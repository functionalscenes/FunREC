"""The 3D stage both viewers share: meshes, materials, light, the cutaway and the drawn joints."""
from __future__ import annotations

import html
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import viser
import viser.transforms as vtf

from toolkit.viz import meshes
from toolkit.viz.meshes import Mesh
from toolkit.viz.scene import PRISMATIC, REVOLUTE, FunctionalScene, Part

CAPTURED, CLAY = "Captured", "Clay"

PART_COLORS = ("#E8694A", "#3B8BD9", "#2FA58A", "#EFAE3B", "#8A6FD1", "#D65B94", "#74AB3D", "#3DB4C8")
CLAY_COLOR = "#F1EDE6"
ACCENT = "#FF5A36"
INK = "#1F2933"
BRAND = (31, 111, 120)

CUT_STEP = 0.1           # m between two positions of the cutaway
FIELD_OF_VIEW = np.radians(50)
SAME_SURFACE = 0.03      # m; surface of two predictions closer than this counts as the same


def rgb(color: str) -> np.ndarray:
    """"#RRGGBB" as three floats in 0..1."""
    return np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255


def rgb255(color: str) -> tuple[int, int, int]:
    return tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))


def part_color(scene: FunctionalScene, part: Part) -> str:
    return PART_COLORS[[p.id for p in scene.parts].index(part.id) % len(PART_COLORS)]


# ---------- Geometry of a scene ----------

@dataclass(eq=False)
class PreparedScene:
    """A scene with its meshes loaded, in the scene's world."""
    scene: FunctionalScene
    up: np.ndarray                # (3,) unit vector
    static: Mesh
    parts: dict[int, Mesh]        # at state 0
    floor: float                  # height of the floor along `up`
    top: float                    # height of the highest static surface
    ceiling: float | None         # height of the ceiling, when the scene has one
    _bodies: dict[int, np.ndarray] = field(default_factory=dict)

    @property
    def colored(self) -> bool:
        return self.static.colors is not None

    def bounds(self, part: Part) -> tuple[np.ndarray, np.ndarray]:
        """Corners of the box around a part over its whole motion."""
        points = self.body(part)
        T = part.joint.transforms(np.linspace(*part.limits, 9))
        moved = np.einsum("nij,kj->nki", T[:, :3, :3], points) + T[:, None, :3, 3]
        return moved.reshape(-1, 3).min(axis=0), moved.reshape(-1, 3).max(axis=0)

    def body(self, part: Part) -> np.ndarray:
        """Points of the main pieces of a part's mesh at state 0."""
        if part.id not in self._bodies:
            mesh = self.parts[part.id]
            vertices = mesh.keep_faces(meshes.main_pieces(mesh)).vertices
            self._bodies[part.id] = vertices[:: max(1, len(vertices) // 5000)].astype(np.float64)
        return self._bodies[part.id]


def prepare_scene(scene: FunctionalScene, max_triangles: int, cache_dir: Path | None, up=None,
                  report=lambda share: None) -> PreparedScene:
    """report(share) is called with the finished share of the work, 0 to 1."""
    start = time.time()
    paths = [Path(p) for p in (*(p.mesh_path for p in scene.parts), *(s.path for s in scene.statics))]
    total, done = max(sum(p.stat().st_size for p in paths if p.is_file()), 1), 0

    def load(path, limit: int) -> Mesh:
        nonlocal done
        size = Path(path).stat().st_size if Path(path).is_file() else 0
        mesh = meshes.prepare(path, limit, cache_dir, lambda share: report(0.9 * (done + share * size) / total))
        done += size
        report(0.9 * done / total)
        return mesh

    print(f"Preparing {scene.source.lower()} of {scene.name} ({len(scene.parts)} parts) ...", flush=True)
    parts = {p.id: load(p.mesh_path, max(max_triangles // 10, 20_000)).moved(p.world)
             for p in scene.parts}
    # Separate predictions overlap, and what is covered twice is dropped when they are combined.
    share = int(max_triangles / len(scene.statics) ** 0.75)

    def make_static() -> Mesh:
        statics = [load(s.path, share).moved(s.world) for s in scene.statics]
        return statics[0] if len(statics) == 1 else _combine_statics(scene, statics, parts)

    if len(scene.statics) == 1:
        static = make_static()
    else:
        key = [[*meshes.file_key(s.path), s.world.tolist()] for s in scene.statics]
        key += [[*meshes.file_key(p.mesh_path), p.joint.kind, p.joint.axis.tolist(), p.joint.pivot.tolist(),
                 float(p.states[0]), float(p.states[-1])] for p in scene.parts]
        static = meshes.cached(make_static, [*key, share, SAME_SURFACE], cache_dir)

    cameras = np.stack([scene.cameras[f] for f in scene.frames[:: max(1, len(scene.frames) // 200)]])
    if up is None:
        up = meshes.estimate_up(static, cameras)
    if static.colors is None:
        static = meshes.without_outer_shell(static, cameras[:: max(1, len(cameras) // 40), :3, 3])

    prepared = PreparedScene(scene, up, static, parts, floor=_find_floor(static, up),
                             top=float((static.vertices @ up).max()), ceiling=None)
    prepared.ceiling = _find_ceiling(prepared)
    report(1.0)
    print(f"  ready in {time.time() - start:.1f} s, {len(static.faces) / 1e6:.2f} M triangles", flush=True)
    return prepared


def _combine_statics(scene: FunctionalScene, statics: list[Mesh], parts: dict[int, Mesh]) -> Mesh:
    """One static mesh from the predictions of several interactions.

    Each of them sees the parts of the other interactions as static, and large areas are covered more
    than once. Surface on another interaction's part is dropped, and surface is only added where the
    previous meshes have none.
    """
    combined = None
    for source, mesh in zip(scene.statics, statics):
        for part in scene.parts:
            if part.id != source.interaction_id:
                # The other recording may have seen the part as it was left, not only at state 0.
                for state in {0.0, float(part.states[0]), float(part.states[-1])}:
                    moved = parts[part.id].moved(part.joint.transform(state))
                    mesh = mesh.keep_faces(~meshes.covered_faces(mesh, moved, SAME_SURFACE, overlap=0.0))
        if combined is not None:
            mesh = mesh.keep_faces(~meshes.covered_faces(mesh, combined, SAME_SURFACE))
        combined = mesh if combined is None else _concatenate(combined, mesh)
    return combined


def _concatenate(a: Mesh, b: Mesh) -> Mesh:
    colors = None if a.colors is None or b.colors is None else np.concatenate([a.colors, b.colors])
    return Mesh(np.concatenate([a.vertices, b.vertices]),
                np.concatenate([a.faces, b.faces + np.uint32(len(a.vertices))]),
                np.concatenate([a.normals, b.normals]), colors, np.concatenate([a.occlusion, b.occlusion]))


def _find_floor(static: Mesh, up: np.ndarray) -> float:
    """The height with the most surface that faces up, close to the bottom of the scene."""
    normals, areas = meshes.normals_and_areas(static.vertices, static.faces)
    heights = static.face_centers() @ up
    bottom = float(np.percentile(heights, 0.5))
    level = (normals @ up > 0.9) & (heights > bottom - 0.1) & (heights < bottom + 0.4)
    if areas[level].sum() < 0.01 * areas.sum():
        return bottom  # the floor was not recorded
    area, edges = np.histogram(heights[level], bins=np.arange(bottom - 0.1, bottom + 0.45, 0.05), weights=areas[level])
    best = int(np.argmax(area))
    level &= (heights >= edges[best]) & (heights <= edges[best + 1])
    return float(np.average(heights[level], weights=areas[level]))


def _find_ceiling(prepared: PreparedScene) -> float | None:
    """The lowest height above all parts where a large share of the room is covered from above."""
    static, up = prepared.static, prepared.up
    normals, areas = meshes.normals_and_areas(static.vertices, static.faces)
    heights = static.face_centers() @ up
    facing = normals @ up
    floor_area = areas[(facing > 0.9) & (heights < prepared.floor + 0.3)].sum()
    lowest = prepared.floor + 1.9
    for part in prepared.scene.parts:
        low, high = prepared.bounds(part)
        corners = np.array([[x, y, z] for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
        lowest = max(lowest, float(np.percentile(corners @ up, 60)))
    down = (facing < -0.9) & (heights > lowest)
    if floor_area == 0 or areas[down].sum() < 0.08 * floor_area:
        return None
    edges = np.arange(lowest, prepared.top + 0.1, 0.05)
    area, _ = np.histogram(heights[down], bins=edges, weights=areas[down])
    if len(area) == 0:
        return None
    wide = np.flatnonzero(area >= 0.2 * area.max())
    return float(edges[wide[0]])


# ---------- The stage ----------

class Stage:
    """Shows one `PreparedScene` in a viser server."""

    def __init__(self, server: viser.ViserServer):
        self.server = server
        self.prepared: PreparedScene | None = None
        self.look = CLAY
        self.tint_parts = False
        self.selected: int | None = None
        self._levels = np.zeros(0)
        self._slabs: list[Mesh] = []
        self._slab_nodes: list[viser.GlbHandle] = []
        self._part_frames: dict[int, viser.FrameHandle] = {}
        self._part_nodes: dict[int, viser.GlbHandle] = {}
        self._joint_nodes: list[viser.SceneNodeHandle] = []
        self._cut = np.inf
        self._shows = 0
        self._flights: dict[int, tuple] = {}
        _configure(server)

    @property
    def scene(self) -> FunctionalScene:
        return self.prepared.scene

    # ----- Showing a scene -----

    def path(self, name: str) -> str:
        """The scene tree path for a node that goes away together with the scene on the stage.

        Every scene gets paths of its own.
        """
        return f"/scene{self._shows}/{name}"

    def show(self, prepared: PreparedScene, look: str | None = None) -> None:
        with self.server.atomic():
            self.clear()
            self._shows += 1
            self._root = self.server.scene.add_frame(self.path("")[:-1], show_axes=False)
            self.prepared = prepared
            self.look = look or (CAPTURED if prepared.colored else CLAY)
            if not prepared.colored:
                self.look = CLAY
            self.server.scene.set_up_direction(prepared.up)
            _light(self.server, prepared)
            low = prepared.floor + 0.4
            self._levels = np.arange(low, prepared.top, CUT_STEP)
            self._slabs = meshes.slice_by_height(prepared.static, prepared.up, self._levels)
            shown = prepared.static
            if prepared.ceiling is not None:
                shown = shown.keep_faces(shown.face_centers() @ prepared.up < prepared.ceiling - 0.03)
            self._sight = meshes.Sight(shown)
            for i, slab in enumerate(self._slabs):
                self._slab_nodes.append(
                    None if slab.is_empty else self._add_mesh(self.path(f"static/{i:03d}"), slab, None))
            for part in prepared.scene.parts:
                self._part_frames[part.id] = self.server.scene.add_frame(self.path(f"parts/{part.id}"), show_axes=False)
                self._part_nodes[part.id] = self._add_mesh(
                    self.path(f"parts/{part.id}/mesh"), prepared.parts[part.id], part)
            self.cut_at(self._cut)

    def clear(self) -> None:
        self.select(None)
        if self.prepared is not None:
            self._root.remove()  # and everything below it
        self.prepared = None
        self._slab_nodes, self._part_nodes, self._part_frames = [], {}, {}

    def _add_mesh(self, name: str, mesh: Mesh, part: Part | None) -> viser.GlbHandle:
        # Light is baked into the colours (see _glb). The one thing that changes is where the parts are,
        # so only they throw a shadow, and only the static scene receives it.
        return self.server.scene.add_glb(name, self._glb(mesh, part), cast_shadow=False,
                                         receive_shadow=False if part is not None else 0.28)

    def _glb(self, mesh: Mesh, part: Part | None) -> bytes:
        occlusion = mesh.occlusion[:, None].astype(np.float64)
        if self.look == CAPTURED and mesh.colors is not None:
            # A scan already holds the light of the room it was taken in.
            color = mesh.colors / 255 * (0.8 + 0.2 * occlusion)
            if part is not None and (self.tint_parts or part.id == self.selected):
                brightness = color.mean(axis=1, keepdims=True)
                color = 0.45 * color + 0.55 * rgb(part_color(self.scene, part)) * (0.45 + 0.65 * brightness)
        else:
            base = rgb(CLAY_COLOR if part is None else part_color(self.scene, part))
            # A part turns towards the light when it opens, so its enclosed side is not darkened as much.
            shade = _tinted_occlusion(occlusion if part is None else 0.45 + 0.55 * occlusion)
            color = base * _studio_light(mesh.normals, self.prepared.up) * shade
        return meshes.to_glb(mesh, color, normals=part is not None, double_sided=part is not None)

    def restyle(self, look: str | None = None, tint_parts: bool | None = None) -> None:
        """Change the colours without touching poses, the cut or the camera."""
        look = self.look if look is None or not self.prepared.colored else look
        static_changed = look != self.look
        self.look = look
        self.tint_parts = self.tint_parts if tint_parts is None else tint_parts
        with self.server.atomic():
            if static_changed:
                for node, slab in zip(self._slab_nodes, self._slabs):
                    if node is not None:
                        node.glb_data = self._glb(slab, None)
            for part in self.scene.parts:
                self._restyle_part(part)

    def _restyle_part(self, part: Part) -> None:
        self._part_nodes[part.id].glb_data = self._glb(self.prepared.parts[part.id], part)

    # ----- Cutaway -----

    @property
    def cut_range(self) -> tuple[float, float]:
        """Lowest and highest position of the cutaway, in metres above the floor."""
        return 0.4, float(np.ceil((self.prepared.top - self.prepared.floor) / CUT_STEP) * CUT_STEP)

    def default_cut(self) -> float:
        low, high = self.cut_range
        if self.prepared.ceiling is None:
            return high
        steps = np.floor((self.prepared.ceiling - 0.03 - self.prepared.floor - low) / CUT_STEP + 1e-6)
        return float(low + max(steps, 0) * CUT_STEP)

    def cut_at(self, height: float) -> None:
        """Hide static surface more than `height` metres above the floor."""
        self._cut = height
        bottoms = np.concatenate([[-np.inf], self._levels])
        with self.server.atomic():
            for node, bottom in zip(self._slab_nodes, bottoms):
                if node is not None:
                    node.visible = bool(bottom < self.prepared.floor + height - CUT_STEP / 2)

    # ----- Parts -----

    def part_node(self, part_id: int) -> viser.GlbHandle:
        return self._part_nodes[part_id]

    def place(self, part_id: int, T: np.ndarray) -> None:
        frame, node = self._part_frames[part_id], self._part_nodes[part_id]
        # A closed part lies in the surface around it, where its shadow would only be noise.
        away = bool(np.abs(T - np.eye(4)).max() > 0.02)
        if node.cast_shadow != away:
            node.cast_shadow = away
        frame.wxyz = vtf.SO3.from_matrix(T[:3, :3]).wxyz
        frame.position = T[:3, 3]

    def select(self, part_id: int | None) -> None:
        """Highlight a part and draw its joint. None clears the selection."""
        if part_id == self.selected:
            return
        previous, self.selected = self.selected, part_id
        with self.server.atomic():
            for node in self._joint_nodes:
                node.remove()
            self._joint_nodes = []
            for changed in (previous, part_id):
                if changed in self._part_nodes and self.look == CAPTURED and not self.tint_parts:
                    self._restyle_part(self.scene.part(changed))
            if part_id is not None:
                self._draw_joint(self.scene.part(part_id))

    def set_joint_visible(self, visible: bool) -> None:
        for node in self._joint_nodes:
            node.visible = visible

    # ----- Joint drawing -----

    def motion_path(self, part: Part, states) -> np.ndarray:
        """Where the part's handle goes: the point of the part that moves most, at the given states."""
        T = part.joint.transforms(states)
        anchor = self._anchor(part)
        return T[:, :3, :3] @ anchor + T[:, :3, 3]

    def _anchor(self, part: Part) -> np.ndarray:
        """A point of the part, at state 0, that shows its motion well."""
        vertices = self.prepared.body(part)
        axis, pivot = part.joint.axis, part.joint.pivot
        center = (vertices.min(axis=0) + vertices.max(axis=0)) / 2
        if part.joint.kind == PRISMATIC:
            along = vertices @ axis
            return center + (np.percentile(along, 99) - center @ axis) * axis
        offset = vertices - pivot
        radial = offset - (offset @ axis)[:, None] * axis
        distance = np.linalg.norm(radial, axis=1)
        far = distance >= np.percentile(distance, 95)
        direction = radial[far].mean(axis=0)
        direction /= max(np.linalg.norm(direction), 1e-9)
        middle = pivot + np.median(offset @ axis) * axis
        return middle + direction * (np.percentile(distance, 99) + 0.02)

    def _draw_joint(self, part: Part) -> None:
        add, joint = self.server.scene, part.joint
        accent = rgb255(ACCENT)
        path = self.motion_path(part, np.linspace(*part.limits, 40))
        if joint.kind == REVOLUTE:
            along = (self.prepared.body(part) - joint.pivot) @ joint.axis
            low, high = along.min() - 0.06, along.max() + 0.06
            ends = joint.pivot + np.array([[low], [high]]) * joint.axis
            self._joint_nodes.append(_tube(add, "/joint/axis", ends, 0.006, INK))
            for i, end in enumerate(ends):
                self._joint_nodes.append(add.add_icosphere(f"/joint/end{i}", radius=0.014, color=rgb255(INK),
                                                           position=end, cast_shadow=False))
        self._joint_nodes.append(_tube(add, "/joint/path", path, 0.005, ACCENT))
        for i, (tip, before) in enumerate(((path[-1], path[-3]), (path[0], path[2]))):
            if i == 0:
                self._joint_nodes.append(_cone(add, "/joint/head", tip, tip - before, ACCENT))
            else:
                self._joint_nodes.append(add.add_icosphere("/joint/start", radius=0.011, color=accent, position=tip,
                                                           cast_shadow=False))

    # ----- Camera -----

    def overview(self, parts: list[Part] | None = None) -> tuple[np.ndarray, np.ndarray]:
        """(position, look_at) from which the given parts are seen from the front, from above and a little
        from the side."""
        prepared, up = self.prepared, self.prepared.up
        parts = parts or prepared.scene.parts
        boxes = [prepared.bounds(p) for p in parts]
        low = np.min([b[0] for b in boxes], axis=0)
        high = np.max([b[1] for b in boxes], axis=0)
        target = (low + high) / 2
        frames = [f for p in parts for f in prepared.scene.frames if p.interval[0] <= f <= p.interval[1]]
        cameras = np.array([prepared.scene.cameras[f][:3, 3] for f in frames[:: max(1, len(frames) // 100)]]
                           or [prepared.scene.cameras[prepared.scene.frames[0]][:3, 3]])
        toward = cameras.mean(axis=0) - target
        toward -= (toward @ up) * up
        if np.linalg.norm(toward) < 0.05:  # people walk around in the middle of the parts
            toward = -prepared.scene.cameras[prepared.scene.frames[0]][:3, 2]
            toward -= (toward @ up) * up
        toward /= np.linalg.norm(toward)
        side = np.cross(up, toward)
        # From the side of the handle an open door does not hide what is behind it.
        if len(parts) == 1 and parts[0].joint.kind == REVOLUTE and (target - parts[0].joint.pivot) @ side < 0:
            side = -side
        size = np.linalg.norm(high - low)
        distance = 0.75 + 0.9 * size
        level = float(np.clip(20 + 6 * size, 20, 48))

        def seen_from(turn: float, pitch: float) -> np.ndarray:
            around = np.cos(np.radians(turn)) * toward + np.sin(np.radians(turn)) * side
            return target + distance * (np.cos(np.radians(pitch)) * around + np.sin(np.radians(pitch)) * up)

        if len(parts) > 1:
            corners = np.array([[x, y, z] for low, high in boxes
                                for x in (low[0], high[0]) for y in (low[1], high[1]) for z in (low[2], high[2])])
            return _fit_view(corners, target - seen_from(0, level), up)
        # Take the first of these views, best ones first, in which little stands in front of the part.
        body = prepared.body(parts[0])
        body = body[:: max(1, len(body) // 200)]
        views = [seen_from(turn, pitch) for pitch in (level, level + 15) for turn in (32, -32, 12, -12, 50, -50)]
        shares = [self._sight.visible_share(view, body) for view in views]
        good = next((i for i, share in enumerate(shares) if share > 0.9 * max(shares)), 0)
        return views[good], target

    def look_from(self, position, look_at, seconds: float = 0.0) -> None:
        """Set where new browser windows start, and move those that are open within `seconds`."""
        position, look_at = np.asarray(position, dtype=np.float64), np.asarray(look_at, dtype=np.float64)
        self.server.initial_camera.position = tuple(position)
        self.server.initial_camera.look_at = tuple(look_at)
        self.server.initial_camera.fov = FIELD_OF_VIEW
        self._flights = {}
        for client_id, client in self.server.get_clients().items():
            if seconds > 0:
                start = (np.array(client.camera.position), np.array(client.camera.look_at))
                self._flights[client_id] = (time.perf_counter(), seconds, start, (position, look_at))
            else:
                self._move_client(client, position, look_at)

    def _move_client(self, client, position, look_at) -> None:
        with client.atomic():
            client.camera.up_direction = self.prepared.up
            client.camera.position = position
            client.camera.look_at = look_at

    def fly(self) -> None:
        """Continue the movements that `look_from` started. Called by the viewers' loops."""
        clients = self.server.get_clients()
        for client_id, (began, seconds, start, end) in list(self._flights.items()):
            share = min((time.perf_counter() - began) / seconds, 1.0)
            if client_id in clients:
                eased = share * share * (3 - 2 * share)
                self._move_client(clients[client_id], *((1 - eased) * a + eased * b for a, b in zip(start, end)))
            if share >= 1 or client_id not in clients:
                del self._flights[client_id]


def _fit_view(points: np.ndarray, forward: np.ndarray, up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(position, look_at) of the closest camera that looks along `forward` and has all points in its picture."""
    forward = forward / np.linalg.norm(forward)
    right = np.cross(forward, up)
    right /= np.linalg.norm(right)
    above = np.cross(right, forward)
    depth = points @ forward
    tall = 0.8 * np.tan(FIELD_OF_VIEW / 2)  # some air around the parts
    center, nearest = [], []
    for side, slope in ((right, 1.2 * tall), (above, tall)):
        # A point is in the picture if |point - camera| along `side` <= slope * its depth. Both borders
        # together give the camera's position along `side` and how far forward it can go.
        low, high = (points @ side + slope * depth).min(), (points @ side - slope * depth).max()
        center.append((low + high) / 2)
        nearest.append((low - high) / (2 * slope))
    position = center[0] * right + center[1] * above + min(nearest) * forward
    return position, position + (depth.mean() - min(nearest)) * forward


# ---------- Look of the page ----------

def _configure(server: viser.ViserServer) -> None:
    server.gui.configure_theme(control_layout="collapsible", control_width="medium", dark_mode=False,
                               show_logo=False, show_share_button=False, brand_color=BRAND)
    top, bottom = np.array([250, 251, 252.0]), np.array([218, 224, 230.0])
    ramp = np.linspace(0, 1, 512)[:, None] ** 1.3
    gradient = (top + ramp * (bottom - top))[:, None, :].repeat(2, axis=1)
    server.scene.set_background_image(np.round(gradient).astype(np.uint8), format="png")


def _side_directions(up: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Two horizontal unit vectors at a right angle, the same ones for every mesh of a scene."""
    side = np.cross(up, np.eye(3)[np.argmin(np.abs(up))])
    side /= np.linalg.norm(side)
    return side, np.cross(up, side)


def _studio_light(normals: np.ndarray, up: np.ndarray) -> np.ndarray:
    """Soft light from above and slightly from one side, (V, 1). Each wall of a room gets its own tone."""
    side, front = _side_directions(up)
    light = 0.91 + 0.10 * (normals @ up) + 0.06 * (normals @ side) + 0.035 * (normals @ front)
    return light[:, None]


def _tinted_occlusion(occlusion: np.ndarray) -> np.ndarray:
    """Occlusion as a colour: enclosed places turn slightly warm instead of grey."""
    return np.array([0.46, 0.41, 0.38]) + np.array([0.54, 0.59, 0.62]) * np.clip(occlusion * 1.12, 0, 1) ** 1.1


def _light(server: viser.ViserServer, prepared: PreparedScene) -> None:
    """A single light for the shadows of the parts and for the drawn joints."""
    server.scene.configure_default_lights(enabled=False)
    server.scene.configure_environment_map(None)
    side, front = _side_directions(prepared.up)
    toward = prepared.up + 0.28 * side + 0.18 * front
    toward /= np.linalg.norm(toward)
    center = (prepared.static.vertices.min(axis=0) + prepared.static.vertices.max(axis=0)) / 2
    server.scene.add_light_directional("/light/key", intensity=2.2, cast_shadow=True,
                                       position=tuple(center + 12 * toward))
    server.scene.add_light_ambient("/light/fill", intensity=1.6)


def _tube(scene, name, points, radius, color, sides=10):
    """A round line through `points`, as a mesh."""
    points = np.asarray(points, dtype=np.float64)
    tangent = np.gradient(points, axis=0)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-12)[:, None]
    helper = np.eye(3)[np.argmin(np.abs(tangent).sum(axis=0))]
    u = np.cross(tangent, helper)
    u /= np.linalg.norm(u, axis=1)[:, None]
    v = np.cross(tangent, u)
    angle = 2 * np.pi * np.arange(sides) / sides
    ring = np.cos(angle)[None, :, None] * u[:, None] + np.sin(angle)[None, :, None] * v[:, None]
    vertices = (points[:, None] + radius * ring).reshape(-1, 3)
    i = np.arange(len(points) - 1)[:, None] * sides
    j, k = np.arange(sides)[None], (np.arange(sides) + 1)[None] % sides
    faces = np.concatenate([np.stack([i + j, i + k, i + sides + j], axis=-1).reshape(-1, 3),
                            np.stack([i + k, i + sides + k, i + sides + j], axis=-1).reshape(-1, 3)])
    return scene.add_mesh_simple(name, vertices, faces, color=rgb255(color), side="double", cast_shadow=False,
                                 receive_shadow=False)


def _cone(scene, name, tip, direction, color, length=0.045, radius=0.017, sides=20):
    direction = direction / max(np.linalg.norm(direction), 1e-12)
    u = np.cross(direction, np.eye(3)[np.argmin(np.abs(direction))])
    u /= np.linalg.norm(u)
    v = np.cross(direction, u)
    angle = 2 * np.pi * np.arange(sides) / sides
    ring = tip + radius * (np.cos(angle)[:, None] * u + np.sin(angle)[:, None] * v)
    vertices = np.concatenate([ring, [tip + length * direction, tip]])
    j, k = np.arange(sides), (np.arange(sides) + 1) % sides
    faces = np.concatenate([np.stack([j, k, np.full(sides, sides)], axis=1),
                            np.stack([k, j, np.full(sides, sides + 1)], axis=1)])
    return scene.add_mesh_simple(name, vertices, faces, color=rgb255(color), side="double", cast_shadow=False,
                                 receive_shadow=False)


def card(title: str, subtitle: str = "", chips: list[tuple[str, str]] = ()) -> str:
    """A small HTML block for the control panel. `chips` are (text, colour) pairs."""
    badges = "".join(
        f'<span style="display:inline-block;margin:6px 6px 0 0;padding:2px 9px;border-radius:99px;font-size:11px;'
        f'font-weight:600;background:{color}22;color:{color}">{html.escape(text)}</span>' for text, color in chips)
    return (f'<div style="padding:10px 14px 8px;line-height:1.4">'
            f'<div style="font-size:15px;font-weight:650;letter-spacing:-.01em">{html.escape(title)}</div>'
            f'<div style="font-size:12px;opacity:.7;margin-top:2px">{html.escape(subtitle)}</div>{badges}</div>')
