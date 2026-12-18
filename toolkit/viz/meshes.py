"""Meshes for the viewers: loading, simplifying, shading and writing them for the browser.

The result of `prepare` is cached on disk, outside the dataset folder. It carries ambient occlusion per
vertex, which shows the shape of meshes without texture.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

# Part of the cache key: raise it when `prepare` changes what it returns.
CACHE_VERSION = 1

MAX_EDGE = 0.5            # m; longer edges are split, so that occlusion can vary across a wall
OCCLUSION_STEP = 0.1      # edges along which occlusion changes by more are split as well ...
MIN_EDGE = 0.05           # ... down to this length in m
CREASE_ANGLE = 35.0       # degrees; faces that meet at a larger angle keep a hard edge
OCCLUSION_RADIUS = 0.45   # m
OCCLUSION_RAYS = 40


@dataclass(frozen=True, eq=False)
class Mesh:
    vertices: np.ndarray                 # (V, 3) float32
    faces: np.ndarray                    # (F, 3) uint32
    normals: np.ndarray                  # (V, 3) float32
    colors: np.ndarray | None            # (V, 3) uint8 sRGB, or None for an uncoloured mesh
    occlusion: np.ndarray                # (V,) float32, 1 = open, 0 = fully enclosed

    @property
    def is_empty(self) -> bool:
        return len(self.faces) == 0

    def moved(self, T: np.ndarray) -> "Mesh":
        if np.array_equal(T, np.eye(4)):
            return self
        R, t = T[:3, :3], T[:3, 3]
        return replace(self, vertices=(self.vertices @ R.T + t).astype(np.float32),
                       normals=(self.normals @ R.T).astype(np.float32))

    def keep_faces(self, keep: np.ndarray) -> "Mesh":
        faces = self.faces[keep]
        used, inverse = np.unique(faces, return_inverse=True)
        return Mesh(self.vertices[used], inverse.reshape(-1, 3).astype(np.uint32), self.normals[used],
                    None if self.colors is None else self.colors[used], self.occlusion[used])

    def face_centers(self) -> np.ndarray:
        return self.vertices[self.faces].mean(axis=1)

    def face_normals(self) -> np.ndarray:
        return normals_and_areas(self.vertices, self.faces)[0]


def normals_and_areas(vertices, faces):
    """Unit normals and areas."""
    a, b, c = (vertices[faces[:, i]].astype(np.float64) for i in range(3))
    cross = np.cross(b - a, c - a)
    length = np.linalg.norm(cross, axis=1)
    return cross / np.maximum(length, 1e-20)[:, None], length / 2


# ---------- Preparing a mesh ----------

def prepare(path: str | Path, max_triangles: int, cache_dir: str | Path | None = None, report=None) -> Mesh:
    """Read a PLY and make it ready to show. `cache_dir` None disables the cache.

    report(share) is called with the finished share of the work, 0 to 1, while the mesh is prepared.
    """
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Mesh not found: {path}")
    return cached(lambda: _prepare(path, max_triangles, report or (lambda share: None)),
                  file_key(path) + [max_triangles], cache_dir)


def file_key(path: Path) -> list:
    """Identifies the content of a file without reading it."""
    stat = Path(path).stat()
    return [str(Path(path).resolve()), stat.st_size, stat.st_mtime_ns]


def cached(make, key: list, cache_dir: str | Path | None) -> Mesh:
    """The mesh that `make` returns, from disk when it was made before with the same `key`."""
    if cache_dir is None:
        return make()
    settings = [CACHE_VERSION, MAX_EDGE, OCCLUSION_STEP, MIN_EDGE, CREASE_ANGLE, OCCLUSION_RADIUS, OCCLUSION_RAYS, key]
    path = Path(cache_dir) / f"{hashlib.sha256(json.dumps(settings).encode()).hexdigest()[:24]}.npz"
    if path.is_file():
        return _read_cache(path)
    mesh = make()
    _write_cache(path, mesh)
    return mesh


def _read_cache(path: Path) -> Mesh:
    with np.load(path) as data:
        return Mesh(data["vertices"], data["faces"], data["normals"],
                    data["colors"] if "colors" in data else None, data["occlusion"])


def _write_cache(path: Path, mesh: Mesh) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: v for k, v in vars(mesh).items() if v is not None}
    partial = path.with_name(f"{path.stem}.{os.getpid()}.partial.npz")
    np.savez(partial, **arrays)
    os.replace(partial, path)  # two viewers may prepare the same mesh at once


def _prepare(path: Path, max_triangles: int, report) -> Mesh:
    import open3d as o3d

    mesh = o3d.io.read_triangle_mesh(str(path))
    if len(mesh.triangles) == 0:
        raise ValueError(f"{path} has no triangles.")
    report(0.05)
    mesh.merge_close_vertices(1e-5)  # join vertices that are stored once per triangle
    if len(mesh.triangles) > max_triangles:
        mesh = _simplify(mesh, max_triangles)
    report(0.3)
    mesh.remove_degenerate_triangles()
    mesh.remove_duplicated_triangles()
    mesh.remove_unreferenced_vertices()

    vertices = np.asarray(mesh.vertices, dtype=np.float64)
    faces = np.asarray(mesh.triangles, dtype=np.int64)
    colors = np.asarray(mesh.vertex_colors) if mesh.has_vertex_colors() else None
    budget = int(1.2 * max_triangles)
    while True:
        edges = _Edges(faces)
        split = edges.lengths(vertices) > MAX_EDGE
        if not split.any() or edges.faces_after(split) > budget:
            break
        faces, pairs = edges.split(split, len(vertices))
        vertices = np.concatenate([vertices, vertices[pairs].mean(axis=1)])
        colors = None if colors is None else np.concatenate([colors, colors[pairs].mean(axis=1)])

    vertices, faces, normals, colors = _crease_normals(vertices, faces, colors, CREASE_ANGLE)
    report(0.5)
    scene = raycaster(vertices, faces)
    occlusion = _ambient_occlusion(scene, vertices, normals, lambda share: report(0.5 + 0.5 * share))
    for _ in range(8 if colors is None else 0):
        # Split triangles across which the occlusion changes by more than OCCLUSION_STEP, at their longest edge.
        edges = _Edges(faces)
        lengths = edges.lengths(vertices)
        change = np.abs(occlusion[edges.ends[:, 0]] - occlusion[edges.ends[:, 1]])
        coarse = ((change > OCCLUSION_STEP) & (lengths > 2 * MIN_EDGE))[edges.of_face].any(axis=1)
        longest = np.argmax(lengths[edges.of_face], axis=1)
        split = np.zeros(len(lengths), dtype=bool)
        split[edges.of_face[coarse, longest[coarse]]] = True
        if not split.any() or edges.faces_after(split) > budget:
            break
        faces, pairs = edges.split(split, len(vertices))
        new, new_normals = vertices[pairs].mean(axis=1), normals[pairs].mean(axis=1)
        new_normals /= np.maximum(np.linalg.norm(new_normals, axis=1), 1e-20)[:, None]
        occlusion = np.concatenate([occlusion, _ambient_occlusion(scene, new, new_normals)])
        vertices, normals = np.concatenate([vertices, new]), np.concatenate([normals, new_normals])
    return Mesh(vertices.astype(np.float32), faces.astype(np.uint32), normals.astype(np.float32),
                None if colors is None else np.round(np.clip(colors, 0, 1) * 255).astype(np.uint8),
                occlusion.astype(np.float32))


def _simplify(mesh, max_triangles):
    import open3d as o3d

    if not mesh.has_vertex_colors():
        return mesh.simplify_quadric_decimation(max_triangles)
    # The colours of a scan sit on its vertices: merge vertices on a regular grid.
    if not mesh.has_vertex_normals():
        mesh.compute_vertex_normals()
    size = np.sqrt(2 * mesh.get_surface_area() / max_triangles)
    for _ in range(8):
        coarse = mesh.simplify_vertex_clustering(size, o3d.geometry.SimplificationContraction.Average)
        if len(coarse.triangles) <= max_triangles:
            break
        size *= 1.02 * np.sqrt(len(coarse.triangles) / max_triangles)
    # Orient each face like the averaged normals of its vertices.
    faces = np.asarray(coarse.triangles).copy()
    normals, _ = normals_and_areas(np.asarray(coarse.vertices), faces)
    turned = np.einsum("ij,ij->i", normals, np.asarray(coarse.vertex_normals)[faces].sum(axis=1)) < 0
    faces[turned] = faces[turned][:, ::-1]
    coarse.triangles = o3d.utility.Vector3iVector(faces)
    return coarse


class _Edges:
    """The edges of a triangle mesh, and the mesh that results from splitting some of them at the middle.

    Both faces of an edge get the same new vertex, so no cracks open.
    """

    def __init__(self, faces: np.ndarray):
        self.faces = faces
        edges = np.sort(faces[:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2), axis=1)
        key = edges[:, 0].astype(np.int64) << 32 | edges[:, 1]
        key, inverse = np.unique(key, return_inverse=True)
        self.ends = np.column_stack([key >> 32, key & 0xFFFFFFFF])   # (E, 2) vertices
        self.of_face = inverse.reshape(-1, 3)                        # (F, 3) edges 01, 12 and 20

    def lengths(self, vertices: np.ndarray) -> np.ndarray:
        return np.linalg.norm(vertices[self.ends[:, 0]] - vertices[self.ends[:, 1]], axis=1)

    def faces_after(self, split: np.ndarray) -> int:
        return len(self.faces) + int(split[self.of_face].sum())

    def split(self, split: np.ndarray, num_vertices: int) -> tuple[np.ndarray, np.ndarray]:
        """The new faces, and the (N, 2) pairs of vertices whose middles are the new vertices."""
        middle = np.full(len(self.ends), -1)
        middle[split] = num_vertices + np.arange(split.sum())
        m = middle[self.of_face]
        out = [self.faces[(m < 0).all(axis=1)]]
        for k in range(3):  # rotate, so that every case is handled once
            a, b, c = (self.faces[:, (i + k) % 3] for i in range(3))
            ab, bc, ca = (m[:, (i + k) % 3] for i in range(3))
            one = (ab >= 0) & (bc < 0) & (ca < 0)
            out += [np.stack(t, axis=1)[one] for t in ((a, ab, c), (ab, b, c))]
            two = (ab >= 0) & (bc >= 0) & (ca < 0)
            out += [np.stack(t, axis=1)[two] for t in ((ab, b, bc), (a, ab, bc), (a, bc, c))]
        three = (m >= 0).all(axis=1)
        a, b, c = self.faces[three].T
        ab, bc, ca = m[three].T
        out += [np.stack(t, axis=1) for t in ((a, ab, ca), (ab, b, bc), (ca, bc, c), (ab, bc, ca))]
        return np.concatenate(out), self.ends[split]


def _crease_normals(vertices, faces, colors, angle):
    """Smooth normals that stop at sharp edges. Vertices on such an edge are duplicated."""
    face_normals, areas = normals_and_areas(vertices, faces)
    corner_vertex = faces.reshape(-1)
    corner_face = np.repeat(np.arange(len(faces)), 3)
    order = np.argsort(corner_vertex, kind="stable")
    count = np.bincount(corner_vertex, minlength=len(vertices))
    start = np.concatenate([[0], np.cumsum(count)[:-1]])

    # Every pair of corners at the same vertex; a fan of very many faces keeps its face normals.
    sizes = np.where(count[corner_vertex] <= 48, count[corner_vertex], 0)
    first = np.repeat(np.arange(len(corner_vertex)), sizes)
    offset = np.arange(len(first)) - np.repeat(np.cumsum(sizes) - sizes, sizes)
    second = order[start[corner_vertex[first]] + offset]
    f1, f2 = corner_face[first], corner_face[second]
    smooth = np.einsum("ij,ij->i", face_normals[f1], face_normals[f2]) > np.cos(np.radians(angle))
    weighted = face_normals[f2[smooth]] * areas[f2[smooth], None]
    normals = np.stack([np.bincount(first[smooth], weighted[:, i], minlength=len(corner_vertex))
                        for i in range(3)], axis=1)
    length = np.linalg.norm(normals, axis=1)
    flat = length < 1e-15
    normals[flat] = face_normals[corner_face[flat]]
    normals /= np.maximum(np.linalg.norm(normals, axis=1), 1e-20)[:, None]

    key = np.column_stack([corner_vertex, np.round(normals * 64).astype(np.int64)])
    _, index, inverse = np.unique(key, axis=0, return_index=True, return_inverse=True)
    source = corner_vertex[index]
    return (vertices[source], inverse.reshape(-1, 3), normals[index], None if colors is None else colors[source])


def _ambient_occlusion(scene, vertices, normals, report=lambda share: None):
    """Share of the hemisphere above each vertex that is open within OCCLUSION_RADIUS."""
    import open3d as o3d

    rng = np.random.default_rng(0)
    u, v = (np.arange(OCCLUSION_RAYS) + 0.5) / OCCLUSION_RAYS, rng.random(OCCLUSION_RAYS)
    radius, phi = np.sqrt(u), 2 * np.pi * v
    hemisphere = np.column_stack([radius * np.cos(phi), radius * np.sin(phi), np.sqrt(1 - u)])  # cosine weighted

    helper = np.where(np.abs(normals[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    tangent = np.cross(normals, helper)
    tangent /= np.maximum(np.linalg.norm(tangent, axis=1), 1e-20)[:, None]
    bitangent = np.cross(normals, tangent)
    origins = vertices + 0.004 * normals
    open_share = np.zeros(len(vertices))
    for i, (x, y, z) in enumerate(hemisphere):
        directions = x * tangent + y * bitangent + z * normals
        rays = np.concatenate([origins, directions], axis=1).astype(np.float32)
        hit = scene.cast_rays(o3d.core.Tensor(rays))["t_hit"].numpy()
        open_share += np.clip(hit / OCCLUSION_RADIUS, 0, 1) ** 0.75  # a near hit darkens more than a far one
        report((i + 1) / len(hemisphere))
    return open_share / len(hemisphere)


def raycaster(vertices, faces):
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(vertices, dtype=np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(faces, dtype=np.uint32)))
    return scene


def covered_faces(mesh: Mesh, other: Mesh, distance: float, overlap: float = 0.015) -> np.ndarray:
    """(F,) which faces of `mesh` repeat the surface of `other`, at most `distance` away from it.

    Faces closer than `overlap` to the border of `other` do not count, so that two meshes joined by this
    test overlap a little instead of leaving a gap.
    """
    import open3d as o3d

    centers = mesh.face_centers()
    low, high = other.vertices.min(axis=0) - distance, other.vertices.max(axis=0) + distance
    near = np.flatnonzero(((centers > low) & (centers < high)).all(axis=1))
    covered = np.zeros(len(centers), dtype=bool)
    if len(near) == 0:
        return covered
    scene = raycaster(other.vertices, other.faces)
    normals = mesh.face_normals()[near]
    result = np.ones(len(near), dtype=bool)
    for corner in range(3):
        outward = mesh.vertices[mesh.faces[near, corner]] - centers[near]
        length = np.maximum(np.linalg.norm(outward, axis=1), 1e-9)[:, None]
        points = (centers[near] + outward * (1 + overlap / length)).astype(np.float32)
        closest = scene.compute_closest_points(o3d.core.Tensor(points))["points"].numpy()
        offset = closest - points
        # Past the border the closest surface is off to the side, not above or below.
        sideways = offset - np.einsum("ij,ij->i", offset, normals)[:, None] * normals
        result &= (np.linalg.norm(offset, axis=1) < distance) & (np.linalg.norm(sideways, axis=1) < 0.35 * distance)
    covered[near[result]] = True
    return covered


def main_pieces(mesh: Mesh, share: float = 0.3) -> np.ndarray:
    """(F,) the faces of the largest connected piece and of those with at least `share` of its area."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    # Vertices are doubled at sharp edges; connect them by position.
    _, position = np.unique(np.round(mesh.vertices / 1e-4).astype(np.int64), axis=0, return_inverse=True)
    faces = position.reshape(-1)[mesh.faces]
    n = int(faces.max()) + 1
    links = coo_matrix((np.ones(2 * len(faces), dtype=np.int8),
                        (np.concatenate([faces[:, 0], faces[:, 1]]), np.concatenate([faces[:, 1], faces[:, 2]]))),
                       shape=(n, n))
    _, label = connected_components(links, directed=False)
    piece = label[faces[:, 0]]
    area = np.bincount(piece, weights=normals_and_areas(mesh.vertices, mesh.faces)[1])
    return (area >= share * area.max())[piece]


class Sight:
    """What of a mesh can be seen from where. Surface seen from behind is not drawn, so it hides nothing."""

    def __init__(self, mesh: Mesh):
        self._scene = raycaster(mesh.vertices, mesh.faces)

    def visible_share(self, eye: np.ndarray, points: np.ndarray) -> float:
        """Share of `points` with nothing between them and `eye`."""
        import open3d as o3d

        direction = points - eye
        length = np.linalg.norm(direction, axis=1)
        direction = direction / length[:, None]
        start = np.full(len(points), 0.05)
        blocked, undecided = np.zeros(len(points), dtype=bool), np.ones(len(points), dtype=bool)
        for _ in range(5):  # each round passes one layer of surface that is seen from behind
            rays = np.concatenate([eye + start[:, None] * direction, direction], axis=1).astype(np.float32)
            hit = self._scene.cast_rays(o3d.core.Tensor(rays))
            reach = start + hit["t_hit"].numpy()
            facing = np.einsum("ij,ij->i", hit["primitive_normals"].numpy(), direction) < 0
            before = undecided & (reach < length - 0.06)
            blocked |= before & facing
            undecided = before & ~facing
            if not undecided.any():
                break
            start = np.where(undecided, reach + 0.005, start)
        return float(1 - blocked.mean())


# ---------- Cutting ----------

def without_outer_shell(mesh: Mesh, cameras: np.ndarray) -> Mesh:
    """Drop the outside of a building: faces no camera was in front of, with nothing but sky before them.

    A wall with two sides keeps its inner one, so that a wall between the viewer and the room is seen
    from behind and disappears. Faces that a round uncovers, such as the back of a cabinet, go in the
    next round.
    """
    for _ in range(4):
        smaller = _without_uncovered_faces(mesh, cameras)
        if len(mesh.faces) - len(smaller.faces) < 0.0005 * len(mesh.faces):
            return smaller
        mesh = smaller
    return mesh


def _without_uncovered_faces(mesh: Mesh, cameras: np.ndarray) -> Mesh:
    centers, normals = mesh.face_centers(), mesh.face_normals()
    front = np.zeros(len(centers), dtype=bool)
    for camera in cameras:
        front |= np.einsum("ij,ij->i", normals, camera - centers) > 0
    candidates = np.flatnonzero(~front)
    if len(candidates) == 0:
        return mesh
    import open3d as o3d

    scene = raycaster(mesh.vertices, mesh.faces)
    rng = np.random.default_rng(0)
    open_rays = np.zeros(len(candidates))
    num_rays = 12
    for _ in range(num_rays):
        direction = rng.normal(size=(len(candidates), 3))
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        direction = normals[candidates] + 0.95 * direction  # cosine weighted around the normal
        direction /= np.linalg.norm(direction, axis=1)[:, None]
        rays = np.concatenate([centers[candidates] + 0.004 * normals[candidates], direction], axis=1)
        hit = scene.cast_rays(o3d.core.Tensor(rays.astype(np.float32)))["t_hit"].numpy()
        open_rays += ~np.isfinite(hit)
    # Also faces that are enclosed and turned away from every camera, like the back of a cabinet.
    hidden = mesh.occlusion[mesh.faces[candidates]].mean(axis=1) < 0.15
    keep = np.ones(len(centers), dtype=bool)
    keep[candidates[(open_rays >= 0.75 * num_rays) | hidden]] = False
    return mesh.keep_faces(keep)


def slice_by_height(mesh: Mesh, up: np.ndarray, levels: np.ndarray) -> list[Mesh]:
    """Cut the mesh at each height along `up`. Returns len(levels) + 1 meshes, lowest first."""
    rest, slabs = mesh, []
    for level in levels:
        below, rest = _cut(rest, up, level)
        slabs.append(below)
    return slabs + [rest]


def _cut(mesh: Mesh, up, level):
    height = mesh.vertices @ np.asarray(up, dtype=np.float32) - np.float32(level)
    above = height > 0
    count = above[mesh.faces].sum(axis=1)
    crossing = np.flatnonzero((count == 1) | (count == 2))
    if len(crossing) == 0:
        return mesh.keep_faces(count == 0), mesh.keep_faces(count == 3)

    # Turn each crossing face so that its first corner is the one alone on its side.
    faces = mesh.faces[crossing].astype(np.int64)
    alone_above = count[crossing] == 1
    lonely = np.argmax(above[faces] == alone_above[:, None], axis=1)
    a, b, c = (faces[np.arange(len(faces)), (lonely + i) % 3] for i in range(3))

    n = len(mesh.vertices)
    weight_b = (height[a] / (height[a] - height[b]))[:, None]
    weight_c = (height[a] / (height[a] - height[c]))[:, None]

    def extend(values):
        x = values.astype(np.float32)
        if x.ndim == 1:
            x = x[:, None]
        new = np.concatenate([x, x[a] + weight_b * (x[b] - x[a]), x[a] + weight_c * (x[c] - x[a])])
        new = new[:, 0] if values.ndim == 1 else new
        return np.round(new).astype(np.uint8) if values.dtype == np.uint8 else new

    ab, ac = n + np.arange(len(a)), n + len(a) + np.arange(len(a))
    tip = np.stack([a, ab, ac], axis=1)
    base = np.concatenate([np.stack([ab, b, c], axis=1), np.stack([ab, c, ac], axis=1)])
    base_above = np.concatenate([~alone_above, ~alone_above])
    whole = Mesh(extend(mesh.vertices),
                 np.concatenate([mesh.faces[count == 0], mesh.faces[count == 3], tip, base]).astype(np.uint32),
                 extend(mesh.normals), None if mesh.colors is None else extend(mesh.colors), extend(mesh.occlusion))
    is_above = np.concatenate([np.zeros((count == 0).sum(), bool), np.ones((count == 3).sum(), bool),
                               alone_above, base_above])
    return whole.keep_faces(~is_above), whole.keep_faces(is_above)


# ---------- Writing ----------

def _srgb_to_linear(srgb: np.ndarray) -> np.ndarray:
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_glb(mesh: Mesh, rgb: np.ndarray, *, normals: bool = False, double_sided: bool = False) -> bytes:
    """Binary glTF with one colour per vertex, shown as it is, without light. `rgb` is (V, 3) or (3,), sRGB in 0..1.

    glTF stores linear colours, here with 16 bits. Normals are only needed for the outline under the
    mouse, and are stored as 32-bit floats.
    """
    rgb = np.broadcast_to(np.asarray(rgb, dtype=np.float64), mesh.vertices.shape)
    linear = np.round(_srgb_to_linear(np.clip(rgb, 0, 1)) * 65535)
    rgba = np.column_stack([linear, np.full(len(linear), 65535)])
    vertices = np.ascontiguousarray(mesh.vertices, dtype="<f4")
    float32, uint16, uint32, vertex_data, index_data = 5126, 5123, 5125, 34962, 34963
    arrays = {"POSITION": (vertices, float32, "VEC3"), "COLOR_0": (rgba.astype("<u2"), uint16, "VEC4")}
    if normals:
        arrays["NORMAL"] = (np.ascontiguousarray(mesh.normals, dtype="<f4"), float32, "VEC3")
    arrays["indices"] = (mesh.faces.astype("<u4").reshape(-1), uint32, "SCALAR")

    views, accessors, chunks, offset = [], [], [], 0
    for name, (array, component, kind) in arrays.items():
        data = array.tobytes()  # a multiple of 4 bytes long in every case
        views.append({"buffer": 0, "byteOffset": offset, "byteLength": len(data),
                      "target": index_data if name == "indices" else vertex_data})
        accessors.append({"bufferView": len(accessors), "componentType": component, "count": len(array), "type": kind})
        chunks.append(data)
        offset += len(data)
    accessors[0].update(min=vertices.min(axis=0).tolist(), max=vertices.max(axis=0).tolist())
    accessors[1]["normalized"] = True
    order = {name: i for i, name in enumerate(arrays)}
    indices = order.pop("indices")
    gltf = {
        "asset": {"version": "2.0"}, "scene": 0, "scenes": [{"nodes": [0]}], "nodes": [{"mesh": 0}],
        "meshes": [{"primitives": [{"attributes": order, "indices": indices, "material": 0}]}],
        "materials": [{"doubleSided": double_sided, "extensions": {"KHR_materials_unlit": {}}}],
        "accessors": accessors, "bufferViews": views, "buffers": [{"byteLength": offset}],
        "extensionsUsed": ["KHR_materials_unlit"],
    }
    header = json.dumps(gltf, separators=(",", ":")).encode()
    header += b" " * (-len(header) % 4)
    return b"".join([struct.pack("<4sII", b"glTF", 2, 12 + 8 + len(header) + 8 + offset),
                     struct.pack("<I4s", len(header), b"JSON"), header,
                     struct.pack("<I4s", offset, b"BIN\0"), *chunks])


# ---------- Up direction ----------

LOOKS_DOWN = 30  # degrees by which the camera is expected to look down


def estimate_up(mesh: Mesh, cameras: np.ndarray) -> np.ndarray:
    """The vertical of the scene, from its floors and walls and from how the camera was held.

    cameras: (N, 4, 4) camera-to-world. A dataset world is the first camera, so its vertical is tilted.
    """
    # The prior: a hand-held camera looks down by LOOKS_DOWN degrees.
    down = np.radians(LOOKS_DOWN)
    prior = -(np.cos(down) * cameras[:, :3, 1] + np.sin(down) * cameras[:, :3, 2]).mean(axis=0)
    prior /= np.linalg.norm(prior)
    normals, areas = normals_and_areas(mesh.vertices, mesh.faces)
    if len(normals) > 200_000:
        pick = np.random.default_rng(0).choice(len(normals), 200_000, replace=False)
        normals, areas = normals[pick], areas[pick]
    areas = areas / areas.sum()

    # Directions within 50 degrees of the expected one, about 2 degrees apart.
    i = np.arange(6000) + 0.5
    z, phi = 1 - 2 * i / 6000, np.pi * (1 + 5 ** 0.5) * i
    sphere = np.column_stack([np.sqrt(1 - z * z) * np.cos(phi), np.sqrt(1 - z * z) * np.sin(phi), z])
    candidates = sphere[sphere @ prior > np.cos(np.radians(50))]

    best, best_score = prior, -1.0
    for block in np.array_split(candidates, max(1, len(candidates) // 64)):
        along = np.abs(normals @ block.T)
        level = (areas[:, None] * (along > np.cos(np.radians(6)))).sum(axis=0)
        upright = (areas[:, None] * (along < np.sin(np.radians(4)))).sum(axis=0)
        score = (level + upright) * (0.5 + 0.5 * (block @ prior))
        if score.max() > best_score:
            best, best_score = block[np.argmax(score)], score.max()
    for _ in range(10):
        # The vertical is the direction that horizontal faces share and that walls have none of.
        along = normals @ best
        level, upright = np.abs(along) > np.cos(np.radians(8)), np.abs(along) < np.sin(np.radians(8))
        n, w = normals[level | upright], areas[level | upright]
        sign = np.where(level[level | upright], 1.0, -1.0)
        values, vectors = np.linalg.eigh(np.einsum("i,i,ij,ik->jk", sign, w, n, n))
        new = vectors[:, -1] * np.sign(vectors[:, -1] @ best)
        if new @ best > 1 - 1e-12:
            break
        best = new
    return best
