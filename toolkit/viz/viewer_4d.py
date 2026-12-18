#!/usr/bin/env python3
"""Play a recording in 3D: the scene, its moving parts, the camera and the person.

    python -m toolkit.viz.viewer_4d --scene data/RealFun4D/<scene_id>
    python -m toolkit.viz.viewer_4d --scene data/RealFun4D/<scene_id> --pred output

The whole recording is played. The video, the depth and the mask of the person come from the dataset, also
when predictions are shown. Predictions of single interactions have no camera in between: there the video
goes on, and the camera and the depth points are hidden.
"""
from __future__ import annotations

import html
import time
from collections import OrderedDict
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import tyro
import viser.transforms as vtf
from PIL import Image

from toolkit.dataset import Dataset
from toolkit.viz.scene import REVOLUTE, Part
from toolkit.viz.session import Options, Session
from toolkit.viz.stage import INK, part_color, rgb255

ALL = "All interactions"
FOLLOW, RECORDING, FREE = "Follow the parts", "Recording camera", "Free"
# Which depth points of the video frame are shown: the person (hands, arms, body), the rest, or both.
NONE, PERSON, REST, FRAME = "none", "person", "rest", "frame"

SHOWN_HZ = 20            # pictures per second sent to the browser; faster playback skips frames
IMAGE_WIDTH = 480        # px
MAX_POINT_DEPTH = 5.0    # m
CACHED_FRAMES = 240
AHEAD = 10               # shown frames that are read before they are needed


@dataclass
class Options4D(Options):
    fps: float = 30.0
    """Playback speed at the start, in recorded frames per second."""


# ---------- Reading frames ----------

@dataclass(frozen=True, eq=False)
class Picture:
    image: np.ndarray      # (h, w, 3) uint8
    points: np.ndarray     # (N, 3) float32, in the camera
    colors: np.ndarray     # (N, 3) uint8


def lift(depth: np.ndarray, keep: np.ndarray, K: np.ndarray, stride: int) -> tuple[np.ndarray, np.ndarray]:
    """Every `stride`-th pixel of `keep` in 3D. Returns the points and the (rows, columns) they come from."""
    d = depth[::stride, ::stride]
    valid = keep[::stride, ::stride] & (d > 0.1) & (d < MAX_POINT_DEPTH)
    # Pixels on a depth edge hang in the air between two surfaces.
    jump = np.zeros_like(d)
    for axis in (0, 1):
        step = np.abs(np.diff(d, axis=axis))
        before, after = [(0, 0), (0, 0)], [(0, 0), (0, 0)]
        before[axis], after[axis] = (1, 0), (0, 1)
        jump = np.maximum(jump, np.maximum(np.pad(step, before), np.pad(step, after)))
    valid &= jump < 0.015 * stride * np.maximum(d, 0.5)
    rows, cols = np.nonzero(valid)
    z = d[rows, cols]
    rows, cols = rows * stride, cols * stride
    points = np.stack([(cols - K[0, 2]) / K[0, 0] * z, (rows - K[1, 2]) / K[1, 1] * z, z], axis=1)
    return points.astype(np.float32), np.stack([rows, cols])


class FrameReader:
    """Reads the pictures of a recording ahead of time, on a few threads."""

    def __init__(self, dataset: Dataset):
        self.dataset = dataset
        self._pool = ThreadPoolExecutor(max_workers=6)
        self._cache: OrderedDict[tuple[int, str], Future] = OrderedDict()

    def shows_person(self, frames: list[int]) -> bool:
        """Whether the masks mark a person, in a sample of the given frames."""
        if not frames:
            return False
        sample = [frames[i] for i in np.linspace(0, len(frames) - 1, min(24, len(frames))).astype(int)]
        return any(self._pool.map(lambda f: bool((self._mask(f) >= Dataset.HAND_RIGHT).any()), sample))

    def _mask(self, frame: int) -> np.ndarray:
        try:
            return self.dataset.load_mask(frame)
        except FileNotFoundError:
            return np.zeros((1, 1), dtype=np.uint8)

    def _read(self, frame: int, content: str) -> Picture:
        color = self.dataset.load_color(frame)[..., :3]
        height = round(IMAGE_WIDTH * color.shape[0] / color.shape[1])
        image = np.asarray(
            Image.fromarray(color).resize((IMAGE_WIDTH, height), Image.Resampling.BILINEAR, reducing_gap=2))
        points, colors = np.zeros((0, 3), dtype=np.float32), np.zeros((0, 3), dtype=np.uint8)
        if content != NONE:
            depth = self.dataset.load_depth(frame)
            person = self._mask(frame) >= Dataset.HAND_RIGHT
            if person.shape != depth.shape:
                person = np.zeros(depth.shape, dtype=bool)
            keep = {PERSON: person, REST: ~person, FRAME: np.ones_like(person)}[content]
            stride = max(1, round(depth.shape[1] / (640 if content == PERSON else 360)))
            points, (rows, cols) = lift(depth, keep, self.dataset.K, stride)
            colors = color[rows, cols]
            if content != PERSON:
                # These points lie on the meshes. Bring them slightly closer to the camera that took them,
                # along their rays, so that the two do not flicker through each other.
                points *= 0.985
        return Picture(image, points, colors)

    def _request(self, frame: int, content: str) -> Future:
        key = (frame, content)
        if key in self._cache:
            self._cache.move_to_end(key)
        else:
            self._cache[key] = self._pool.submit(self._read, frame, content)
            while len(self._cache) > CACHED_FRAMES:
                _, old = self._cache.popitem(last=False)
                old.cancel()
        return self._cache[key]

    def get(self, frame: int, content: str, ahead=()) -> Picture:
        wanted = self._request(frame, content)
        for later in ahead:
            self._request(later, content)
        return wanted.result()


# ---------- Drawings for the panel ----------

def timeline_svg(parts: list[tuple[Part, str]], first: int, last: int, frame: int) -> str:
    """The interactions along the recording, in the colours of their parts, with the current position."""
    span = max(last - first, 1)

    def x(f):
        return 300 * np.clip((f - first) / span, 0, 1)

    bars = "".join(
        f'<rect x="{x(p.interval[0]):.1f}" y="6" width="{max(x(p.interval[1]) - x(p.interval[0]), 2):.1f}" height="12" '
        f'rx="3" fill="{color}" opacity="{1 if p.interval[0] <= frame <= p.interval[1] else .45}"/>'
        for p, color in parts)
    return (f'<svg viewBox="-4 0 308 24" style="width:100%;display:block">'
            f'<rect x="0" y="6" width="300" height="12" rx="3" fill="{INK}" opacity=".07"/>{bars}'
            f'<line x1="{x(frame):.1f}" x2="{x(frame):.1f}" y1="2" y2="22" stroke="{INK}" stroke-width="1.6" '
            f'stroke-linecap="round"/></svg>')


@dataclass(eq=False)
class StateChart:
    """The state of a part over its interaction. The curve is drawn once, the marker for each frame."""
    part: Part
    color: str
    _curve: str = field(init=False)

    WIDTH, TOP, BOTTOM = 300.0, 8.0, 74.0

    def __post_init__(self):
        start, end = self.part.interval
        inside = (self.part.frames >= start) & (self.part.frames <= end)
        frames, states = self.part.frames[inside], self.part.states[inside]
        step = max(1, len(frames) // 240)
        line = " ".join(f"{self._x(f):.1f},{self._y(s):.1f}" for f, s in zip(frames[::step], states[::step]))
        base = self.BOTTOM
        area = f"{self._x(frames[0]):.1f},{base} {line} {self._x(frames[::step][-1]):.1f},{base}" if len(frames) else ""
        low, high = self.part.limits
        grid = "".join(
            f'<line x1="0" x2="{self.WIDTH}" y1="{self._y(v):.1f}" y2="{self._y(v):.1f}" stroke="{INK}" opacity=".12"/>'
            for v in (low, high))
        self._curve = (f'{grid}<polygon points="{area}" fill="{self.color}" opacity=".16"/>'
                       f'<polyline points="{line}" fill="none" stroke="{self.color}" stroke-width="2" '
                       f'stroke-linejoin="round"/>')

    def _x(self, frame) -> float:
        start, end = self.part.interval
        return self.WIDTH * float(np.clip((frame - start) / max(end - start, 1), 0, 1))

    def _y(self, state) -> float:
        low, high = self.part.limits
        return self.BOTTOM - (self.BOTTOM - self.TOP) * float((state - low) / max(high - low, 1e-9))

    def svg(self, frame: int) -> str:
        state = self.part.state_at(frame)
        x, y = self._x(frame), self._y(state)
        kind = "Revolute" if self.part.joint.kind == REVOLUTE else "Prismatic"
        return (
            f'<div style="padding:6px 14px 8px">'
            f'<div style="display:flex;justify-content:space-between;align-items:baseline;gap:8px">'
            f'<span style="font-size:13px;font-weight:650">{self.part.id} · {html.escape(self.part.title)}</span>'
            f'<span style="font-size:17px;font-weight:650;color:{self.color};font-variant-numeric:tabular-nums;'
            f'white-space:nowrap">{self.part.joint.format_state(state)}</span></div>'
            f'<div style="font-size:11.5px;opacity:.65;line-height:1.35;margin:1px 0 6px">{kind}. '
            f'{html.escape(self.part.description)}</div>'
            f'<svg viewBox="-5 0 310 80" style="width:100%;display:block">{self._curve}'
            f'<line x1="{x:.1f}" x2="{x:.1f}" y1="4" y2="{self.BOTTOM}" stroke="{INK}" opacity=".35" '
            f'stroke-dasharray="2 3"/><circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{self.color}" stroke="white" '
            f'stroke-width="1.5"/></svg></div>')


# ---------- Viewer ----------

class Viewer4D:
    def __init__(self, options: Options4D):
        self.session = Session(options, label="4D scene")
        self.server, self.stage = self.session.server, self.session.stage
        self.dataset = self.session.dataset
        self.reader = FrameReader(self.dataset)
        intervals = [p.interval for p in self.stage.scene.parts]
        self.has_person = self.reader.shows_person(
            [f for f in self.dataset.frame_ids if any(a <= f <= b for a, b in intervals)])
        self.position = 0.0            # index into self.frames, with a fraction while playing
        self.frames: list[int] = []
        self._shown = None             # what is on screen, to skip what has not changed
        self._followed: dict[int, float] = {}   # client ID -> field of view before following the camera
        self._build_panel(options)
        self._start_scene()
        self.session.on_loaded = self._restart

    @property
    def scene(self):
        return self.stage.scene

    # ----- Panel -----

    def _build_panel(self, options: Options4D) -> None:
        gui, post = self.server.gui, self.session.post
        self.session.add_header(self._start_scene)
        blank = np.full((9 * IMAGE_WIDTH // 16, IMAGE_WIDTH, 3), 235, dtype=np.uint8)
        self.image = gui.add_image(blank, label=None, format="jpeg", jpeg_quality=80)
        with gui.add_folder("Playback"):
            self.timeline = gui.add_html("")
            self.time_control = gui.add_slider("Frame", min=0, max=1, step=1, initial_value=0)
            self.play_control = gui.add_checkbox("Play", True, hint="Space bar")
            self.fps_control = gui.add_slider("Frames / s", min=5, max=240, step=5,
                                              initial_value=int(np.clip(round(options.fps / 5) * 5, 5, 240)))
            self.interaction_control = gui.add_dropdown("Interaction", (ALL,), initial_value=ALL)
        self.chart = gui.add_html("")
        with gui.add_folder("View"):
            self.camera_control = gui.add_dropdown(
                "Camera", (FREE, FOLLOW, RECORDING), initial_value=FREE,
                hint="Follow the parts: go to the next part when it starts to move. Recording camera: look through "
                     "the camera that took the video.")
            self.hand_control = gui.add_checkbox(
                "Hand", self.has_person, disabled=not self.has_person,
                hint="The hands, arms and body of the person, as 3D points of the current video frame. Needs the "
                     "masks of the dataset.")
            self.depth_control = gui.add_checkbox(
                "Depth points", False, hint="Everything else in the current video frame, as 3D points.")
            self.path_control = gui.add_checkbox("Camera path", True)
            self.joint_control = gui.add_checkbox("Axis and range", True)
        self.session.add_appearance(tint_parts=False)

        self.time_control.on_update(lambda e: e.client and post(self._seek_frame, self.time_control.value))
        self.interaction_control.on_update(lambda e: e.client and post(self._choose, self.interaction_control.value))
        for control in (self.camera_control, self.hand_control, self.depth_control, self.path_control,
                        self.joint_control):
            control.on_update(lambda _: post(self._refresh))
        gui.add_command("Play or pause", hotkey="space").on_trigger(lambda _: post(self._toggle))
        gui.add_command("Next frame", hotkey="arrowright", modifier="shift").on_trigger(lambda _: post(self._nudge, 1))
        gui.add_command("Previous frame", hotkey="arrowleft", modifier="shift").on_trigger(
            lambda _: post(self._nudge, -1))

    def _toggle(self) -> None:
        self.play_control.value = not self.play_control.value

    def _nudge(self, by: int) -> None:
        self.play_control.value = False
        self._seek(int(self.position) + by)

    def _seek(self, index: float) -> None:
        self.position = float(np.clip(index, 0, len(self.frames) - 1))

    def _restart(self) -> None:
        """A page that has just loaded starts at the beginning of the video."""
        self._seek(0)
        self._refresh()

    def _seek_frame(self, frame: int) -> None:
        self._seek(np.searchsorted(self.frames, frame))

    def _refresh(self) -> None:
        self._shown = None

    def _content(self) -> str:
        """The depth points to show. Without masks the person cannot be told from the rest."""
        if self.depth_control.value:
            return FRAME if self.hand_control.value or not self.has_person else REST
        return PERSON if self.hand_control.value else NONE

    def _label(self, part: Part) -> str:
        return f"{part.id} · {part.title}"

    # ----- Scene -----

    def _start_scene(self) -> None:
        """Set up everything that belongs to the source on the stage."""
        scene = self.scene
        frame = self.frames[int(self.position)] if self.frames else None
        previous = self.interaction_control.value
        self.colors = {p.id: part_color(scene, p) for p in scene.parts}
        self.charts = {p.id: StateChart(p, self.colors[p.id]) for p in scene.parts}

        intr = self.dataset.intrinsics
        self.frustum = self.server.scene.add_camera_frustum(
            self.stage.path("camera"), fov=2 * np.arctan2(intr.height / 2, intr.fy),
            aspect=intr.width / intr.height, scale=0.08, line_width=2.0, color=rgb255(INK), cast_shadow=False,
            receive_shadow=False, format="jpeg", jpeg_quality=75)
        self.points = self.server.scene.add_point_cloud(
            self.stage.path("points"), np.zeros((1, 3), dtype=np.float32), np.zeros((1, 3), dtype=np.uint8),
            point_size=0.006, point_shape="circle", point_shading="flat", precision="float32", visible=False)
        self.path = self._add_path()

        labels = [self._label(p) for p in scene.parts]
        self.interaction_control.options = (ALL, *labels) if len(labels) > 1 else tuple(labels)
        choice = previous if previous in self.interaction_control.options else self.interaction_control.options[0]
        self.interaction_control.value = choice
        self._choose(choice, frame)

    def _add_path(self):
        frames = np.array(self.scene.frames)
        if len(frames) < 2:
            return None
        frames = frames[:: max(1, len(frames) // 1500)]
        centers = np.stack([self.scene.cameras[f][:3, 3] for f in frames])
        # Predictions of separate interactions have no camera in between.
        joined = np.array([self.scene.camera_at((a + b) // 2) is not None for a, b in zip(frames[:-1], frames[1:])])
        segments = np.stack([centers[:-1], centers[1:]], axis=1)[joined]
        if len(segments) == 0:
            return None
        return self.server.scene.add_line_segments(self.stage.path("camera_path"), segments, (120, 133, 145),
                                                   line_width=1.5)

    def _choose(self, label: str, frame: int | None = None) -> None:
        """Play one interaction or all of them. `frame` is where to continue, if it is part of them."""
        scene = self.scene
        self.frames = list(self.dataset.frame_ids)
        self.focus = None
        if label != ALL:
            self.focus = scene.part(int(label.split(" ", 1)[0]))
            start, end = self.focus.interval
            self.frames = [f for f in self.frames if start <= f <= end]
        if not self.frames:
            raise ValueError(f"{label}: none of its frames is in {self.dataset.color_dir}.")
        index = int(np.searchsorted(self.frames, frame)) if frame is not None else 0
        self.position = float(min(index, len(self.frames) - 1))
        with self.server.atomic():
            first, last = self.frames[0], self.frames[-1]
            self.time_control.min = min(self.time_control.min, first)
            self.time_control.max = max(self.time_control.max, last)
            self.time_control.value = self.frames[int(self.position)]
            self.time_control.min, self.time_control.max = first, max(last, first + 1)
        if self.focus is None and self.camera_control.value != FOLLOW:
            self.stage.look_from(*self.stage.overview())  # all parts: nothing moves the view to the next one
        else:
            self.stage.look_from(*self.stage.overview([self._active_part(self.frames[int(self.position)])]))
        self._refresh()

    def _active_part(self, frame: int) -> Part:
        """The part that moves at `frame`, or the one that moves next."""
        if self.focus is not None:
            return self.focus
        parts = sorted(self.scene.parts, key=lambda p: p.interval)
        return next((p for p in parts if frame <= p.interval[1]), parts[-1])

    # ----- Showing a frame -----

    def show(self) -> None:
        index = int(self.position)
        frame = self.frames[index]
        if self._shown == index:
            self._follow(frame)  # a browser that connected while paused
            return
        self._shown = index
        stride = max(1, round(self.fps_control.value / SHOWN_HZ)) if self.play_control.value else 1
        ahead = [self.frames[(index + k * stride) % len(self.frames)] for k in range(1, AHEAD + 1)]
        picture = self.reader.get(frame, self._content(), ahead)
        part = self._active_part(frame)
        pose = self.scene.camera_at(frame)
        following = self.camera_control.value == RECORDING
        first, last = self.frames[0], self.frames[-1]
        bars = [(p, self.colors[p.id]) for p in self.scene.parts if self.focus in (None, p)]

        if self.stage.selected != part.id:
            self.stage.select(part.id)
            if self.camera_control.value == FOLLOW:
                self.stage.look_from(*self.stage.overview([part]), seconds=1.2)
        with self.server.atomic():
            self.stage.set_joint_visible(self.joint_control.value)
            for p in self.scene.parts:
                self.stage.place(p.id, p.pose_at(frame))
            self.frustum.visible = pose is not None and not following
            self.points.visible = pose is not None and len(picture.points) > 0
            if pose is not None:
                wxyz, position = vtf.SO3.from_matrix(pose[:3, :3]).wxyz, pose[:3, 3]
                self.frustum.wxyz, self.frustum.position = wxyz, position
                self.frustum.image = picture.image
                if len(picture.points) > 0:
                    self.points.points, self.points.colors = picture.points, picture.colors
                    self.points.wxyz, self.points.position = wxyz, position
            if self.path is not None:
                self.path.visible = self.path_control.value and not following
            self.image.image = picture.image
            self.time_control.value = frame
            self.timeline.content = (
                f'<div style="padding:6px 14px 0">'
                f'{timeline_svg(bars, first, last, frame)}'
                f'<div style="display:flex;justify-content:space-between;font-size:11.5px;opacity:.65;'
                f'font-variant-numeric:tabular-nums"><span>{first:05d}</span>'
                f'<span>{"" if pose is not None else "No camera pose for this frame"}</span><span>{last:05d}</span>'
                f'</div></div>')
            self.chart.content = self.charts[part.id].svg(frame)
        self._follow(frame)

    def _follow(self, frame: int) -> None:
        """Put the browsers' cameras where the recording camera is, or give them back."""
        clients = self.server.get_clients()
        if self.camera_control.value != RECORDING:
            for client_id, fov in self._followed.items():
                if client_id in clients:
                    clients[client_id].camera.fov = fov
            if self._followed:
                self._followed.clear()
                self.stage.look_from(*self.stage.overview([self._active_part(frame)]))
            return
        pose, intr = self.scene.camera_at(frame), self.dataset.intrinsics
        if pose is None:
            return  # stay where the last known camera was
        for client_id, client in clients.items():
            camera = client.camera
            if client_id not in self._followed:
                self._followed[client_id] = camera.fov
            # The whole picture fits, whichever side of the window is the tight one.
            half_height = max(intr.height / 2 / intr.fy, intr.width / 2 / intr.fx / max(camera.aspect, 0.1))
            with client.atomic():
                camera.fov = 2 * np.arctan(half_height)
                camera.wxyz = vtf.SO3.from_matrix(pose[:3, :3]).wxyz
                camera.position = pose[:3, 3]

    # ----- Loop -----

    def run(self) -> None:
        last = time.perf_counter()
        while True:
            self.session.run_posted()
            now = time.perf_counter()
            if self.play_control.value and self.session.transfer.anyone_ready():
                self.position = (self.position + min(now - last, 0.2) * self.fps_control.value) % len(self.frames)
            last = now
            self.show()
            self.stage.fly()
            time.sleep(max(0.0, 1 / SHOWN_HZ - (time.perf_counter() - now)))


def main() -> None:
    options = tyro.cli(Options4D, description=__doc__)
    try:
        Viewer4D(options).run()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
