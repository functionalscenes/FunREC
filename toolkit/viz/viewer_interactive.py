#!/usr/bin/env python3
"""Open and close the parts of a scene with the mouse.

    python -m toolkit.viz.viewer_interactive --scene data/RealFun4D/<scene_id>
    python -m toolkit.viz.viewer_interactive --scene data/RealFun4D/<scene_id> --pred output

Drag a door or drawer to move it. It follows its joint and stops at the range seen in the recording.
"""
from __future__ import annotations

import time

import numpy as np
import tyro

from toolkit.viz.scene import REVOLUTE, Joint, Part
from toolkit.viz.session import Options, Session
from toolkit.viz.stage import INK, card, part_color

LOOP_HZ = 50
DRAG_SECONDS = 0.05      # time constant with which a part follows the mouse
GLIDE_SECONDS = 0.28     # ... and a button
CYCLE_SECONDS = 4.0      # one opening and closing while a part plays


def drag_state(joint: Joint, grabbed: np.ndarray, origin: np.ndarray, direction: np.ndarray,
               limits: tuple[float, float], current: float) -> float:
    """The state that brings a grabbed point closest to the mouse.

    grabbed:            the point of the part under the mouse, at state 0
    origin, direction:  the ray from the camera through the mouse
    current:            the state now; the search stays near it, because the circle of a hinge can
                        pass the same ray twice
    """
    low, high = limits
    direction = direction / np.linalg.norm(direction)
    reach = np.radians(50) if joint.kind == REVOLUTE else np.inf
    low, high = max(low, current - reach), min(high, current + reach)
    for _ in range(3):
        states = np.linspace(low, high, 41)
        T = joint.transforms(states)
        offset = T[:, :3, :3] @ grabbed + T[:, :3, 3] - origin
        depth = np.maximum(offset @ direction, 1e-6)
        # Angle to the ray, i.e. distance on the screen, so that parts far away react the same.
        error = np.linalg.norm(offset - (offset @ direction)[:, None] * direction, axis=1) / depth
        best = int(np.argmin(error))
        low, high = states[max(best - 1, 0)], states[min(best + 1, 40)]
    return float(states[best])


class InteractiveViewer:
    def __init__(self, options: Options):
        self.session = Session(options, label="Interactive scene")
        self.server, self.stage = self.session.server, self.session.stage
        self._grab: dict[int, np.ndarray] = {}   # client ID -> grabbed point at state 0
        self._build_panel()
        self._reset()

    @property
    def scene(self):
        return self.stage.scene

    # ----- Panel -----

    def _build_panel(self) -> None:
        gui = self.server.gui
        self.session.add_header(self._reset)
        with gui.add_folder("Part"):
            self.part_control = gui.add_dropdown("Selected", ("-",))
            self.info = gui.add_html("")
            self.state_control = gui.add_slider("Opening", min=0.0, max=1.0, step=0.01, initial_value=0.0)
            self.play_control = gui.add_checkbox("Play this part", False)
        with gui.add_folder("All parts"):
            self.all_buttons = gui.add_button_group("Set to", ("Open", "Closed"))
            self.play_all_control = gui.add_checkbox("Play all", False)
            self.joint_control = gui.add_checkbox("Axis and range", True)
        self.session.add_appearance(tint_parts=True)

        self.part_control.on_update(
            lambda e: e.client and self.session.post(self._select_label, self.part_control.value))
        self.state_control.on_update(
            lambda e: e.client and self.session.post(self._set_from_slider, self.state_control.value))
        self.play_control.on_update(
            lambda e: e.client and self.session.post(self._set_playing, self.play_control.value))
        self.play_all_control.on_update(
            lambda e: e.client and self.session.post(self._set_playing_all, self.play_all_control.value))
        self.all_buttons.on_click(lambda _: self.session.post(self._set_all, self.all_buttons.value))
        self.joint_control.on_update(lambda _: self.session.post(self._update_joint))
        gui.add_command("Open all parts", hotkey="O").on_trigger(lambda _: self.session.post(self._set_all, "Open"))
        gui.add_command("Close all parts", hotkey="C").on_trigger(lambda _: self.session.post(self._set_all, "Closed"))

    def _label(self, part: Part) -> str:
        return f"{part.id} · {part.title}"

    def _reset(self) -> None:
        """Start over with the scene that is on the stage."""
        parts = self.scene.parts
        self.state = {p.id: p.closed for p in parts}     # what is on screen
        self.target = dict(self.state)                   # what it moves to
        self.pace = {p.id: GLIDE_SECONDS for p in parts}
        self.playing: dict[int, float] = {}              # part ID -> phase of its cycle
        self._shown: dict[int, float] = {}
        self._labelled: int | None = None                # part ID that the label and the slider show
        self._grab.clear()
        self.play_control.value = self.play_all_control.value = False
        self.label = self.server.scene.add_label(self.stage.path("state"), "", visible=False,
                                                 font_screen_scale=1.1, anchor="bottom-center")
        for part in parts:
            self._listen(part)
        self.part_control.options = tuple(self._label(p) for p in parts)
        self.selected = None
        self._select(parts[0].id)
        self.stage.look_from(*self.stage.overview())

    # ----- Mouse -----

    def _listen(self, part: Part) -> None:
        node = self.stage.part_node(part.id)

        # Coroutines, because viser keeps the order of events only for those.
        @node.on_drag
        async def _(event) -> None:
            pointer = np.asarray(event.end_position, dtype=np.float64)
            if event.phase == "start":
                T = np.linalg.inv(part.joint.transform(self.state[part.id]))
                point = np.asarray(event.start_position, dtype=np.float64)
                self._grab[event.client_id] = T[:3, :3] @ point + T[:3, 3]
                self.session.post(self._grabbed, part.id)
                return
            grabbed = self._grab.get(event.client_id)
            if grabbed is not None:
                origin = np.asarray(event.client.camera.position, dtype=np.float64)
                self.target[part.id] = drag_state(part.joint, grabbed, origin, pointer - origin, part.limits,
                                                  self.target[part.id])
            if event.phase == "end":
                self._grab.pop(event.client_id, None)

        @node.on_click
        async def _(_event) -> None:
            self.session.post(self._select, part.id)

    def _grabbed(self, part_id: int) -> None:
        self.playing.pop(part_id, None)
        self.pace[part_id] = DRAG_SECONDS
        self._select(part_id)
        self._update_play_controls()

    # ----- Changing states -----

    def _select_label(self, label: str) -> None:
        part = self.scene.part(int(label.split(" ", 1)[0]))
        self._select(part.id)
        self.stage.look_from(*self.stage.overview([part]), seconds=1.0)

    def _select(self, part_id: int) -> None:
        if part_id == self.selected:
            return
        self.selected = part_id
        part = self.scene.part(part_id)
        self.stage.select(part_id)
        self._update_joint()
        self.part_control.value = self._label(part)
        joint = part.joint
        low, high = part.limits
        self.info.content = card(
            part.title[:1].upper() + part.title[1:], part.description,
            [("Revolute" if joint.kind == REVOLUTE else "Prismatic", part_color(self.scene, part)),
             (f"{joint.format_state(low)} to {joint.format_state(high)}", INK)])
        scale, step = (np.degrees(1.0), 1.0) if joint.kind == REVOLUTE else (100.0, 0.1)
        self._slider_scale = scale
        with self.server.atomic():
            self.state_control.label = "Angle (°)" if joint.kind == REVOLUTE else "Distance (cm)"
            # Widen first: the old value has to stay inside while the ends move one after the other.
            self.state_control.min, self.state_control.max = -1e4, 1e4
            self.state_control.value = float(self.state[part_id] * scale)
            self.state_control.min, self.state_control.max = round(low * scale, 1), round(high * scale, 1)
            self.state_control.step = step if high * scale - low * scale > 5 * step else 0.1
        self._update_play_controls()

    def _update_joint(self) -> None:
        self.stage.set_joint_visible(self.joint_control.value)

    def _update_play_controls(self) -> None:
        self.play_control.value = self.selected in self.playing
        self.play_all_control.value = len(self.playing) == len(self.scene.parts)

    def _set_from_slider(self, value: float) -> None:
        low, high = self.scene.part(self.selected).limits
        self.playing.pop(self.selected, None)
        self.pace[self.selected] = DRAG_SECONDS
        self.target[self.selected] = float(np.clip(value / self._slider_scale, low, high))
        self._update_play_controls()

    def _set_all(self, to: str) -> None:
        self.playing.clear()
        for part in self.scene.parts:
            self.pace[part.id] = GLIDE_SECONDS
            self.target[part.id] = part.opened if to == "Open" else part.closed
        self._update_play_controls()

    def _start_playing(self, part: Part) -> None:
        # Begin the cycle where the part is now, so that it does not jump.
        closed, opened = part.closed, part.opened
        share = (self.state[part.id] - closed) / (opened - closed) if opened != closed else 0.0
        self.playing[part.id] = float(np.arccos(np.clip(1 - 2 * share, -1, 1)))
        self.pace[part.id] = DRAG_SECONDS

    def _set_playing(self, on: bool) -> None:
        if on:
            self._start_playing(self.scene.part(self.selected))
        else:
            self.playing.pop(self.selected, None)
        self._update_play_controls()

    def _set_playing_all(self, on: bool) -> None:
        self.playing.clear()
        if on:
            for part in self.scene.parts:
                self._start_playing(part)
        self._update_play_controls()

    # ----- Loop -----

    def step(self, dt: float) -> None:
        """Move every part towards its target and show what changed."""
        for part_id in list(self.playing):
            part = self.scene.part(part_id)
            self.playing[part_id] += dt * 2 * np.pi / CYCLE_SECONDS
            closed, opened = part.closed, part.opened
            self.target[part_id] = closed + (opened - closed) * 0.5 * (1 - np.cos(self.playing[part_id]))
        with self.server.atomic():
            for part in self.scene.parts:
                state, target = self.state[part.id], self.target[part.id]
                if state != target:
                    state += (target - state) * (1 - np.exp(-dt / self.pace[part.id]))
                    low, high = part.limits
                    if abs(target - state) < 1e-3 * max(high - low, 1e-6):
                        state = target
                    self.state[part.id] = state
                if self._shown.get(part.id) != state:
                    self._shown[part.id] = state
                    self.stage.place(part.id, part.joint.transform(state))
                    if part.id == self.selected:
                        self._show_selected(part, state)
                elif part.id == self.selected and self._labelled != part.id:
                    self._show_selected(part, state)

    def _show_selected(self, part: Part, state: float) -> None:
        self._labelled = part.id
        self.label.text = part.joint.format_state(state)
        self.label.position = self.stage.motion_path(part, [state])[0] + 0.05 * self.stage.prepared.up
        self.label.visible = True
        value = round(float(np.clip(state * self._slider_scale, self.state_control.min, self.state_control.max)), 1)
        # Not while the mouse is on the slider: its own value is the target, and is ahead of the part.
        if part.id in self.playing or self._grab or self.pace[part.id] == GLIDE_SECONDS:
            self.state_control.value = value

    def run(self) -> None:
        last = time.perf_counter()
        while True:
            self.session.run_posted()
            now = time.perf_counter()
            self.step(min(now - last, 0.1))
            self.stage.fly()
            last = now
            time.sleep(max(0.0, 1 / LOOP_HZ - (time.perf_counter() - now)))


def main() -> None:
    options = tyro.cli(Options, description=__doc__)
    try:
        InteractiveViewer(options).run()
    except KeyboardInterrupt:
        print()


if __name__ == "__main__":
    main()
