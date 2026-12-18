"""What the two viewers have in common around the stage: options, loading, and the appearance panel."""
from __future__ import annotations

import os
import queue
import traceback
from dataclasses import dataclass, field
from pathlib import Path

import viser

from toolkit.viz.loading import Transfer, preparing
from toolkit.viz.scene import GROUND_TRUTH, PREDICTION, load_sources, open_recording
from toolkit.viz.stage import CAPTURED, CLAY, PreparedScene, Stage, card, prepare_scene


def default_cache_dir() -> Path:
    return Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")) / "funrec" / "viewer"


@dataclass
class Options:
    scene: Path
    """Scene folder, the one that holds color/ and depth/: a scene of the datasets or a recording of your own."""

    pred: Path | None = None
    """Predictions to show: the pipeline's output directory, or the scene's folder in it. Required for a
    recording without ground truth."""

    interactions: list[int] = field(default_factory=list)
    """Only these interactions. Default: all that have a part."""

    host: str = "127.0.0.1"
    """Address to listen on. 0.0.0.0 makes the viewer reachable from other machines."""

    port: int = 8080
    """Port of the page. The next free one is used when it is taken."""

    max_triangles: int = 1_500_000
    """Larger static meshes are simplified to about this size. Lower it for a slow connection."""

    cache_dir: Path = field(default_factory=default_cache_dir)
    """Where prepared meshes are kept, so that a scene opens quickly the next time."""


class Session:
    """The server, its stage and the sources that can be shown on it.

    viser runs GUI callbacks on other threads. They only `post` work; the viewer's main loop does it
    with `run_posted`, so the stage is never changed from two threads at once.
    """

    def __init__(self, options: Options, label: str):
        self.options = options
        self.dataset = open_recording(options.scene)
        sources = load_sources(self.dataset, options.pred, options.interactions or None)
        self.scenes = {source: scene for source, scene in sources.items() if scene.parts}
        if not self.scenes:
            raise ValueError(f"{options.scene} has no interaction with a part to show.")

        self._prepared: dict[str, PreparedScene] = {}
        self._posted: queue.SimpleQueue = queue.SimpleQueue()
        self.on_loaded = lambda: None   # called by the main loop when a browser has received the scene
        # The page opens at once and shows how far the meshes are.
        self.server = viser.ViserServer(host=options.host, port=options.port, label=label, verbose=False)
        self.transfer = Transfer(self.server, self.dataset.root.resolve().name,
                                 lambda: self.post(lambda: self.on_loaded()))
        self.announce()
        self.stage = Stage(self.server)
        # What the user asked to look at comes first: the predictions, if there are any.
        try:
            self.stage.show(self.prepared(PREDICTION if PREDICTION in self.scenes else next(iter(self.scenes))))
        except BaseException:
            self.server.stop()
            raise

    # ----- Work from callbacks -----

    def post(self, action, *args) -> None:
        self._posted.put((action, args))

    def run_posted(self) -> None:
        while True:
            try:
                action, args = self._posted.get_nowait()
            except queue.Empty:
                return
            try:
                action(*args)
            except Exception:  # a failing button must not end the viewer
                traceback.print_exc()

    # ----- Sources -----

    def prepared(self, source: str) -> PreparedScene:
        if source not in self._prepared:
            # With ground truth all sources are in its world, so they share its vertical.
            shared = GROUND_TRUTH in self.scenes
            up = next((p.up for p in self._prepared.values()), None) if shared else None
            scene = self.scenes[source]
            with preparing(self.server, scene.name) as report:
                self._prepared[source] = prepare_scene(
                    scene, self.options.max_triangles, self.options.cache_dir, up, report)
        return self._prepared[source]

    # ----- Panel -----

    def add_header(self, on_source) -> None:
        """Title of the scene and, with predictions, the switch between the sources.

        on_source() is called after the stage shows another source.
        """
        gui = self.server.gui
        self._header = gui.add_html("")
        self._update_header()
        if len(self.scenes) < 2:
            return
        switch = gui.add_dropdown("Showing", tuple(self.scenes), initial_value=self.stage.scene.source)

        def show(source: str) -> None:
            if source == self.stage.scene.source:
                return
            prepared = self.prepared(source)
            look = self.stage.look if prepared.colored and self.look_control.visible else None
            self.stage.show(prepared, look)
            self._update_header()
            self._update_appearance()
            on_source()

        switch.on_update(lambda _: self.post(show, switch.value))

    def _update_header(self) -> None:
        scene = self.stage.scene
        count = len(scene.parts)
        self._header.content = card(
            scene.name, f"{count} movable part{'s' if count != 1 else ''}, {len(scene.frames):,} frames",
            [(scene.source, "#1F6F78" if scene.source == GROUND_TRUTH else "#B4552D")])

    def add_appearance(self, tint_parts: bool) -> None:
        stage, gui = self.stage, self.server.gui
        with gui.add_folder("Appearance"):
            self.look_control = gui.add_button_group("Surface", (CAPTURED, CLAY))
            self.tint_control = gui.add_checkbox("Color the parts", tint_parts)
            low, high = stage.cut_range
            self.cut_control = gui.add_slider(
                "Cut above (m)", min=low, max=high, step=0.1, initial_value=high,
                hint="Hides walls and ceiling above this height over the floor.")
        self.look_control.on_click(lambda _: self.post(self._set_look, self.look_control.value))
        self.tint_control.on_update(lambda _: self.post(stage.restyle, None, self.tint_control.value))
        self.cut_control.on_update(lambda _: self.post(lambda: stage.cut_at(self.cut_control.value)))
        if tint_parts:
            stage.restyle(tint_parts=True)
        self._update_appearance()

    def _set_look(self, look: str) -> None:
        self.stage.restyle(look=look)
        self.tint_control.visible = look == CAPTURED

    def _update_appearance(self) -> None:
        stage = self.stage
        # An uncoloured mesh has one look, in which the parts always have their own colours.
        self.look_control.visible = stage.prepared.colored
        self.tint_control.visible = stage.look == CAPTURED
        low, high = stage.cut_range
        cut = round(stage.default_cut(), 1)
        self.cut_control.min, self.cut_control.max = low, round(high, 1)
        self.cut_control.value = cut
        stage.cut_at(cut)

    def announce(self) -> None:
        host = self.server.get_host()
        shown = "localhost" if host in ("0.0.0.0", "127.0.0.1") else host
        print(f"\nOpen http://{shown}:{self.server.get_port()} in a browser. Ctrl+C ends the viewer.", flush=True)
