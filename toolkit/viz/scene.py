"""What the viewers show: a static scene, any number of articulated parts, and a camera path.

The viewers only know `FunctionalScene`. `load_sources` gives those that can be shown for a recording: the
ground truth, the predictions, or both. Three functions build one:

    load_ground_truth            the annotations of a dataset scene, all interactions in one world
    load_interaction_predictions output folders of the pipeline, one per interaction
    load_scene_prediction        a prediction of a whole scene, stored in the dataset layout

`load_predictions` picks between the last two from what is on disk. A recording without ground truth, such as
one of your own, is opened with `open_recording` and shows its predictions only.

Conventions, as in docs/DATA.md: camera poses are world-to-camera, a part mesh is stored at state 0,
and states are radians (revolute) or metres (prismatic).
"""
from __future__ import annotations

import bisect
import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path

import numpy as np
import viser.transforms as vtf

from toolkit.dataset import ANNOTATIONS_FILE, PREDICTED_INTERACTIONS_FILE, Dataset, frame_keyed

REVOLUTE, PRISMATIC = "revolute", "prismatic"
GROUND_TRUTH, PREDICTION = "Ground truth", "Prediction"


@dataclass(frozen=True, eq=False)
class Joint:
    kind: str           # REVOLUTE or PRISMATIC
    axis: np.ndarray    # (3,) unit vector, world
    pivot: np.ndarray   # (3,) a point on the axis, world; only a drawing anchor for prismatic joints

    def __post_init__(self):
        if self.kind not in (REVOLUTE, PRISMATIC):
            raise ValueError(f"Unknown articulation type {self.kind!r}, expected {REVOLUTE!r} or {PRISMATIC!r}.")
        length = np.linalg.norm(self.axis)
        if not np.isfinite(length) or length == 0:
            raise ValueError("The articulation axis has no length.")
        object.__setattr__(self, "axis", np.asarray(self.axis, dtype=np.float64) / length)
        object.__setattr__(self, "pivot", np.asarray(self.pivot, dtype=np.float64))

    def transforms(self, states) -> np.ndarray:
        """(N, 4, 4) part-to-world transforms at the given states."""
        states = np.atleast_1d(np.asarray(states, dtype=np.float64))
        T = np.tile(np.eye(4), (len(states), 1, 1))
        if self.kind == PRISMATIC:
            T[:, :3, 3] = states[:, None] * self.axis
            return T
        x, y, z = self.axis
        K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
        sin, cos = np.sin(states)[:, None, None], np.cos(states)[:, None, None]
        T[:, :3, :3] = np.eye(3) + sin * K + (1 - cos) * (K @ K)
        T[:, :3, 3] = self.pivot - T[:, :3, :3] @ self.pivot
        return T

    def transform(self, state: float) -> np.ndarray:
        return self.transforms(state)[0]

    def moved(self, T: np.ndarray) -> "Joint":
        """The same joint after the rigid transform `T` of the world."""
        return Joint(self.kind, T[:3, :3] @ self.axis, T[:3, :3] @ self.pivot + T[:3, 3])

    def format_state(self, state: float) -> str:
        # Adding 0.0 turns the -0.0 of a rounded small negative state into 0.0.
        if self.kind == REVOLUTE:
            return f"{round(np.degrees(state)) + 0.0:.0f}°"
        return f"{round(state * 100, 1) + 0.0:.1f} cm"


@dataclass(eq=False)
class Part:
    """One movable part, with the motion observed in the recording."""
    id: int                     # interaction ID
    description: str            # the annotation's sentence
    joint: Joint
    mesh_path: Path
    frames: np.ndarray          # (N,) sorted frame IDs that have a pose
    states: np.ndarray          # (N,) rad or m
    poses: np.ndarray           # (N, 4, 4) part-to-world
    interval: tuple[int, int]   # first and last frame of the interaction
    world: np.ndarray = field(default_factory=lambda: np.eye(4))  # moves mesh_path into the scene's world

    @property
    def title(self) -> str:
        return short_title(self.description) or f"part {self.id}"

    @property
    def limits(self) -> tuple[float, float]:
        """The observed range of states."""
        return float(self.states.min()), float(self.states.max())

    @property
    def closed(self) -> float:
        """The state of the stored mesh: 0, clipped into the observed range."""
        return float(np.clip(0.0, *self.limits))

    @property
    def opened(self) -> float:
        """The end of the range that is farther from closed."""
        return max(self.limits, key=lambda state: abs(state - self.closed))

    def _index(self, frame: int) -> int:
        """The pose that holds at `frame`: the last one at or before it, else the first."""
        return max(int(np.searchsorted(self.frames, frame, side="right")) - 1, 0)

    def state_at(self, frame: int) -> float:
        return float(self.states[self._index(frame)])

    def pose_at(self, frame: int) -> np.ndarray:
        return self.poses[self._index(frame)]


@dataclass(frozen=True, eq=False)
class StaticMesh:
    path: Path
    world: np.ndarray                  # moves the file's vertices into the scene's world
    interaction_id: int | None = None  # None when the mesh covers the whole scene


@dataclass(eq=False)
class FunctionalScene:
    name: str
    source: str                         # GROUND_TRUTH, PREDICTION, or PREDICTION with the interaction it is of
    statics: list[StaticMesh]
    parts: list[Part]                   # ordered by interaction ID
    cameras: dict[int, np.ndarray]      # frame ID -> (4, 4) camera-to-world

    @property
    def frames(self) -> list[int]:
        """The frames that have a camera pose."""
        return sorted(self.cameras)

    @cached_property
    def _max_gap(self) -> float:
        """Poses farther apart than this belong to different stretches of the recording."""
        frames = self.frames
        return 4 * float(np.median(np.diff(frames))) if len(frames) > 1 else 0.0

    def joined(self, before: int, after: int) -> bool:
        """Whether the camera is known between two neighbouring frames that have a pose."""
        return after - before <= self._max_gap

    def camera_at(self, frame: int) -> np.ndarray | None:
        """(4, 4) camera-to-world, or None where the camera is not known.

        Predictions hold only the frames that the pipeline processed, often every second one, and none
        between two interactions. Skipped frames are interpolated, the long gaps are not.
        """
        if frame in self.cameras:
            return self.cameras[frame]
        frames = self.frames
        i = bisect.bisect_left(frames, frame)
        if i == 0 or i == len(frames) or not self.joined(frames[i - 1], frames[i]):
            return None
        a, b = vtf.SE3.from_matrix(self.cameras[frames[i - 1]]), vtf.SE3.from_matrix(self.cameras[frames[i]])
        weight = (frame - frames[i - 1]) / (frames[i] - frames[i - 1])
        return (a @ vtf.SE3.exp(weight * (a.inverse() @ b).log())).as_matrix()

    def part(self, part_id: int) -> Part:
        for part in self.parts:
            if part.id == part_id:
                return part
        raise KeyError(f"No part {part_id} in {self.name} (available: {[p.id for p in self.parts]}).")


# ---------- Text ----------

_VERB = re.compile(
    r"^\s*(?:(?:pull|push|slide|swing|lift|flip|turn|open|close|shut|raise|lower)(?:ing)?"
    r"(?:\s+(?:and|then|or|up|down|out|open|close|closed|shut))*\s+)+(?:the|a|an)?\s*", re.IGNORECASE)
_PLACE = re.compile(
    r"\s*(?:[,;(.]|\b(?:(?:left|right) of|of|in|on|at|below|above|under|underneath|beneath|next|near|between|behind|"
    r"beside|to|from|with|along|inside|directly|immediately|located|standing|that|which)\b(?=\s|$)).*$", re.IGNORECASE)


def short_title(description: str, max_words: int = 5) -> str:
    """"Pull open the top drawer of the kitchen island" -> "top drawer"."""
    rest = _VERB.sub("", description.strip(), count=1)
    title = _PLACE.sub("", rest).strip()
    if not title:
        title = rest.strip(" .,;")
    return " ".join(title.split()[:max_words])


# ---------- Reading files ----------

def _read_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


def _read_cameras(path: Path) -> dict[int, np.ndarray]:
    """camera_poses.json as {frame ID: camera-to-world}."""
    poses = frame_keyed(_read_json(path), source=str(path))
    return {frame: np.linalg.inv(np.asarray(pose, dtype=np.float64)) for frame, pose in poses.items()}


def _read_part(poses_path, mesh_path, part_id, description, interval, world) -> Part:
    data = _read_json(poses_path)
    poses = frame_keyed(data["poses"], source=str(poses_path))
    if not poses:
        raise ValueError(f"{poses_path} has no poses.")
    frames = np.array(sorted(poses))
    local = np.array([poses[f]["T_part_world"] for f in frames], dtype=np.float64)
    states = np.array([float(poses[f]["state"]) for f in frames])
    axis = np.asarray(data["articulation_axis"], dtype=np.float64)
    if abs(states.min()) > abs(states.max()):
        # The sign of an axis is arbitrary; show every part with opening as the positive direction.
        axis, states = -axis, -states
    pivot = data.get("articulation_pivot")
    joint = Joint(str(data["articulation_type"]).lower(), axis,
                  np.zeros(3) if pivot is None else np.asarray(pivot, dtype=np.float64))
    return Part(
        id=part_id, description=description, joint=joint.moved(world), mesh_path=Path(mesh_path), frames=frames,
        states=states,
        # `world` moves mesh and joint, so a pose that acts in the old world is conjugated with it.
        poses=world @ local @ np.linalg.inv(world),
        interval=interval, world=world,
    )


def _intervals(dataset: Dataset) -> dict[int, dict]:
    return {i["interaction_id"]: i for i in dataset.get_interaction_intervals(as_int=True)}


def _keep(ids, wanted, where) -> list[int]:
    ids = sorted(ids)
    if not wanted:
        return ids
    missing = sorted(set(wanted) - set(ids))
    if missing:
        raise ValueError(f"Interactions {missing} have no part in {where} (available: {ids}).")
    return [i for i in ids if i in set(wanted)]


def _parts_folder(root: Path) -> Path | None:
    """Where a whole scene keeps its parts: the pipeline's scene mode in scene/parts/, the datasets in parts/."""
    return next((f for f in (root / "scene" / "parts", root / "parts") if f.is_dir()), None)


def _read_scene_folder(root: Path, dataset: Dataset, source: str, interactions, world) -> FunctionalScene:
    """A whole scene: scene/ under `root`, with the parts in the folder that `_parts_folder` finds."""
    intervals = _intervals(dataset)
    folder = _parts_folder(root) or root / "parts"
    with_mesh = [int(p.stem.split("_")[-1]) for p in folder.glob("part_poses_*.json")
                 if (folder / f"part_{p.stem.split('_')[-1]}.ply").is_file()]
    parts = []
    for part_id in _keep(with_mesh, interactions, folder):
        poses_path = folder / f"part_poses_{part_id}.json"
        part = _read_part(poses_path, folder / f"part_{part_id}.ply", part_id, "", None, world)
        # Scene mode may have found other interactions than the annotated ones, so its own files say what a part is.
        own, info = _read_json(poses_path).get("description"), intervals.get(part_id)
        if own is None and info:
            part.description, part.interval = info["description"], (info["start"], info["end"])
        else:
            part.description, part.interval = own or "", (int(part.frames[0]), int(part.frames[-1]))
        parts.append(part)
    cameras = {f: world @ T for f, T in _read_cameras(root / "scene" / "camera_poses.json").items()}
    return FunctionalScene(name=dataset.root.resolve().name, source=source,
                           statics=[StaticMesh(root / "scene" / "static.ply", world)], parts=parts, cameras=cameras)


# ---------- Recordings ----------

class _UnlistedRecording(Dataset):
    """Images and intrinsics only. Scene mode needs no list of the interactions, it finds them itself."""

    def _read_annotations(self) -> None:
        self.interactions_are_predicted = True
        self.poses_w2c, self.interactions, self._part_pose_cache = {}, [], {}
        self._interactions_by_frame = self._index_interactions_by_frame()


def open_recording(root) -> Dataset:
    """The recording in a scene folder, with or without ground truth."""
    listed = any((Path(root) / name).is_file() for name in (ANNOTATIONS_FILE, PREDICTED_INTERACTIONS_FILE))
    return Dataset(root) if listed else _UnlistedRecording(root)


# ---------- Building scenes ----------

def load_ground_truth(dataset: Dataset, interactions=None) -> FunctionalScene:
    """The annotated scene. Interactions without a part mesh (the excluded ones) are left out."""
    return _read_scene_folder(dataset.root, dataset, GROUND_TRUTH, interactions, np.eye(4))


def _alignment(dataset: Dataset, cameras: dict[int, np.ndarray]) -> np.ndarray:
    """Moves a predicted world into the dataset's, so that the first camera of both coincides.

    A prediction has its own world: the first camera it processed is the origin. Only that first
    camera is used.
    """
    first = min(cameras)
    annotated = dataset.poses_w2c.get(first)
    if annotated is None:
        return np.eye(4)
    return np.linalg.inv(annotated) @ np.linalg.inv(cameras[first])


def load_scene_prediction(root, dataset: Dataset, interactions=None) -> FunctionalScene:
    """A prediction of the whole scene: the output of scene mode, or a folder in the layout of the dataset."""
    root = Path(root)
    world = _alignment(dataset, _read_cameras(root / "scene" / "camera_poses.json"))
    return _read_scene_folder(root, dataset, PREDICTION, interactions, world)


_INTERACTION_FILES = {
    "cameras": "camera_poses/camera_poses.json",
    "poses": "part_poses/part_poses.json",
    "part": "reconstruction/part.ply",
    "static": "reconstruction/static.ply",
}


def _is_interaction(folder: Path) -> bool:
    return folder.name.isdigit() and all((folder / f).is_file() for f in _INTERACTION_FILES.values())


def load_interaction_predictions(folders, dataset: Dataset, interactions=None) -> FunctionalScene:
    """One or more <output_dir>/<scene_id>/<interaction_id>/ folders, placed together in one world."""
    folders = {int(Path(f).name): Path(f) for f in folders}
    intervals = _intervals(dataset)
    parts, statics, cameras = [], [], {}
    for part_id in _keep(folders, interactions, "the predictions"):
        files = {key: folders[part_id] / name for key, name in _INTERACTION_FILES.items()}
        own_cameras = _read_cameras(files["cameras"])
        world = _alignment(dataset, own_cameras)
        info = intervals.get(part_id)
        parts.append(_read_part(files["poses"], files["part"], part_id, info["description"] if info else "",
                                (min(own_cameras), max(own_cameras)), world))
        statics.append(StaticMesh(files["static"], world, interaction_id=part_id))
        cameras.update({f: world @ T for f, T in own_cameras.items()})
    return FunctionalScene(name=dataset.root.resolve().name, source=PREDICTION, statics=statics, parts=parts,
                           cameras=cameras)


def _find_predictions(path, dataset: Dataset) -> tuple[Path | None, list[Path]]:
    """What `path` holds for the dataset's scene: the folder of a whole scene, or those of single interactions.
    It can be the output directory, the scene's folder in it, or one interaction's folder."""
    path = Path(path)
    scene_id = dataset.root.resolve().name
    for root in (path / scene_id, path):
        # Scene mode also leaves its <interaction_id>/ folders here. They lack what was filmed in between.
        if (root / "scene" / "camera_poses.json").is_file() and _parts_folder(root):
            return root, []
        if _is_interaction(root):
            return None, [root]
        folders = [p for p in root.iterdir() if _is_interaction(p)] if root.is_dir() else []
        if folders:
            return None, folders
    raise FileNotFoundError(
        f"No predictions for scene {scene_id} in {path}. Expected <interaction_id>/ folders with "
        f"{', '.join(_INTERACTION_FILES.values())}, or a whole scene with scene/ and its parts.")


def load_predictions(path, dataset: Dataset, interactions=None) -> FunctionalScene:
    """The predictions in `path`, all in the world of the dataset."""
    whole_scene, folders = _find_predictions(path, dataset)
    if whole_scene is not None:
        return load_scene_prediction(whole_scene, dataset, interactions)
    return load_interaction_predictions(folders, dataset, interactions)


def load_predictions_alone(path, dataset: Dataset, interactions=None) -> list[FunctionalScene]:
    """The predictions in `path` for a recording without ground truth.

    The world of a single interaction is its first camera. Without ground truth nothing tells how the worlds of
    two interactions lie to each other, so each interaction is a scene of its own. Scene mode has one world.
    """
    whole_scene, folders = _find_predictions(path, dataset)
    if whole_scene is not None:
        return [load_scene_prediction(whole_scene, dataset, interactions)]
    folders = {int(f.name): f for f in folders}
    kept = _keep(folders, interactions, "the predictions")
    scenes = [load_interaction_predictions([folders[i]], dataset) for i in kept]
    if len(scenes) > 1:
        for part_id, scene in zip(kept, scenes):
            scene.source = f"{PREDICTION}, interaction {part_id}"
    return scenes


def load_sources(dataset: Dataset, pred=None, interactions=None) -> dict[str, FunctionalScene]:
    """Everything that can be shown for a recording, by the name of its source."""
    if dataset.interactions_are_predicted:
        if pred is None:
            raise ValueError(f"{dataset.root} has no ground truth. Pass the output folder of the pipeline with "
                             f"--pred to see the predictions.")
        scenes = load_predictions_alone(pred, dataset, interactions)
    else:
        scenes = [load_ground_truth(dataset, interactions)]
        if pred is not None:
            scenes.append(load_predictions(pred, dataset, interactions))
    return {scene.source: scene for scene in scenes}
