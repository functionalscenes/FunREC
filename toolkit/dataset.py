"""Loader for the recordings of the dataset, see docs/DATA.md for the file layout."""
from __future__ import annotations

import json
import warnings
from dataclasses import dataclass
from pathlib import Path

import imageio.v3 as iio
import numpy as np

try:
    import open3d as o3d  # only for RGB-D images and point clouds
except Exception:
    o3d = None


def num_to_framename(num: int, length: int = 5) -> str:
    """Frame ID to its on-disk name: 95 -> "00095". Use for every path and JSON key
    that is *written*; see frame_key_to_id for the read direction."""
    return str(num).zfill(length)


def frame_key_to_id(key) -> int:
    """Integer frame ID from an on-disk frame key.

    Frame keys are written zero-padded ("00095", see docs/DATA.md), but they denote
    integers: "95" and "00095" are the same frame. Readers match on the integer.
    """
    try:
        return int(key)
    except (TypeError, ValueError):
        raise ValueError(
            f"Frame key {key!r} is not an integer frame ID (expected e.g. \"00095\")."
        ) from None


def frame_keyed(mapping, source: str = "") -> dict:
    """Re-key a frame-indexed mapping by integer frame ID.

    Raises when two keys denote the same frame ("95" and "00095" in one file).
    """
    out: dict = {}
    original: dict = {}
    for key, value in mapping.items():
        frame_id = frame_key_to_id(key)
        if frame_id in out:
            where = f" in {source}" if source else ""
            raise ValueError(
                f"Duplicate frame {frame_id:05d}{where}: keys {original[frame_id]!r} "
                f"and {key!r} denote the same frame."
            )
        original[frame_id] = key
        out[frame_id] = value
    return out


# Largest |fy/fx - 1| loaded without a warning. The pixels of the cameras are square, so a larger
# gap points at a wrong intrinsics file.
PIXEL_ASPECT_TOLERANCE = 0.01

# Interactions without a "status" in interaction_annotations.json count as included.
STATUS_INCLUDED = "included"

# Interactions found by the pipeline (Gemini), for a recording without annotations:
# {"interactions": [{"interaction_id", "frame_start", "frame_end", "description",
#                    "articulation_type", "object_label"}, ...], ...}
ANNOTATIONS_FILE = "interaction_annotations.json"
PREDICTED_INTERACTIONS_FILE = "predicted_interactions.json"

_INTERACTION_FIELDS = ("interaction_id", "frame_start", "frame_end")
_INTRINSIC_FIELDS = ("width", "height", "fx", "fy", "cx", "cy")


@dataclass(frozen=True)
class Intrinsics:
    width: int
    height: int
    fx: float
    fy: float
    cx: float
    cy: float


# eq=False: the fields are arrays, which have no single truth value to compare by.
@dataclass(frozen=True, eq=False)
class ArticulationParams:
    articulation_type: str                  # "prismatic" or "revolute"
    axis: np.ndarray                        # (3,) direction (optionally normalized)
    pivot: np.ndarray | None                # (3,) only meaningful for revolute; None for prismatic

class Dataset:
    """
    Loader for a single <scene_id> folder.

    Directory layout:
        <root>/
          color/*.jpg
          depth/*.png
          masks/*.png
          scene/camera_poses.json
          scene/static.ply
          interaction_annotations.json
          intrinsic.json
          parts/part_poses_<interaction_id>.json
          parts/part_<interaction_id>.ply

    A recording without annotations has only color/, depth/, intrinsic.json and
    predicted_interactions.json, which then gives the interactions. It loads too; only the
    methods that read the missing files raise.
    """

    HAND_RIGHT = 253
    HAND_LEFT = 254
    BODY_OTHER = 255

    def __init__(self, root: str | Path):
        self._open_video(root)
        self._read_annotations()

    def _open_video(self, root: str | Path) -> None:
        """Paths, frame list and intrinsics: all that a recording without annotations has."""
        self.root = Path(root)
        if not self.root.exists():
            raise FileNotFoundError(f"Root not found: {self.root}")

        # Paths
        self.color_dir = self.root / "color"
        self.depth_dir = self.root / "depth"
        self.masks_dir = self.root / "masks"
        self.scene_dir = self.root / "scene"
        self.parts_dir = self.root / "parts"
        self.static_ply = self.scene_dir / "static.ply"

        self.camera_pose_filepath = self.scene_dir / "camera_poses.json"

        # Frame list (based on color/*.jpg), as integer frame IDs
        self.frame_ids = sorted(frame_key_to_id(p.stem) for p in self.color_dir.glob("*.jpg"))
        if not self.frame_ids:
            raise FileNotFoundError(f"No frames found in {self.color_dir}")

        # Intrinsics
        intrinsic_path = self.root / "intrinsic.json"
        with open(intrinsic_path, "r") as f:
            intr = json.load(f)
        missing = [k for k in _INTRINSIC_FIELDS if k not in intr]
        if missing:
            raise ValueError(f"{intrinsic_path} has no {', '.join(repr(k) for k in missing)}.")
        self.intrinsics = Intrinsics(
            width=int(intr["width"]),
            height=int(intr["height"]),
            fx=float(intr["fx"]),
            fy=float(intr["fy"]),
            cx=float(intr["cx"]),
            cy=float(intr["cy"]),
        )
        pixel_aspect = self.intrinsics.fy / self.intrinsics.fx
        if abs(pixel_aspect - 1.0) > PIXEL_ASPECT_TOLERANCE:
            warnings.warn(
                f"{intrinsic_path}: fy/fx = {pixel_aspect:.4f} (fx = {self.intrinsics.fx:.2f}, "
                f"fy = {self.intrinsics.fy:.2f}). The pixels of an RGB-D camera are square to well "
                f"within {PIXEL_ASPECT_TOLERANCE:.0%}; with a wrong focal length every 3D point "
                f"lifted from depth is stretched along that image axis.",
                stacklevel=2,
            )

        self.K = np.array([
            [self.intrinsics.fx, 0.0, self.intrinsics.cx],
            [0.0, self.intrinsics.fy, self.intrinsics.cy],
            [0.0, 0.0, 1.0]
        ], dtype=np.float64)

    def _read_annotations(self) -> None:
        """Ground-truth camera poses and the annotated interactions."""
        # Camera poses (world->camera, as docs/DATA.md states), keyed by integer frame ID (see frame_keyed).
        # Interactions: list of dicts. The annotations win when a folder has both files.
        annotations_path = self.root / ANNOTATIONS_FILE
        predicted_path = self.root / PREDICTED_INTERACTIONS_FILE
        self.interactions_are_predicted = not annotations_path.is_file() and predicted_path.is_file()
        if self.interactions_are_predicted:
            annotations_path = predicted_path
            self.poses_w2c = {}
        else:
            with open(self.camera_pose_filepath, "r") as f:
                self.poses_w2c = frame_keyed(
                    {k: np.array(v, dtype=np.float64) for k, v in json.load(f).items()},
                    source=str(self.camera_pose_filepath),
                )
        with open(annotations_path, "r") as f:
            self.interactions = json.load(f)
        if self.interactions_are_predicted:
            self.interactions = self.interactions["interactions"]
        for position, seg in enumerate(self.interactions):
            missing = [k for k in _INTERACTION_FIELDS if k not in seg]
            if missing:
                name = f"interaction {seg['interaction_id']}" if "interaction_id" in seg else f"entry {position}"
                raise ValueError(
                    f"{annotations_path}: {name} has no {', '.join(repr(k) for k in missing)}."
                )

        # Build quick lookup for interactions per frame
        self._interactions_by_frame = self._index_interactions_by_frame()

        # Cache for part pose JSONs
        self._part_pose_cache: dict[int, dict] = {}

    # ---------- Basic API ----------

    def __len__(self) -> int:
        return len(self.frame_ids)

    def __getitem__(self, idx: int) -> dict:
        """Returns a sample dict for frame index `idx`."""
        frame_id = self.frame_ids[idx]
        sample = {
            "frame_id": frame_id,
            "color": self.load_color(frame_id),          # HxWx3, uint8
            "depth": self.load_depth(frame_id),          # HxW, float32, metres
            "mask": self.load_mask(frame_id),            # HxW, uint8 (0, 1..252, 253, 254, 255)
            "pose_w2c": self.get_camera_pose(frame_id),  # 4x4 float64, world->camera
            "intrinsic": self.K,               # 3x3 float64
            "active_interactions": self.interactions_for_frame(frame_id),  # list[int]
        }
        return sample

    # ---------- File readers ----------

    def get_color_filepath(self, frame_id: int | str) -> Path:
        if isinstance(frame_id, int):
            frame_id = num_to_framename(frame_id)
        return self.color_dir / f"{frame_id}.jpg"

    def get_depth_filepath(self, frame_id: int | str) -> Path:
        if isinstance(frame_id, int):
            frame_id = num_to_framename(frame_id)
        return self.depth_dir / f"{frame_id}.png"

    def load_color(self, frame_id: int | str) -> np.ndarray:
        if isinstance(frame_id, int):
            frame_id = num_to_framename(frame_id)
        path = self.color_dir / f"{frame_id}.jpg"
        arr = iio.imread(path)  # uint8, HxWx3
        return arr

    def load_depth(self, frame_id: int | str, scale_divisor: float = 1000.0) -> np.ndarray:
        if isinstance(frame_id, int):
            frame_id = num_to_framename(frame_id)
        path = self.depth_dir / f"{frame_id}.png"
        if not path.is_file():
            raise FileNotFoundError(f"Depth frame {frame_id} not found: {path}")
        arr = iio.imread(path)
        if arr.dtype != np.uint16:
            arr = arr.astype(np.uint16, copy=False)
        return arr.astype(np.float32) / scale_divisor

    def read_rgbd_image(self, frame_id: int | str, scale_divisor: float = 1000.0, max_depth: float = 4.0):
        """Color and depth of a frame as an Open3D RGB-D image, depth in metres."""
        if o3d is None:
            raise ImportError("open3d is not installed.")
        if isinstance(frame_id, int):
            frame_id = num_to_framename(frame_id)

        color_path = self.color_dir / f"{frame_id}.jpg"
        depth_path = self.depth_dir / f"{frame_id}.png"
        color = o3d.io.read_image(color_path)
        depth = o3d.io.read_image(depth_path)
        rgbd_image = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color,
            depth,
            depth_scale=scale_divisor,
            depth_trunc=max_depth,
            convert_rgb_to_intensity=False
        )
        return rgbd_image

    def load_mask(self, frame_id: int | str) -> np.ndarray:
        if isinstance(frame_id, int):
            frame_id = num_to_framename(frame_id)
        path = self.masks_dir / f"{frame_id}.png"
        arr = iio.imread(path)  # uint8, HxW
        if arr.dtype != np.uint8:
            arr = arr.astype(np.uint8, copy=False)
        return arr

    def get_camera_pose(self, frame_id: int | str) -> np.ndarray:
        """Returns the 4x4 world->camera pose. If the frame has no pose, returns identity.
        Raises for a recording without annotations, which has no poses at all."""
        if self.interactions_are_predicted:
            raise FileNotFoundError(f"No camera poses for this recording: {self.camera_pose_filepath}")
        frame_id = frame_key_to_id(frame_id)
        pose = self.poses_w2c.get(frame_id)
        if pose is None:
            return np.eye(4, dtype=np.float64)
        pose = np.asarray(pose, dtype=np.float64)
        if pose.shape != (4, 4):
            raise ValueError(f"Pose for frame {frame_id} is not 4x4.")
        return pose

    def get_intrinsic_matrix(self) -> np.ndarray:
        """
        Returns the 3x3 camera intrinsic matrix:
            [[fx,  0, cx],
             [ 0, fy, cy],
             [ 0,  0,  1]]
        """
        return self.K

    # ---------- Interactions ----------

    def interactions_for_frame(self, frame_id: int | str) -> list[int]:
        """List of interaction_ids active at this frame (inclusive of endpoints)."""
        return self._interactions_by_frame.get(frame_key_to_id(frame_id), [])

    def _index_interactions_by_frame(self) -> dict[int, list[int]]:
        idx = {fid: [] for fid in self.frame_ids}
        for seg in self.interactions:
            iid = int(seg["interaction_id"])
            start, end = seg["frame_start"], seg["frame_end"]
            for fid in self._range_frame_ids(start, end):
                if fid in idx:
                    idx[fid].append(iid)
        return idx

    def get_interaction_intervals(self, as_int: bool = False, only_included: bool = False):
        """
        Returns a list of interaction intervals.
        Each item: {"interaction_id": int, "start": <str|int>, "end": <str|int>, "description": str,
                    "status": str, "reason": str}

        "status" is the annotation's status ("included" when the annotation has none) and
        "reason" its explanation for any other status. With only_included, interactions whose
        status is not "included" are left out.
        """
        intervals = []
        for seg in self.interactions:
            status = str(seg.get("status", STATUS_INCLUDED))
            if only_included and status != STATUS_INCLUDED:
                continue
            start, end = seg["frame_start"], seg["frame_end"]
            if as_int:
                start, end = int(start), int(end)
            intervals.append({
                "interaction_id": int(seg["interaction_id"]),
                "start": start,
                "end": end,
                "description": seg.get("description", ""),
                "status": status,
                "reason": str(seg.get("reason", "")),
            })
        return intervals

    def get_interaction_interval(self, interaction_id: int, as_int: bool = False):
        """
        Returns the frame_start and frame_end for a given interaction_id.

        Args:
            interaction_id (int): The interaction ID to look up.
            as_int (bool): If True, return frame numbers as ints instead of str.

        Returns:
            tuple: (frame_start, frame_end) or None if not found.
        """
        for seg in self.interactions:
            if int(seg["interaction_id"]) == interaction_id:
                start, end = seg["frame_start"], seg["frame_end"]
                if as_int:
                    start, end = int(start), int(end)
                return start, end
        return None

    @staticmethod
    def _range_frame_ids(start, end) -> list[int]:
        return list(range(frame_key_to_id(start), frame_key_to_id(end) + 1))

    # ---------- Parts ----------

    def list_part_ids(self) -> list[int]:
        """List interaction_ids that have part files present."""
        ids = []
        if not self.parts_dir.exists():
            return ids
        for p in self.parts_dir.glob("part_poses_*.json"):
            try:
                ids.append(int(p.stem.split("_")[-1]))
            except Exception:
                pass
        return sorted(ids)

    def load_part_pose_json(self, interaction_id: int) -> dict:
        """Load and cache part_poses_<interaction_id>.json."""
        if interaction_id in self._part_pose_cache:
            return self._part_pose_cache[interaction_id]
        path = self.parts_dir / f"part_poses_{interaction_id}.json"
        with open(path, "r") as f:
            data = json.load(f)
        # "poses" is re-keyed by integer frame ID, like every other frame-indexed
        # mapping the toolkit hands out.
        if "poses" in data:
            data["poses"] = frame_keyed(data["poses"], source=str(path))
        self._part_pose_cache[interaction_id] = data
        return data

    def get_part_pose(self, interaction_id: int, frame_id: int | str) -> dict | None:
        """
        Returns:
            dict with keys {"state", "T_part_world"} for this frame,
            or None if not present.
        """
        frame_id = frame_key_to_id(frame_id)
        data = self.load_part_pose_json(interaction_id)
        poses = data.get("poses", {})
        entry = poses.get(frame_id)
        if entry is None:
            return None
        # Ensure ndarray for T_part_world
        T = np.array(entry["T_part_world"], dtype=np.float64)
        return {"state": float(entry["state"]), "T_part_world": T}

    def get_part_articulation_params(self, interaction_id: int, normalize_axis: bool = True) -> ArticulationParams:
        """
        Return articulation parameters for a part (interaction).
        Reads parts/part_poses_<interaction_id>.json and extracts:
            - articulation_type: "prismatic" | "revolute"
            - articulation_axis: (3,)
            - articulation_pivot: (3,) or None (pivot is meaningful only for revolute)
        """
        data = self.load_part_pose_json(interaction_id)

        art_type = str(data["articulation_type"]).lower()
        axis = np.array(data["articulation_axis"], dtype=np.float64)
        pivot = data.get("articulation_pivot", None)
        pivot_arr = None if pivot is None else np.array(pivot, dtype=np.float64)

        if normalize_axis:
            n = np.linalg.norm(axis)
            if n == 0:
                raise ValueError(f"Articulation axis has zero length for interaction {interaction_id}")
            axis = axis / n

        return ArticulationParams(
            articulation_type=art_type,
            axis=axis,
            pivot=pivot_arr if art_type == "revolute" else None
        )

    # ---------- Point clouds ----------

    def get_static_pcd_path(self):
        p = self.scene_dir / "static.ply"
        return str(p)

    def get_part_pcd_path(self, interaction_id: int):
        p = self.parts_dir / f"part_{interaction_id}.ply"
        return str(p)

    def load_static_scene_pcd(self):
        """Returns Open3D point cloud for static scene."""
        if o3d is None:
            raise ImportError("open3d is not installed.")
        p = self.scene_dir / "static.ply"
        return o3d.io.read_point_cloud(str(p))

    def load_part_pcd(self, interaction_id: int):
        """Returns Open3D point cloud for a part."""
        if o3d is None:
            raise ImportError("open3d is not installed.")
        p = self.parts_dir / f"part_{interaction_id}.ply"
        return o3d.io.read_point_cloud(str(p))

    # ---------- Mask helpers ----------

    @staticmethod
    def mask_is_background(mask: np.ndarray) -> np.ndarray:
        return mask == 0

    @classmethod
    def mask_is_interaction(cls, mask: np.ndarray) -> np.ndarray:
        # Labels 1..252 are interaction IDs
        return (mask > 0) & (mask < cls.HAND_RIGHT)

    @classmethod
    def mask_interaction_id(cls, mask: np.ndarray, interaction_id: int) -> np.ndarray:
        if not (1 <= interaction_id <= 252):
            raise ValueError("interaction_id must be in [1, 252]")
        return mask == interaction_id

    @classmethod
    def mask_is_right_hand(cls, mask: np.ndarray) -> np.ndarray:
        return mask == cls.HAND_RIGHT

    @classmethod
    def mask_is_left_hand(cls, mask: np.ndarray) -> np.ndarray:
        return mask == cls.HAND_LEFT

    @classmethod
    def mask_is_other_body(cls, mask: np.ndarray) -> np.ndarray:
        return mask == cls.BODY_OTHER

