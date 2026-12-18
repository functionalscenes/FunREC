"""Readers for the files that the pipeline steps write."""
import functools
import json
from pathlib import Path

import cv2
import imageio.v3 as iio
import numpy as np

from funrec.utils.oversegmentation import check_overseg_settings
# The frame-key helpers are shared with the evaluator and re-exported here.
from toolkit.dataset import frame_key_to_id, frame_keyed, num_to_framename  # noqa: F401

# Written to object_seg/ by the object_segmentation step: the score of every detection per keyframe
DETECTION_REPORT_NAME = "detections.json"


def _archive_index(frame_id_to_idx, frame_id, path, step):
    """Position of `frame_id` in a mask archive.

    The steps store a mask for every frame they process, an empty one included, so a frame
    that is missing means the archive was written for other frames.
    """
    idx = frame_id_to_idx.get(frame_id)
    if idx is None:
        stored = sorted(frame_id_to_idx)
        raise ValueError(
            f"Frame {frame_id} is not in {path} ({len(stored)} frames, {stored[0]} to {stored[-1]}). "
            f"The file was written with another video_sequence.frame_every; "
            f"run the {step} step again."
        )
    return idx


@functools.lru_cache(maxsize=4)
def _load_hand_mask_npz(npz_path: str):
    """Load and cache hand mask NPZ. Returns (masks, frame_id_to_idx)."""
    data = np.load(npz_path)
    masks = data["masks"]          # (N, H, W) bool
    frame_ids = data["frame_ids"]  # (N,) int
    frame_id_to_idx = {int(fid): i for i, fid in enumerate(frame_ids)}
    return masks, frame_id_to_idx


def load_hand_mask(config, frame_id: int | str, use_cv2=False) -> np.ndarray:
    """Hand mask of a frame: (H, W) bool, or uint8 in {0, 255} with `use_cv2`."""
    if isinstance(frame_id, str):
        frame_id = int(frame_id)

    npz_path = Path(config["output"]["output_dir"]) / \
        config["output"]["hand_seg"] / "hand_masks.npz"

    # Without an archive, the masks are read from per-frame PNGs
    if not npz_path.exists():
        frame_name = num_to_framename(frame_id)
        png_path = npz_path.parent / f"{frame_name}_hand_mask.png"
        if use_cv2:
            return cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        arr = iio.imread(str(png_path))
        return arr > 0

    masks, frame_id_to_idx = _load_hand_mask_npz(str(npz_path))
    mask = masks[_archive_index(frame_id_to_idx, frame_id, npz_path, "hand_segmentation")]

    if use_cv2:
        return mask.astype(np.uint8) * 255

    return mask


@functools.lru_cache(maxsize=4)
def _load_part_mask_npz(npz_path: str):
    """Load and cache part mask NPZ. Returns (masks, frame_id_to_idx)."""
    data = np.load(npz_path)
    masks = data["masks"]          # (N, H, W) bool
    frame_ids = data["frame_ids"]  # (N,) int
    frame_id_to_idx = {int(fid): i for i, fid in enumerate(frame_ids)}
    return masks, frame_id_to_idx


def load_part_mask(config, frame_id: int | str, use_cv2=False) -> np.ndarray:
    """Part mask of a frame: (H, W) bool, or uint8 in {0, 255} with `use_cv2`."""
    if isinstance(frame_id, str):
        frame_id = int(frame_id)

    npz_path = Path(config["output"]["output_dir"]) / \
        config["output"]["part_seg"] / "part_masks.npz"

    # Without an archive, the masks are read from per-frame PNGs
    if not npz_path.exists():
        frame_name = num_to_framename(frame_id)
        png_path = npz_path.parent / f"{frame_name}_part_mask.png"
        if use_cv2:
            return cv2.imread(str(png_path), cv2.IMREAD_GRAYSCALE)
        arr = iio.imread(str(png_path))
        return arr > 0

    masks, frame_id_to_idx = _load_part_mask_npz(str(npz_path))
    mask = masks[_archive_index(frame_id_to_idx, frame_id, npz_path, "part_segmentation")]

    if use_cv2:
        return mask.astype(np.uint8) * 255

    return mask


def load_camera_poses(config):
    """
    Load camera poses (world->camera) from JSON.

    Args:
        config: dict with keys:
            - output.output_dir
            - output.camera_poses

    Returns:
        dict[int, np.ndarray]: Mapping from integer frame ID to (4,4) pose matrix.
    """
    path = Path(config["output"]["output_dir"]) / config["output"]["camera_poses"] / "camera_poses.json"

    with open(path, "r") as f:
        pose_dict = json.load(f)

    return frame_keyed(
        {k: np.array(v, dtype=np.float32) for k, v in pose_dict.items()}, source=str(path)
    )


def load_part_poses(config):
    """Load the result of the part_pose step.

    Returns a dict with `articulation_type`, `articulation_axis` (3,), `articulation_pivot` (3,)
    (empty for a prismatic joint) and `poses`: {frame ID: {"state": float, "T_part_world": (4, 4)}}.
    """
    path = Path(config["output"]["output_dir"]) / config["output"]["part_poses"] / "part_poses.json"

    with open(path, "r") as f:
        pose_dict = json.load(f)

    articulation_type = pose_dict.get("articulation_type", None)
    articulation_axis = np.array(pose_dict.get("articulation_axis", []), dtype=np.float32)
    articulation_pivot = np.array(pose_dict.get("articulation_pivot", []), dtype=np.float32)

    poses = frame_keyed(
        {
            k: {
                "state": float(v["state"]),
                "T_part_world": np.array(v["T_part_world"], dtype=np.float32),
            }
            for k, v in pose_dict["poses"].items()
        },
        source=str(path),
    )

    return {
        "articulation_type": articulation_type,
        "articulation_axis": articulation_axis,
        "articulation_pivot": articulation_pivot,
        "poses": poses
    }


def load_moving_part_track_indices(config, with_support=False):
    """Indices of the moving-part tracks selected by the moving_tracks step.

    ``with_support`` adds the support tracks, if the step saved them: tracks that
    are at rest while visible but whose predicted positions follow the part. They
    mark image regions of the part and carry no information about its motion.
    """
    path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / "moving_part_tracks.npz"
    data = np.load(path)
    if with_support and "support_indices" in data.files:
        return data["support_indices"]
    return data["indices"]


def read_track_data(config, with_support=False):
    """3D tracks of the moving part and of the static scene.

    Returns (moving_coords (T, Nm, 3), moving_visibs (T, Nm), static_coords (T, Ns, 3),
    static_visibs (T, Ns)). See `load_moving_part_track_indices` for `with_support`.
    """
    track_path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / "result.npz"
    static_track_path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / "static_tracks.npz"

    track_data = np.load(track_path)
    coords = track_data["coords"]
    visibs = track_data["visibs"]

    moving_part_track_idx = load_moving_part_track_indices(config, with_support)

    static_track_data = np.load(static_track_path)
    static_track_idx = static_track_data["indices"]

    moving_part_track_coords = coords[:, moving_part_track_idx, :]
    moving_part_track_visibs = visibs[:, moving_part_track_idx]

    static_track_coords = coords[:, static_track_idx, :]
    static_track_visibs = visibs[:, static_track_idx]

    return moving_part_track_coords, moving_part_track_visibs, static_track_coords, static_track_visibs


def load_moving_part_track_scores(config):
    """(T, N) float64 visibility scores of the tracks selected on the moving part, in the order of
    `read_track_data`."""
    track_path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / "result.npz"
    with np.load(track_path) as track_data:
        if "visib_scores" not in track_data.files:
            raise KeyError(f"{track_path} holds no visibility scores: run the 3d_tracks step again, or set "
                           f"model.part_pose.min_visibility to null and weight_by_visibility and "
                           f"order_by_visibility to False.")
        return track_data["visib_scores"][:, load_moving_part_track_indices(config)].astype(np.float64)


def load_projected_tracks(config, data_loader=None, frame_ids=None):
    """Full-array (pixels, depth, valid) for the 3D tracks.

    Reads pixels_2d, depth_2d and valid from tracks/result.npz. If the file does not hold them,
    they are computed with project_3d_tracks, which needs data_loader and frame_ids.
    Shapes: (T, N, 2) / (T, N) / (T, N).
    """
    track_path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / "result.npz"
    track_data = np.load(track_path)
    if {"pixels_2d", "depth_2d", "valid"}.issubset(set(track_data.files)):
        if frame_ids is not None and track_data["pixels_2d"].shape[0] != len(frame_ids):
            raise ValueError(
                f"{track_path} holds tracks over {track_data['pixels_2d'].shape[0]} frames, but "
                f"{len(frame_ids)} frames are being processed. The file was written with another "
                f"video_sequence.frame_every; run the 3d_tracks step again."
            )
        return track_data["pixels_2d"], track_data["depth_2d"], track_data["valid"]
    from funrec.utils.tracking_3d import project_3d_tracks  # imported here: tracking_3d imports this module
    if data_loader is None or frame_ids is None:
        raise ValueError(
            "result.npz lacks pixels_2d/depth_2d/valid; pass data_loader and frame_ids "
            "so they can be recomputed."
        )
    return project_3d_tracks(config, data_loader, frame_ids, track_data["coords"])


def read_track_2d_data(config, data_loader=None, frame_ids=None, with_support=False):
    """2D counterpart of read_track_data.

    Returns the projected pixels/depth/valid sliced for the moving-part and static
    subsets, using the same index files as read_track_data:
    (moving_px, moving_depth, moving_valid, static_px, static_depth, static_valid).
    """
    pixels, depth, valid = load_projected_tracks(config, data_loader, frame_ids)
    base = Path(config["output"]["output_dir"]) / config["output"]["tracks"]
    moving_idx = load_moving_part_track_indices(config, with_support)
    static_idx = np.load(base / "static_tracks.npz")["indices"]
    return (pixels[:, moving_idx], depth[:, moving_idx], valid[:, moving_idx],
            pixels[:, static_idx], depth[:, static_idx], valid[:, static_idx])


def load_object_mask(config, frame_id: int) -> np.ndarray | None:
    """Load the object mask of a frame. Returns (H,W) bool or None if not found."""
    path = Path(config["output"]["output_dir"]) / \
        config["output"]["object_seg"] / f"{frame_id:05d}_object_mask.png"
    if not path.exists():
        return None
    arr = iio.imread(path)
    return arr > 0


def load_object_mask_confidences(config, frame_ids):
    """Confidence of the object mask of every frame: the score of the most confident detection on
    the nearest keyframe that has one (the earlier of two equally near), from the detection report
    of the object_segmentation step.

    Returns:
        {frame_id: float in [0, 1]}; empty when no keyframe has a detection.
    """
    path = Path(config["output"]["output_dir"]) / config["output"]["object_seg"] / DETECTION_REPORT_NAME
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing: run the object_segmentation step again, it writes the "
                                f"confidences of the object masks.")
    scores = {int(frame_id): max(s) for frame_id, s in json.loads(path.read_text())["scores"].items() if s}
    if not scores:
        return {}
    return {frame_id: scores[min(scores, key=lambda keyframe: (abs(keyframe - frame_id), keyframe))]
            for frame_id in frame_ids}


def load_instance_masks(config, frame_id: int, resize_to=None):
    """Load per-instance segmentation masks for a frame.

    Args:
        config: pipeline config dict.
        frame_id: integer frame ID.
        resize_to: optional (H, W) tuple to resize masks via nearest interpolation.

    Returns:
        List of (H, W) bool arrays, one per instance.
        Falls back to union object mask if instance masks don't exist.
    """
    output_dir = Path(config["output"]["output_dir"])
    obj_seg_dir = output_dir / config["output"]["object_seg"]
    instance_dir = obj_seg_dir / "instance_masks"

    masks = []
    if instance_dir.exists():
        i = 0
        while True:
            mask_path = instance_dir / f"{frame_id:05d}_instance_{i}.png"
            if not mask_path.exists():
                break
            mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
            if mask is not None:
                if resize_to is not None:
                    mask = cv2.resize(mask, (resize_to[1], resize_to[0]),
                                      interpolation=cv2.INTER_NEAREST)
                masks.append(mask > 0)
            i += 1

    if masks:
        return masks

    # Fallback: use union object mask as a single instance
    union = load_object_mask(config, frame_id)
    if union is not None and resize_to is not None:
        union = cv2.resize(union.astype(np.uint8), (resize_to[1], resize_to[0]),
                           interpolation=cv2.INTER_NEAREST) > 0
    return [union] if union is not None else []


def load_segment_map(config, frame_id: int):
    """Load the precomputed SAM oversegmentation of a keyframe (oversegmentation step).

    Raises if the maps on disk were made with other SAM settings than the config's.

    Returns:
        instance_map: (H, W) int32, 0 = background, 1..S = segment ids.
        num_segments: int S.
        segment_areas: (S,) int64 pixel counts per segment.
    """
    overseg_dir = Path(config["output"]["output_dir"]) / config["output"].get("oversegmentation", "oversegmentation")
    path = overseg_dir / f"{frame_id:05d}_segments.npz"
    if not path.exists():
        raise FileNotFoundError(
            f"Oversegmentation for frame {frame_id} not found: {path}. "
            "Run the 'oversegmentation' step first, and check that "
            "model.3d_tracks.keyframe_interval and "
            "model.part_segmentation.keyframe_interval are multiples of "
            "model.oversegmentation.keyframe_interval."
        )
    check_overseg_settings(overseg_dir, (config.get("model") or {}).get("oversegmentation"))
    with np.load(path) as data:
        return data["instance_map"], int(data["num_segments"]), data["segment_areas"]
