import json
import shutil
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
SAM1_REPO = REPO_ROOT / "third_party" / "sam"
SAM1_CHECKPOINT = SAM1_REPO / "checkpoints" / "sam_vit_h_4b8939.pth"
SAM1_MODEL_TYPE = "vit_h"

# model.oversegmentation.sam. All but allow_tf32 are arguments of SAM's automatic mask generator.
SAM_DEFAULTS = {
    "points_per_side": 32,
    "points_per_batch": 256,
    "pred_iou_thresh": 0.7,
    "box_nms_thresh": 0.6,
    "stability_score_thresh": 0.85,
    "crop_n_layers": 1,
    "crop_n_points_downscale_factor": 2,
    "min_mask_region_area": 100,
    "allow_tf32": False,
}
# Not compared when a reader checks the maps on disk against the config: the batch size only sets
# how many prompts SAM processes at once.
SETTINGS_NOT_COMPARED = ("points_per_batch",)

SETTINGS_FILE = "settings.json"


def sam_settings(sam_cfg):
    """The `sam` block of the config with every missing key filled in."""
    sam_cfg = dict(sam_cfg or {})
    unknown = sorted(set(sam_cfg) - set(SAM_DEFAULTS))
    if unknown:
        raise ValueError(
            f"Unknown key(s) in model.oversegmentation.sam: {', '.join(unknown)}. "
            f"Known keys: {', '.join(SAM_DEFAULTS)}."
        )
    settings = {**SAM_DEFAULTS, **sam_cfg}
    if not isinstance(settings["allow_tf32"], bool):
        raise ValueError(
            f"model.oversegmentation.sam.allow_tf32 must be true or false, got {settings['allow_tf32']!r}."
        )
    return settings


@contextmanager
def sam1_numerics(device, allow_tf32=False):
    """Run SAM 1 in float32, with the same numerics in every process.

    Inside the context autocast is off and TF32 matrix products are set to `allow_tf32`; TF32 is
    put back on exit.
    """
    import torch

    matmul = torch.backends.cuda.matmul
    tf32_before = matmul.allow_tf32
    matmul.allow_tf32 = allow_tf32
    try:
        with torch.autocast(torch.device(device).type, enabled=False):
            yield
    finally:
        matmul.allow_tf32 = tf32_before


def build_sam1_amg(sam_cfg, device="cuda"):
    """Build SAM 1 ViT-H and its automatic mask generator (the oversegmenter).

    segment_anything is imported here, not at module level, so the numpy helpers below can be
    imported without it.
    """
    settings = sam_settings(sam_cfg)
    if not Path(SAM1_CHECKPOINT).is_file():
        raise FileNotFoundError(
            f"SAM 1 checkpoint not found: {SAM1_CHECKPOINT}. "
            "Run `bash download_models.sh` in the repository root to fetch it."
        )
    if str(SAM1_REPO) not in sys.path:
        sys.path.append(str(SAM1_REPO))
    from segment_anything import SamAutomaticMaskGenerator, sam_model_registry

    sam = sam_model_registry[SAM1_MODEL_TYPE](checkpoint=str(SAM1_CHECKPOINT))
    sam = sam.to(device)

    del settings["allow_tf32"]  # not an argument of the generator: applied by sam1_numerics
    mask_generator = SamAutomaticMaskGenerator(model=sam, **settings)
    return sam, mask_generator


def masks_to_instance_map(masks, image_shape):
    """Convert SAM mask dicts into a single integer instance map.

    SAM's masks overlap. A pixel goes to the smallest mask that contains it (on equal area,
    the earlier one in the list), so a small segment inside a large one stays a segment of
    its own.

    Args:
        masks: list of dicts with "segmentation" (H, W) bool.
        image_shape: (H, W).

    Returns:
        instance_map: (H, W) int32, 0 = background, 1..S = segment ids, assigned in list
            order; masks that are fully covered by smaller ones get no id, so ids are
            consecutive and no area is zero.
        num_segments: int S.
        segment_areas: (S,) int64 pixel counts.
    """
    H, W = image_shape
    segmentations = [np.asarray(m["segmentation"], dtype=bool) for m in masks]
    mask_areas = [int(seg.sum()) for seg in segmentations]

    # Painted from the largest to the smallest, so the smallest is the one left on top.
    owner = np.zeros((H, W), dtype=np.int32)
    for i in sorted(range(len(segmentations)), key=lambda i: (mask_areas[i], i), reverse=True):
        owner[segmentations[i]] = i + 1

    visible_areas = np.bincount(owner.ravel(), minlength=len(segmentations) + 1)[1:]
    kept = visible_areas > 0
    segment_id = np.zeros(len(segmentations) + 1, dtype=np.int32)
    segment_id[1:][kept] = np.arange(1, kept.sum() + 1)
    return segment_id[owner], int(kept.sum()), visible_areas[kept].astype(np.int64)


def instance_map_to_mask_dicts(instance_map):
    """Inverse of masks_to_instance_map: instance map -> SAM-style mask dicts.

    Each dict holds "segmentation" (the mask the part_segmentation vote reads) and "area".
    """
    num_segments = int(instance_map.max())
    dicts = []
    for s in range(1, num_segments + 1):
        seg = instance_map == s
        dicts.append({"segmentation": seg, "area": int(seg.sum())})
    return dicts


def resize_instance_map(instance_map, target_hw):
    """Nearest-neighbor resize for integer label maps.

    cv2.resize does not support int32 inputs, so round-trip through uint16
    (SAM produces far fewer than 65535 segments per frame).
    """
    th, tw = target_hw
    if instance_map.shape == (th, tw):
        return instance_map
    assert instance_map.max() < np.iinfo(np.uint16).max, "too many segments for uint16 resize"
    resized = cv2.resize(instance_map.astype(np.uint16), (tw, th), interpolation=cv2.INTER_NEAREST)
    return resized.astype(np.int32)


def clear_oversegmentation_outputs(overseg_out_path):
    """Remove what an earlier run of the step wrote to `oversegmentation/`.

    Segment maps are stored per frame, so only maps of the current run may be there. Files the
    step does not write are left alone.
    """
    overseg_out_path = Path(overseg_out_path)
    shutil.rmtree(overseg_out_path / "viz", ignore_errors=True)
    for segment_file in overseg_out_path.glob("*_segments.npz"):
        segment_file.unlink()
    (overseg_out_path / SETTINGS_FILE).unlink(missing_ok=True)


def settings_that_shape_segments(overseg_cfg):
    """The SAM settings that are recorded with the maps and compared by `check_overseg_settings`."""
    settings = sam_settings((overseg_cfg or {}).get("sam"))
    return {k: v for k, v in settings.items() if k not in SETTINGS_NOT_COMPARED}


def write_overseg_settings(overseg_out_path, overseg_cfg):
    """Record next to the segment maps the settings they are made with."""
    path = Path(overseg_out_path) / SETTINGS_FILE
    path.write_text(json.dumps({"sam": settings_that_shape_segments(overseg_cfg)}, indent=2) + "\n")


def check_overseg_settings(overseg_out_path, overseg_cfg):
    """Raise if the segment maps in the folder were made with other SAM settings than the config's.

    A folder without the settings file cannot be checked; that only gives a warning.
    """
    path = Path(overseg_out_path) / SETTINGS_FILE
    if not path.is_file():
        warnings.warn(
            f"{path} is missing, so the oversegmentation in {Path(overseg_out_path)} cannot be checked "
            "against model.oversegmentation.sam of the config. Rerun the 'oversegmentation' step to be sure."
        )
        return
    stored = json.loads(path.read_text()).get("sam", {})
    current = settings_that_shape_segments(overseg_cfg)
    changed = [key for key in current if key not in stored or stored[key] != current[key]]
    if changed:
        raise ValueError(
            f"The oversegmentation in {Path(overseg_out_path)} was made with other settings than the config's: "
            + ", ".join(f"sam.{key} = {stored.get(key, 'not recorded')!r} (config: {current[key]!r})" for key in changed)
            + ". Rerun the 'oversegmentation' step, or set model.oversegmentation.sam back."
        )


def check_keyframe_intervals(config, steps):
    """Raise, before any step runs, if a step would ask for keyframes that are not oversegmented.

    The oversegmentation step writes a segment map for every `keyframe_interval`-th processed frame.
    3d_tracks (with `query_mode: per_segment`) and part_segmentation read the maps of their own
    keyframes, so their intervals have to be multiples of it.
    """
    model = config["model"]
    overseg_interval = (model.get("oversegmentation") or {}).get("keyframe_interval", 5)
    readers = {}
    if "3d_tracks" in steps and model["3d_tracks"].get("query_mode", "bbox_grid") == "per_segment":
        readers["model.3d_tracks.keyframe_interval"] = model["3d_tracks"]["keyframe_interval"]
    if "part_segmentation" in steps:
        readers["model.part_segmentation.keyframe_interval"] = \
            model["part_segmentation"]["keyframe_interval"]

    if (readers or "oversegmentation" in steps) and overseg_interval < 1:
        raise ValueError(f"model.oversegmentation.keyframe_interval must be >= 1, got {overseg_interval}.")
    mismatched = {key: value for key, value in readers.items() if value % overseg_interval != 0}
    if mismatched:
        raise ValueError(
            f"Keyframe intervals do not fit together. Not a multiple of "
            f"model.oversegmentation.keyframe_interval = {overseg_interval}: "
            + ", ".join(f"{key} = {value}" for key, value in mismatched.items())
            + ". These steps read the segments of their own keyframes, which the oversegmentation step "
            "would not all process. Normally the three intervals are equal."
        )
