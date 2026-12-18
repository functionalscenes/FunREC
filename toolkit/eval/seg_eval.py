"""Segmentation metric: IoU of the part masks."""
import os
import re
from glob import glob
from pathlib import Path
from typing import NamedTuple

import imageio.v3 as iio
import numpy as np

from ..dataset import frame_key_to_id
from .eval_utils.frames import require_every_gt_frame

# The GT mask encodes one interaction per label value, so a label must fit in a uint8 png
# and 0 is reserved for background.
MAX_INTERACTION_ID = 252

# Written by the pipeline's part_segmentation step: "masks" (N, H, W) and "frame_ids" (N,).
PART_MASKS_NPZ = "part_masks.npz"

_LEADING_DIGITS = re.compile(r"^(\d+)")


class PartMaskScore(NamedTuple):
    mean_iou: float | None  # mean IoU over the GT frames; None if nothing could be scored
    has_gt_mask: bool       # False if no GT frame contains the interaction's label


def load_mask(masks_dir: str | Path) -> np.ndarray:
    path = masks_dir
    arr = iio.imread(path)  # uint8, HxW
    if arr.dtype != np.uint8:
        arr = arr.astype(np.uint8, copy=False)
    return arr


def mask_interaction_id(mask: np.ndarray, interaction_id: int) -> np.ndarray:
    if not (1 <= interaction_id <= MAX_INTERACTION_ID):
        raise ValueError(f"interaction_id must be in [1, {MAX_INTERACTION_ID}]")
    return mask == interaction_id


def _frame_id(path) -> int:
    """Frame ID from a mask filename: the leading digits of the basename.

    Handles '00095.png' and '00095_part_mask.png'. The width does not matter: '95.png' is
    the same frame as '00095.png'.
    """
    name = os.path.basename(path)
    match = _LEADING_DIGITS.match(name)
    if match is None:
        raise ValueError(f"Mask filename {name!r} does not start with a frame ID.")
    return frame_key_to_id(match.group(1))


def compute_iou(gt_mask, pred_mask):
    """
    Binary intersection-over-union of the two masks.

    Both masks are thresholded first. Returns None when both are empty, where the IoU is
    undefined.
    """
    gt_bin = np.asarray(gt_mask).astype(bool)
    pred_bin = np.asarray(pred_mask).astype(bool)

    intersection = np.count_nonzero(gt_bin & pred_bin)
    union = np.count_nonzero(gt_bin | pred_bin)

    if union == 0:
        return None
    return intersection / union


def _load_predicted_masks(pred_dir, frame_start, frame_end):
    """Predicted masks of the frames in [frame_start, frame_end]: {frame_id: loader}.

    One PNG per frame, named by its frame ID, takes precedence. Without any PNG the masks
    are read from part_masks.npz, the file the pipeline writes.
    """
    pngs = {
        _frame_id(f): f
        for f in sorted(glob(os.path.join(pred_dir, "*.png")))
        if frame_start <= _frame_id(f) <= frame_end
    }
    if pngs:
        return {frame_id: (lambda path=path: load_mask(path) > 0) for frame_id, path in pngs.items()}

    npz_path = os.path.join(pred_dir, PART_MASKS_NPZ)
    if not os.path.isfile(npz_path):
        return {}
    with np.load(npz_path) as data:
        masks, frame_ids = data["masks"], data["frame_ids"]
    if len(masks) != len(frame_ids):
        raise ValueError(
            f"{npz_path}: {len(masks)} masks but {len(frame_ids)} frame IDs."
        )
    return {
        int(frame_id): (lambda mask=mask: np.asarray(mask) > 0)
        for frame_id, mask in zip(frame_ids, masks)
        if frame_start <= int(frame_id) <= frame_end
    }


def evaluate_part_masks(gt_dir, pred_dir, interaction_id, frame_start, frame_end, frame_every=1) -> PartMaskScore:
    """
    Mean per-frame IoU of the predicted part mask against the GT mask for one interaction.

    This is the average of the per-frame IoUs, not a dataset-level IoU over pooled counts;
    every scored frame therefore weighs the same regardless of how large the part is in it.

    An interaction whose label appears in none of its GT frames has no ground truth to be
    scored against: its mean IoU is None and has_gt_mask is False, whatever was predicted.
    """
    if frame_every < 1:
        raise ValueError(f"frame_every must be >= 1, got {frame_every}.")

    gt_by_frame = {
        _frame_id(f): f
        for f in sorted(glob(os.path.join(gt_dir, "*.png")))
        if frame_start <= _frame_id(f) <= frame_end
        and (_frame_id(f) - frame_start) % frame_every == 0
    }
    # Every predicted frame is indexed; the intersection below decides which are scored.
    pred_by_frame = _load_predicted_masks(pred_dir, frame_start, frame_end)

    # Masks are compared frame to frame: a GT frame is scored against the prediction for
    # that same frame, and every GT frame must have one.
    if not gt_by_frame:
        raise ValueError(
            f"No GT masks in {gt_dir} for [{frame_start}, {frame_end}] (every {frame_every})."
        )
    require_every_gt_frame(
        gt_by_frame, pred_by_frame, "Segmentation", frame_start, frame_end, frame_every
    )
    common_keys = sorted(gt_by_frame)

    ious = []
    skipped = 0
    has_gt_mask = False

    for frame_id in common_keys:
        gt = mask_interaction_id(load_mask(gt_by_frame[frame_id]), interaction_id)
        pred = pred_by_frame[frame_id]()
        has_gt_mask = has_gt_mask or bool(gt.any())

        if gt.shape != pred.shape:
            raise ValueError(
                f"Frame {frame_id:05d}: GT mask is {gt.shape} but the prediction is "
                f"{pred.shape}."
            )

        iou = compute_iou(gt, pred)
        if iou is None:
            skipped += 1
        else:
            ious.append(iou)

    if not has_gt_mask:
        print(
            f"[Warning] Segmentation: label {interaction_id} appears in none of the "
            f"{len(gt_by_frame)} GT masks of [{frame_start}, {frame_end}]; there is no "
            f"ground-truth mask to score against."
        )
        return PartMaskScore(None, False)

    if not ious:
        print("[Warning] No valid IoU measurements (GT and prediction empty on every frame).")
        return PartMaskScore(None, True)

    mean_iou = float(np.mean(ious))

    print("\nSegmentation (moving part):")
    print(f"  Valid frames: {len(ious)}")
    print(f"  Skipped (GT and prediction both empty): {skipped}")
    print(f"  Mean IoU: {mean_iou:.4f}")
    print(f"  frames scored: {len(common_keys)}")

    return PartMaskScore(mean_iou, True)


def evaluate_mean_iou(gt_dir, pred_dir, interaction_id, frame_start, frame_end, frame_every=1):
    """
    The mean IoU of evaluate_part_masks: a float, or None if no frame was scorable.
    """
    score = evaluate_part_masks(gt_dir, pred_dir, interaction_id, frame_start, frame_end, frame_every)
    return score.mean_iou
