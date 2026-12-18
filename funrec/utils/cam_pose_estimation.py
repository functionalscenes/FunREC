import json
from pathlib import Path

import numpy as np
import pysuperansac
import torch
import torch.nn.functional as F
from scipy.linalg import expm, logm
from scipy.spatial import cKDTree

from funrec.utils.common import get_valid_depth_mask
from funrec.utils.rigid_fit import run_superansac_rigid_body_transform

OBJECT_WEIGHT_SOURCES = ("fixed", "mask_confidence")
OBJECT_WEIGHT_MODES = ("drop", "scale", "before_sampling")
CELL_SELECTION = ("random", "confidence")
# Lowest weight given to RoMa's dense confidence. RoMa draws a fixed number of matches without
# replacement, so enough of them need a non-zero confidence.
MIN_DENSE_WEIGHT = 1e-3


def match_weight_settings(config):
    """`model.camera_pose.match_weights` with its defaults, checked.

    Returns a dict with
        use_hand_masks: leave out the matches that touch a hand mask in either frame.
        use_object_masks: weigh down the matches that touch an object mask in either frame.
        object_weight_source: where the weight of those matches comes from: "fixed" (`object_weight`)
            or "mask_confidence" (the product of the confidences of the object masks of the
            two frames; 1 for an end point off the mask).
        object_weight: the weight in [0, 1] of "fixed".
        object_weight_mode: what the weight does: "drop" (a match is kept with the
            probability of its weight, and its confidence is scaled), "scale" (its confidence is
            scaled, nothing is dropped) or "before_sampling" (RoMa's confidence is scaled before
            RoMa samples its matches). A match with weight 0 is always left out.
        cell_selection: the match a cell of `match_cell_size` keeps: "random", or "confidence"
            (the one with the highest scaled confidence).
        order_by_confidence: hand the matches to the rigid fit in order of falling scaled
            confidence.
    The defaults use neither the masks nor RoMa's confidence.
    """
    cfg = config["model"]["camera_pose"].get("match_weights") or {}
    settings = {
        "use_hand_masks": bool(cfg.get("use_hand_masks", False)),
        "use_object_masks": bool(cfg.get("use_object_masks", False)),
        "object_weight_source": cfg.get("object_weight_source", "fixed"),
        "object_weight": float(cfg.get("object_weight", 0.25)),
        "object_weight_mode": cfg.get("object_weight_mode", "drop"),
        "cell_selection": cfg.get("cell_selection", "random"),
        "order_by_confidence": bool(cfg.get("order_by_confidence", False)),
    }
    unknown = sorted(set(cfg) - set(settings))
    if unknown:
        raise ValueError(
            f"model.camera_pose.match_weights has unknown keys: {', '.join(unknown)}; "
            f"known keys: {', '.join(settings)}.")
    if not 0.0 <= settings["object_weight"] <= 1.0:
        raise ValueError(
            f"model.camera_pose.match_weights.object_weight is {settings['object_weight']}; it must lie in [0, 1].")
    for name, known in (("object_weight_source", OBJECT_WEIGHT_SOURCES), ("object_weight_mode", OBJECT_WEIGHT_MODES),
                        ("cell_selection", CELL_SELECTION)):
        if settings[name] not in known:
            raise ValueError(
                f"model.camera_pose.match_weights.{name} is '{settings[name]}'; "
                f"known values: {', '.join(known)}.")
    if (settings["use_object_masks"] and settings["object_weight_mode"] == "scale"
            and not settings["order_by_confidence"] and settings["cell_selection"] != "confidence"):
        raise ValueError(
            "model.camera_pose.match_weights.object_weight_mode 'scale' has no effect without "
            "order_by_confidence True or cell_selection 'confidence': nothing else reads the confidence.")
    return settings


def match_weight_combination(settings):
    """How the weights at the two end points of a match combine (see `match_mask_weights`)."""
    return "product" if settings["object_weight_source"] == "mask_confidence" else "min"


def mask_weight_map(shape, hand_mask, object_mask, hand_weight, object_weight):
    """(H, W) float32 weight of the matches at every pixel of a frame: `hand_weight` on the
    hand mask, `object_weight` on the object mask, the smaller one where both hold, 1 elsewhere.
    A mask may be None."""
    weights = np.ones(shape, dtype=np.float32)
    for mask, weight in ((object_mask, object_weight), (hand_mask, hand_weight)):
        if mask is not None and weight < 1.0:
            mask = mask.astype(bool)
            weights[mask] = np.minimum(weights[mask], weight)
    return weights


def match_mask_weights(kpts1, kpts2, source_weights, target_weights, combine="min"):
    """Weight of each match, from the weights at its two end points (nearest pixel).

    Args:
        kpts1, kpts2: (N, 2) pixel coordinates (x, y) in the source and the target frame.
        source_weights, target_weights: (H, W) weight maps, see `mask_weight_map`.
        combine: "min" (the smaller of the two) or "product".

    Returns:
        (N,) float64.
    """
    def at(weights, kpts):
        H, W = weights.shape
        x = np.clip(np.rint(kpts[:, 0]).astype(np.int64), 0, W - 1)
        y = np.clip(np.rint(kpts[:, 1]).astype(np.int64), 0, H - 1)
        return weights[y, x].astype(np.float64)

    at_source, at_target = at(source_weights, kpts1), at(target_weights, kpts2)
    return at_source * at_target if combine == "product" else np.minimum(at_source, at_target)


def dense_match_weights(weights_from, weights_to, warp, combine="min"):
    """Weight of every dense match of one direction of a RoMa warp.

    Args:
        weights_from: (H_img, W_img) tensor, weight map of the frame the warp starts from.
        weights_to: (H_img, W_img) tensor, weight map of the frame it points into.
        warp: (1, H, W, 2) normalised coordinates in the second frame of the match of every
            grid pixel of the first.
        combine: "min" (the smaller of the two weights) or "product".

    Returns:
        (1, H, W, 1): the weight at the grid pixel combined with the weight at its match, at
        least `MIN_DENSE_WEIGHT`.
    """
    H, W = warp.shape[1:3]
    at_grid = F.interpolate(weights_from[None, None], size=(H, W), mode="area")
    at_match = F.grid_sample(
        weights_to[None, None], warp.to(weights_to.dtype), mode="bilinear",
        padding_mode="border", align_corners=False)
    weights = at_grid * at_match if combine == "product" else torch.minimum(at_grid, at_match)
    return weights.clamp(min=MIN_DENSE_WEIGHT).permute(0, 2, 3, 1)


def get_roma_matches_batched(roma_model, data_loader, pairs, num_matches=5000, frame_weights=None,
                             combine_weights="min"):
    """Batch-process multiple image pairs through RoMa in a single forward pass.

    Args:
        roma_model: RoMaV2 model instance.
        data_loader: Dataset loader with get_color_filepath() and intrinsics.
        pairs: list of (s, t) frame ID tuples.
        num_matches: number of correspondences to sample per pair.
        frame_weights: {frame_id: (H, W) float32 weight map} or None. RoMa samples its matches
            in proportion to its confidence; with weight maps the confidence of every dense
            match is first multiplied by its weight (`dense_match_weights`), so that matches
            on down-weighted pixels are sampled less often (weight 0: only when the others run out).
        combine_weights: how the weights at the two ends of a match combine: "min" or "product".

    Returns:
        List of (kpts1, kpts2, confidence) tensor tuples, one per input pair; `confidence` is
        (N,), the (weighted) confidence each match was sampled with.
    """
    from romav2.romav2 import _map_confidence

    W, H = data_loader.intrinsics.width, data_loader.intrinsics.height
    has_hr = roma_model.H_hr is not None and roma_model.W_hr is not None

    # --- Image loading + resizing, once per frame ---
    unique_frames = {frame_id for pair in pairs for frame_id in pair}

    frame_lr = {}
    frame_hr = {}
    for fid in unique_frames:
        img = roma_model._load_image(data_loader.get_color_filepath(fid))
        frame_lr[fid] = F.interpolate(img, size=(roma_model.H_lr, roma_model.W_lr),
                                       mode="bicubic", align_corners=False, antialias=True)
        if has_hr:
            frame_hr[fid] = F.interpolate(img, size=(roma_model.H_hr, roma_model.W_hr),
                                           mode="bicubic", align_corners=False, antialias=True)

    imgs_A_lr = []
    imgs_B_lr = []
    imgs_A_hr = [] if has_hr else None
    imgs_B_hr = [] if has_hr else None

    for s, t in pairs:
        imgs_A_lr.append(frame_lr[s])
        imgs_B_lr.append(frame_lr[t])
        if has_hr:
            imgs_A_hr.append(frame_hr[s])
            imgs_B_hr.append(frame_hr[t])

    imgs_A_lr_batch = torch.cat(imgs_A_lr, dim=0)
    imgs_B_lr_batch = torch.cat(imgs_B_lr, dim=0)
    imgs_A_hr_batch = torch.cat(imgs_A_hr, dim=0) if has_hr else None
    imgs_B_hr_batch = torch.cat(imgs_B_hr, dim=0) if has_hr else None

    # --- Batched forward pass ---
    roma_model.eval()
    raw_preds = roma_model(imgs_A_lr_batch, imgs_B_lr_batch, imgs_A_hr_batch, imgs_B_hr_batch)

    # --- Post-process ---
    warp_AB = raw_preds["warp_AB"]
    confidence_AB = raw_preds["confidence_AB"]
    warp_BA = raw_preds["warp_BA"]
    confidence_BA = raw_preds["confidence_BA"]

    overlap_AB, precision_AB = _map_confidence(
        confidence=confidence_AB, threshold=roma_model.threshold
    )
    if roma_model.bidirectional:
        overlap_BA, precision_BA = _map_confidence(
            confidence=confidence_BA, threshold=roma_model.threshold
        )
    else:
        overlap_BA = None
        precision_BA = None

    # Sample per batch element (sample() only processes element [0])
    results = []
    for b in range(len(pairs)):
        preds_b = {
            "warp_AB": warp_AB[b:b+1],
            "overlap_AB": overlap_AB[b:b+1],
            "precision_AB": precision_AB[b:b+1],
            "warp_BA": warp_BA[b:b+1] if warp_BA is not None else None,
            "overlap_BA": overlap_BA[b:b+1] if overlap_BA is not None else None,
            "precision_BA": precision_BA[b:b+1] if precision_BA is not None else None,
        }
        if frame_weights is not None:
            s, t = pairs[b]
            overlap = preds_b["overlap_AB"]
            weights_s = torch.as_tensor(frame_weights[s], device=overlap.device, dtype=torch.float32)
            weights_t = torch.as_tensor(frame_weights[t], device=overlap.device, dtype=torch.float32)
            preds_b["overlap_AB"] = overlap * dense_match_weights(
                weights_s, weights_t, preds_b["warp_AB"], combine_weights).to(overlap.dtype)
            if preds_b["overlap_BA"] is not None:
                preds_b["overlap_BA"] = preds_b["overlap_BA"] * dense_match_weights(
                    weights_t, weights_s, preds_b["warp_BA"], combine_weights).to(overlap.dtype)
        matches, confidence, _, _ = roma_model.sample(preds_b, num_matches)
        kpts1, kpts2 = roma_model.to_pixel_coordinates(matches, H, W, H, W)
        results.append((kpts1, kpts2, confidence))

    return results


def filter_2d_correspondences(
    kpts1,                # array [N, 2] (x, y)
    kpts2,                # array [N, 2] (x, y)
    region_mask1=None,    # [H1, W1] or None
    region_mask2=None,    # [H2, W2] or None
    valid_depth_mask1=None, # [H1, W1] or None
    valid_depth_mask2=None, # [H2, W2] or None
    return_index=False      # also return the indices of the kept matches
):
    """
    Keep the matches that lie on valid pixels of both frames.

    Returns (kpts1_f, kpts2_f) after:
      - rounding the coordinates to the nearest pixel,
      - dropping matches whose source point is outside the image,
      - clipping target points to the image,
      - requiring the region and depth masks to be True in both frames.
    With `return_index`, also the (M,) indices of the kept matches in the input.
    """
    kpts1 = np.asarray(kpts1)
    kpts2 = np.asarray(kpts2)
    if kpts1.ndim != 2 or kpts1.shape[-1] != 2:
        raise ValueError("kpts1 must be [N, 2]")
    if kpts2.ndim != 2 or kpts2.shape[-1] != 2:
        raise ValueError("kpts2 must be [N, 2]")
    if kpts1.shape[0] != kpts2.shape[0]:
        raise ValueError("kpts1 and kpts2 must have the same length")

    # The image sizes come from the masks; at least one mask per image is needed
    def _shape(mask_a, mask_b):
        if mask_a is not None:
            return mask_a.shape
        if mask_b is not None:
            return mask_b.shape
        raise ValueError("Provide at least one mask (region or depth) per image to infer shape.")

    H1, W1 = _shape(region_mask1, valid_depth_mask1)
    H2, W2 = _shape(region_mask2, valid_depth_mask2)

    def _as_bool(x, shape):
        return np.ones(shape, dtype=bool) if x is None else x.astype(bool, copy=False)

    region_mask1      = _as_bool(region_mask1,      (H1, W1))
    valid_depth_mask1 = _as_bool(valid_depth_mask1, (H1, W1))
    region_mask2      = _as_bool(region_mask2,      (H2, W2))
    valid_depth_mask2 = _as_bool(valid_depth_mask2, (H2, W2))

    # Nearest pixel
    x1 = np.rint(kpts1[:, 0].astype(np.float32)).astype(np.int64)
    y1 = np.rint(kpts1[:, 1].astype(np.float32)).astype(np.int64)
    x2 = np.rint(kpts2[:, 0].astype(np.float32)).astype(np.int64)
    y2 = np.rint(kpts2[:, 1].astype(np.float32)).astype(np.int64)

    # Source points inside the image
    inb1 = (x1 >= 0) & (x1 < W1) & (y1 >= 0) & (y1 < H1)
    empty = (np.zeros((0, 2), dtype=np.int32), np.zeros((0, 2), dtype=np.int32))
    if return_index:
        empty = (*empty, np.zeros(0, dtype=np.int64))
    if not np.any(inb1):
        return empty

    x1, y1, x2, y2 = x1[inb1], y1[inb1], x2[inb1], y2[inb1]

    # Clip target points to the image
    np.clip(x2, 0, W2 - 1, out=x2)
    np.clip(y2, 0, H2 - 1, out=y2)

    # Apply region & depth validity on both frames
    ok1 = region_mask1[y1, x1] & valid_depth_mask1[y1, x1]
    ok2 = region_mask2[y2, x2] & valid_depth_mask2[y2, x2]
    ok  = ok1 & ok2
    if not np.any(ok):
        return empty

    k1_f = np.stack((x1[ok], y1[ok]), axis=1).astype(np.int32)
    k2_f = np.stack((x2[ok], y2[ok]), axis=1).astype(np.int32)
    if return_index:
        return k1_f, k2_f, np.flatnonzero(inb1)[ok]
    return k1_f, k2_f


def uniform_correspondence_sampling(
    kpts1,
    kpts2,
    image_shape,
    cell_size=(20, 20),
    strategy="random",      # "first" (deterministic), "random" (uniform within each cell) or "confidence"
    rng=None,              # np.random.Generator or np.random module; used only for "random"
    scores=None            # (N,) score of each match; used only for "confidence"
):
    """
    Uniform grid-based sampling of correspondences using fixed cell size.

    Args:
        kpts1 (ndarray): (N, 2) source keypoints (x, y).
        kpts2 (ndarray): (N, 2) target keypoints (x, y).
        image_shape (tuple): (H, W) of the image.
        cell_size (tuple): (cell_H, cell_W) in pixels.
        strategy (str): "first" (keep first seen per cell), "random" (pick 1 uniformly at random per cell)
            or "confidence" (keep the match with the highest score per cell; the first one among equals).
        rng: np.random.Generator or np.random module for randomness (only used for "random").
        scores (ndarray): (N,) scores of the matches (only used for "confidence").

    Returns:
        kpts1_sel (ndarray): (M, 2) sampled source keypoints.
        kpts2_sel (ndarray): (M, 2) sampled target keypoints.
        mask (ndarray): (N,) boolean mask of selected correspondences.
    """
    H, W = image_shape
    cell_H, cell_W = cell_size

    if kpts1.size == 0:
        return kpts1, kpts2, np.zeros(0, dtype=bool)

    # number of cells along x/y
    nx = int(np.ceil(W / cell_W))
    ny = int(np.ceil(H / cell_H))

    # compute cell ids for each keypoint
    xs = kpts1[:, 0]
    ys = kpts1[:, 1]
    cx = np.clip((xs // cell_W).astype(np.int64), 0, nx - 1)
    cy = np.clip((ys // cell_H).astype(np.int64), 0, ny - 1)
    cell_id = cy * nx + cx  # unique id per cell

    if strategy == "first":
        # keep first index per cell in original order
        _, first_idx = np.unique(cell_id, return_index=True)
        keep_idx = np.sort(first_idx)  # input order
    elif strategy == "random":
        rng = rng or np.random
        r = rng.random(kpts1.shape[0])
        order = np.lexsort((r, cell_id))           # sort by cell, then random key
        cid_sorted = cell_id[order]
        _, first_idx = np.unique(cid_sorted, return_index=True)
        keep_idx = order[first_idx]
    elif strategy == "confidence":
        if scores is None:
            raise ValueError("Strategy 'confidence' needs the scores of the matches.")
        order = np.lexsort((-np.asarray(scores, dtype=np.float64), cell_id))  # by cell, then falling score
        _, first_idx = np.unique(cell_id[order], return_index=True)
        keep_idx = order[first_idx]
    else:
        raise ValueError(f"Unknown strategy '{strategy}'. Use 'first', 'random' or 'confidence'.")

    mask = np.zeros(kpts1.shape[0], dtype=bool)
    mask[keep_idx] = True

    return kpts1[mask], kpts2[mask], mask

def run_superansac_essential_matrix(matches, K, image_size, inlier_thr=3.0):
    """
    Robust essential-matrix fit between two frames of the same camera.

    Args:
        matches: (N, 4) matched pixels, [source xy, target xy].
        K: (3, 3) intrinsics.
        image_size: (H, W).
        inlier_thr: inlier threshold in pixels.

    Returns:
        E: (3, 3) essential matrix.
        mask: (N, 1) uint8, 1 for the inliers.
    """
    H, W = image_size

    settings = pysuperansac.RANSACSettings()
    settings.inlier_threshold = inlier_thr
    settings.min_iterations = 1000
    settings.max_iterations = 5000
    settings.confidence = 0.999
    settings.sampler = pysuperansac.SamplerType.PROSAC
    settings.scoring = pysuperansac.ScoringType.MAGSAC
    settings.local_optimization = pysuperansac.LocalOptimizationType.NestedRANSAC
    settings.final_optimization = pysuperansac.LocalOptimizationType.LSQ

    E, inliers, _, _ = pysuperansac.estimateEssentialMatrix(
        np.ascontiguousarray(matches),
        K,
        K,
        [W, H, W, H],
        [],
        config=settings)

    mask = np.zeros((matches.shape[0], 1), dtype=np.uint8)
    mask[inliers] = 1

    return E, mask


def filter_matches_with_masks(kpts1, kpts2, mask1, mask2):
    """
    Which matches lie on True pixels of the masks of both images.

    Args:
        kpts1, kpts2 (np.ndarray): (N, 2) matched pixels (x, y) in image 1 and image 2.
        mask1, mask2 (np.ndarray): (H, W) boolean masks of image 1 and image 2.

    Returns:
        valid (np.ndarray): (N,) bool. A match with an end point outside its image is not valid.
    """
    kpts1_int = np.round(kpts1).astype(int)
    kpts2_int = np.round(kpts2).astype(int)

    H1, W1 = mask1.shape
    H2, W2 = mask2.shape

    in_bounds1 = (0 <= kpts1_int[:, 0]) & (kpts1_int[:, 0] < W1) & \
                 (0 <= kpts1_int[:, 1]) & (kpts1_int[:, 1] < H1)
    in_bounds2 = (0 <= kpts2_int[:, 0]) & (kpts2_int[:, 0] < W2) & \
                 (0 <= kpts2_int[:, 1]) & (kpts2_int[:, 1] < H2)
    in_bounds = in_bounds1 & in_bounds2

    valid = np.zeros(len(kpts1), dtype=bool)

    idx = np.where(in_bounds)[0]
    valid[idx] = mask1[kpts1_int[idx, 1], kpts1_int[idx, 0]] & \
                 mask2[kpts2_int[idx, 1], kpts2_int[idx, 0]]

    return valid


def lift_pairs_to_3d(kpts1, kpts2, depth_s, depth_t, K1, K2=None, max_depth=np.inf):
    """
    Lift matched 2D keypoints from two RGB-D frames to aligned 3D-3D correspondences.

    Args:
        kpts1: (N, 2) pixel coords (x, y) in source image
        kpts2: (N, 2) pixel coords (x, y) in target image
        depth_s: (Hs, Ws) depth map (meters) for source
        depth_t: (Ht, Wt) depth map (meters) for target
        K1: (3, 3) intrinsics for source
        K2: (3, 3) intrinsics for target (if None, uses K1)
        max_depth: float, maximum valid depth (metres)

    Returns:
        pts_xyz_s: (M, 3) 3D points from source
        pts_xyz_t: (M, 3) 3D points from target
        pair_valid: (N,) bool mask of valid pairs
        idx: (M,) indices of valid pairs
    """
    if K2 is None:
        K2 = K1

    fx1, fy1 = K1[0, 0], K1[1, 1]
    cx1, cy1 = K1[0, 2], K1[1, 2]
    fx2, fy2 = K2[0, 0], K2[1, 1]
    cx2, cy2 = K2[0, 2], K2[1, 2]

    Hs, Ws = depth_s.shape
    Ht, Wt = depth_t.shape

    # nearest-neighbor sampling of depths
    u1 = np.clip(np.rint(kpts1[:, 0]).astype(np.int64), 0, Ws - 1)
    v1 = np.clip(np.rint(kpts1[:, 1]).astype(np.int64), 0, Hs - 1)
    z1 = depth_s[v1, u1].astype(np.float64)

    u2 = np.clip(np.rint(kpts2[:, 0]).astype(np.int64), 0, Wt - 1)
    v2 = np.clip(np.rint(kpts2[:, 1]).astype(np.int64), 0, Ht - 1)
    z2 = depth_t[v2, u2].astype(np.float64)

    # pairwise validity
    valid1 = np.isfinite(z1) & (z1 > 0) & (z1 <= max_depth)
    valid2 = np.isfinite(z2) & (z2 > 0) & (z2 <= max_depth)
    pair_valid = valid1 & valid2

    if not np.any(pair_valid):
        return (np.empty((0, 3), dtype=np.float64),
                np.empty((0, 3), dtype=np.float64),
                pair_valid,
                np.empty((0,), dtype=np.int64))

    idx = np.nonzero(pair_valid)[0]

    # compute 3D coordinates directly
    Xs = (u1[idx] - cx1) * z1[idx] / fx1
    Ys = (v1[idx] - cy1) * z1[idx] / fy1
    Zs = z1[idx]
    pts_xyz_s = np.stack((Xs, Ys, Zs), axis=1)

    Xt = (u2[idx] - cx2) * z2[idx] / fx2
    Yt = (v2[idx] - cy2) * z2[idx] / fy2
    Zt = z2[idx]
    pts_xyz_t = np.stack((Xt, Yt, Zt), axis=1)

    return pts_xyz_s, pts_xyz_t, pair_valid, idx


def information_matrix(source_points, target_points, transformation, max_distance):
    """
    Information matrix of a rigid fit, as Open3D's get_information_matrix_from_point_clouds
    defines it: every source point is moved by `transformation` and paired with its nearest
    target point within `max_distance`; the paired target points p contribute G^T G with
    G = [-[p]x | I]. The last diagonal entry is the number of pairs.

    The contributions are summed in a fixed order, so equal inputs give equal results.

    Args:
        source_points: (N, 3)
        target_points: (M, 3)
        transformation: (4, 4) source -> target
        max_distance: float

    Returns:
        (6, 6) information matrix, rotation first, then translation.
    """
    moved = source_points @ transformation[:3, :3].T + transformation[:3, 3]
    dist, idx = cKDTree(target_points).query(moved, k=1, distance_upper_bound=max_distance)
    p = target_points[idx[np.isfinite(dist)]]

    sx, sy, sz = p.sum(axis=0)
    cross = np.array([[0.0, -sz, sy], [sz, 0.0, -sx], [-sy, sx, 0.0]])
    info = np.zeros((6, 6))
    info[:3, :3] = (p ** 2).sum() * np.eye(3) - np.einsum("ni,nj->ij", p, p)
    info[:3, 3:] = cross
    info[3:, :3] = cross.T
    info[3:, 3:] = len(p) * np.eye(3)
    return info


def pose_estimation(depth_s, depth_t,
                    kpts1, kpts2,
                    intrinsic_matrix,
                    config,
                    source_moving_mask=None,
                    target_moving_mask=None,
                    filter_matches_with_moving_masks=False,
                    filter_matches_with_depth=False,
                    use_essential_matrix_fitting=False,
                    compute_info_matrix=True,
                    rng=None,
                    confidence=None,
                    source_weights=None,
                    target_weights=None):
    """
    Rigid fit of the camera motion between two frames from their pixel matches and depth maps.

    The matches are filtered (depth, moving masks), reduced to one per cell of
    `model.camera_pose.match_cell_size`, lifted to 3D and fitted with SupeRansac.
    `model.camera_pose.match_weights` (see `match_weight_settings`) decides how the confidence
    of the matches and the weight maps enter: which matches are thinned out, which match a
    cell keeps, and the order in which the fit receives them. SupeRansac's PROSAC sampler draws
    its minimal samples from the front of that order first, while every match counts when a
    candidate motion is scored.

    Args:
        depth_s, depth_t: (H, W) depth maps of the source and the target frame, metres.
        kpts1, kpts2: (N, 2) matched pixels (x, y).
        intrinsic_matrix: (3, 3) camera matrix.
        config: pipeline config.
        source_moving_mask, target_moving_mask: (H, W) bool, pixels whose matches are left out
            with `filter_matches_with_moving_masks`.
        filter_matches_with_depth: drop matches without valid depth; not needed for matches that
            went through `filter_2d_correspondences`.
        use_essential_matrix_fitting: keep only the inliers of an essential-matrix fit.
        compute_info_matrix: compute the information matrix; the identity otherwise.
        rng: np.random.Generator that subsamples the matches; the global numpy state if None.
        confidence: (N,) confidence of the matches; 1 for every match if None.
        source_weights, target_weights: (H, W) weight maps of the two frames (`mask_weight_map`);
            every match weighs 1 if None.

    Returns:
        success, (4, 4) transformation source -> target, (6, 6) information matrix.
    """

    H, W = depth_s.shape

    if filter_matches_with_depth:
        valid_mask_depth_s = get_valid_depth_mask(depth_s, max_depth=config["video_sequence"]["max_depth"])
        valid_mask_depth_t = get_valid_depth_mask(depth_t, max_depth=config["video_sequence"]["max_depth"])
        valid_match_mask = filter_matches_with_masks(kpts1, kpts2, valid_mask_depth_s, valid_mask_depth_t)
        kpts1 = kpts1[valid_match_mask]
        kpts2 = kpts2[valid_match_mask]
        if confidence is not None:
            confidence = confidence[valid_match_mask]

    if filter_matches_with_moving_masks:
        def _static_pixels(moving_mask):
            return np.ones((H, W), dtype=bool) if moving_mask is None else ~moving_mask.astype(bool, copy=False)

        valid_match_mask = filter_matches_with_masks(
            kpts1, kpts2, _static_pixels(source_moving_mask), _static_pixels(target_moving_mask))
        kpts1 = kpts1[valid_match_mask]
        kpts2 = kpts2[valid_match_mask]
        if confidence is not None:
            confidence = confidence[valid_match_mask]

    # Score of each match: its confidence times the weight of the masks it touches. With
    # "before_sampling" the confidence already carries the weight. Matches with weight 0 are left out.
    weights_cfg = match_weight_settings(config)
    scores = np.ones(len(kpts1)) if confidence is None else np.asarray(confidence, dtype=np.float64)
    if source_weights is not None and target_weights is not None:
        mask_weights = match_mask_weights(kpts1, kpts2, source_weights, target_weights,
                                          combine=match_weight_combination(weights_cfg))
        if weights_cfg["object_weight_mode"] == "drop":
            kept = (rng or np.random).random(len(mask_weights)) < mask_weights
        else:
            kept = mask_weights > 0
        kpts1, kpts2, scores, mask_weights = kpts1[kept], kpts2[kept], scores[kept], mask_weights[kept]
        if weights_cfg["object_weight_mode"] != "before_sampling":
            scores = scores * mask_weights

    # One match per image cell
    if weights_cfg["cell_selection"] == "confidence":
        kpts1, kpts2, selected = uniform_correspondence_sampling(
            kpts1, kpts2,
            (H, W),
            cell_size=tuple(config["model"]["camera_pose"]["match_cell_size"]),
            strategy="confidence",
            scores=scores,
        )
    else:
        kpts1, kpts2, selected = uniform_correspondence_sampling(
            kpts1, kpts2,
            (H, W),
            cell_size=tuple(config["model"]["camera_pose"]["match_cell_size"]),
            rng=rng,
        )
    if weights_cfg["order_by_confidence"]:
        order = np.argsort(-scores[selected], kind="stable")
        kpts1, kpts2 = kpts1[order], kpts2[order]

    assert len(kpts1) == len(kpts2)
    if len(kpts1) < 6:
        return False, np.eye(4), None

    K = intrinsic_matrix
    if use_essential_matrix_fitting:
        matches = np.hstack((kpts1, kpts2))
        _, mask = run_superansac_essential_matrix(matches, K, (H, W))
        mask = mask.astype(bool).flatten()
        if np.sum(mask) == 0:
            return False, np.eye(4), None

        kpts1 = kpts1[mask]
        kpts2 = kpts2[mask]

    # 3D-3D correspondences
    kpts1_xyz, kpts2_xyz, _, _ = lift_pairs_to_3d(
        kpts1, kpts2, depth_s, depth_t, K1=K, max_depth=config["video_sequence"]["max_depth"])
    assert len(kpts1_xyz) == len(kpts2_xyz)
    if len(kpts1_xyz) < 6:
        return False, np.eye(4), None

    # Rigid fit
    matches_3d = np.hstack((kpts1_xyz, kpts2_xyz))
    T, mask = run_superansac_rigid_body_transform(
        matches_3d, inlier_thr=config["model"]["camera_pose"]["max_correspondence_distance"])
    if not np.any(mask):
        return False, np.eye(4), np.eye(6)

    info = np.eye(6)
    if compute_info_matrix:
        info = information_matrix(
            kpts1_xyz,
            kpts2_xyz,
            T,
            config["model"]["camera_pose"]["max_correspondence_distance"],
        )

    return True, T, info


def bridge_failed_steps(frame_ids, step_transforms, fit_pair):
    """
    Fill in the frame-to-frame motions that have no rigid fit of their own.

    A run of consecutive failed steps between two frames a and b is bridged by one fit over a
    wider pair: (a, b) itself when it spans more than one step, else, in this order, the pairs
    that start one frame earlier, end one frame later, or both. The steps next to the run have
    fits, so the motion from a to b follows from the bridge, and it is split evenly over the
    steps of the run (constant velocity).

    Args:
        frame_ids: list of N frame ids.
        step_transforms: list of N-1 entries; entry k is the (4, 4) motion from frame k to
            frame k+1, or None where its fit failed.
        fit_pair: callable (source_frame_id, target_frame_id) -> (success, (4, 4), information).

    Returns:
        steps: the N-1 motions, without None.
        bridges: one dict per run with the frame ids `source` and `target` of the pair that was
            fitted, its `transformation` and `information`, and the indices `steps` it fills.

    Raises:
        RuntimeError: when none of the wider pairs of a run can be fitted.
    """
    steps = list(step_transforms)
    num_frames = len(frame_ids)
    bridges = []

    k = 0
    while k < len(steps):
        if steps[k] is not None:
            k += 1
            continue
        a = k
        while k < len(steps) and steps[k] is None:
            k += 1
        b = k  # the steps a .. b-1, between the frames a and b, have no fit

        candidates = [(a, b)] if b - a > 1 else []
        candidates += [(i, j) for i, j in ((a - 1, b), (a, b + 1), (a - 1, b + 1)) if i >= 0 and j < num_frames]
        for i, j in candidates:
            success, T_ij, info = fit_pair(frame_ids[i], frame_ids[j])
            if success:
                break
        else:
            raise RuntimeError(
                f"Camera pose estimation failed: no rigid fit between frames {frame_ids[a]} and "
                f"{frame_ids[b]}, and none over the neighbouring frames "
                f"({', '.join(f'{frame_ids[i]}-{frame_ids[j]}' for i, j in candidates) or 'none available'}). "
                "The frames have too few matches with valid depth."
            )

        T_ab = T_ij
        if i < a:
            T_ab = T_ab @ np.linalg.inv(steps[i])
        if j > b:
            T_ab = np.linalg.inv(steps[b]) @ T_ab
        step = T_ab if b - a == 1 else np.real(expm(logm(T_ab) / (b - a)))
        for n in range(a, b):
            steps[n] = step
        bridges.append({
            "source": frame_ids[i],
            "target": frame_ids[j],
            "transformation": T_ij,
            "information": info,
            "steps": list(range(a, b)),
        })

    return steps, bridges


def pose_graph_residual(pose_graph):
    """
    Residual of an Open3D pose graph at its current node poses: the sum over all edges of
    e^T Lambda e, with e the misalignment between the edge's transformation and the two node
    poses and Lambda the edge's information matrix. Before the optimization, with the node
    poses chained from the frame-to-frame edges, this is the value global_optimization starts
    from ("[Initial] residual" in its log). The frame-to-frame edges then contribute nothing,
    so it measures how much the loop closures contradict the chain.
    """
    residual = 0.0
    for edge in pose_graph.edges:
        source_pose = pose_graph.nodes[edge.source_node_id].pose
        target_pose = pose_graph.nodes[edge.target_node_id].pose
        M = np.linalg.inv(edge.transformation) @ np.linalg.inv(target_pose) @ source_pose
        e = np.array([
            (M[2, 1] - M[1, 2]) / 2.0,
            (M[0, 2] - M[2, 0]) / 2.0,
            (M[1, 0] - M[0, 1]) / 2.0,
            M[0, 3], M[1, 3], M[2, 3],
        ])
        residual += float(e @ edge.information @ e)
    return residual


def camera_pose_diagnostics(
    num_nodes,                  # frames
    num_edges,                  # edges of the pose graph before the optimization
    num_loop_closures_kept,     # loop closures the optimization did not prune
    initial_residual,           # pose_graph_residual before the optimization
    bridged_pairs,              # list of (frame_id, frame_id): consecutive frames without a fit of their own
    max_residual_per_node=5.0,
):
    """
    Checks of estimated camera poses that need no reference.

    The result is flagged as suspect when the initial residual of the pose graph, divided by
    the number of frames, exceeds `max_residual_per_node`.

    Returns a dict with JSON-serialisable values:
        num_nodes, num_edges, num_loop_closures, num_loop_closures_kept, bridged_pairs,
        initial_residual_per_node, suspect, reasons
    """
    residual_per_node = float(initial_residual) / max(int(num_nodes), 1)

    reasons = []
    if residual_per_node > max_residual_per_node:
        reasons.append(
            "the loop closures contradict the frame-to-frame fits "
            f"(initial pose-graph residual per node {residual_per_node:.1f} > {max_residual_per_node:g})"
        )

    return {
        "num_nodes": int(num_nodes),
        "num_edges": int(num_edges),
        "num_loop_closures": int(num_edges) - (int(num_nodes) - 1),
        "num_loop_closures_kept": int(num_loop_closures_kept),
        "bridged_pairs": [[int(s), int(t)] for s, t in bridged_pairs],
        "initial_residual_per_node": residual_per_node,
        "suspect": len(reasons) > 0,
        "reasons": reasons,
    }


def save_camera_poses(config, frame_ids, optimized_poses):
    """
    Save camera poses (world->camera) to camera_poses.json, keyed by zero-padded frame ID.

    Args:
        config: dict
        frame_ids (list[int]): Frame IDs.
        optimized_poses (list[np.ndarray]): List of (4, 4) pose matrices.
    """
    pose_dict = {}
    for frame_id, pose in zip(frame_ids, optimized_poses):
        pose_dict[f"{frame_id:05d}"] = pose.tolist()

    path = Path(config["output"]["output_dir"]) / config["output"]["camera_poses"] / "camera_poses.json"
    with open(path, "w") as f:
        json.dump(pose_dict, f, indent=2)


def save_camera_pose_diagnostics(config, diagnostics):
    """Save the checks of the camera poses (`camera_pose_diagnostics`) next to camera_poses.json."""
    path = Path(config["output"]["output_dir"]) / config["output"]["camera_poses"] / "diagnostics.json"
    with open(path, "w") as f:
        json.dump(diagnostics, f, indent=2)
