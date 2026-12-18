from contextlib import contextmanager
from pathlib import Path

import cv2
import numpy as np
import torch

from funrec.utils.io import frame_key_to_id, load_camera_poses, load_hand_mask, num_to_framename


@contextmanager
def tracker_numerics(device="cuda"):
    """Run TAPIP3D with the same numerics in every process.

    TF32 matrix products and autocast are switched off inside the context, and TF32 is put back
    on exit. The step enters its own autocast context around the tracker.
    """
    matmul = torch.backends.cuda.matmul
    tf32_before = matmul.allow_tf32
    matmul.allow_tf32 = False
    try:
        with torch.autocast(torch.device(device).type, enabled=False):
            yield
    finally:
        matmul.allow_tf32 = tf32_before


def prepare_hand_mask(config, frame_id: int | str, inference_res, dilation_kernel_size=16):
    """Hand mask of a frame, dilated and resized to `inference_res` (H, W); uint8, 1 on the hand."""
    hand_mask = load_hand_mask(config, frame_id, use_cv2=True)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel_size, dilation_kernel_size))
    dilated_mask = cv2.dilate(hand_mask, kernel, iterations=1)
    resized_mask = cv2.resize(dilated_mask, (inference_res[1], inference_res[0]), interpolation=cv2.INTER_LINEAR)

    return (resized_mask > 127).astype(np.uint8)


def _grid_pick(pix, n, W):
    """Pick at most `n` evenly spread pixels of one segment, away from its border.

    `pix` holds the valid pixels of the segment as row-major flat indices into the (H, W)
    image. A square grid of spacing ``sqrt(valid_area / n)`` is laid over the segment, and the
    valid pixel farthest from the border of the valid area is kept in every occupied cell. If
    more than `n` cells are occupied, the result is evenly subsampled to `n`.
    """
    n = int(n)
    ys = pix // W
    xs = pix % W
    y0, x0 = int(ys.min()), int(xs.min())
    h = int(ys.max()) - y0 + 1
    w = int(xs.max()) - x0 + 1

    # Distance to the border of the valid area. The padding makes the image edge of the crop
    # a border too, like depth holes and hand pixels, which are not in `pix`.
    sub = np.zeros((h + 2, w + 2), dtype=np.uint8)
    sub[ys - y0 + 1, xs - x0 + 1] = 1
    dist = cv2.distanceTransform(sub, cv2.DIST_L2, 3)[ys - y0 + 1, xs - x0 + 1]

    spacing = max(1.0, np.sqrt(len(pix) / float(n)))
    by = ((ys - y0) / spacing).astype(np.int64)
    bx = ((xs - x0) / spacing).astype(np.int64)
    ncols = int(bx.max()) + 1
    bin_id = by * ncols + bx

    # Per cell the pixel with the largest distance; ties go to the smaller flat index
    order = np.lexsort((pix, -dist, bin_id))
    bin_sorted = bin_id[order]
    first = np.empty(len(order), dtype=bool)
    first[0] = True
    first[1:] = bin_sorted[1:] != bin_sorted[:-1]
    chosen = np.sort(pix[order[first]])

    if len(chosen) > n:
        idx = np.unique(np.linspace(0, len(chosen) - 1, n).round().astype(np.int64))
        chosen = chosen[idx]
    return chosen


def get_segment_queries(
    instance_map,
    timestep,
    depths,
    intrinsics,
    extrinsics,
    hand_mask,
    bboxes,
    spacing_px=8.0,
    min_points=3,
    max_points=50,
    max_total=512,
    min_segment_area=100,
    overlap_threshold=0.3,
):
    """Query points spread uniformly over the oversegmentation segments inside object boxes.

    The boxes are handled one by one. Over the valid pixels (depth > 0 and off the hand mask),
    a segment `s` gets queries in a box `b` if
        |s ∩ valid ∩ b| >= min_segment_area  and
        |s ∩ valid ∩ b| / |s ∩ valid| >= overlap_threshold.
    Their number is clip(round(area_in_box / spacing_px**2), min_points, max_points). If the
    keyframe gets more than `max_total` in total, the numbers above `min_points` are scaled down,
    and if `min_points` for every pair is already too many, the smallest pairs are left out.
    `_grid_pick` places the points inside each pair. Pixels picked twice where boxes overlap
    are kept once. The background (segment 0) gets no query.

    Args:
        instance_map: (H, W) int array at inference resolution; 0 = background.
        timestep: keyframe index t into depths/intrinsics/extrinsics.
        depths: (T, H, W) float tensor at inference resolution.
        intrinsics: (T, 3, 3) tensor.
        extrinsics: (T, 4, 4) world->cam tensor (relative to frame 0).
        hand_mask: (H, W) bool/uint8 dilated hand mask to exclude, or None.
        bboxes: list of enlarged (x0, y0, x1, y1) object boxes at inference resolution,
            x1 and y1 exclusive.
        spacing_px: target spacing between queries, in inference-resolution px.
        min_points: smallest number of queries per (segment, box) pair.
        max_points: largest number of queries per (segment, box) pair.
        max_total: largest number of queries of the keyframe.
        min_segment_area: smallest number of valid pixels of a pair.
        overlap_threshold: smallest share of a segment's valid pixels inside the box.

    Returns:
        queries: (N, 4) float32 tensor on depths.device, columns [t, xw, yw, zw]. N = 0 when
            no pair qualifies.
        segment_ids: (N,) int32 array, the oversegmentation id (> 0) of each query.
    """
    t = timestep
    H, W = instance_map.shape
    device = depths.device

    def _empty():
        return (
            torch.zeros((0, 4), dtype=torch.float32, device=device),
            np.zeros((0,), dtype=np.int32),
        )

    S = int(instance_map.max())
    if S == 0 or not bboxes:
        return _empty()

    depth_t = depths[t].detach().cpu().numpy()
    valid = depth_t > 0
    if hand_mask is not None:
        valid &= ~np.asarray(hand_mask).astype(bool)

    seg_flat = instance_map.ravel()
    valid_flat = valid.ravel()
    # |s ∩ valid| over the whole image
    cnt_valid = np.bincount(seg_flat[valid_flat], minlength=S + 1).astype(np.float64)

    # --- (segment, box) pairs with enough area and overlap ---
    seg_range = np.arange(S + 1)
    pair_seg, pair_bbox, pair_area = [], [], []
    for bi, (x0, y0, x1, y1) in enumerate(bboxes):
        crop_seg = instance_map[y0:y1, x0:x1].ravel()
        crop_valid = valid[y0:y1, x0:x1].ravel()
        if not crop_valid.any():
            continue
        cnt_in = np.bincount(crop_seg[crop_valid], minlength=S + 1).astype(np.float64)
        overlap = cnt_in / np.maximum(cnt_valid, 1.0)
        keep = (seg_range > 0) & (cnt_in >= min_segment_area) & (overlap >= overlap_threshold)
        ks = np.nonzero(keep)[0]
        if len(ks) == 0:
            continue
        pair_seg.append(ks)
        pair_bbox.append(np.full(len(ks), bi, dtype=np.int64))
        pair_area.append(cnt_in[ks])

    if not pair_seg:
        return _empty()

    pair_seg = np.concatenate(pair_seg).astype(np.int64)
    pair_bbox = np.concatenate(pair_bbox).astype(np.int64)
    pair_area = np.concatenate(pair_area).astype(np.float64)

    # --- queries per pair: area / spacing², clipped, then limited to max_total ---
    n = np.clip(np.round(pair_area / float(spacing_px) ** 2).astype(np.int64), min_points, max_points)
    k = len(pair_seg)
    if n.sum() > max_total:
        if k * min_points > max_total:
            # The largest pairs get min_points each, the others none.
            keep_count = max(1, max_total // min_points)
            order = np.sort(np.argsort(-pair_area, kind="stable")[:keep_count])
            pair_seg, pair_bbox, pair_area = pair_seg[order], pair_bbox[order], pair_area[order]
            n = np.full(len(order), min_points, dtype=np.int64)
        else:
            # Scale down what is above min_points.
            extra = (n - min_points).astype(np.float64)
            budget = max_total - k * min_points
            scaled = extra * (budget / extra.sum())
            n = min_points + np.floor(scaled).astype(np.int64)
            leftover = int(max_total - n.sum())
            if leftover > 0:
                frac = np.where(n < max_points, scaled - np.floor(scaled), -1.0)
                order = np.lexsort((pair_bbox, pair_seg, -frac))  # largest remainder first
                n[order[:leftover]] += 1

    # --- points inside each pair ---
    bbox_masks = []
    for (x0, y0, x1, y1) in bboxes:
        m = np.zeros((H, W), dtype=bool)
        m[y0:y1, x0:x1] = True
        bbox_masks.append(m)

    picks_flat, picks_seg = [], []
    for s, bi, ns in zip(pair_seg, pair_bbox, n):
        pix = np.flatnonzero((instance_map == s) & valid & bbox_masks[bi])
        if len(pix) == 0:
            continue
        chosen = _grid_pick(pix, min(int(ns), len(pix)), W)
        picks_flat.append(chosen)
        picks_seg.append(np.full(len(chosen), s, dtype=np.int32))

    if not picks_flat:
        return _empty()

    all_flat = np.concatenate(picks_flat)
    seg_ids = np.concatenate(picks_seg)
    # A pixel belongs to one segment, so duplicates from overlapping boxes have the same id.
    all_flat, uidx = np.unique(all_flat, return_index=True)
    segment_ids = seg_ids[uidx].astype(np.int32)

    y = all_flat // W
    x = all_flat % W

    # Unproject to world coordinates, as TAPIP3D does for its grid queries, in float64.
    xy = torch.from_numpy(np.stack([x, y], axis=-1).astype(np.float64)).to(device)
    d = depths[t][torch.from_numpy(y).to(device), torch.from_numpy(x).to(device)].double()

    inv_intrinsics = torch.linalg.inv(intrinsics[t].double())
    inv_extrinsics = torch.linalg.inv(extrinsics[t].double())

    xy_homo = torch.cat([xy, torch.ones_like(xy[:, :1])], dim=-1)
    xy_homo = (inv_intrinsics @ xy_homo.T).T
    local_coords = xy_homo * d[:, None]
    local_coords_homo = torch.cat([local_coords, torch.ones_like(local_coords[:, :1])], dim=-1)
    world_coords = (inv_extrinsics @ local_coords_homo.T).T[:, :3].float()

    queries = torch.cat([torch.full_like(world_coords[:, :1], fill_value=float(t)), world_coords], dim=-1)
    return queries, segment_ids


def project_3d_tracks(config, data_loader, frame_ids, coords_3d, pose_type="w2c"):
    """
    Project 3D tracks to image pixels for each frame.

    Args:
        config: config passed to load_camera_poses
        data_loader: provides .K (3x3) and the image size as .intrinsics.width / .height
        frame_ids (List[int]): frame indices corresponding to coords_3d[t]
        coords_3d (np.ndarray): shape (T, N, 3), world coordinates
        pose_type (str): 'c2w' if cam_poses give camera-to-world; 'w2c' if they give world-to-camera.

    Returns:
        pixels (np.ndarray): (T, N, 2) pixel coordinates (nan where invalid)
        depth  (np.ndarray): (T, N) depths in camera coordinates (nan where invalid)
        valid  (np.ndarray): (T, N) boolean mask: in front of the camera and, rounded to the
            nearest pixel, inside the image. A frame without a camera pose has no valid sample.
    """
    assert len(frame_ids) == coords_3d.shape[0], \
        "Error: Number of frames does not match the track lengths"

    K = np.asarray(data_loader.K, dtype=np.float64)  # (3,3), the same for every frame
    fx, fy = K[0, 0], K[1, 1]
    cx, cy = K[0, 2], K[1, 2]
    W, H = data_loader.intrinsics.width, data_loader.intrinsics.height

    cam_poses = load_camera_poses(config)  # dict: frame ID -> 4x4 pose
    T, N, _ = coords_3d.shape

    pixels = np.full((T, N, 2), np.nan, dtype=np.float32)
    depth  = np.full((T, N),     np.nan, dtype=np.float32)
    valid  = np.zeros((T, N),    dtype=bool)

    for t, frame_id in enumerate(frame_ids):
        key = frame_key_to_id(frame_id)
        if key not in cam_poses:
            continue

        P = np.asarray(cam_poses[key], dtype=np.float64)  # (4,4)
        if pose_type == "c2w":
            w2c = np.linalg.inv(P)
        elif pose_type == "w2c":
            w2c = P
        else:
            raise ValueError("pose_type must be 'c2w' or 'w2c'")

        R = w2c[:3, :3]  # world -> cam
        tvec = w2c[:3, 3]

        Xw = coords_3d[t] # (N,3) world
        Xc = Xw @ R.T + tvec  # (N,3) camera

        z = Xc[:, 2]
        depth[t] = z

        X, Y, Z = Xc[:,0], Xc[:,1], Xc[:,2]
        u = fx * (X / Z) + cx
        v = fy * (Y / Z) + cy
        uv = np.stack([u, v], axis=-1)  # (N,2)

        u = np.round(u).astype(np.int32)
        v = np.round(v).astype(np.int32)

        mask = (z > 1e-8) & (u >= 0) & (u < W) & (v >= 0) & (v < H)

        pixels[t, mask] = uv[mask].astype(np.float32)
        depth[t, ~mask] = np.nan
        valid[t] = mask

    return pixels, depth, valid


def _seg_color(sid):
    """Deterministic bright BGR color for a positive oversegmentation id.

    The color is a multiplicative hash of the id, so an id has the same color everywhere.
    """
    h = (int(sid) * 2654435761) & 0xFFFFFFFF
    b = 80 + (h & 0x7F)
    g = 80 + ((h >> 8) & 0x7F)
    r = 80 + ((h >> 16) & 0x7F)
    return (int(b), int(g), int(r))


def viz_projected_queries(
    config,
    data_loader,
    frame_ids,
    query_points,
    segment_ids,
    source_keyframes,
    point_radius=3,
    thickness=-1,
):
    """Save one overlay per source keyframe showing its 3D-tracking query points.

    The query points of each keyframe are projected onto its own frame with
    `project_3d_tracks`. Per-segment queries are colored by segment id (`_seg_color`), grid
    queries (segment_id == -1) are yellow.

    Args:
        query_points: (N, 4) world coords [t, xw, yw, zw] as stored in the tracks npz.
        segment_ids:  (N,) int32; -1 = grid query, > 0 = oversegmentation segment id.
        source_keyframes: (N,) int32; index into frame_ids the query was seeded at.

    Saves: <output_dir>/<tracks>/query_viz/<frame_name>.png
    """
    output_path = Path(config["output"]["output_dir"])
    query_viz_path = output_path / Path(config["output"]["tracks"]) / "query_viz"
    query_viz_path.mkdir(parents=True, exist_ok=True)

    query_points = np.asarray(query_points)
    segment_ids = np.asarray(segment_ids)
    source_keyframes = np.asarray(source_keyframes)

    BASE_COLOR = (0, 255, 255)  # BGR yellow, for grid queries

    for t in np.unique(source_keyframes):
        t = int(t)
        frame_id = frame_ids[t]
        frame_name = num_to_framename(frame_id)

        sel = np.where(source_keyframes == t)[0]
        if len(sel) == 0:
            continue

        # Project this keyframe's query world coords onto its own frame.
        q_world = query_points[sel, 1:4][None]  # (1, N_sel, 3)
        px, _, val = project_3d_tracks(config, data_loader, [frame_id], q_world)
        px = px[0]     # (N_sel, 2)
        val = val[0]   # (N_sel,)
        seg_sel = segment_ids[sel]

        rgb = data_loader.load_color(frame_name)  # H x W x 3 (RGB)
        img = (rgb * 255).astype(np.uint8) if rgb.dtype != np.uint8 else rgb.copy()
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

        n_drawn = 0
        for (u, v), sid, ok in zip(px, seg_sel, val):
            if not ok or not np.isfinite(u) or not np.isfinite(v):
                continue
            color = BASE_COLOR if int(sid) <= 0 else _seg_color(int(sid))
            cv2.circle(
                img_bgr,
                (int(round(float(u))), int(round(float(v)))),
                point_radius,
                color,
                thickness,
                lineType=cv2.LINE_AA,
            )
            n_drawn += 1

        cv2.imwrite(str(query_viz_path / f"{frame_name}.png"), img_bgr)
