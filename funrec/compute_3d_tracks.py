"""Step 6, 3d_tracks: track query points in 3D through the interaction with TAPIP3D.

Queries are placed on keyframes, every `model.3d_tracks.keyframe_interval` frames. Each
keyframe is tracked backward to the first frame and forward to the last one. With
`model.3d_tracks.pad_short_slices`, a stretch of at most half a tracker window is padded to a
full window (`frames_to_pad`). The result, `tracks/result.npz`, holds for all keyframes together:

    coords            (T, N, 3)  track positions in the frame of the first camera
    visib_scores      (T, N)     visibility score of the tracker in [0, 1], float16
    visibs            (T, N)     bool, the score is at least `VISIBILITY_THRESHOLD`
    query_points      (N, 4)     [keyframe index, x, y, z] each track starts from
    segment_ids       (N,)       oversegmentation segment of the query, -1 for grid queries;
                                 ids compare within one keyframe only
    source_keyframes  (N,)       index into the processed frames of the query's keyframe
    pixels_2d, depth_2d, valid   the tracks projected into every frame (`project_3d_tracks`)
    frame_ids         (T,)       dataset frame IDs of the processed frames
    intrinsics, extrinsics       cameras at the tracker's resolution, relative to the first frame
"""
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from tqdm import tqdm

from funrec.utils.common import cuda_cleanup, get_frame_ids
from funrec.utils.io import (
    frame_key_to_id,
    load_camera_poses,
    load_instance_masks,
    load_segment_map,
)
from funrec.utils.oversegmentation import resize_instance_map
from funrec.utils.tracking_3d import (
    get_segment_queries,
    prepare_hand_mask,
    project_3d_tracks,
    tracker_numerics,
    viz_projected_queries,
)

# `third_party/` sits beside `funrec/` at the repository root.
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT_DIR)

from third_party.tapip3d.utils.inference_utils import (
    load_model,
    _inference_with_grid,
    resize_depth_bilinear,
    get_grid_queries_with_mask_exclusion,
    get_grid_queries_in_bbox,
)
from third_party.tapip3d.datasets.data_ops import _filter_one_depth

DEVICE = "cuda"

# A track counts as visible in a frame from this score on.
VISIBILITY_THRESHOLD = 0.9


def get_enlarged_bbox_from_mask(mask, scale=1.5):
    """
    Compute the bounding box of a binary mask and enlarge it by `scale`.
    Returns (x0, y0, x1, y1) clamped to image bounds, or None if mask is empty.
    """
    ys, xs = np.where(mask)
    if len(ys) == 0:
        return None

    x0, x1 = xs.min(), xs.max()
    y0, y1 = ys.min(), ys.max()

    cx = (x0 + x1) / 2.0
    cy = (y0 + y1) / 2.0
    w = (x1 - x0) * scale
    h = (y1 - y0) * scale

    H, W = mask.shape
    x0 = max(0, int(cx - w / 2))
    y0 = max(0, int(cy - h / 2))
    x1 = min(W, int(cx + w / 2))
    y1 = min(H, int(cy + h / 2))

    return (x0, y0, x1, y1)


def object_boxes(config, frame_id, inference_res):
    """Enlarged boxes (x0, y0, x1, y1) of the object masks of a keyframe, at `inference_res` (H, W).

    One box per instance the object_segmentation step detected on the keyframe, or the box of
    its propagated mask if it detected none.
    """
    scale = config["model"]["3d_tracks"]["object_bbox_scale"]
    masks = load_instance_masks(config, frame_id, resize_to=inference_res)
    boxes = [get_enlarged_bbox_from_mask(mask, scale=scale) for mask in masks]
    return [box for box in boxes if box is not None]


def read_inputs(config, data_loader, frame_ids):
    """Color, depth, intrinsics and camera poses of the processed frames, as numpy arrays."""
    intrinsic = data_loader.K
    cam_poses = load_camera_poses(config)

    video, depths, intrinsics, extrinsics = [], [], [], []
    for frame_id in frame_ids:
        video.append(data_loader.load_color(frame_id))
        depths.append(data_loader.load_depth(frame_id))
        intrinsics.append(intrinsic)
        extrinsics.append(cam_poses[frame_key_to_id(frame_id)])

    return {
        "video": np.array(video),
        "depths": np.array(depths),
        "intrinsics": np.array(intrinsics),
        "extrinsics": np.array(extrinsics),
    }


def prepare_inputs(data, inference_res: Tuple[int, int], num_threads: int = 8, device: str = "cuda"):
    """Resize the inputs to the tracker's resolution and move them to `device`.

    Depth edges are filtered the way TAPIP3D does it, and the camera poses are made relative
    to the first frame.
    """
    video = data["video"]
    assert video.ndim == 4 and video.shape[-1] == 3 and video.dtype == np.uint8, \
        f"Invalid video shape or dtype: {video.shape}, {video.dtype}"
    depths = data["depths"]
    intrinsics = data["intrinsics"]
    extrinsics = data["extrinsics"]

    first_pose_inv = np.linalg.inv(extrinsics[0])
    extrinsics = np.stack([first_pose_inv @ E for E in extrinsics])

    _original_res = depths.shape[1:3]

    intrinsics[:, 0, :] *= (inference_res[1] - 1) / (_original_res[1] - 1)
    intrinsics[:, 1, :] *= (inference_res[0] - 1) / (_original_res[0] - 1)

    with ThreadPoolExecutor(num_threads) as executor:
        video_futures = [executor.submit(cv2.resize, rgb, (inference_res[1], inference_res[0]), interpolation=cv2.INTER_LINEAR) for rgb in video]
        depths_futures = [executor.submit(resize_depth_bilinear, depth, (inference_res[1], inference_res[0])) for depth in depths]

        video = np.stack([future.result() for future in video_futures])
        depths = np.stack([future.result() for future in depths_futures])

        depths_futures = [executor.submit(_filter_one_depth, depth, 0.08, 15, intrinsic) for depth, intrinsic in zip(depths, intrinsics)]
        depths = np.stack([future.result() for future in depths_futures])

    video = (torch.from_numpy(video).permute(0, 3, 1, 2).float() / 255.0).to(device)
    depths = torch.from_numpy(depths).float().to(device)
    intrinsics = torch.from_numpy(intrinsics).float().to(device)
    extrinsics = torch.from_numpy(extrinsics).float().to(device)

    return video, depths, intrinsics, extrinsics


def keyframe_queries(config, t, frame_id, depths, intrinsics, extrinsics, inference_res):
    """Query points of keyframe `t` and the oversegmentation segment each one was sampled from.

    With `query_mode: per_segment`, queries are spread over the oversegmentation segments
    inside the enlarged object boxes. If that selects nothing, or with `query_mode:
    bbox_grid`, a regular grid is used instead: clipped to the object boxes, or over the
    whole image when the keyframe has no object mask.

    Returns:
        query_point: (N, 4) tensor, columns [t, x, y, z] in the frame of the first camera.
        segment_ids: (N,) int32 array, -1 for grid queries.
    """
    tracking_cfg = config["model"]["3d_tracks"]
    query_grid_size = tracking_cfg["query_grid_size"]

    if tracking_cfg["exclude_hands"]:
        hand_mask_np = prepare_hand_mask(
            config,
            frame_id=frame_id,
            inference_res=inference_res,
            dilation_kernel_size=tracking_cfg["hand_mask_dilation_kernel_size"],
        )
    else:
        hand_mask_np = np.zeros(inference_res, dtype=bool)
    hand_mask = torch.from_numpy(hand_mask_np).bool().to(depths.device)

    bboxes = object_boxes(config, frame_id, inference_res)

    if tracking_cfg["query_mode"] == "per_segment":
        per_segment_cfg = tracking_cfg["per_segment"]
        instance_map_full, _, _ = load_segment_map(config, frame_id)
        instance_map = resize_instance_map(instance_map_full, inference_res)

        query_point, segment_ids = get_segment_queries(
            instance_map,
            timestep=t,
            depths=depths,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            hand_mask=hand_mask_np if tracking_cfg["exclude_hands"] else None,
            bboxes=bboxes,
            spacing_px=per_segment_cfg["query_spacing_px"],
            min_points=per_segment_cfg["min_points_per_segment"],
            max_points=per_segment_cfg["max_points_per_segment"],
            max_total=per_segment_cfg["max_queries_per_keyframe"],
            min_segment_area=per_segment_cfg["min_segment_area"],
            overlap_threshold=per_segment_cfg["bbox_overlap_threshold"],
        )
        if query_point.shape[0] > 0:
            seg_counts = np.bincount(segment_ids)[1:]
            seg_counts = seg_counts[seg_counts > 0]
            print(
                f"  t={t}: {query_point.shape[0]} queries over {len(bboxes)} bbox(es), "
                f"{len(seg_counts)} segments "
                f"(min/med/max per segment: {int(seg_counts.min())}/"
                f"{int(np.median(seg_counts))}/{int(seg_counts.max())})"
            )
            return query_point, segment_ids
        print(f"  t={t}: no segments selected, falling back to grid queries")

    if bboxes:
        query_parts = [
            get_grid_queries_in_bbox(
                query_grid_size,
                timestep=t,
                depths=depths,
                intrinsics=intrinsics,
                extrinsics=extrinsics,
                bbox=bbox,
                hand_mask_t=hand_mask,
            )
            for bbox in bboxes
        ]
        query_point = torch.cat(query_parts, dim=0)
        print(f"  t={t}: {len(bboxes)} instance bbox(es), {query_point.shape[0]} queries")
    else:
        query_point = get_grid_queries_with_mask_exclusion(
            query_grid_size,
            timestep=t,
            depths=depths,
            intrinsics=intrinsics,
            extrinsics=extrinsics,
            hand_mask_t=hand_mask,
        )
    return query_point, np.full(query_point.shape[0], -1, dtype=np.int32)


def frames_to_pad(num_frames, seq_len):
    """Number of frames to append to a slice of `num_frames` frames before tracking.

    TAPIP3D tracks in windows of `seq_len` frames that advance by half a window. A slice of
    half a window or less is padded with copies of its last frame to one full window.
    """
    return seq_len - num_frames if num_frames <= seq_len // 2 else 0


def run_tracker(model, video, depths, intrinsics, extrinsics, query_point, num_iters, grid_size):
    """Track `query_point` forward through `video` with TAPIP3D.

    Returns coords (T, N, 3) and visibility scores (T, N) in [0, 1].
    """
    # Depth range of the scene without outliers.
    valid_depths = depths[depths > 0].reshape(-1)
    q25 = torch.kthvalue(valid_depths, int(0.25 * len(valid_depths))).values
    q75 = torch.kthvalue(valid_depths, int(0.75 * len(valid_depths))).values
    depth_roi = torch.tensor(
        [1e-7, (q75 + 1.5 * (q75 - q25)).item()], dtype=torch.float32, device=video.device)

    model.set_image_size(tuple(video.shape[-2:]))
    preds, _ = _inference_with_grid(
        model=model,
        video=video[None],
        depths=depths[None],
        intrinsics=intrinsics[None],
        extrinsics=extrinsics[None],
        query_point=query_point[None],
        num_iters=num_iters,
        depth_roi=depth_roi,
        grid_size=grid_size,
    )
    return preds.coords[0], torch.sigmoid(preds.visibs[0])


def track_from_first_frame(model, video, depths, intrinsics, extrinsics, queries, num_iters, grid_size, pad_short_slices):
    """Track `queries`, which sit on the first frame, through one slice of the video.

    If `pad_short_slices` is set, a slice of at most half a tracker window is padded to a full
    window (see `frames_to_pad`).

    Returns coords (T, N, 3) and visibility scores (T, N) for the T frames of the slice.
    """
    num_frames = video.shape[0]
    pad = frames_to_pad(num_frames, model.seq_len) if pad_short_slices else 0
    if pad:
        video, depths, intrinsics, extrinsics = (
            torch.cat([x, x[-1:].expand(pad, *x.shape[1:])], dim=0)
            for x in (video, depths, intrinsics, extrinsics)
        )
    coords, scores = run_tracker(
        model=model,
        video=video,
        depths=depths,
        intrinsics=intrinsics,
        extrinsics=extrinsics,
        query_point=queries,
        num_iters=num_iters,
        grid_size=grid_size,
    )
    return coords[:num_frames], scores[:num_frames]


def track_keyframe(model, video, depths, intrinsics, extrinsics, query_point, t, num_iters, grid_size, pad_short_slices):
    """Track the queries of keyframe `t` over the whole video.

    TAPIP3D tracks forward from the frame of the query. The video is cut at the keyframe:
    one pass runs backward over frames t..0 and one forward over frames t..T-1.

    Returns coords (T, N, 3) and visibility scores (T, N) in frame order.
    """
    queries = query_point.clone()
    queries[:, 0] = 0  # both slices start at the keyframe

    def track(select):
        return track_from_first_frame(
            model, select(video), select(depths), select(intrinsics), select(extrinsics), queries, num_iters, grid_size,
            pad_short_slices,
        )

    if t == 0:
        return track(lambda x: x)

    coords_back, scores_back = track(lambda x: x[: t + 1].flip(0))
    coords_back, scores_back = coords_back.flip(0), scores_back.flip(0)
    if t == video.shape[0] - 1:
        return coords_back, scores_back

    coords_fwd, scores_fwd = track(lambda x: x[t:])
    # The keyframe is the first frame of both passes; its sample is taken from the backward one.
    return torch.cat([coords_back, coords_fwd[1:]], dim=0), torch.cat([scores_back, scores_fwd[1:]], dim=0)


def compute_3d_tracks(config, data_loader, interaction_id):
    tracking_cfg = config["model"]["3d_tracks"]
    tracks_output_path = Path(config["output"]["output_dir"]) / config["output"]["tracks"]
    tracks_output_path.mkdir(parents=True, exist_ok=True)

    query_mode = tracking_cfg["query_mode"]
    if query_mode not in ("per_segment", "bbox_grid"):
        raise ValueError(f"model.3d_tracks.query_mode must be 'per_segment' or 'bbox_grid', got {query_mode!r}.")
    object_seg_path = Path(config["output"]["output_dir"]) / config["output"]["object_seg"]
    if query_mode == "per_segment" and not object_seg_path.is_dir():
        raise FileNotFoundError(
            f"{object_seg_path} not found. With model.3d_tracks.query_mode 'per_segment' the queries are "
            f"placed around the object, so the object_segmentation step has to run first. Without it, every "
            f"keyframe would fall back to a sparse grid over the whole image.")
    query_grid_size = tracking_cfg["query_grid_size"]
    num_iters = tracking_cfg["num_iters"]

    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    timesteps = range(0, len(frame_ids), tracking_cfg["keyframe_interval"])

    model = load_model(tracking_cfg["tapip3d_model_path"])
    model.to(DEVICE)
    resolution_scale = np.sqrt(tracking_cfg["resolution_factor"])
    inference_res = (int(model.image_size[0] * resolution_scale), int(model.image_size[1] * resolution_scale))
    model.set_image_size(inference_res)

    video, depths, intrinsics, extrinsics = prepare_inputs(
        data=read_inputs(config, data_loader, frame_ids),
        inference_res=inference_res,
        num_threads=tracking_cfg["num_threads"],
        device=DEVICE,
    )

    all_coords = []
    all_scores = []
    all_visibs = []
    all_query_points = []
    all_segment_ids = []
    all_source_keyframes = []

    with tracker_numerics(DEVICE):
        for t in tqdm(timesteps, desc="Estimating 3D tracks"):
            query_point, segment_ids = keyframe_queries(
                config, t, frame_ids[t], depths, intrinsics, extrinsics, inference_res
            )
            if query_point.shape[0] == 0:
                print(f"  t={t}: no query point, keyframe skipped")
                continue

            with torch.autocast(torch.device(DEVICE).type, dtype=torch.bfloat16):
                coords, scores = track_keyframe(
                    model, video, depths, intrinsics, extrinsics, query_point, t, num_iters, query_grid_size,
                    tracking_cfg["pad_short_slices"],
                )

            all_coords.append(coords.cpu().numpy())
            all_scores.append(scores.float().cpu().numpy())
            all_visibs.append((scores >= VISIBILITY_THRESHOLD).cpu().numpy())
            all_query_points.append(query_point.cpu().numpy())
            all_segment_ids.append(segment_ids)
            all_source_keyframes.append(np.full(query_point.shape[0], t, dtype=np.int32))

    if not all_coords:
        raise RuntimeError(
            f"3d_tracks found no query point on any of the {len(timesteps)} keyframes of interaction "
            f"{interaction_id}. A query needs a valid depth value, a pixel outside the hand mask "
            f"(model.3d_tracks.exclude_hands) and, where the object_segmentation step found an object, "
            f"a pixel inside its enlarged box (model.3d_tracks.object_bbox_scale). Check the depth "
            f"images of the interaction and the masks of the hand_segmentation and object_segmentation steps."
        )

    all_coords = np.concatenate(all_coords, axis=1)                      # (T, N, 3)
    all_scores = np.concatenate(all_scores, axis=1)                      # (T, N)
    all_visibs = np.concatenate(all_visibs, axis=1)                      # (T, N)
    all_query_points = np.concatenate(all_query_points, axis=0)          # (N, 4)
    all_segment_ids = np.concatenate(all_segment_ids, axis=0)            # (N,)
    all_source_keyframes = np.concatenate(all_source_keyframes, axis=0)  # (N,)

    # Projected once here and stored with the tracks, for the moving_tracks and part_segmentation steps.
    pixels_2d, depth_2d, valid = project_3d_tracks(config, data_loader, frame_ids, all_coords)

    if tracking_cfg["debug"]:
        viz_projected_queries(
            config,
            data_loader,
            frame_ids,
            all_query_points,
            all_segment_ids,
            all_source_keyframes,
        )

    result = {
        "intrinsics": intrinsics.cpu().numpy(),
        "extrinsics": extrinsics.cpu().numpy(),
        "coords": all_coords,
        "visib_scores": all_scores.astype(np.float16),
        "visibs": all_visibs,
        "query_points": all_query_points,
        "segment_ids": all_segment_ids,
        "source_keyframes": all_source_keyframes,
        "pixels_2d": pixels_2d,
        "depth_2d": depth_2d,
        "valid": valid,
        "frame_ids": np.asarray(frame_ids, dtype=np.int64),
    }
    if tracking_cfg["save_viewer_inputs"]:
        result["video"] = video.cpu().numpy()
        result["depths"] = depths.cpu().numpy()
    np.savez(tracks_output_path / "result.npz", **result)

    cuda_cleanup()
