"""Part pose metrics: ADD and ADD-S.

Modified from https://github.com/NVlabs/BundleSDF/blob/master/benchmark_ho3d.py and
https://github.com/NVlabs/BundleSDF/blob/master/Utils.py
"""
import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.spatial import cKDTree

from ..dataset import frame_keyed, num_to_framename
from .eval_utils.cameras import get_frame_initial_and_start_cameras
from .eval_utils.frames import require_every_gt_frame
from .eval_utils.part_pose_viz import save_part_pose_visualizations
from .eval_utils.points import transform_points

# Seed of the random surface sampling; the evaluator's --seed sets another one.
DEFAULT_SEED = 0

# Threshold of the accuracy-threshold curve the ADD / ADD-S AUCs integrate over, in metres.
AUC_MAX_ERROR = 0.1


def read_model_points(path, n_samples: int | None = None, seed: int = DEFAULT_SEED):
    """
    Read a mesh .ply and return points sampled uniformly on its surface.

    Args:
        path: str | Path to the .ply file.
        n_samples: number of surface points to sample.
        seed: seed for Open3D's sampler, so repeated evaluations agree.

    Returns:
        pts: (N, 3) numpy array, dtype=np.float32
    """
    p = Path(path)
    if p.suffix.lower() != ".ply":
        raise ValueError(f"Expected a .ply file, got: {p.suffix}")

    mesh = o3d.io.read_triangle_mesh(str(p))

    if n_samples is None:
        raise ValueError(f"n_samples is required to sample points from {p}.")
    if not mesh.has_triangles():
        raise ValueError(
            f"{p} has no triangles, so surface points cannot be sampled from it. "
            f"The part model must be a mesh, not a point cloud."
        )

    o3d.utility.random.seed(int(seed))
    pcd = mesh.sample_points_uniformly(number_of_points=int(n_samples))

    return np.asarray(pcd.points, dtype=np.float32)


def _extract_part_poses(d, frame_start=None, frame_end=None, frame_every=1):
    """Part poses in [frame_start, frame_end], keyed by integer frame ID."""
    poses = d.get("poses", {})
    if not poses:
        return {}

    keys_sorted = sorted(poses.keys())  # int keys, set by the caller

    # Determine range if not provided
    min_key, max_key = keys_sorted[0], keys_sorted[-1]
    frame_start = min_key if frame_start is None else frame_start
    frame_end   = max_key if frame_end   is None else frame_end

    # Filter by range & stride
    selected_keys = [k for k in keys_sorted if frame_start <= k <= frame_end and (k - frame_start) % frame_every == 0]

    for k in selected_keys:
        if "T_part_world" not in poses[k]:
            raise KeyError(f"Frame {k:05d} has a pose entry but no 'T_part_world' field.")

    states = {k: np.array(poses[k]["T_part_world"], dtype=np.float64).reshape(4, 4) for k in selected_keys}
    return states


def add_err(pred: np.ndarray, gt: np.ndarray, model_pts: np.ndarray) -> float:
    """
    ADD: average distance between corresponding model points under the two poses.
    """
    model_pts64 = model_pts.astype(np.float64, copy=False)
    pred_pts = transform_points(model_pts64, pred)
    gt_pts = transform_points(model_pts64, gt)
    return np.linalg.norm(pred_pts - gt_pts, axis=1).mean()


def adi_err(pred: np.ndarray, gt: np.ndarray, model_pts: np.ndarray) -> float:
    """
    ADD-S: average distance from each model point to the closest one under the other pose.

    It is computed for every part, symmetric or not, and is a lower bound of ADD.
    """
    model_pts64 = model_pts.astype(np.float64, copy=False)
    pred_pts = transform_points(model_pts64, pred)
    gt_pts = transform_points(model_pts64, gt)
    nn_index = cKDTree(pred_pts)
    nn_dists, _ = nn_index.query(gt_pts, k=1)
    return float(np.mean(nn_dists))


def compute_auc(errors, max_val=AUC_MAX_ERROR):
    """
    Area under the accuracy-threshold curve up to max_val metres.
    """
    errors = np.sort(np.array(errors, dtype=np.float64))
    n = len(errors)
    if n == 0:
        return 0.0

    prec = np.arange(1, n + 1, dtype=np.float64) / float(n)
    idx = np.where(errors < max_val)[0]

    mrec = np.concatenate(([0.0], errors[idx], [max_val]))
    mpre = np.concatenate(([0.0], prec[idx], [prec[idx[-1]]] if len(idx) > 0 else [0.0]))

    for i in range(1, len(mpre)):
        mpre[i] = max(mpre[i], mpre[i - 1])

    i = np.where(mrec[1:] != mrec[:-1])[0] + 1
    ap = np.sum((mrec[i] - mrec[i - 1]) * mpre[i]) / max_val
    return ap


def evaluate_part_pose(gt_part_pose_file, pred_part_pose_file, gt_part_mesh_path, gt_traj_file,
                       interaction_id, frame_start, frame_end, frame_every=1, viz=False,
                       viz_dir="eval_viz", seed=DEFAULT_SEED):
    """
    Score the predicted part poses against the GT ones over [frame_start, frame_end].

    Returns:
        (ADD, ADD-S, AUC of ADD, AUC of ADD-S); the first two are means over the frames, metres.
    """
    # ---- GT poses, keyed by frame ID ----
    if not os.path.isfile(gt_part_pose_file):
        raise FileNotFoundError(f"GT part pose file not found: {gt_part_pose_file}")
    with open(gt_part_pose_file, 'r') as f:
        raw = json.load(f)
    raw["poses"] = frame_keyed(raw.get("poses", {}), source=str(gt_part_pose_file))
    gt = raw

    # ---- Predicted poses, keyed by frame ID ----
    if not os.path.isfile(pred_part_pose_file):
        raise FileNotFoundError(f"Predicted part pose file not found: {pred_part_pose_file}")
    with open(pred_part_pose_file, 'r') as f:
        raw = json.load(f)
    raw["poses"] = frame_keyed(raw.get("poses", {}), source=str(pred_part_pose_file))
    pred = raw

    # ---- Points on the GT part mesh, in the world frame of frame 0 ----
    model_pts = read_model_points(gt_part_mesh_path, n_samples=10000, seed=seed)

    # ---- Poses of the scored frames ----
    # Every predicted frame in the window is loaded (stride 1), so the predictions may be
    # denser than the GT sampling; only the GT frames are scored.
    gt_poses_dict = _extract_part_poses(gt, frame_start=frame_start, frame_end=frame_end, frame_every=frame_every)
    pred_poses_dict = _extract_part_poses(pred, frame_start=frame_start, frame_end=frame_end, frame_every=1)

    # Poses are compared frame to frame: a GT frame is scored against the prediction for
    # that same frame, and every GT frame must have one.
    if not gt_poses_dict:
        raise ValueError(
            f"No GT part poses in [{frame_start}, {frame_end}] (every {frame_every})."
        )
    require_every_gt_frame(
        gt_poses_dict, pred_poses_dict, "Part poses", frame_start, frame_end, frame_every
    )
    common_keys = sorted(gt_poses_dict)

    gt_poses_abs = [np.array(gt_poses_dict[k], dtype=np.float64).reshape(4, 4) for k in common_keys]
    pred_poses_abs_ws = [np.array(pred_poses_dict[k], dtype=np.float64).reshape(4, 4) for k in common_keys]

    # ---- Predicted poses in the GT world frame ----
    # The world frame of the predictions is the camera of frame_start.
    cam_w2c_0, cam_w2c_start = get_frame_initial_and_start_cameras(gt_traj_file, frame_start)

    T_w0_ws = cam_w2c_start @ np.linalg.inv(cam_w2c_0)
    pred_poses_abs_ws = [Tp @ T_w0_ws for Tp in pred_poses_abs_ws]
    pred_poses_abs_w0 = [np.linalg.inv(T_w0_ws) @ Tp for Tp in pred_poses_abs_ws]

    # ---- Metrics ----
    add_errors = [add_err(P, G, model_pts) for P, G in zip(pred_poses_abs_w0, gt_poses_abs)]
    adi_errors = [adi_err(P, G, model_pts) for P, G in zip(pred_poses_abs_w0, gt_poses_abs)]
    auc_add = compute_auc(add_errors)
    auc_adi = compute_auc(adi_errors)

    # ---- Visualizations ----
    if viz:
        save_part_pose_visualizations(
            out_dir=os.path.join(viz_dir, f"part_pose_inter{interaction_id}_start{frame_start}"),
            model_pts=model_pts,
            gt_poses=gt_poses_abs,
            pred_poses=pred_poses_abs_w0,
            frame_keys=[num_to_framename(k) for k in common_keys],
            add_errors=add_errors,
            adi_errors=adi_errors,
        )

    print("\nPart pose (6D):")
    print(f"ADD mean error:   {np.mean(add_errors)*100:.2f} cm")
    print(f"ADD-S mean error: {np.mean(adi_errors)*100:.2f} cm")
    print(f"ADD AUC:          {auc_add:.3f}")
    print(f"ADD-S AUC:        {auc_adi:.3f}")
    print(f"frames scored:    {len(common_keys)}/{len(gt_poses_dict)}")

    return float(np.mean(add_errors)), float(np.mean(adi_errors)), auc_add, auc_adi
