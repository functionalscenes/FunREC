"""Camera trajectory metrics with evo.

Modified from https://github.com/Junyi42/monst3r/blob/main/dust3r/utils/vo_eval.py
"""
import json
import os
from copy import deepcopy

import evo.main_ape as main_ape
import evo.main_rpe as main_rpe
import matplotlib.pyplot as plt
import numpy as np
from evo.core import sync
from evo.core.metrics import PoseRelation, Unit
from evo.core.trajectory import PosePath3D, PoseTrajectory3D

from ...dataset import frame_keyed

# evo.tools.plot is imported only where a plot is drawn.


def load_functional_scenes_poses(gt_file, frame_start=None, frame_end=None, frame_every=1):
    """
    Load *world-to-camera (w2c)* 4x4 poses from a functional-scene JSON, keyed by frame ID.

    Args:
        gt_file (str or Path): Path to the JSON file containing 4x4 world-to-camera poses.
        frame_start (int, optional): First frame index to include. Default: the earliest.
        frame_end (int, optional): Last frame index to include. Default: the latest.
        frame_every (int, optional): Sample every Nth frame from frame_start. Default: 1.

    Returns:
        dict[int, np.ndarray]: frame ID -> (4, 4) world-to-camera pose.
    """
    if not os.path.isfile(gt_file):
        raise FileNotFoundError(f"Camera pose file not found: {gt_file}")

    with open(gt_file, "r") as f:
        poses_w2c = frame_keyed(
            {k: np.array(v, dtype=np.float64) for k, v in json.load(f).items()},
            source=str(gt_file),
        )

    if len(poses_w2c) <= 3:
        raise ValueError(f"Expected more than 3 poses in {gt_file}, got {len(poses_w2c)}")

    if frame_every < 1:
        raise ValueError(f"frame_every must be >= 1, got {frame_every}.")

    keys_sorted = sorted(poses_w2c)
    frame_start = keys_sorted[0] if frame_start is None else frame_start
    frame_end = keys_sorted[-1] if frame_end is None else frame_end

    selected = [
        k for k in keys_sorted
        if frame_start <= k <= frame_end and (k - frame_start) % frame_every == 0
    ]
    if not selected:
        raise ValueError(
            f"No frames found in range [{frame_start}, {frame_end}] with stride {frame_every}"
        )

    return {k: poses_w2c[k] for k in selected}


def poses_to_tum(poses, frame_ids):
    """
    Convert a list of 4x4 poses into the TUM-RGBD layout evo expects.

    Args:
        poses (list[np.ndarray]): (4, 4) poses, in the order they should be scored.
        frame_ids (sequence[int]): the frame ID of each pose. These become the evo
            timestamps, so that sync.associate_trajectories matches on frame ID.

    Returns:
        traj_tum (np.ndarray): (N, 7), [x, y, z, qw, qx, qy, qz].
        timestamps_mat (np.ndarray): (N,) frame IDs as floats.
    """
    timestamps_mat = np.asarray(frame_ids, dtype=float)
    pose_path = PosePath3D(poses_se3=list(poses))
    traj = PoseTrajectory3D(poses_se3=pose_path.poses_se3, timestamps=timestamps_mat)
    traj_tum = np.column_stack((traj.positions_xyz, traj.orientations_quat_wxyz))
    return traj_tum, timestamps_mat


def make_traj(traj) -> PoseTrajectory3D:
    """evo trajectory from a (TUM array, timestamps) pair."""
    poses, timestamps = traj
    return PoseTrajectory3D(
        positions_xyz=poses[:, :3],
        orientations_quat_wxyz=poses[:, 3:],
        timestamps=timestamps,
    )


def eval_metrics(pred_traj, gt_traj, plot_path=None):
    """Trajectory errors of `pred_traj` against `gt_traj`, both (TUM array, timestamps) of
    *camera-to-world* poses, as `poses_to_tum` returns them. With `plot_path`, both
    trajectories are also drawn into that file.

    Returns:
        dict: ate (m, no alignment), ate_aligned (m, after a Sim(3) alignment),
            rpe_trans (m) and rpe_rot (deg) between consecutive frames.
    """
    # The timestamps are frame IDs, so poses are matched by frame.
    traj_ref, traj_est = sync.associate_trajectories(make_traj(gt_traj), make_traj(pred_traj))
    if plot_path is not None:
        plot_trajectory(traj_est, traj_ref, plot_path)

    # Both trajectories are metric, camera-to-world and start at the same camera, so the ATE
    # is measured without alignment. The ATE after a Sim(3) alignment is a second number, for
    # methods whose output has no metric scale.
    ate_result = main_ape.ape(
        traj_ref,
        traj_est,
        pose_relation=PoseRelation.translation_part,
        align=False,
        correct_scale=False,
    )
    # With align=True evo moves the estimate in place, so it gets a copy; the RPE below
    # must see the trajectory as predicted.
    ate_aligned_result = main_ape.ape(
        traj_ref,
        deepcopy(traj_est),
        pose_relation=PoseRelation.translation_part,
        align=True,
        correct_scale=True,
    )

    # RPE between consecutive frames, without alignment.
    rpe_kwargs = dict(delta=1, delta_unit=Unit.frames, rel_delta_tol=0.01, all_pairs=True)
    rpe_rot_result = main_rpe.rpe(
        traj_ref, traj_est, pose_relation=PoseRelation.rotation_angle_deg, **rpe_kwargs
    )
    rpe_trans_result = main_rpe.rpe(
        traj_ref, traj_est, pose_relation=PoseRelation.translation_part, **rpe_kwargs
    )

    return {
        "ate": float(ate_result.stats["rmse"]),
        "ate_aligned": float(ate_aligned_result.stats["rmse"]),
        "rpe_trans": float(rpe_trans_result.stats["rmse"]),
        "rpe_rot": float(rpe_rot_result.stats["rmse"]),
    }


def best_plotmode(traj):
    """The evo plot mode that shows the two axes along which the trajectory extends most."""
    from evo.tools import plot

    _, i1, i2 = np.argsort(np.var(traj.positions_xyz, axis=0))
    plot_axes = "xyz"[i2] + "xyz"[i1]
    return getattr(plot.PlotMode, plot_axes)


def plot_trajectory(pred_traj, gt_traj, out_path):
    """Save a plot of the predicted and the GT trajectory, two evo trajectories."""
    from evo.tools import plot

    fig = plt.figure(figsize=(8, 8))
    plot_mode = best_plotmode(gt_traj)
    ax = plot.prepare_axis(fig, plot_mode)
    plot.traj(ax, plot_mode, gt_traj, "--", "gray", "Ground Truth")
    plot.traj(ax, plot_mode, pred_traj, "-", "blue", "Predicted")
    fig.savefig(out_path)
    plt.close(fig)
    print(f"Saved trajectory to {out_path}")
