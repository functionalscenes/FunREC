"""Camera trajectory metrics: absolute and relative pose error."""
import os

import numpy as np

from .eval_utils.frames import require_every_gt_frame
from .eval_utils.vo_eval import eval_metrics, load_functional_scenes_poses, poses_to_tum


def evaluate_camera_pose(gt_traj_file, pred_traj_file, interaction_id, frame_start, frame_end,
                         frame_every=1, viz=False, viz_dir="eval_viz"):
    """
    Score a predicted camera trajectory against the GT one over [frame_start, frame_end].

    Both trajectories are expressed in the frame of their first common camera. The
    pipeline fixes that camera as its world and works with metric depth, so the errors are
    measured there without fitting the prediction onto the GT first.

    Returns:
        dict with
            ate (float): RMSE of the camera positions, metres, without alignment.
            ate_aligned (float): the same after a Sim(3) alignment (rotation, translation
                and scale fitted onto the GT), metres. For comparison with methods whose
                trajectories have no metric scale.
            rpe_trans (float): relative pose error between consecutive frames, translation, metres.
            rpe_rot (float): relative pose error between consecutive frames, rotation, degrees.

    Raises:
        ValueError: a GT frame of the window has no predicted pose.
    """
    gt_poses = load_functional_scenes_poses(
        gt_traj_file, frame_start=frame_start, frame_end=frame_end, frame_every=frame_every
    )
    # Every predicted frame in the window is loaded (stride 1), so the predictions may be
    # denser than the GT sampling; only the GT frames are scored.
    pred_poses = load_functional_scenes_poses(
        pred_traj_file, frame_start=frame_start, frame_end=frame_end, frame_every=1
    )

    # Trajectories are compared frame to frame: a GT frame is scored against the
    # prediction for that same frame, and every GT frame must have one.
    require_every_gt_frame(
        gt_poses, pred_poses, "Camera poses", frame_start, frame_end, frame_every
    )
    common_keys = sorted(gt_poses)
    if len(common_keys) < 2:
        raise ValueError(
            f"Only {len(common_keys)} GT frame in [{frame_start}, {frame_end}] (every "
            f"{frame_every}); at least 2 are needed for a trajectory."
        )

    # Normalize both to the first frame, so the two trajectories start from the same
    # reference. The poses are world-to-camera; evo wants camera-to-world, whose
    # translations are the camera positions, so each normalized pose is inverted.
    gt_first_inv = np.linalg.inv(gt_poses[common_keys[0]])
    pred_first_inv = np.linalg.inv(pred_poses[common_keys[0]])
    gt_traj = poses_to_tum(
        [np.linalg.inv(gt_poses[k] @ gt_first_inv) for k in common_keys], common_keys
    )
    pred_traj = poses_to_tum(
        [np.linalg.inv(pred_poses[k] @ pred_first_inv) for k in common_keys], common_keys
    )

    plot_path = None
    if viz:
        os.makedirs(viz_dir, exist_ok=True)
        plot_path = os.path.join(viz_dir, f"camera_pose_inter{interaction_id}_start{frame_start}.png")
    metrics = eval_metrics(pred_traj, gt_traj, plot_path=plot_path)

    print("\nCamera pose estimation:")
    print(
        f"\nATE: {metrics['ate']:.4f} m (Sim(3)-aligned: {metrics['ate_aligned']:.4f} m), "
        f"RPE trans: {metrics['rpe_trans']:.4f} m, RPE rot: {metrics['rpe_rot']:.4f} deg"
    )
    print(f"frames scored:    {len(common_keys)}")

    return metrics
