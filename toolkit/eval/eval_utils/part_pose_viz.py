import csv
import os

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d

from .points import transform_points


def _point_cloud(points, color):
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd.paint_uniform_color(color)
    return pcd


def save_part_pose_visualizations(
    out_dir: str,
    model_pts: np.ndarray,
    gt_poses: list[np.ndarray],
    pred_poses: list[np.ndarray],
    frame_keys: list[str],
    add_errors: list[float],
    adi_errors: list[float],
):
    """
    Save the posed part and the errors of every scored frame:
      out_dir/overlays/frame_{key}.ply  model points under the GT (green) and the predicted pose (magenta)
      out_dir/errors_per_frame.csv      ADD and ADD-S, metres
      out_dir/metrics_plot.png          the same as a plot

    All lists have one entry per frame, in the same order. The poses are applied to model_pts.
    """
    ov_dir = os.path.join(out_dir, "overlays")
    os.makedirs(ov_dir, exist_ok=True)

    for gt_pose, pred_pose, key in zip(gt_poses, pred_poses, frame_keys):
        both = (_point_cloud(transform_points(model_pts, gt_pose), (0.0, 1.0, 0.0))
                + _point_cloud(transform_points(model_pts, pred_pose), (1.0, 0.0, 1.0)))
        o3d.io.write_point_cloud(os.path.join(ov_dir, f"frame_{key}.ply"), both, write_ascii=False)

    csv_path = os.path.join(out_dir, "errors_per_frame.csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["frame_key", "ADD_m", "ADDS_m"])
        for key, add, adds in zip(frame_keys, add_errors, adi_errors):
            w.writerow([key, f"{add:.8f}", f"{adds:.8f}"])

    png_path = os.path.join(out_dir, "metrics_plot.png")
    plt.figure(figsize=(6, 3.5))
    plt.plot(add_errors, label="ADD (m)")
    plt.plot(adi_errors, label="ADD-S (m)")
    plt.xlabel("scored frame")
    plt.ylabel("error (m)")
    plt.title("Per-frame pose errors")
    plt.legend()
    plt.tight_layout()
    plt.savefig(png_path, dpi=160)
    plt.close()

    print(f"[viz] Wrote overlays to: {ov_dir}")
    print(f"[viz] Per-frame CSV:     {csv_path}")
    print(f"[viz] Plot:              {png_path}")
