from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")  # figures are only saved
import matplotlib.pyplot as plt


def _set_axes_equal_3d(ax):
    """Make 3D plot axes have equal scale."""
    x_limits = ax.get_xlim3d()
    y_limits = ax.get_ylim3d()
    z_limits = ax.get_zlim3d()

    x_range = abs(x_limits[1] - x_limits[0])
    x_middle = np.mean(x_limits)
    y_range = abs(y_limits[1] - y_limits[0])
    y_middle = np.mean(y_limits)
    z_range = abs(z_limits[1] - z_limits[0])
    z_middle = np.mean(z_limits)

    plot_radius = 0.5 * max([x_range, y_range, z_range])

    ax.set_xlim3d([x_middle - plot_radius, x_middle + plot_radius])
    ax.set_ylim3d([y_middle - plot_radius, y_middle + plot_radius])
    ax.set_zlim3d([z_middle - plot_radius, z_middle + plot_radius])


def _safe_unit(v):
    n = float(np.linalg.norm(v))
    if n == 0.0 or not np.isfinite(n):
        return v * 0.0, 0.0
    return v / n, n


def visualize_articulation(gt_axis, gt_pivot,
                           pred_axis, pred_pivot,
                           art_orientation_error_rad,
                           out_path,
                           title_prefix="Articulation (GT cam-0)"):
    """
    Save a 3D plot of the GT and the predicted axis, both in the GT camera of frame 0.
    """
    # A prismatic joint has no pivot; its axis is drawn through the origin
    if gt_pivot is None:
        gt_pivot = np.zeros(3, dtype=np.float64)
    if pred_pivot is None:
        pred_pivot = np.zeros(3, dtype=np.float64)

    gt_axis_u, _ = _safe_unit(np.asarray(gt_axis, dtype=np.float64))
    pred_axis_u, _ = _safe_unit(np.asarray(pred_axis, dtype=np.float64))
    gt_pivot = np.asarray(gt_pivot, dtype=np.float64)
    pred_pivot = np.asarray(pred_pivot, dtype=np.float64)

    # Length of the drawn axes
    length = 0.25 * (
        np.linalg.norm(gt_pivot) +
        np.linalg.norm(pred_pivot) +
        1.0
    )

    gt_p0 = gt_pivot - length * gt_axis_u
    gt_p1 = gt_pivot + length * gt_axis_u

    pr_p0 = pred_pivot - length * pred_axis_u
    pr_p1 = pred_pivot + length * pred_axis_u

    fig = plt.figure(figsize=(7, 6))
    ax = fig.add_subplot(111, projection="3d")

    # Coordinate axes at the origin
    ax.quiver(0, 0, 0, 1, 0, 0, length=length*0.6, linewidth=1, label="X")
    ax.quiver(0, 0, 0, 0, 1, 0, length=length*0.6, linewidth=1, label="Y")
    ax.quiver(0, 0, 0, 0, 0, 1, length=length*0.6, linewidth=1, label="Z")

    # GT axis (arrow + segment)
    ax.quiver(gt_pivot[0], gt_pivot[1], gt_pivot[2],
              gt_axis_u[0], gt_axis_u[1], gt_axis_u[2],
              length=length, linewidth=2, label="GT axis")
    ax.plot([gt_p0[0], gt_p1[0]], [gt_p0[1], gt_p1[1]], [gt_p0[2], gt_p1[2]], linewidth=1)

    # Pred axis (arrow + segment)
    ax.quiver(pred_pivot[0], pred_pivot[1], pred_pivot[2],
              pred_axis_u[0], pred_axis_u[1], pred_axis_u[2],
              length=length, linewidth=2, label="Pred axis (aligned)")
    ax.plot([pr_p0[0], pr_p1[0]], [pr_p0[1], pr_p1[1]], [pr_p0[2], pr_p1[2]], linewidth=1)

    # pivots
    ax.scatter(gt_pivot[0], gt_pivot[1], gt_pivot[2], s=30)
    ax.scatter(pred_pivot[0], pred_pivot[1], pred_pivot[2], s=30)

    deg = float(np.degrees(art_orientation_error_rad))
    ax.set_title(f"{title_prefix}\nAxis angle error: {deg:.2f}°")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    _set_axes_equal_3d(ax)
    # One legend entry per label
    handles, labels = ax.get_legend_handles_labels()
    uniq = dict(zip(labels, handles))
    ax.legend(uniq.values(), uniq.keys(), loc="upper right", fontsize=9)

    plt.tight_layout()
    plt.savefig(out_path, dpi=160)
    plt.close(fig)


def plot_pred_and_gt_states(pred_states, gt_states, gt_keys_sorted, gt_type, out_path):
    """
    Plots predicted vs ground-truth articulation states over frames.
    Handles both revolute (in degrees) and prismatic (linear) types.
    Saves the figure to out_path (as .jpg or .png).
    """
    def _wrap_angle(x):
        return (x + np.pi) % (2 * np.pi) - np.pi

    if gt_type == "revolute":
        pred_vals = [_wrap_angle(pred_states[k]) for k in gt_keys_sorted]
        gt_vals = [_wrap_angle(gt_states[k]) for k in gt_keys_sorted]
        pred_vals = np.degrees(pred_vals)
        gt_vals = np.degrees(gt_vals)
        ylabel = "state (degrees)"
    else:
        pred_vals = [pred_states[k] for k in gt_keys_sorted]
        gt_vals = [gt_states[k] for k in gt_keys_sorted]
        ylabel = "state (linear units)"

    frames = np.arange(len(gt_keys_sorted))

    plt.figure(figsize=(6, 4))
    plt.plot(frames, gt_vals, label="Ground Truth", color="black", linewidth=1.5)
    plt.plot(frames, pred_vals, label="Prediction", color="orange", linewidth=1.5, linestyle="--", marker="o",
             markersize=3)
    plt.xlabel("Frame")
    plt.ylabel(ylabel)
    plt.title(f"{gt_type.capitalize()} articulation: Prediction vs Ground Truth")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Plot saved to: {out_path}")
