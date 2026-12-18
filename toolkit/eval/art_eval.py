"""Articulation metrics: joint type, axis orientation, hinge position, range and state."""
import json
import os

import numpy as np

from ..dataset import frame_keyed
from .eval_utils.art_viz import plot_pred_and_gt_states, visualize_articulation
from .eval_utils.cameras import get_frame_initial_and_start_cameras
from .eval_utils.frames import require_every_gt_frame

# Caps applied when the predicted articulation type does not match the GT type.
# The state of a revolute joint is an angle and that of a prismatic joint a
# displacement, so across a type mismatch the two are not comparable and the error
# is capped instead of measured. The axis orientation error stays measurable in
# either case (it is the angle between a hinge axis and a rail direction), so it is
# always computed rather than capped.
POS_MAX_ERROR_GT_REVOLUTE = 0.25              # metres, both hinge position errors
STATE_MAX_ERROR_GT_PRISMATIC = 0.25           # metres
STATE_MAX_ERROR_GT_REVOLUTE = np.pi / 2       # radians


def _safe_unit(v, eps=1e-12):
    v = np.asarray(v, dtype=np.float64)
    n = np.linalg.norm(v)
    if n < eps:
        return v * 0.0, 0.0
    return v / n, n


def _line_line_distance(p1, d1, p2, d2, eps=1e-12):
    """
    Shortest distance between two (possibly skew or parallel) 3D lines:
      L1: x = p1 + t*d1,  L2: x = p2 + s*d2, with d1,d2 assumed unit.
    """
    d1 = np.asarray(d1, dtype=np.float64)
    d2 = np.asarray(d2, dtype=np.float64)
    p1 = np.asarray(p1, dtype=np.float64)
    p2 = np.asarray(p2, dtype=np.float64)

    cross = np.cross(d1, d2)
    denom = np.linalg.norm(cross)
    dp = p2 - p1

    if denom < eps:
        # Lines are parallel; distance is norm of component of dp orthogonal to d1
        # i.e., length of dp - (dp·d1)d1
        proj = np.dot(dp, d1) * d1
        return np.linalg.norm(dp - proj)

    # Skew lines: |(dp · (d1 × d2))| / ||d1 × d2||
    return abs(np.dot(dp, cross)) / denom


def _extent_along_axis(mesh_path, pivot, axis):
    """Where the GT part lies along its hinge: the lowest and highest of its vertices
    projected onto the hinge line, as signed distances from the pivot along `axis` (unit).

    Turning the part about its hinge does not move these projections, so the state the GT
    mesh is stored in does not matter.
    """
    import open3d as o3d

    assert os.path.isfile(mesh_path), f"File not found: {mesh_path}"
    vertices = np.asarray(o3d.io.read_point_cloud(str(mesh_path)).points, dtype=np.float64)
    if len(vertices) == 0:
        raise ValueError(f"The GT part mesh has no vertices: {mesh_path}")
    along = (vertices - pivot) @ axis
    return float(along.min()), float(along.max())


def _segment_line_distance(p1, d1, t_lo, t_hi, p2, d2, eps=1e-12):
    """Shortest distance between the segment x = p1 + t*d1, t in [t_lo, t_hi], and the
    line x = p2 + s*d2, with d1, d2 unit.

    Along the segment, the squared distance to the line is a convex quadratic in t, so its
    minimum on [t_lo, t_hi] is at the closest approach of the two lines clamped into that
    interval: the line-to-line distance when the lines pass closest within the segment,
    otherwise the distance from its nearer end.
    """
    p1, d1, p2, d2 = (np.asarray(v, dtype=np.float64) for v in (p1, d1, p2, d2))
    w = p1 - p2
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if denom < eps:
        t = t_lo  # parallel: the distance is the same everywhere
    else:
        t = (b * np.dot(d2, w) - np.dot(d1, w)) / denom
    t = min(max(t, t_lo), t_hi)
    q = p1 + t * d1 - p2
    return float(np.linalg.norm(q - np.dot(q, d2) * d2))


def _extract_states(d, negate=False, frame_start=None, frame_end=None, frame_every=1,
                    source=""):
    """Joint states in [frame_start, frame_end], keyed by integer frame ID.

    "00400" and "400" are the same frame, so JSON files match however they pad their keys.
    """
    poses = d.get("poses", {})
    if not poses:
        return {}

    poses = frame_keyed(poses, source=source)

    keys_sorted = sorted(poses)
    frame_start = keys_sorted[0] if frame_start is None else frame_start
    frame_end = keys_sorted[-1] if frame_end is None else frame_end

    if frame_every < 1:
        raise ValueError(f"frame_every must be >= 1, got {frame_every}.")

    selected = [
        k for k in keys_sorted
        if frame_start <= k <= frame_end and (k - frame_start) % frame_every == 0
    ]

    states = {}
    for k in selected:
        v = poses[k]
        if "state" not in v:
            raise KeyError(f"Frame {k:05d} has a pose but no 'state' field.")
        val = float(v["state"])
        if negate:
            val = -val
        states[k] = val

    return states


def evaluate_articulation(gt_part_pose_file, pred_part_pose_file, gt_part_mesh_path, gt_traj_file,
                          interaction_id, frame_start, frame_end, frame_every=1, viz=False,
                          viz_dir="eval_viz", penalize_type_mismatch=True):
    """Score a predicted articulation against the GT one.

    Returns (gt_type, type_error, orientation_error, position_error,
    position_error_line_line, range_error, state_error).

    The hinge position error is the shortest distance between the predicted hinge line and
    the GT hinge over the part's extent along it (from the GT part mesh).
    ``position_error_line_line`` is the distance between the two infinite lines; the two are
    equal when the lines pass closest on the part. Both are None for a prismatic joint.

    The articulation type error (0 or 1) is always returned.

    ``penalize_type_mismatch`` decides what happens to the remaining metrics when the
    predicted type is wrong:
      True  — position, state and range errors are set to the caps at the top of this
              module, keeping the interaction in the averages with a bounded penalty.
      False — they are returned as ``None`` and dropped from the averages, so those
              metrics describe only the interactions whose type was predicted correctly.
    The axis orientation error is measured in both cases; it is well defined across a
    type mismatch.
    """
    assert os.path.isfile(gt_part_pose_file), f"File not found: {gt_part_pose_file}"
    with open(gt_part_pose_file, 'r') as f:
        gt = json.load(f)

    assert os.path.isfile(pred_part_pose_file), f"File not found: {pred_part_pose_file}"
    with open(pred_part_pose_file, 'r') as f:
        pred = json.load(f)

    # --- Articulation type error ---
    valid_types = {"prismatic", "revolute"}
    assert gt.get("articulation_type") in valid_types, \
        f'Unknown articulation type {gt.get("articulation_type")}'
    assert pred.get("articulation_type") in valid_types, \
        f'Unknown articulation type {pred.get("articulation_type")}'

    gt_type = gt["articulation_type"]
    pred_type = pred["articulation_type"]

    art_type_error = int(gt_type != pred_type)

    gt_axis = np.array(gt["articulation_axis"], dtype=np.float64)
    gt_pivot = np.array(gt["articulation_pivot"], dtype=np.float64) if gt_type == "revolute" else None

    pred_axis = np.array(pred["articulation_axis"], dtype=np.float64)
    pred_pivot = np.array(pred["articulation_pivot"], dtype=np.float64) if pred_type == "revolute" else None

    # --- Common coordinate system: the GT camera of frame 0 ---
    # GT parameters are expressed in it. Predicted ones are expressed in the camera of
    # frame_start, which the predictions treat as the identity.
    cam_w2c_frame_0, cam_w2c_frame_start = get_frame_initial_and_start_cameras(gt_traj_file, frame_start)

    # Relative transform: cam_start -> cam_0 (both W2C)
    T_cam0_from_camStart = cam_w2c_frame_0 @ np.linalg.inv(cam_w2c_frame_start)
    R = T_cam0_from_camStart[:3, :3]
    t = T_cam0_from_camStart[:3, 3]

    # The axis is a direction (rotated only), the pivot a point.
    pred_axis = R @ pred_axis
    if pred_pivot is not None:
        pred_pivot = R @ pred_pivot + t

    # --- Axis orientation error ---
    gt_axis, gt_axis_norm = _safe_unit(gt_axis)
    pred_axis, pred_axis_norm = _safe_unit(pred_axis)

    if gt_axis_norm == 0.0 or pred_axis_norm == 0.0:
        raise ValueError(
            f"Degenerate articulation axis: |gt_axis| = {gt_axis_norm:.3e}, "
            f"|pred_axis| = {pred_axis_norm:.3e}. Both must be non-zero to compare directions."
        )

    # Angle between the two axes, whatever their direction
    dotv = float(np.clip(np.abs(np.dot(pred_axis, gt_axis)), -1.0, 1.0))
    art_orientation_error = float(np.arccos(dotv))  # radians, 0 to pi/2

    if viz:
        os.makedirs(viz_dir, exist_ok=True)
        visualize_articulation(
            gt_axis=gt_axis,
            gt_pivot=gt_pivot,
            pred_axis=pred_axis,
            pred_pivot=pred_pivot,
            art_orientation_error_rad=art_orientation_error,
            out_path=os.path.join(viz_dir, f"articulation_inter{interaction_id}_start{frame_start}.png"),
            title_prefix=f"Articulation (GT cam-0) — inter {interaction_id}, start {frame_start}"
        )

    # --- Type mismatch ---
    # A revolute state is an angle and a prismatic state a displacement, so once the
    # type is wrong the state, range and pivot comparisons have no common meaning.
    # Cap them or drop them, per `penalize_type_mismatch`; the orientation error above
    # is measured either way.
    if art_type_error == 1:
        if penalize_type_mismatch:
            if gt_type == "revolute":
                art_position_error = POS_MAX_ERROR_GT_REVOLUTE
                art_state_error = STATE_MAX_ERROR_GT_REVOLUTE
            else:
                # A rail has no pivot, so there is no position error to cap.
                art_position_error = None
                art_state_error = STATE_MAX_ERROR_GT_PRISMATIC
            art_position_error_line_line = art_position_error
            art_range_error = art_state_error
            capped = "capped"
        else:
            art_position_error = art_position_error_line_line = None
            art_range_error = art_state_error = None
            capped = "dropped from the averages"

        unit = "rad" if gt_type == "revolute" else "m"
        print("\nArticulation estimation:")
        print(
            f"\nType error: 1 (GT {gt_type}, predicted {pred_type}), "
            f"axis orientation error: {art_orientation_error:.4f} rad, "
            f"position/state/range {capped} ({unit})"
        )
        return (gt_type, art_type_error, art_orientation_error, art_position_error,
                art_position_error_line_line, art_range_error, art_state_error)


    # --- Hinge position error (revolute) ---
    if gt_type == "revolute":
        t_lo, t_hi = _extent_along_axis(gt_part_mesh_path, gt_pivot, gt_axis)
        art_position_error = _segment_line_distance(gt_pivot, gt_axis, t_lo, t_hi, pred_pivot, pred_axis)
        art_position_error_line_line = float(_line_line_distance(gt_pivot, gt_axis, pred_pivot, pred_axis))
    else:
        # A prismatic joint has no pivot. None is skipped by the averages.
        art_position_error = art_position_error_line_line = None

    # --- Range and state errors ---
    gt_states = _extract_states(gt, negate=False, frame_start=frame_start, frame_end=frame_end,
                                frame_every=frame_every, source=str(gt_part_pose_file))
    # Every predicted frame in the window is loaded (stride 1), so the predictions may be
    # denser than the GT sampling; only the GT frames are scored.
    pred_states = _extract_states(pred, negate=False, frame_start=frame_start, frame_end=frame_end,
                                  frame_every=1, source=str(pred_part_pose_file))

    # Temporal order, which np.unwrap below needs
    gt_keys_sorted = sorted(gt_states)

    # States are compared frame to frame: a GT frame is scored against the prediction
    # for that same frame, and every GT frame must have one.
    require_every_gt_frame(
        gt_keys_sorted, pred_states, "Articulation states", frame_start, frame_end, frame_every
    )
    common_keys = gt_keys_sorted
    if len(common_keys) < 2:
        raise ValueError(
            f"Only {len(common_keys)} GT frame in [{frame_start}, {frame_end}] (every "
            f"{frame_every}); at least 2 are needed for the state and range errors."
        )

    gt_vals_in_order = np.array([gt_states[k] for k in common_keys], dtype=np.float64)
    pred_on_gt_vals = np.array([pred_states[k] for k in common_keys], dtype=np.float64)

    # Revolute states may be stored as continuous angles or wrapped into (-pi, pi]. The range
    # is taken after np.unwrap and the state differences modulo 2 pi, which covers both.
    if gt_type == "revolute":
        gt_range_vals = np.unwrap(gt_vals_in_order)
        pred_range_vals = np.unwrap(pred_on_gt_vals)
    else:
        gt_range_vals = gt_vals_in_order
        pred_range_vals = pred_on_gt_vals
    gt_range = float(np.max(gt_range_vals) - np.min(gt_range_vals))
    pred_range = float(np.max(pred_range_vals) - np.min(pred_range_vals))
    art_range_error = float(abs(pred_range - gt_range))

    if gt_type == "revolute":
        # The axis may point either way, so the smaller error of the two signs counts
        diffs_direct = np.abs(((pred_on_gt_vals - gt_vals_in_order + np.pi) % (2*np.pi)) - np.pi)
        diffs_flipped = np.abs(((-pred_on_gt_vals - gt_vals_in_order + np.pi) % (2*np.pi)) - np.pi)
        art_state_error1 = float(np.mean(diffs_direct))
        art_state_error2 = float(np.mean(diffs_flipped))
        art_state_error = min(art_state_error1, art_state_error2)
        plot_pred_vals = pred_on_gt_vals if art_state_error1 <= art_state_error2 else -pred_on_gt_vals
    else:
        diffs_direct = np.abs(pred_on_gt_vals - gt_vals_in_order)
        diffs_flipped = np.abs(-pred_on_gt_vals - gt_vals_in_order)

        art_state_error_direct = float(np.mean(diffs_direct))
        art_state_error_flipped = float(np.mean(diffs_flipped))

        art_state_error = min(art_state_error_direct, art_state_error_flipped)
        plot_pred_vals = pred_on_gt_vals if art_state_error_direct <= art_state_error_flipped else -pred_on_gt_vals

    pred_plot_dict = {k: float(v) for k, v in zip(common_keys, plot_pred_vals.tolist())}
    gt_plot_dict = {k: float(v) for k, v in zip(common_keys, gt_vals_in_order.tolist())}

    if viz:
        os.makedirs(viz_dir, exist_ok=True)
        plot_pred_and_gt_states(
            pred_states=pred_plot_dict,
            gt_states=gt_plot_dict,
            gt_keys_sorted=common_keys,
            gt_type=gt_type,
            out_path=os.path.join(viz_dir, f"states_inter{interaction_id}_start{frame_start}.jpg"),
        )

    print("\nArticulation estimation:")
    if gt_type == "prismatic":
        print(f"\nType error: {art_type_error:.4f}, axis orientation error: {art_orientation_error:.4f} rad, "
              f"State error: {art_state_error:.4f} m, frames scored: {len(common_keys)}/{len(gt_keys_sorted)}")
    elif gt_type == "revolute":
        print(f"\nType error: {art_type_error:.4f}, axis orientation error: {art_orientation_error:.4f} rad, "
              f"axis position error: {art_position_error:.4f} m, "
              f"State error: {art_state_error:.4f} rad, frames scored: {len(common_keys)}/{len(gt_keys_sorted)}")

    return (gt_type, art_type_error, art_orientation_error, art_position_error,
            art_position_error_line_line, art_range_error, art_state_error)

