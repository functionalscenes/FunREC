import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import open3d as o3d
from scipy.spatial.transform import Rotation as R

from funrec.utils.common import to_o3d_pcd
from funrec.utils.io import frame_keyed, num_to_framename
from funrec.utils.rigid_fit import RANSAC_MAX_ITERATIONS, run_superansac_rigid_body_transform


def available_threads(num_threads):
    """
    Number of threads for a configured `model.num_threads`.

    -1 stands for every CPU this process may run on; under a scheduler, those of the job.
    """
    if num_threads != -1:
        return num_threads
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def check_tracks_match_frames(config, frame_ids, num_track_frames):
    """
    Raise if the saved tracks were not computed on the frames `frame_ids`.

    The tracks are indexed by position in the frame list. Tracks of another frame sampling
    (a changed `frame_every`, or another interaction window) can have the
    same number of frames, and would then give poses under the wrong frame IDs.

    num_track_frames: number of frames of the loaded tracks
    """
    def describe(ids):
        ids = [int(i) for i in ids]
        return ", ".join(str(i) for i in ids[:2]) + (f", ... {ids[-1]}" if len(ids) > 2 else "")

    track_path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / "result.npz"
    with np.load(track_path) as track_data:
        track_frame_ids = track_data["frame_ids"].tolist() if "frame_ids" in track_data.files else None
    if track_frame_ids is not None and track_frame_ids != list(frame_ids):
        raise ValueError(
            f"The tracks in {track_path} were computed on frames {describe(track_frame_ids)} "
            f"({len(track_frame_ids)} frames), expected {describe(frame_ids)} ({len(frame_ids)} frames). "
            "Run the 3d_tracks and moving_tracks steps again with the current frame sampling."
        )
    if num_track_frames != len(frame_ids):
        raise ValueError(
            f"The tracks in {track_path} cover {num_track_frames} frames, expected {len(frame_ids)}. "
            "Run the 3d_tracks and moving_tracks steps again with the current frame sampling."
        )


def visibility_settings(config):
    """How `model.part_pose` uses the visibility scores of the tracker, checked.

    Returns a dict with
        min_visibility: a track takes part in the frames in which its score is at least this;
            None takes the tracker's own visibility (a score of at least 0.9).
        weight_by_visibility: a point pair counts in the rigid fit and in the pose graph with the
            product of its two scores.
        order_by_visibility: the rigid fit receives the point pairs in order of that product,
            highest first, and SupeRansac's PROSAC sampler tries them in this order.
    The defaults do not read the scores.
    """
    cfg = config["model"]["part_pose"]
    min_visibility = cfg.get("min_visibility")
    if min_visibility is not None and not 0.0 <= min_visibility <= 1.0:
        raise ValueError(f"model.part_pose.min_visibility is {min_visibility}; it must lie in [0, 1] or be null.")
    return {
        "min_visibility": min_visibility,
        "weight_by_visibility": bool(cfg.get("weight_by_visibility", False)),
        "order_by_visibility": bool(cfg.get("order_by_visibility", False)),
    }


def extract_3d3d_corrs(moving_coords, moving_visibs, s, t, drop_nan=True, exclude=None, return_index=False):
    """
    moving_coords: (T, N, 3) float
    moving_visibs: (T, N) bool or {0,1} or float confidences
    s, t: int frame indices
    exclude: optional (N,) bool, tracks to leave out of this pair

    Returns:
      P_s: (M, 3) points from frame s
      P_t: (M, 3) corresponding points from frame t
      idx: with `return_index`, (M,) track indices kept (P_s[i] <-> P_t[i] is track idx[i])
    """
    vs = moving_visibs[s].astype(bool)
    vt = moving_visibs[t].astype(bool)
    mask = vs & vt  # visible in both frames
    if exclude is not None:
        mask &= ~exclude

    if drop_nan:
        finite_s = np.isfinite(moving_coords[s]).all(axis=1)
        finite_t = np.isfinite(moving_coords[t]).all(axis=1)
        mask &= finite_s & finite_t

    idx = np.nonzero(mask)[0]
    P_s = moving_coords[s, idx, :]
    P_t = moving_coords[t, idx, :]
    return (P_s, P_t, idx) if return_index else (P_s, P_t)


def find_stationary_tracks(
    coords,                         # (T, N, 3)
    visibs,                         # (T, N)
    pairs,                          # list of (s, t) frame-index pairs
    static_thr=0.01,
    moving_thr=0.03,
    min_moving_fraction=0.5,
    min_moving_tracks=3,
    max_stationary_fraction=0.3,
    max_iterations=3,
):
    """
    Find tracks that stay in place while the rest of the track set moves.

    Two things are detected:

      - Motion pairs: frame pairs in which most of the moving tracks seen in both frames move by
        more than `moving_thr`. A moving track is one that moves by more than `moving_thr` in at
        least one pair, so tracks that never move do not take part in this vote.
      - Stationary tracks: tracks that move by less than `static_thr` in more than
        `max_stationary_fraction` of the motion pairs they are seen in. They are removed from
        the vote and the motion pairs are recomputed, up to `max_iterations` times.

    Returns:
        stationary:       (N,) bool, tracks to drop altogether
        pair_stationary:  (P, N) bool, tracks that do not move in a motion pair (all False for
                          the other pairs); they can be left out of the fit of that pair
    """
    coords = np.asarray(coords)
    seen = np.asarray(visibs).astype(bool) & np.isfinite(coords).all(axis=-1)
    num_tracks = coords.shape[1]
    if len(pairs) == 0 or num_tracks == 0:
        return np.zeros(num_tracks, dtype=bool), np.zeros((len(pairs), num_tracks), dtype=bool)

    s_idx = np.array([p[0] for p in pairs])
    t_idx = np.array([p[1] for p in pairs])
    covisible = seen[s_idx] & seen[t_idx]                                    # (P, N)
    displacement = np.zeros(covisible.shape, dtype=np.float32)
    chunk = 256  # pairs per block, bounds the memory of the (pairs, tracks, 3) differences
    for start in range(0, len(pairs), chunk):
        block = slice(start, start + chunk)
        displacement[block] = np.linalg.norm(
            np.nan_to_num(coords[t_idx[block]] - coords[s_idx[block]]), axis=-1
        )
    displacement[~covisible] = 0.0
    moved = displacement >= moving_thr
    still = covisible & (displacement < static_thr)

    keep = np.ones(num_tracks, dtype=bool)
    motion_pair = np.zeros(len(pairs), dtype=bool)
    for _ in range(max_iterations):
        moving_tracks = moved.any(axis=0) & keep
        num_seen = (covisible & moving_tracks).sum(axis=1)
        num_moved = (moved & moving_tracks).sum(axis=1)
        motion_pair = num_moved >= np.maximum(min_moving_tracks, min_moving_fraction * num_seen)
        if not motion_pair.any():
            break
        num_motion_pairs = covisible[motion_pair].sum(axis=0)
        num_still = still[motion_pair].sum(axis=0)
        newly_stationary = keep & (num_still > max_stationary_fraction * num_motion_pairs)
        if not newly_stationary.any():
            break
        keep &= ~newly_stationary

    pair_stationary = still & motion_pair[:, None]
    return ~keep, pair_stationary


def articulation_motion(articulation_type, axis, pivot, state_change):
    """
    4x4 rigid motion of the part for a change of its state: a rotation by `state_change`
    radians about the hinge (revolute) or a translation by `state_change` metres along the
    axis (prismatic).
    """
    axis = np.asarray(axis, dtype=np.float64)
    T = np.eye(4)
    if articulation_type == "revolute":
        T[:3, :3] = R.from_rotvec(axis * state_change).as_matrix()
        T[:3, 3] = (np.eye(3) - T[:3, :3]) @ np.asarray(pivot, dtype=np.float64)
    else:
        T[:3, 3] = axis * state_change
    return T


def continuous_states(states, articulation_type, linked=None):
    """
    States of consecutive frames as a continuous sequence.

    The pose graph determines the angle of a revolute part up to full turns, and a solve leaves
    every frame on the turn its initial value was nearest to. The first state is kept, and every
    later one is moved by full turns to within half a turn of the state before it, so a part
    that opens further than 180 degrees keeps one continuous trajectory.

    linked: optional (T,) bool, the frames whose state is measured. Only they are compared with
            each other: the other frames sit wherever the prior between their neighbours put
            them, which is on a path to the wrong turn if the neighbours were a turn apart.
            They get the correction of the linked frames around them, in proportion to their
            position between the two (so they stay as they are when those are not moved).

    Prismatic states are returned as they are.
    """
    states = np.asarray(states, dtype=np.float64)
    if articulation_type != "revolute":
        return states
    linked_frames = np.arange(len(states)) if linked is None else np.flatnonzero(linked)
    if len(linked_frames) == 0:
        return states
    correction = np.unwrap(states[linked_frames]) - states[linked_frames]
    return states + np.interp(np.arange(len(states)), linked_frames, correction)


def pivot_nearest_to_points(pivot, axis, points):
    """
    The point of the hinge line that is nearest to the centroid of `points`.

    Any point of the hinge line describes the same rotation, and the pose graph leaves the
    position of the pivot along the axis undetermined. Moving it next to the part gives the
    same pivot for the same hinge and a point that can be shown as the hinge location.

    pivot: (3,) a point on the hinge line, axis: (3,) its direction, points: (N, 3)
    """
    pivot = np.asarray(pivot, dtype=np.float64)
    axis = np.asarray(axis, dtype=np.float64)
    axis = axis / np.linalg.norm(axis)
    centroid = np.asarray(points, dtype=np.float64).reshape(-1, 3).mean(axis=0)
    return pivot + ((centroid - pivot) @ axis) * axis


def pair_fit_rms(T_fit, information, T_model):
    """
    RMS distance (metres) between the positions two rigid motions give to the points of a pair fit.

    `information` is the 6x6 matrix returned with the fit `T_fit`: the sum over the fitted
    points y of G^T G with G = [-[y]x | I]. The second moments of the points are recovered from
    it, so the distance is exact for motions of any size:
        mean_k |T_model T_fit^-1 y_k - y_k|^2 = trace(M W M^T) / n,   M = [R_err - I | t_err]
    where W = sum_k [y_k; 1] [y_k; 1]^T and n is the number of points.
    """
    information = np.asarray(information, dtype=np.float64)
    a = information[:3, :3]
    b = information[:3, 3:]
    W = np.zeros((4, 4))
    W[:3, :3] = 0.5 * np.trace(a) * np.eye(3) - a
    W[:3, 3] = W[3, :3] = (b[2, 1], b[0, 2], b[1, 0])
    W[3, 3] = np.trace(information[3:, 3:]) / 3.0

    T_err = np.asarray(T_model, dtype=np.float64) @ np.linalg.inv(T_fit)
    M = np.hstack([T_err[:3, :3] - np.eye(3), T_err[:3, 3:4]])
    return float(np.sqrt(max(np.trace(M @ W @ M.T), 0.0) / max(W[3, 3], 1e-12)))


def relative_state_from_transform(T, axis, articulation_type):
    """
    State change described by a rigid transform between two frames, given the articulation axis:
    the rotation angle about the axis (revolute, radians) or the translation along it (prismatic).
    """
    axis = np.asarray(axis, dtype=np.float64)
    if articulation_type == "revolute":
        return float(R.from_matrix(T[:3, :3]).as_rotvec() @ axis)
    return float(T[:3, 3] @ axis)


def largest_linked_group(num_frames, edges):
    """
    Frames of the largest group that the frame pairs in `edges` connect.

    Returns:
        (num_frames,) bool
    """
    parent = list(range(num_frames))

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    for s, t in edges:
        parent[find(s)] = find(t)
    roots = np.array([find(a) for a in range(num_frames)], dtype=int)
    if num_frames == 0:
        return np.zeros(0, dtype=bool)
    return roots == np.bincount(roots, minlength=num_frames).argmax()


def extrapolate_end_steps(states, linked, max_frames):
    """
    State changes for the frame steps before the first and after the last linked frame.

    The frames outside the linked group have no measured state. Where at most `max_frames`
    of them sit at an end of the sequence, they continue with the state change per frame
    between the two linked frames next to that end, provided those are at most `max_frames`
    apart. Longer runs are left alone: nothing says for how long the part kept moving.

    states: (T,) states, linked: (T,) bool (see `largest_linked_group`)

    Returns:
        dict {step index k: state change from frame k to frame k+1}
    """
    states = np.asarray(states, dtype=np.float64)
    num_frames = len(states)
    linked_idx = np.flatnonzero(linked)
    changes = {}
    if len(linked_idx) < 2:
        return changes
    first, second = linked_idx[0], linked_idx[1]
    if 1 <= first <= max_frames and second - first <= max_frames:
        rate = (states[second] - states[first]) / (second - first)
        changes.update({int(k): float(rate) for k in range(first)})
    last, before_last = linked_idx[-1], linked_idx[-2]
    if 1 <= num_frames - 1 - last <= max_frames and last - before_last <= max_frames:
        rate = (states[last] - states[before_last]) / (last - before_last)
        changes.update({int(k): float(rate) for k in range(last, num_frames - 1)})
    return changes


def part_pose_diagnostics(
    states,                 # (T,) estimated states: radians (revolute) or metres (prismatic)
    axis,                   # (3,) estimated articulation axis
    articulation_type,
    measurements,           # list of (s, t, T_st): rigid fits between frame indices s < t
    step_measured,          # (T-1,) bool: frames k and k+1 have a rigid fit
    graph_edges=None,       # list of (s, t): frame pairs whose fits the first solve of the pose graph kept
    state_tolerance=None,
    min_state_range=None,
    max_unobserved_fraction=0.2,
    pivot_distance=None,    # distance (m) from the hinge to the centroid of the tracks of the part (revolute)
    max_pivot_distance=1.0,
    loop_stride=None,       # fits between frames at least this many frames apart close loops over the chain
    max_unconfirmed_steps=9,
):
    """
    Checks of an estimated state trajectory that need no reference.

    The states are only measured as far as the rigid fits of the frame pairs in `graph_edges` connect
    the frames. Frames that no fit links to the largest connected group of frames get their
    state from a prior alone. The result is flagged as suspect when
      - the first frame is one of them: the state there is 0 by definition, so the offset of
        the whole trajectory is then not measured,
      - more than `max_unobserved_fraction` of the frames are,
      - the states change by less than `min_state_range` although they were estimated from
        moving tracks,
      - the hinge lies more than `max_pivot_distance` metres from the tracks of the part
        (`pivot_distance`, revolute only), or
      - more than `max_unconfirmed_steps` consecutive frame steps are unconfirmed. A frame step is
        unconfirmed when at least 3 fits between frames `loop_stride` or more apart span it and
        `graph_edges` holds none of them.

    Reported in addition:
      - the share of the fits between non-adjacent frames whose state change (see
        `relative_state_from_transform`) differs from the estimated one by more than
        `state_tolerance`.
      - the state of the last frame relative to the first. It is near 0 when the part is brought
        back to where it started, and says nothing about a part that is left open.

    `state_tolerance` and `min_state_range` default to 5 degrees (revolute) / 2 cm (prismatic).

    Returns a dict with JSON-serialisable values:
        num_unmeasured_steps, unobserved_frames (frame indices), first_frame_observed,
        state_range, end_state_offset, inconsistent_pair_fraction, pivot_distance (None without a hinge),
        longest_unconfirmed_run (None without `loop_stride`), suspect, reasons
    """
    states = np.asarray(states, dtype=np.float64)
    step_measured = np.asarray(step_measured, dtype=bool)
    num_frames = len(states)
    revolute = articulation_type == "revolute"
    if state_tolerance is None:
        state_tolerance = np.deg2rad(5.0) if revolute else 0.02
    if min_state_range is None:
        min_state_range = np.deg2rad(5.0) if revolute else 0.02
    if graph_edges is None:
        graph_edges = [(s, t) for s, t, _ in measurements]

    in_largest_group = largest_linked_group(num_frames, graph_edges)

    deviations = np.array([
        abs(relative_state_from_transform(T, axis, articulation_type) - (states[t] - states[s]))
        for s, t, T in measurements if t - s > 1
    ])
    if revolute:
        deviations = np.abs((deviations + np.pi) % (2 * np.pi) - np.pi)
    inconsistent_pair_fraction = float(np.mean(deviations > state_tolerance)) if len(deviations) else 0.0

    state_range = float(states.max() - states.min()) if num_frames else 0.0

    longest_unconfirmed_run = None
    if loop_stride is not None:
        kept = set(graph_edges)
        num_spanning = np.zeros(max(num_frames - 1, 0), dtype=int)
        num_kept = np.zeros_like(num_spanning)
        for s, t, _ in measurements:
            if t - s >= loop_stride:
                num_spanning[s:t] += 1
                num_kept[s:t] += (s, t) in kept
        longest_unconfirmed_run = run = 0
        for unconfirmed in (num_spanning >= 3) & (num_kept == 0):
            run = run + 1 if unconfirmed else 0
            longest_unconfirmed_run = max(longest_unconfirmed_run, run)

    reasons = []
    if num_frames and not in_largest_group[0]:
        reasons.append("the first frame is not connected to the other frames by any measurement")
    if np.count_nonzero(~in_largest_group) > max_unobserved_fraction * num_frames:
        reasons.append("many frames are not connected to the other frames by any measurement")
    if state_range < min_state_range:
        reasons.append("the estimated states hardly change")
    if pivot_distance is not None and pivot_distance > max_pivot_distance:
        reasons.append(f"the hinge is {pivot_distance:.1f} m away from the tracks of the part")
    if longest_unconfirmed_run is not None and longest_unconfirmed_run > max_unconfirmed_steps:
        reasons.append(
            f"no fit between distant frames agrees with the others across {longest_unconfirmed_run} consecutive frame steps")

    return {
        "num_unmeasured_steps": int(np.count_nonzero(~step_measured)),
        "unobserved_frames": [int(i) for i in np.flatnonzero(~in_largest_group)],
        "first_frame_observed": bool(num_frames and in_largest_group[0]),
        "state_range": state_range,
        "end_state_offset": float(states[-1] - states[0]) if num_frames else 0.0,
        "inconsistent_pair_fraction": inconsistent_pair_fraction,
        "pivot_distance": None if pivot_distance is None else float(pivot_distance),
        "longest_unconfirmed_run": longest_unconfirmed_run,
        "suspect": len(reasons) > 0,
        "reasons": reasons,
    }


def estimate_prismatic_params_LS(
    tracks,            # shape (T, N, 3)
    mask=None,         # bool mask of shape (T, N), True = observed; None: all are
    normalize_d0=True  # True: d[0] = 0; False: zero mean over time
):
    """
    Joint least-squares estimate of a global prismatic axis and per-timestep displacements.

    The model is p_{t,i} = c_i + (u_i + d_t) * axis for the position of track i in frame t.

    Returns:
        axis: (3,) unit vector, in the dominant direction of the motion
        d:    (T,) displacement per timestep
        c:    (N, 3) anchor per track, orthogonal to the axis
        u:    (N,) constant offset per track along the axis
    """
    T, N, _ = tracks.shape
    if mask is None:
        mask = np.ones((T, N), dtype=bool)

    # 1) Per-track time means μ_i over the observed frames
    mu = np.zeros((N, 3), dtype=np.float64)
    for i in range(N):
        m_i = mask[:, i]
        if not np.any(m_i):
            raise ValueError(f"Track {i} has no observations.")
        mu[i] = tracks[m_i, i].mean(axis=0)

    # 2) Center each track by its μ_i
    centered_list = []
    for t in range(T):
        m_t = mask[t]
        if np.any(m_t):
            centered_list.append(tracks[t, m_t] - mu[m_t])
    if len(centered_list) == 0:
        raise ValueError("No observed data after masking.")
    X = np.vstack(centered_list)  # shape (sum_t |obs_t|, 3)

    # 3) The axis is the principal component: the right-singular vector of the largest singular value
    _, _, Vt = np.linalg.svd(X, full_matrices=False)
    axis = Vt[0]
    axis = axis / np.linalg.norm(axis)

    # Axis direction: displacements increase on average over time
    num = 0.0
    den = 0
    for t in range(T - 1):
        m_pair = mask[t] & mask[t+1]
        if np.any(m_pair):
            delta = tracks[t+1, m_pair] - tracks[t, m_pair]
            num += np.dot(delta.mean(axis=0), axis)
            den += 1
    if den > 0 and num < 0:
        axis = -axis

    # 4) Per-timestep displacements d_t = mean_i ( (p_{t,i} - μ_i)·axis ) over observed tracks
    d = np.zeros(T, dtype=np.float64)
    for t in range(T):
        m_t = mask[t]
        if np.any(m_t):
            proj = (tracks[t, m_t] - mu[m_t]) @ axis
            d[t] = proj.mean()
        else:
            d[t] = np.nan

    # Timesteps without an observation are interpolated
    if np.isnan(d).any():
        good = ~np.isnan(d)
        if good.sum() < 2:
            raise ValueError("Not enough observed timesteps to estimate displacements.")
        d = np.interp(np.arange(T), np.flatnonzero(good), d[good])

    # Axis sign: the dominant motion direction is positive
    diffs = np.diff(d)
    pos_sum = np.nansum(np.clip(diffs, 0, np.inf))
    neg_sum = -np.nansum(np.clip(diffs, -np.inf, 0))

    if pos_sum < neg_sum:
        axis = -axis
        d = -d

    # Gauge: d[0] = 0 or zero mean
    if normalize_d0:
        d = d - d[0]
    else:
        d = d - d.mean()

    # 5) Per-track offsets along the axis u_i = μ_i·axis and anchors c_i = μ_i - u_i axis
    u = mu @ axis
    c = mu - np.outer(u, axis)

    return axis, d, c, u


def _orthonormal_basis_perp(a):
    """Unit vectors u, v that complete the axis a to a right-handed orthonormal basis {u, v, a}."""
    a = a / np.linalg.norm(a)
    # pick a vector not parallel to a
    tmp = np.array([1.0, 0.0, 0.0]) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(a, tmp)
    u /= np.linalg.norm(u)
    v = np.cross(a, u)
    return u, v


def _project_to_plane(vec, a):
    return vec - np.dot(vec, a) * a


def estimate_revolute_params_LS(
    tracks,            # shape (T, N, 3)
    mask=None,         # bool mask of shape (T, N), True = observed; None: all are
    normalize_theta0=True  # True: theta[0] = 0; False: zero mean over time
):
    """
    Joint LS estimate for a single revolute joint shared by all tracks.

    Returns:
        a:      (3,) unit axis, of either sign; the angles follow it
        o:      (3,) point on the axis, the mean of the per-track means
        theta:  (T,) rotation angle per timestep
        h:      (N,) coordinate per track along the axis
        r:      (N, 3) reference radial vector per track, orthogonal to a: the one at t=0, or the mean
                over the observed timesteps where t=0 is not observed
    """
    T, N, _ = tracks.shape
    if mask is None:
        mask = np.ones((T, N), dtype=bool)

    # 1) Per-track time means μ_i over observed frames
    mu = np.zeros((N, 3), dtype=np.float64)
    for i in range(N):
        m_i = mask[:, i]
        if not np.any(m_i):
            raise ValueError(f"Track {i} has no observations.")
        mu[i] = tracks[m_i, i].mean(axis=0)

    # 2) Axis direction a from PCA of centered data (p_{t,i} - μ_i)
    centered = []
    for t in range(T):
        m_t = mask[t]
        if np.any(m_t):
            centered.append(tracks[t, m_t] - mu[m_t])
    X = np.vstack(centered)  # (M,3)
    # smallest singular vector is plane normal -> axis
    _, S, Vt = np.linalg.svd(X, full_matrices=False)
    a = Vt[-1]
    a = a / np.linalg.norm(a)

    # 3) Pivot o: the mean of μ_i
    o = mu.mean(axis=0)

    # 4) Decompose observations: along-axis and in-plane parts
    # h_{t,i}, q_{t,i}
    h_ti = np.full((T, N), np.nan, dtype=np.float64)
    q_ti = np.full((T, N, 3), np.nan, dtype=np.float64)
    for t in range(T):
        m_t = mask[t]
        if not np.any(m_t):
            continue
        delta = tracks[t, m_t] - o  # (n_t,3)
        h_ti[t, m_t] = delta @ a
        q_ti[t, m_t] = delta - np.outer(h_ti[t, m_t], a)

    # Per-track constant h_i
    h = np.nanmean(h_ti, axis=0)

    # Reference radial vectors r_i (⊥ a)
    r = np.zeros((N, 3), dtype=np.float64)
    for i in range(N):
        if mask[0, i]:
            r[i] = q_ti[0, i]
        else:
            qi_obs = q_ti[:, i]
            r[i] = np.nanmean(qi_obs, axis=0)
        # Ensure orthogonal to a
        r[i] = _project_to_plane(r[i], a)

    # Tracks on the axis (r_i near zero) do not take part in the angle fit
    valid_i = np.linalg.norm(r, axis=1) > 1e-8

    # 5) Compute per-timestep rotation angles via 2D Procrustes on the plane ⟂ a
    u, v = _orthonormal_basis_perp(a)
    # 2D coords of r_i
    Rx = r @ u
    Ry = r @ v

    theta = np.full(T, np.nan, dtype=np.float64)
    for t in range(T):
        m_t = mask[t] & valid_i
        if not np.any(m_t):
            continue
        qt = q_ti[t, m_t]  # (k,3)
        Xp = qt @ u
        Yp = qt @ v
        # LS single-angle fit between (Rx,Ry) -> (Xp,Yp)
        x, y = Rx[m_t], Ry[m_t]
        xp, yp = Xp, Yp
        c = np.sum(x * xp + y * yp)
        s = np.sum(x * yp - y * xp)
        theta[t] = np.arctan2(s, c)

    # Timesteps without an observation are interpolated
    good = ~np.isnan(theta)
    if good.sum() == 0:
        raise ValueError("No timesteps have enough observations to estimate angles.")
    if good.sum() < T:
        theta = np.interp(np.arange(T), np.flatnonzero(good), theta[good])

    # Continuous across +/-pi
    theta = np.unwrap(theta)

    # Gauge: theta[0] = 0 or zero mean
    if normalize_theta0:
        theta = theta - theta[0]
    else:
        theta = theta - theta.mean()

    return a, o, theta, h, r


def weighted_rigid_fit(source, target, weights):
    """(4, 4) rigid motion that takes the (N, 3) points `source` to `target` with the least sum of
    weighted squared distances."""
    weights = weights / weights.sum()
    source_mean, target_mean = weights @ source, weights @ target
    U, _, Vt = np.linalg.svd((source - source_mean).T @ ((target - target_mean) * weights[:, None]))
    T = np.eye(4)
    T[:3, :3] = Vt.T @ np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T[:3, 3] = target_mean - T[:3, :3] @ source_mean
    return T


def weighted_information_matrix(points, weights):
    """(6, 6) information matrix of a rigid fit, rotation first, in which each of the (N, 3) target
    points counts with its weight (see `pair_fit_rms`)."""
    sx, sy, sz = weights @ points
    cross = np.array([[0.0, -sz, sy], [sz, 0.0, -sx], [-sy, sx, 0.0]])
    info = np.zeros((6, 6))
    info[:3, :3] = (weights @ (points ** 2).sum(axis=1)) * np.eye(3) - np.einsum("n,ni,nj->ij", weights, points, points)
    info[:3, 3:] = cross
    info[3:, :3] = cross.T
    info[3:, 3:] = weights.sum() * np.eye(3)
    return info


# Rounds of the weighted refit: inliers of the last fit, then the fit to them
WEIGHTED_REFITS = 3


def part_pose_estimation(kpts1_xyz, kpts2_xyz, config, compute_info_matrix=True, weights=None):
    """
    Robust rigid fit between the positions of the part's points in two frames.

    Args:
        kpts1_xyz, kpts2_xyz: (N, 3) positions in the two frames. SupeRansac's PROSAC sampler
            tries the first ones first.
        weights: (N,) weight of each point pair, or None. With weights, the robust fit is followed
            by weighted least-squares fits to its inliers, and the information matrix counts
            every inlier with its weight.

    Returns:
        success, (4, 4) transformation first -> second frame, (6, 6) information matrix (the
        identity without `compute_info_matrix`).
    """
    assert len(kpts1_xyz) == len(kpts2_xyz)
    if len(kpts1_xyz) < 3:
        return False, np.eye(4), None

    part_pose_cfg = config["model"]["part_pose"]
    max_distance = part_pose_cfg["max_correspondence_distance"]

    T, mask = run_superansac_rigid_body_transform(
        np.hstack((kpts1_xyz, kpts2_xyz)),
        inlier_thr=max_distance,
        max_iterations=part_pose_cfg.get("ransac_max_iterations", RANSAC_MAX_ITERATIONS))
    if not np.any(mask):
        return False, np.eye(4), np.eye(6)

    if weights is not None:
        def inliers_of(T):
            residuals = np.linalg.norm(kpts1_xyz @ T[:3, :3].T + T[:3, 3] - kpts2_xyz, axis=1)
            return residuals < max_distance

        for _ in range(WEIGHTED_REFITS):
            inliers = inliers_of(T)
            if inliers.sum() < 3 or weights[inliers].sum() <= 0:
                break
            T = weighted_rigid_fit(kpts1_xyz[inliers], kpts2_xyz[inliers], weights[inliers])
        inliers = inliers_of(T)
        if inliers.sum() < 3:
            return False, np.eye(4), None
        info = weighted_information_matrix(kpts2_xyz[inliers], weights[inliers]) if compute_info_matrix else np.eye(6)
        return True, T, info

    info = np.eye(6)
    if compute_info_matrix:
        info = o3d.pipelines.registration.get_information_matrix_from_point_clouds(
            to_o3d_pcd(kpts1_xyz), to_o3d_pcd(kpts2_xyz), max_distance, T)

    return True, T, info


def T_to_quat_trans(T):
    """Quaternion (x, y, z, w) and translation of a (4, 4) transformation."""
    return R.from_matrix(T[:3, :3]).as_quat(), T[:3, 3]


def quat_trans_to_matrix(quat, trans):
    """
    Convert quaternion (x,y,z,w) and translation (x,y,z) into a 4x4 transformation matrix.
    """
    rotation_matrix = R.from_quat(quat).as_matrix()
    transformation_matrix = np.eye(4)
    transformation_matrix[:3, :3] = rotation_matrix
    transformation_matrix[:3, 3] = trans
    return transformation_matrix


def save_part_poses(config, frame_ids, optimized_poses, optimized_states, articulation_params, diagnostics=None):
    """
    Save the articulation, the state and the pose of the part in every frame to part_poses.json,
    with zero-padded frame IDs as keys.

    Args:
        config: pipeline config.
        frame_ids (list[int]): Frame IDs.
        optimized_poses (list[np.ndarray]): (4, 4) part poses, `T_part_world`.
        optimized_states (list[float]): States, radians (revolute) or metres (prismatic).
        articulation_params (ArticulationParams): Joint type, axis and pivot.
        diagnostics (dict, optional): Reference-free checks of the result, stored as given.
    """
    assert len(frame_ids) == len(optimized_poses) == len(optimized_states)

    pose_dict = {}
    pose_dict["articulation_type"] = articulation_params.type
    pose_dict["articulation_axis"] = articulation_params.axis.tolist()

    if articulation_params.type == "revolute":
        pose_dict["articulation_pivot"] = articulation_params.pivot.tolist()

    # Range of the states seen in the clip, in the unit of "state" (radians or metres).
    pose_dict["motion_range"] = [float(min(optimized_states)), float(max(optimized_states))]

    if diagnostics is not None:
        pose_dict["diagnostics"] = diagnostics

    pose_dict["poses"] = {}
    for frame_id, pose, state in zip(frame_ids, optimized_poses, optimized_states):
        pose_dict["poses"][num_to_framename(frame_id)] = {"state": state, "T_part_world": pose.tolist()}

    path = Path(config["output"]["output_dir"]) / config["output"]["part_poses"] / "part_poses.json"
    with open(path, "w") as f:
        json.dump(pose_dict, f, indent=2)


def plot_states(config):
    """
    Plot the articulation state vs frame number and save the figure.
    If articulation_type == 'revolute', converts radians to degrees.
    Marks and annotates the max/min state values with padding to avoid cropping.
    """
    save_path = Path(config["output"]["output_dir"]) / config["output"]["part_poses"]
    with open(save_path / "part_poses.json", "r") as f:
        data = json.load(f)

    art_type = data.get("articulation_type", "prismatic")
    poses = frame_keyed(data["poses"], source=str(save_path / "part_poses.json"))

    frames = sorted(poses)
    states = [float(poses[k].get("state", np.nan)) for k in frames]

    # Convert to degrees if revolute
    if art_type == "revolute":
        states = np.degrees(states)
        ylabel = "state (degrees)"
    else:
        ylabel = "state (linear units)"

    # Create figure
    plt.figure(figsize=(5, 4))
    plt.plot(frames, states, marker="o", linewidth=1.5, markersize=3)
    plt.title(f"{art_type.capitalize()} articulation")
    plt.xlabel("frame")
    plt.ylabel(ylabel)
    plt.grid(True)

    # Compute y-limits with padding
    y_min, y_max = np.min(states), np.max(states)
    y_pad = 0.05 * (y_max - y_min if y_max != y_min else 1)
    plt.ylim(y_min - y_pad, y_max + y_pad)

    # Find and mark max/min values
    max_idx = np.argmax(states)
    min_idx = np.argmin(states)
    max_frame, max_val = frames[max_idx], states[max_idx]
    min_frame, min_val = frames[min_idx], states[min_idx]

    plt.scatter([max_frame], [max_val], color="red", s=25, zorder=3)
    plt.scatter([min_frame], [min_val], color="blue", s=25, zorder=3)

    # Text alignment that keeps the labels inside the plot
    def text_alignment(frame_idx, frames):
        if frame_idx > len(frames) * 0.8:
            return "right", (-5, 8)
        else:
            return "left", (5, 8)

    ha_max, offset_max = text_alignment(max_idx, frames)
    ha_min, offset_min = text_alignment(min_idx, frames)

    plt.annotate(
        f"max: {max_val:.3f}",
        xy=(max_frame, max_val),
        xytext=offset_max,
        textcoords="offset points",
        color="red",
        fontsize=9,
        ha=ha_max,
    )
    plt.annotate(
        f"min: {min_val:.3f}",
        xy=(min_frame, min_val),
        xytext=(offset_min[0], -12),
        textcoords="offset points",
        color="blue",
        fontsize=9,
        ha=ha_min,
    )

    plt.tight_layout()

    save_path.mkdir(parents=True, exist_ok=True)
    out_file = save_path / "state_plot.jpg"
    plt.savefig(out_file, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"[*] State plot saved to {out_file}")
