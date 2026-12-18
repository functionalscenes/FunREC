import json
import os
from pathlib import Path

import numpy as np
import open3d as o3d
from scipy.optimize import least_squares
from scipy.spatial.distance import cdist

SELECTION_REPORT_NAME = "selection.json"

_DISTINCT_COLORS = np.array([
    [1.0, 0.0, 0.0],    # red
    [0.0, 0.5, 1.0],    # blue
    [0.0, 0.8, 0.2],    # green
    [1.0, 0.6, 0.0],    # orange
    [0.6, 0.0, 0.8],    # purple
    [0.0, 0.8, 0.8],    # cyan
    [0.9, 0.9, 0.0],    # yellow
    [1.0, 0.0, 0.6],    # magenta/pink
    [0.4, 0.3, 0.0],    # brown
    [0.0, 0.4, 0.0],    # dark green
    [0.0, 0.0, 0.6],    # navy
    [0.8, 0.4, 0.6],    # mauve
], dtype=np.float64)


def save_clustered_tracks(
    moving_tracks: np.ndarray,
    labels: np.ndarray,
    timesteps: list[int],
    save_dir: str,
    noise_label: int = -1,
    noise_color=(0.5, 0.5, 0.5),
    visibs: np.ndarray | None = None,  # optional (T, N)
    *,
    moving_cluster_id: int | None = None,
    selected_color: tuple[float, float, float] = (1.0, 0.0, 0.0),
    others_gray: tuple[float, float, float] = (0.7, 0.7, 0.7),
):
    """
    Saves:
      1) All-clusters PLY (each cluster in its own colour; noise in noise_color).
      2) If moving_cluster_id is provided: a HIGHLIGHT PLY with ALL visible points:
         - points in the selected cluster = selected_color
         - all other points (including noise) = others_gray
    """
    assert moving_tracks.ndim == 3 and moving_tracks.shape[2] == 3, "moving_tracks must be (T, N, 3)"
    T, N, _ = moving_tracks.shape
    if len(labels) != N:
        raise ValueError(f"labels length ({len(labels)}) must match number of tracks ({N})")

    os.makedirs(save_dir, exist_ok=True)
    labels = np.asarray(labels)
    n_colors = len(_DISTINCT_COLORS)

    for timestep in timesteps:
        if not (0 <= timestep < T):
            raise ValueError(f"timestep must be in [0, {T-1}], got {timestep}")

        pts_all = moving_tracks[timestep].astype(np.float64)

        # Visibility
        if visibs is not None:
            vis_mask = (visibs[timestep] > 0)
        else:
            vis_mask = np.ones(N, dtype=bool)

        # -------------------
        # 1) All-clusters PLY
        # -------------------
        pts = pts_all[vis_mask]
        lbls = labels[vis_mask]

        colors = np.zeros((len(lbls), 3), dtype=np.float64)
        for i, lab in enumerate(lbls):
            if lab == noise_label:
                colors[i] = np.array(noise_color, dtype=np.float64)
            else:
                colors[i] = _DISTINCT_COLORS[int(lab) % n_colors]

        pcd_all = o3d.geometry.PointCloud()
        pcd_all.points = o3d.utility.Vector3dVector(pts)
        pcd_all.colors = o3d.utility.Vector3dVector(colors)

        out_all = os.path.join(save_dir, f"clustered_t{timestep:04d}.ply")
        o3d.io.write_point_cloud(out_all, pcd_all)
        print(f"Saved: {out_all}")

        # ---------------------------------------------------------------
        # 2) Highlight PLY: all visible points; selected in color, others gray
        # ---------------------------------------------------------------
        if moving_cluster_id is not None:
            pts_hl = pts_all[vis_mask]
            lbls_hl = labels[vis_mask]

            colors_hl = np.tile(np.array(others_gray, dtype=np.float64), (pts_hl.shape[0], 1))
            sel_mask = (lbls_hl == moving_cluster_id)
            if np.any(sel_mask):
                colors_hl[sel_mask] = np.array(selected_color, dtype=np.float64)

            pcd_hl = o3d.geometry.PointCloud()
            pcd_hl.points = o3d.utility.Vector3dVector(pts_hl)
            pcd_hl.colors = o3d.utility.Vector3dVector(colors_hl)

            out_hl = os.path.join(save_dir, f"cluster_{moving_cluster_id}_highlight_t{timestep:04d}.ply")
            o3d.io.write_point_cloud(out_hl, pcd_hl)
            print(f"Saved: {out_hl}")

    print("All selected timesteps saved.")


def rodrigues_rot(P, n0, n1):
    """Rotate points with the rotation that takes the normal ``n0`` onto ``n1`` (Rodrigues' formula).

    Args:
        P: (N, 3) points, or a single point (3,).
        n0, n1: (3,) normals; they need not have unit length.

    Returns:
        (N, 3) rotated points. For parallel normals the points are returned as they are.
    """
    P = np.asarray(P)
    if P.ndim == 1:
        P = P[np.newaxis, :]

    n0 = n0 / np.linalg.norm(n0)
    n1 = n1 / np.linalg.norm(n1)
    k = np.cross(n0, n1)
    if np.linalg.norm(k) == 0:
        return P
    k = k / np.linalg.norm(k)
    theta = np.arccos(np.dot(n0, n1))

    along_axis = (k * P).sum(axis=1)
    return (P * np.cos(theta) + np.cross(k, P) * np.sin(theta)
            + k * along_axis[:, None] * (1 - np.cos(theta)))


class LineFitting:
    """Least-squares fit of a line to 3-D points."""

    def fit_line_least_squares(self, points):
        """
        Fit a 3D line to a set of points using least squares.

        Parameters:
            points (np.ndarray): Nx3 array of 3D points.

        Returns:
            point_on_line (np.ndarray): A point on the best-fit line (mean of input points).
            direction (np.ndarray): Unit direction vector of the best-fit line.
        """
        assert points.ndim == 2 and points.shape[1] == 3, "Expected Nx3 array of 3D points"

        # Step 1: Compute mean (a point on the line)
        point_on_line = np.mean(points, axis=0)

        # Step 2: Subtract mean
        centered = points - point_on_line

        # Step 3: PCA via SVD (main direction = first principal component)
        _, _, Vt = np.linalg.svd(centered)
        direction = Vt[0]  # First principal component

        # Normalize direction
        direction /= np.linalg.norm(direction)

        return direction, point_on_line


class CircleFitting:
    """Least-squares fit of a circle to 3-D points."""

    def fit_circle_least_squares(self, inlier_pts):
        """
        Refit the circle using least squares to minimize distance errors and recompute the axis.

        :param inlier_pts: Subset of points classified as inliers.
        :returns: Refined center, axis, and radius.
        """

        def residuals(params, x, y):
            """Compute residuals for least squares."""
            xc, yc, r = params
            return np.sqrt((x - xc) ** 2 + (y - yc) ** 2) - r

        # Estimate best-fitting plane using PCA
        mean_pts = np.mean(inlier_pts, axis=0)
        centered_pts = inlier_pts - mean_pts
        _, _, Vt = np.linalg.svd(centered_pts)
        refined_axis = Vt[2, :]  # Plane normal

        # Project points to XY plane in rotated frame
        inlier_pts_rot = rodrigues_rot(inlier_pts - mean_pts, refined_axis, [0, 0, 1])
        x_data, y_data = inlier_pts_rot[:, 0], inlier_pts_rot[:, 1]

        # Initial guess: center = mean, radius = mean distance to mean
        x0, y0 = np.mean(x_data), np.mean(y_data)
        r0 = np.mean(np.linalg.norm(inlier_pts_rot[:, :2] - [x0, y0], axis=1))
        initial_guess = [x0, y0, r0]

        result = least_squares(residuals, initial_guess, args=(x_data, y_data))

        # Get refined values
        refined_center_2d = np.array([result.x[0], result.x[1], 0])
        refined_radius = result.x[2]
        refined_center_3d = rodrigues_rot(refined_center_2d, [0, 0, 1], refined_axis)[0] + mean_pts

        return refined_center_3d, refined_axis, refined_radius


def compute_prismatic_states(translations, axis):
    """
    Computes the prismatic displacement state d_t for each timestep, assuming motion along a fixed axis.

    Parameters:
        translations (np.ndarray): (T, 3) array of 3D points (motion track).
        axis (np.ndarray): (3,) unit direction vector of translation.

    Returns:
        displacements (np.ndarray): (T,) array where d[0] = 0 and others are relative displacements.
        motion_range (float): Total motion range = max displacement - min displacement.
    """
    axis = axis / np.linalg.norm(axis)
    origin = translations[0]  # reference point at t=0
    relative = translations - origin  # shape (T, 3)
    displacements = np.dot(relative, axis)  # project onto axis
    motion_range = np.max(displacements) - np.min(displacements)
    return displacements, motion_range


def compute_revolute_states(translations, center, normal, radius):
    """
    Computes the angular motion range of an articulated object moving along a circular arc.

    Parameters:
    translations (np.ndarray): Nx3 array of 3D translation points.
    center (np.ndarray): Center of the fitted circle (shape (3,)).
    normal (np.ndarray): Normal vector of the circle's plane (shape (3,)), does not need to be unit length.
    radius (float): Radius of the circle.

    Returns:
    tuple: (angles, motion_range_rad, min_angle_point, max_angle_point)
        - angles (np.ndarray): Angles (in radians) of each projected point on the circle, relative to a reference axis.
        - motion_range_rad (float): The angular range of motion (in radians).
        - min_angle_point (np.ndarray): 3D point on the circle corresponding to min angle.
        - max_angle_point (np.ndarray): 3D point on the circle corresponding to max angle.
    """

    center = np.asarray(center)
    normal = normal / np.linalg.norm(normal)

    # Define a local basis in the plane of the circle
    ref_x = translations[0] - center
    ref_x -= np.dot(ref_x, normal) * normal  # ensure it's in the plane
    ref_x /= np.linalg.norm(ref_x)
    ref_y = np.cross(normal, ref_x)

    # Project each point onto the plane and compute its angle
    angles = []
    for p in translations:
        v = p - center
        v_proj = v - np.dot(v, normal) * normal  # project onto plane
        x_comp = np.dot(v_proj, ref_x)
        y_comp = np.dot(v_proj, ref_y)
        angle = np.arctan2(y_comp, x_comp)
        angles.append(angle)

    angles = np.unwrap(np.array(angles))  # unwrap to handle angle wrapping
    angle_min, angle_max = np.min(angles), np.max(angles)
    motion_range = angle_max - angle_min

    # Compute the 3D arc endpoints
    min_angle_point = center + radius * (np.cos(angle_min) * ref_x + np.sin(angle_min) * ref_y)
    max_angle_point = center + radius * (np.cos(angle_max) * ref_x + np.sin(angle_max) * ref_y)

    return angles, motion_range, min_angle_point, max_angle_point


def choose_cluster_by_motion(
    labels, moving_tracks, moving_visibs,
    min_tracks=5, agg='median', min_valid_steps=2, size_exponent=0.0
):
    """
    Select the cluster with the largest motion, weighted by cluster size ** size_exponent.

    The motion of a track is its average frame-to-frame displacement (only using
    steps where the track is visible at t-1 and t).

    Excludes:
      - noise (-1)
      - clusters with size < min_tracks
      - tracks with < min_valid_steps valid step pairs

    Args:
        labels         : (N_moving,)
        moving_tracks  : (T, N_moving, 3)
        moving_visibs  : (T, N_moving) bool/int
        min_tracks     : minimum tracks required per cluster
        agg            : 'median' | 'mean' aggregation across tracks
        min_valid_steps: per-track minimum valid step pairs to count it
        size_exponent  : 0 scores a cluster by its motion alone; 1 scores it by
                         the total motion of its tracks
    Returns:
        best_label (int) or None
    """

    vis = moving_visibs.astype(bool)                 # (T, N_moving)
    step = np.linalg.norm(moving_tracks[1:] - moving_tracks[:-1], axis=2)  # (T-1, N_moving)
    valid = vis[1:] & vis[:-1]                       # (T-1, N_moving)

    # Per-track score = average step length over valid steps (no NaN reductions here)
    sum_disp = (step * valid).sum(axis=0)            # (N_moving,)
    cnt_valid = valid.sum(axis=0)                    # (N_moving,)

    with np.errstate(invalid='ignore', divide='ignore'):
        per_track_scores = sum_disp / cnt_valid
    # Invalidate tracks with too few valid steps
    per_track_scores[cnt_valid < min_valid_steps] = np.nan

    best_label = None
    best_score = -np.inf
    best_size  = -1

    for lab in np.unique(labels):
        if lab == -1:
            continue  # exclude noise
        idx = (labels == lab)
        size = int(idx.sum())
        if size < min_tracks:
            continue

        scores_k = per_track_scores[idx]
        # keep only tracks with a valid score
        mask = ~np.isnan(scores_k)
        if not np.any(mask):
            continue

        score_k = np.median(scores_k[mask]) if agg == 'median' else np.mean(scores_k[mask])
        score_k = score_k * size ** size_exponent
        print(f"label id {lab}: score {score_k} ")
        # prefer higher score; tie-break by larger cluster
        if (score_k > best_score) or (np.isclose(score_k, best_score) and size > best_size):
            best_score = score_k
            best_size  = size
            best_label = lab

    return best_label


def choose_cluster_by_object_mask(
    instance_masks_per_frame,
    labels,
    moving_2d_tracks,
    moving_visibs,
    *,
    min_tracks: int = 5,
):
    """Select the cluster that overlaps the object masks most.

    The score of a cluster is the number of its visible track positions that project into
    an object mask, summed over the frames; in a frame with several instances the one
    that holds most of the cluster's tracks counts. Instance ids need not be consistent
    across frames. Ties go to the larger cluster.

    Args:
        instance_masks_per_frame: per frame, a list of (H, W) bool masks (possibly empty).
        labels: (N,) cluster labels of the moving tracks; -1 is unassigned.
        moving_2d_tracks: (T, N, 2) pixel positions (x, y).
        moving_visibs: (T, N) visibility.
        min_tracks: smallest cluster that is considered.

    Returns:
        Label of the best cluster, or None if no cluster has ``min_tracks`` tracks.
    """
    T, N = moving_2d_tracks.shape[:2]
    vis = moving_visibs.astype(float)

    # Per frame, (K_i, N) membership of the tracks in each of the K_i instance masks.
    frame_memberships = []
    for i in range(T):
        inst_masks = instance_masks_per_frame[i]
        if not inst_masks:
            frame_memberships.append(None)
            continue

        xy = moving_2d_tracks[i]
        xs = np.rint(xy[:, 0]).astype(int)
        ys = np.rint(xy[:, 1]).astype(int)

        mem_list = []
        for M in inst_masks:
            mem = np.zeros(N, dtype=float)
            if M is not None:
                H, W = M.shape[:2]
                in_bounds = (xs >= 0) & (xs < W) & (ys >= 0) & (ys < H)
                if np.any(in_bounds):
                    idx = np.where(in_bounds)[0]
                    mem[idx] = M[ys[idx], xs[idx]].astype(float)
            mem_list.append(mem)

        frame_memberships.append(np.stack(mem_list, axis=0))

    unique_labels = np.unique(labels)
    best_label = None
    best_score = -np.inf
    best_size = -1
    cluster_scores = []

    for lab in unique_labels[unique_labels != -1]:
        cl_idx = (labels == lab)
        size = int(cl_idx.sum())
        if size < min_tracks:
            continue

        cl_vis = vis[:, cl_idx]
        score = 0.0
        for i in range(T):
            if frame_memberships[i] is None:
                continue
            evidence_per_inst = (frame_memberships[i][:, cl_idx] * cl_vis[i][None, :]).sum(axis=1)
            best_inst_evidence = evidence_per_inst.max()
            if best_inst_evidence > 0:
                score += best_inst_evidence

        cluster_scores.append((lab, size, score))
        if (score > best_score) or (np.isclose(score, best_score) and size > best_size):
            best_score = score
            best_size = size
            best_label = int(lab)

    cluster_scores.sort(key=lambda x: x[2], reverse=True)
    print("[moving_tracks] Object-mask scores of the clusters (sorted):")
    for lab, size, score in cluster_scores:
        print(f"  id={lab:3d} | size={size:3d} | score={score:.6f}")

    return best_label


# ---------------------------------------------------------------------------
# Static / moving split
# ---------------------------------------------------------------------------

def visible_displacement(coords, visibs, reference="first_visible", statistic="mean"):
    """Mean or largest distance of each track from a reference position, over its visible frames.

    Args:
        coords: (T, N, 3) 3-D track positions.
        visibs: (T, N) visibility (bool / 0-1).
        reference: ``"first_visible"`` measures from the position at the first frame
            in which the track is visible, ``"first_frame"`` from the position at
            frame 0, whether or not the track is visible there.
        statistic: ``"mean"`` or ``"max"`` over the visible frames.

    Returns:
        (N,) displacement in metres; 0 for tracks that are never visible.
    """
    vis = np.asarray(visibs).astype(bool)
    if reference == "first_visible":
        first_visible = np.argmax(vis, axis=0)
        reference_positions = coords[first_visible, np.arange(coords.shape[1])]
    elif reference == "first_frame":
        reference_positions = coords[0]
    else:
        raise ValueError(f"Unknown displacement reference: {reference}")

    dists = np.linalg.norm(coords - reference_positions[None, :, :], axis=2)
    if statistic == "max":
        return (dists * vis).max(axis=0)
    if statistic != "mean":
        raise ValueError(f"Unknown displacement statistic: {statistic}")
    visible_counts = vis.sum(axis=0)
    return (dists * vis).sum(axis=0) / np.maximum(visible_counts, 1)


def split_static_moving_tracks(coords, visibs, threshold, reference="first_visible", statistic="mean"):
    """Split tracks into moving and static by their displacement while visible.

    A track is moving if its displacement from the reference position exceeds
    ``threshold``. A track is static if it is not moving and also stays within
    ``threshold`` of its position at frame 0. Other tracks belong to neither set.

    Args:
        coords: (T, N, 3) 3-D track positions.
        visibs: (T, N) visibility (bool / 0-1).
        threshold: displacement threshold in metres.
        reference, statistic: see ``visible_displacement``.

    Returns:
        moving_mask, static_mask: (N,) bool.
    """
    displacement = visible_displacement(coords, visibs, reference, statistic)
    moving_mask = displacement > threshold
    static_mask = ~moving_mask
    if reference != "first_frame":
        static_mask &= visible_displacement(coords, visibs, "first_frame", statistic) <= threshold
    return moving_mask, static_mask


# ---------------------------------------------------------------------------
# Rigid-motion consensus
# ---------------------------------------------------------------------------

# Row tracks tested at once in pairwise_rigid_consistency: bounds its working memory.
CONSISTENCY_CHUNK_SIZE = 64


def pairwise_rigid_consistency(row_tracks, col_tracks, col_visibs, consensus_cfg,
                               row_visibs=None, chunk_size=CONSISTENCY_CHUNK_SIZE):
    """Test pairs of tracks for moving as one rigid body.

    Two points on a rigid body keep their distance. For a row track i and a column
    track j, the standard deviation of their distance over the frames they share is
    compared with their joint motion in those frames, i.e. the smaller of the two
    tracks' positional RMS spreads. A pair that barely moves while it is observed
    says nothing about rigidity and is not tested. A tested pair is consistent if
    its distance varies by at most ``distance_ratio`` of the joint motion and by at
    most ``distance_tol``.

    The shared frames of a pair are those in which both tracks are visible. With
    ``row_visibs=None`` they are the frames in which the column track is visible,
    so a row track enters with all its positions, including the tracker's
    estimates for frames in which the point is not observed.

    The row tracks are processed ``chunk_size`` at a time, so the working memory
    is that of ``chunk_size`` x M pairs and only the two boolean results have the
    full size. The result does not depend on ``chunk_size``.

    Args:
        row_tracks: (T, K, 3) positions of the tracks being tested.
        col_tracks: (T, M, 3) positions of the tracks they are tested against.
        col_visibs: (T, M) visibility of the column tracks.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.
        row_visibs: (T, K) visibility of the row tracks, or None.
        chunk_size: row tracks tested at once; None tests all of them at once.

    Returns:
        consistent: (K, M) bool, pairs that pass the test.
        testable:   (K, M) bool, pairs with enough shared frames and joint motion.
    """
    min_co_vis = consensus_cfg.get("min_co_visible_frames", 3)
    min_motion = consensus_cfg.get("min_motion", 0.02)
    distance_ratio = consensus_cfg.get("distance_ratio", 0.3)
    distance_tol = consensus_cfg.get("distance_tol", 0.02)

    T, K, _ = row_tracks.shape
    M = col_tracks.shape[1]
    col_vis = np.asarray(col_visibs).astype(bool)
    row_vis = None if row_visibs is None else np.asarray(row_visibs).astype(bool)

    # Second moments are accumulated in float64 about a common origin.
    origin = col_tracks[col_vis].mean(axis=0) if col_vis.any() else np.zeros(3)
    cols = col_tracks.astype(np.float64) - origin
    col_w = col_vis.astype(np.float64)
    col_sq = (cols ** 2).sum(axis=2) * col_w
    col_weighted = [cols[:, :, c] * col_w for c in range(3)]
    visible_cols = [np.flatnonzero(col_vis[t]) for t in range(T)]
    visible_col_positions = [np.ascontiguousarray(cols[t, visible_cols[t]]) for t in range(T)]

    consistent = np.zeros((K, M), dtype=bool)
    testable = np.zeros((K, M), dtype=bool)
    chunk_size = K if chunk_size is None else max(int(chunk_size), 1)
    for start in range(0, K, chunk_size):
        chunk = slice(start, min(start + chunk_size, K))
        k = chunk.stop - chunk.start
        rows = row_tracks[:, chunk].astype(np.float64) - origin
        vis = np.ones((T, k), dtype=bool) if row_vis is None else row_vis[:, chunk]
        row_w = vis.astype(np.float64)
        # Positions of frames without visibility get weight 0 below; they must be finite for that.
        row_positions = np.where(vis[:, :, None], rows, 0.0)

        n_shared = row_w.T @ col_w
        n = np.maximum(n_shared, 1.0)

        # Standard deviation of the pairwise distance over the shared frames. The sums are kept
        # per column track (M, k), so that a frame adds to whole rows of them.
        sum_d = np.zeros((M, k), dtype=np.float64)
        sum_d2 = np.zeros((M, k), dtype=np.float64)
        for t in range(T):
            col_idx = visible_cols[t]
            if len(col_idx) == 0 or not vis[t].any():
                continue
            dists = cdist(visible_col_positions[t], row_positions[t], metric="euclidean")
            dists *= row_w[t][None, :]
            sum_d[col_idx] += dists
            dists *= dists
            sum_d2[col_idx] += dists
        dist_std = np.sqrt(np.maximum(sum_d2.T / n - (sum_d.T / n) ** 2, 0.0))

        # RMS spread of each track's position over the shared frames of the pair
        row_var = ((rows ** 2).sum(axis=2) * row_w).T @ col_w / n
        col_var = row_w.T @ col_sq / n
        for c in range(3):
            row_var -= ((rows[:, :, c] * row_w).T @ col_w / n) ** 2
            col_var -= (row_w.T @ col_weighted[c] / n) ** 2
        joint_motion = np.sqrt(np.maximum(np.minimum(row_var, col_var), 0.0))

        testable[chunk] = (n_shared >= min_co_vis) & (joint_motion >= min_motion)
        consistent[chunk] = testable[chunk] & (
            dist_std <= np.minimum(distance_tol, distance_ratio * joint_motion))
    return consistent, testable


def rigid_consistency_matrix(tracks, visibs, consensus_cfg):
    """``pairwise_rigid_consistency`` of a set of tracks with itself.

    Args:
        tracks: (T, N, 3) positions.
        visibs: (T, N) visibility.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.

    Returns:
        consistent, testable: (N, N) bool, symmetric, with an empty diagonal.
    """
    consistent, testable = pairwise_rigid_consistency(
        tracks, tracks, visibs, consensus_cfg, row_visibs=visibs)
    np.fill_diagonal(consistent, False)
    np.fill_diagonal(testable, False)
    return consistent, testable


def rigid_group_agreement(consistent, testable, members, consensus_cfg):
    """Row tracks that move rigidly with a group of column tracks.

    A row track agrees with the group if it can be tested against at least
    ``min_pairs`` of its members and is consistent with at least
    ``min_agreement`` of those.

    Args:
        consistent, testable: (K, M) bool from ``pairwise_rigid_consistency``.
        members: (M,) bool, the group among the column tracks.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.

    Returns:
        (K,) bool.
    """
    min_agreement = consensus_cfg.get("min_agreement", 0.5)
    min_pairs = consensus_cfg.get("min_pairs", 3)
    n_tested = testable[:, members].sum(axis=1)
    n_consistent = consistent[:, members].sum(axis=1)
    return (n_tested >= min_pairs) & (n_consistent >= min_agreement * n_tested)


def grow_rigid_group(consistent, testable, members, candidates, consensus_cfg):
    """Membership of a rigid group as a fixed point of pairwise consistency.

    Starting from ``members``, the group is repeatedly replaced by the candidates
    that agree with it (``rigid_group_agreement``) until it no longer changes. An
    update that would shrink the group below ``min_group_size`` is not applied.

    Args:
        consistent, testable: (N, N) bool from ``rigid_consistency_matrix``.
        members: (N,) bool, initial members.
        candidates: (N,) bool, tracks that may belong to the group.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.

    Returns:
        (N,) bool membership.
    """
    min_group_size = consensus_cfg.get("min_group_size", 5)
    members = np.asarray(members, dtype=bool)
    for _ in range(consensus_cfg.get("max_iterations", 5)):
        new_members = candidates & rigid_group_agreement(
            consistent, testable, members, consensus_cfg)
        if new_members.sum() < min_group_size or np.array_equal(new_members, members):
            break
        members = new_members
    return members


def rigid_consensus_clustering(consistent, testable, consensus_cfg):
    """Group tracks into rigid bodies by pairwise consistency.

    Greedy: the unassigned track with the most consistent unassigned partners seeds
    a group, the group is grown with ``grow_rigid_group`` and removed, and the
    procedure repeats until no seed has ``min_group_size`` tracks left. Tracks that
    move with nothing else stay unassigned.

    Args:
        consistent, testable: (N, N) bool from ``rigid_consistency_matrix``.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.

    Returns:
        labels: (N,) int group labels ordered by extraction, -1 = unassigned.
    """
    min_group_size = consensus_cfg.get("min_group_size", 5)
    N = consistent.shape[0]

    labels = np.full(N, -1, dtype=int)
    free = np.ones(N, dtype=bool)
    for label in range(consensus_cfg.get("max_groups", 8)):
        n_partners = (consistent & free[None, :]).sum(axis=1) * free
        seed = int(np.argmax(n_partners))
        if n_partners[seed] + 1 < min_group_size:
            break
        members = consistent[seed] & free
        members[seed] = True
        members = grow_rigid_group(consistent, testable, members, free, consensus_cfg)
        labels[members] = label
        free &= ~members

    unique, counts = np.unique(labels, return_counts=True)
    print("[RigidConsensus] Cluster distribution:")
    for u, c in zip(unique, counts):
        print(f"  Label {u}: {c} tracks")
    return labels


def choose_rigid_group(labels, moving_tracks, moving_visibs, consistency, consensus_cfg,
                       min_tracks=5, size_exponent=0.0):
    """The group with the largest motion whose tracks agree with each other.

    A group in which fewer than ``min_agreement`` of the tracks agree with the group is
    skipped, and the next one is taken.

    Args:
        labels: (N_moving,) labels from ``rigid_consensus_clustering``, -1 = unassigned.
        moving_tracks, moving_visibs: (T, N_moving, 3) / (T, N_moving) the moving tracks.
        consistency: (consistent, testable) of the moving tracks.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.
        min_tracks, size_exponent: see ``choose_cluster_by_motion``.

    Returns:
        label: the chosen group, or None if there is no group of ``min_tracks`` tracks.
        holds_together: whether at least ``min_agreement`` of its tracks agree with the
            group. If no group does, the one with the largest motion is returned.
        num_skipped: number of groups that did not hold together.
    """
    candidates = np.asarray(labels).copy()
    best, num_skipped = None, 0
    while True:
        label = choose_cluster_by_motion(
            candidates, moving_tracks, moving_visibs, min_tracks=min_tracks, agg="median",
            size_exponent=size_exponent)
        if label is None:
            return best, False, num_skipped
        best = label if best is None else best
        members = labels == label
        agree = rigid_group_agreement(*consistency, members, consensus_cfg)
        if (members & agree).sum() >= consensus_cfg.get("min_agreement", 0.5) * members.sum():
            return label, True, num_skipped
        print(f"[moving_tracks] Group {label} ({int(members.sum())} tracks) does not hold together, skipped")
        candidates[members] = -1
        num_skipped += 1


def tracks_following_predicted_motion(coords, visibs, member_mask, candidate_mask, consensus_cfg):
    """Candidates whose predicted trajectory moves rigidly with a group of tracks.

    A point that is only observed while the part rests (the inside of a drawer,
    the back of a door) shows no motion of its own, but the tracker still
    estimates its position in the frames in which it is hidden. A candidate is
    returned if those estimates agree with the group over the members' visible
    frames (``rigid_group_agreement``).

    Args:
        coords: (T, N, 3) positions of all tracks.
        visibs: (T, N) visibility of all tracks.
        member_mask: (N,) bool, the group.
        candidate_mask: (N,) bool, tracks to test.
        consensus_cfg: dict with the keys of ``model.moving_tracks.rigid_consensus``.

    Returns:
        (N,) bool, the accepted candidates.
    """
    accepted = np.zeros(coords.shape[1], dtype=bool)
    member_idx = np.where(member_mask)[0]
    candidate_idx = np.where(candidate_mask & ~member_mask)[0]
    if len(member_idx) == 0:
        return accepted

    consistent, testable = pairwise_rigid_consistency(
        coords[:, candidate_idx], coords[:, member_idx], visibs[:, member_idx], consensus_cfg)
    accepted[candidate_idx] = rigid_group_agreement(
        consistent, testable, np.ones(len(member_idx), dtype=bool), consensus_cfg)
    return accepted


# ---------------------------------------------------------------------------
# Report of the selection
# ---------------------------------------------------------------------------

def selection_checks(selected_visibs, num_tracks, num_moving, frame_ids, checks_cfg):
    """Checks of the selected moving-part tracks that need no reference.

    The selection is flagged as suspect when

    * it has fewer than ``min_tracks`` tracks,
    * more than ``max_moving_fraction`` of all tracks count as moving, or
    * more than ``max_gap_frames`` consecutive frames show fewer than
      ``min_visible_tracks`` of the selected tracks: the motion of the part is not
      observed across such a stretch.

    Args:
        selected_visibs: (T, n) visibility of the selected tracks.
        num_tracks, num_moving: number of all tracks and of the moving ones.
        frame_ids: (T,) ids of the processed frames.
        checks_cfg: ``model.moving_tracks.checks``.

    Returns a dict with JSON-serialisable values:
        moving_fraction: share of all tracks that count as moving.
        min_visible_selected, min_visible_fraction: smallest number of selected tracks
            visible in a frame, and the same as a share of the selection.
        frames_with_few_visible_tracks: ids of the frames with fewer than
            ``min_visible_tracks`` visible selected tracks.
        longest_gap_frames: longest run of such frames.
        suspect, reasons: whether a check failed, and which.
    """
    min_tracks = checks_cfg.get("min_tracks", 15)
    max_moving_fraction = checks_cfg.get("max_moving_fraction", 0.7)
    min_visible_tracks = checks_cfg.get("min_visible_tracks", 3)
    max_gap_frames = checks_cfg.get("max_gap_frames", 10)

    num_selected = selected_visibs.shape[1]
    visible_per_frame = np.asarray(selected_visibs).astype(bool).sum(axis=1)
    few = visible_per_frame < min_visible_tracks
    longest_gap = run = 0
    for is_few in few:
        run = run + 1 if is_few else 0
        longest_gap = max(longest_gap, run)
    moving_fraction = float(num_moving / max(num_tracks, 1))
    min_visible = int(visible_per_frame.min()) if len(visible_per_frame) else 0

    reasons = []
    if num_selected < min_tracks:
        reasons.append(f"only {num_selected} tracks were selected")
    if moving_fraction > max_moving_fraction:
        reasons.append(f"{moving_fraction:.0%} of all tracks count as moving")
    if longest_gap > max_gap_frames:
        reasons.append(
            f"fewer than {min_visible_tracks} selected tracks are visible in {longest_gap} consecutive frames")

    return {
        "moving_fraction": moving_fraction,
        "min_visible_selected": min_visible,
        "min_visible_fraction": float(min_visible / max(num_selected, 1)),
        "frames_with_few_visible_tracks": [int(frame_ids[i]) for i in np.flatnonzero(few)],
        "longest_gap_frames": int(longest_gap),
        "suspect": len(reasons) > 0,
        "reasons": reasons,
    }


def load_selection_report(config):
    """The report the moving_tracks step wrote next to its selection (``selection.json``).

    Returns None if there is no ``selection.json``.
    """
    path = Path(config["output"]["output_dir"]) / config["output"]["tracks"] / SELECTION_REPORT_NAME
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)
