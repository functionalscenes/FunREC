"""Step 7, moving_tracks: split the 3D tracks into static and moving ones and select the tracks of
the moving part.

Written to ``<output_dir>/<tracks>/``:

* ``static_tracks.npz``: ``indices``, ``mask`` of the static tracks.
* ``moving_part_tracks.npz``: ``indices``, ``mask`` of the selected tracks, and ``support_indices``,
  ``support_mask`` of the selection plus its support tracks.
* ``cluster_labels.npz``: ``labels`` of all tracks (-2 static, -1 unassigned, >= 0 clusters),
  ``moving_labels`` and ``moving_indices`` of the moving ones.
* ``selection.json``: the rule that selected the part and checks of the selection, see
  ``selection_report``.
"""
import json
from pathlib import Path

import hdbscan
import numpy as np
from sklearn.preprocessing import StandardScaler

from funrec.utils.common import cuda_cleanup, get_frame_ids
from funrec.utils.io import load_instance_masks, load_projected_tracks
from funrec.utils.moving_tracks import (
    SELECTION_REPORT_NAME,
    CircleFitting,
    LineFitting,
    choose_cluster_by_motion,
    choose_cluster_by_object_mask,
    choose_rigid_group,
    compute_prismatic_states,
    compute_revolute_states,
    grow_rigid_group,
    rigid_consensus_clustering,
    rigid_consistency_matrix,
    rigid_group_agreement,
    save_clustered_tracks,
    selection_checks,
    split_static_moving_tracks,
    tracks_following_predicted_motion,
)

# A rigid motion is not determined by fewer points.
MIN_PART_TRACKS = 3
# Smallest cluster a selection rule accepts.
MIN_CLUSTER_TRACKS = 5

GROUPINGS = ("rigid", "hdbscan")
SELECTION_RULES = ("motion", "object_mask")
DISPLACEMENT_STATISTICS = ("mean", "max")


def require_part_tracks(n_tracks, n_total, description):
    """Fail the step when too few tracks are left to describe a moving part."""
    if n_tracks < MIN_PART_TRACKS:
        raise RuntimeError(
            f"[moving_tracks] No moving part found: {description} ({n_tracks} of "
            f"{n_total} tracks, at least {MIN_PART_TRACKS} are needed).")


def check_options(moving_cfg):
    """Reject option values the step does not know, naming the config key."""
    def check(key, value, known):
        if value not in known:
            raise ValueError(
                f"model.moving_tracks.{key} is '{value}'; known values: {', '.join(known)}.")

    check("displacement", moving_cfg.get("displacement", "mean"), DISPLACEMENT_STATISTICS)
    check("grouping", moving_cfg["grouping"], GROUPINGS)
    check("select_by", moving_cfg["select_by"], SELECTION_RULES)


def split_tracks(coords, visibs, moving_cfg):
    """Static / moving split of all tracks by their displacement while visible.

    Returns:
        moving_indices: (N_moving,) indices of the moving tracks.
        static_mask: (N,) bool; some tracks are neither moving nor static, see
            ``split_static_moving_tracks``.
    """
    moving_mask, static_mask = split_static_moving_tracks(
        coords, visibs, moving_cfg["min_displacement"], moving_cfg.get("static_reference", "first_visible"),
        moving_cfg.get("displacement", "mean"))
    return np.where(moving_mask)[0], static_mask


def cluster_by_motion_fit(moving_tracks, articulation_type, clustering_cfg):
    """HDBSCAN clusters of the moving tracks in the space of per-track motion fits.

    Every track is fitted on its own with the motion of the articulation type: a line
    (prismatic) or a circle (revolute). The features are the position in the first frame,
    the fitted axis, for a circle the direction of its moment about the origin, and the
    range of the motion along the fit. Axes are oriented like the first fitted one.

    Returns:
        (N_moving,) cluster labels; -1 for tracks without a cluster, with a membership
        probability below ``min_probability`` or without a fit.
    """
    if articulation_type not in ("prismatic", "revolute"):
        raise ValueError(
            f"Unknown articulation type '{articulation_type}' (expected 'prismatic' or 'revolute'); "
            "it comes from the articulation_type step.")

    n_moving = moving_tracks.shape[1]
    fitted = np.zeros(n_moving, dtype=bool)
    reference_axis = None
    axes, moments, ranges = [], [], []
    for i in range(n_moving):
        positions = moving_tracks[:, i, :]
        if articulation_type == "prismatic":
            axis, _ = LineFitting().fit_line_least_squares(positions)
        else:
            try:
                center, axis, radius = CircleFitting().fit_circle_least_squares(positions)
            except (np.linalg.LinAlgError, ValueError):
                continue
        axis = axis / np.linalg.norm(axis)
        if reference_axis is None:
            reference_axis = axis
        elif np.dot(axis, reference_axis) < 0:
            axis = -axis

        if articulation_type == "prismatic":
            _, motion_range = compute_prismatic_states(positions, axis)
        else:
            _, motion_range, _, _ = compute_revolute_states(positions, center, axis, radius)
            moments.append(np.cross(center, axis))
        axes.append(axis)
        ranges.append(motion_range)
        fitted[i] = True

    labels = np.full(n_moving, -1, dtype=int)
    if not fitted.any():
        return labels

    features = [moving_tracks[0][fitted], np.array(axes)]
    if articulation_type == "revolute":
        moments = np.array(moments)
        moments /= (np.linalg.norm(moments, axis=1, keepdims=True) + 1e-6)
        features.append(moments)
    features.append(np.array(ranges).reshape(-1, 1))
    features = StandardScaler().fit_transform(np.concatenate(features, axis=1))

    clusterer = hdbscan.HDBSCAN(
        min_cluster_size=clustering_cfg["min_cluster_size"],
        min_samples=clustering_cfg["min_samples"],
    )
    fitted_labels = clusterer.fit_predict(features)
    fitted_labels[clusterer.probabilities_ < clustering_cfg["min_probability"]] = -1
    labels[fitted] = fitted_labels

    print("[moving_tracks] HDBSCAN cluster distribution:")
    for label, count in zip(*np.unique(labels, return_counts=True)):
        print(f"  Label {label}: {count} tracks")
    return labels


def choose_cluster(rule, labels, moving_tracks, moving_visibs, moving_pixels, motion_cfg,
                   config, frame_ids):
    """Pick the cluster of the moving part with a selection rule.

    Args:
        rule: ``"motion"`` (largest motion, see ``choose_cluster_by_motion``) or
            ``"object_mask"`` (largest overlap with the object masks of step 3, see
            ``choose_cluster_by_object_mask``).
        labels: (N_moving,) cluster labels, -1 = unassigned.
        moving_tracks, moving_visibs, moving_pixels: (T, N_moving, 3) / (T, N_moving) /
            (T, N_moving, 2) positions, visibility and projections of the moving tracks.
        motion_cfg: ``size_exponent`` of ``choose_cluster_by_motion``.

    Returns:
        cluster_id: label of the chosen cluster, or None.
        reason: why no cluster was chosen, or None.
    """
    if rule == "motion":
        cluster_id = choose_cluster_by_motion(
            labels, moving_tracks, moving_visibs, min_tracks=MIN_CLUSTER_TRACKS, agg="median",
            **motion_cfg)
    else:
        instance_masks = [load_instance_masks(config, frame_id) for frame_id in frame_ids]
        if not any(len(masks) > 0 for masks in instance_masks):
            print("[moving_tracks] No object masks found (object_segmentation step)")
            return None, "the object_segmentation step left no object masks"
        cluster_id = choose_cluster_by_object_mask(
            instance_masks, labels, moving_pixels, moving_visibs, min_tracks=MIN_CLUSTER_TRACKS)
    if cluster_id is None:
        return None, f"the clustering found no cluster of at least {MIN_CLUSTER_TRACKS} tracks"
    return cluster_id, None


def add_substitution_reason(report, reason):
    """Append a reason why the configured selection was replaced."""
    earlier = report.get("substitution_reason")
    report["substitution_reason"] = reason if earlier is None else f"{earlier}; {reason}"


def finalize_part_tracks(labels, moving_cluster_id, coords, visibs, moving_indices,
                         static_mask, consensus_cfg, size_exponent=1.0, consistency=None,
                         report=None):
    """Turn the chosen cluster into the final moving-part tracks.

    * If no cluster was chosen, the moving tracks are grouped by rigid-motion
      consistency and the group with the largest motion is taken; if there is no
      such group either, all moving tracks are taken as one part.
    * ``refine_selected``: the selection is re-assigned by rigid-motion consistency.
      Tracks of the cluster that do not move with it are dropped, and moving tracks
      outside it that do are added. A cluster that
      does not move as one body (fewer than ``min_group_size`` of its tracks agree
      with it although most of them can be tested) is treated as if none had been
      chosen. Groups that do not hold together are then skipped
      (``choose_rigid_group``); if none does, the one with the largest motion is kept
      without the refinement.
    * ``extend_support``: tracks that are neither selected nor static, but whose
      predicted positions follow the part, are collected as support tracks. They
      show no motion while visible and are of no use for pose estimation, but they
      mark image regions that belong to the part.

    Args:
        labels: (N_moving,) cluster labels of the moving tracks, -1 = noise.
        moving_cluster_id: label of the chosen cluster, or None.
        coords, visibs: (T, N, 3) / (T, N) all tracks.
        moving_indices: (N_moving,) indices of the moving tracks.
        static_mask: (N,) bool static tracks.
        consensus_cfg: ``model.moving_tracks.rigid_consensus``.
        size_exponent: see ``choose_cluster_by_motion``.
        consistency: (consistent, testable) of the moving tracks if already
            computed, see ``rigid_consistency_matrix``.
        report: dict that receives what happened here: ``select_by`` and ``grouping`` when
            the chosen cluster was replaced, the reason appended to
            ``substitution_reason``, ``groups_skipped``, and ``refinement`` (tracks
            before, dropped, added).

    Returns:
        labels: (N_moving,) labels in which ``moving_cluster_id`` marks exactly
            the final selection.
        moving_cluster_id: label of the final selection.
        support_mask: (N,) bool, the final selection plus its support tracks.
    """
    report = {} if report is None else report
    N = coords.shape[1]
    labels = np.asarray(labels).copy()
    moving_tracks = coords[:, moving_indices]
    moving_visibs = visibs[:, moving_indices]
    refine = consensus_cfg.get("refine_selected", True)
    min_group_size = consensus_cfg.get("min_group_size", 5)

    if consistency is None and (moving_cluster_id is None or refine):
        consistency = rigid_consistency_matrix(moving_tracks, moving_visibs, consensus_cfg)

    if refine and moving_cluster_id is not None:
        # A cluster that was tested and does not hold together is replaced; one whose
        # tracks move too little to be tested is kept as it is.
        selected = labels == moving_cluster_id
        agree = rigid_group_agreement(*consistency, selected, consensus_cfg)
        tested = consistency[1][:, selected].sum(axis=1) >= consensus_cfg.get("min_pairs", 3)
        if ((selected & agree).sum() < min_group_size
                and (selected & tested).sum() > 0.5 * selected.sum()):
            print("[moving_tracks] The selected cluster does not move as one body, "
                  "grouping the moving tracks by rigid motion")
            add_substitution_reason(report, "the selected cluster does not move as one body")
            moving_cluster_id = None

    if moving_cluster_id is None:
        print("[moving_tracks] No cluster selected, grouping the moving tracks by rigid motion")
        labels = rigid_consensus_clustering(*consistency, consensus_cfg)
        moving_cluster_id, holds_together, report["groups_skipped"] = choose_rigid_group(
            labels, moving_tracks, moving_visibs, consistency, consensus_cfg,
            min_tracks=MIN_CLUSTER_TRACKS, size_exponent=size_exponent)
        if moving_cluster_id is not None and not holds_together:
            # The tracks of the group do not agree, so it is not refined.
            refine = False
        report["grouping"] = "rigid"
        report["select_by"] = "motion"
    if moving_cluster_id is None:
        print("[moving_tracks] No rigid group found, treating all moving tracks as one part")
        moving_cluster_id = 0
        labels[:] = moving_cluster_id
        report["select_by"] = "all_moving_tracks"
        add_substitution_reason(
            report,
            f"no group of at least {max(min_group_size, MIN_CLUSTER_TRACKS)} moving tracks moves as one rigid group")
    selected = labels == moving_cluster_id

    if refine:
        refined = grow_rigid_group(
            *consistency, selected, np.ones(len(labels), dtype=bool), consensus_cfg)
        report["refinement"] = {
            "before": int(selected.sum()),
            "dropped": int((selected & ~refined).sum()),
            "added": int((refined & ~selected).sum()),
        }
        print(f"[moving_tracks] Rigid-consistency refinement: {int(selected.sum())} -> "
              f"{int(refined.sum())} tracks ({int((selected & ~refined).sum())} dropped, "
              f"{int((refined & ~selected).sum())} added)")
        labels[selected & ~refined] = -1
        labels[refined] = moving_cluster_id
        selected = refined

    require_part_tracks(int(selected.sum()), N, "the selected cluster is too small")

    support_mask = np.zeros(N, dtype=bool)
    support_mask[moving_indices[selected]] = True
    if consensus_cfg.get("extend_support", True):
        support_mask |= tracks_following_predicted_motion(
            coords, visibs, support_mask, ~static_mask, consensus_cfg)
    print(f"[moving_tracks] Moving part: {int(selected.sum())} tracks, "
          f"{int(support_mask.sum()) - int(selected.sum())} additional support tracks")
    return labels, moving_cluster_id, support_mask


def selection_report(report, visibs, static_mask, moving_indices, selected_indices, support_mask,
                     frame_ids, checks_cfg):
    """Content of ``selection.json``: how the part was selected, and checks of the result.

    Keys:
        configured: ``grouping`` and ``select_by`` of ``model.moving_tracks``.
        grouping: how the moving tracks were grouped: ``rigid`` or ``hdbscan``.
        select_by: what picked the group that became the part: ``motion``, ``object_mask``, or
            ``all_moving_tracks`` when no group was found.
        substituted: whether ``grouping`` or ``select_by`` is not the configured one.
        substitution_reason: why the cluster chosen first was not used, or None. With
            ``substituted`` false, the same grouping and rule then chose again.
        groups_skipped: rigid groups with a larger motion that were passed over because
            their tracks do not agree with each other.
        refinement: tracks of the chosen cluster before the rigid-consistency refinement,
            and how many it dropped and added; None if it did not run.
        num_tracks, num_static, num_moving, num_selected, num_support: track counts
            (``num_support`` without the selected tracks).
        moving_fraction, min_visible_selected, min_visible_fraction,
            frames_with_few_visible_tracks, longest_gap_frames, suspect, reasons: see
            ``selection_checks``.
    """
    n_tracks = visibs.shape[1]
    out = {
        "configured": report["configured"],
        "grouping": report["grouping"],
        "select_by": report["select_by"],
        "substituted": any(report[key] != value for key, value in report["configured"].items()),
        "substitution_reason": report.get("substitution_reason"),
        "groups_skipped": report.get("groups_skipped", 0),
        "refinement": report.get("refinement"),
        "num_tracks": int(n_tracks),
        "num_static": int(np.count_nonzero(static_mask)),
        "num_moving": int(len(moving_indices)),
        "num_selected": int(len(selected_indices)),
        "num_support": int(np.count_nonzero(support_mask)) - int(len(selected_indices)),
    }
    out.update(selection_checks(
        visibs[:, selected_indices], n_tracks, len(moving_indices), frame_ids, checks_cfg))
    return out


def save_selection(tracks_path, viz_path, moving_tracks, moving_indices, labels, moving_cluster_id,
                   support_mask, n_tracks):
    """Write ``moving_part_tracks.npz``, ``cluster_labels.npz`` and the point clouds for viewing.

    Returns the indices of the selected tracks.
    """
    selected_indices = moving_indices[labels == moving_cluster_id]
    selected_mask = np.zeros(n_tracks, dtype=bool)
    selected_mask[selected_indices] = True
    np.savez(
        tracks_path / "moving_part_tracks.npz",
        indices=selected_indices,
        mask=selected_mask,
        support_indices=np.where(support_mask)[0],
        support_mask=support_mask,
    )

    all_labels = np.full(n_tracks, -2, dtype=int)
    all_labels[moving_indices] = labels
    np.savez(tracks_path / "cluster_labels.npz",
             labels=all_labels, moving_labels=labels, moving_indices=moving_indices)

    T = moving_tracks.shape[0]
    save_clustered_tracks(
        moving_tracks,
        labels,
        timesteps=[0, int(T/4), int(T/2), int(3*T/4), T-1],
        save_dir=viz_path,
        moving_cluster_id=moving_cluster_id,
    )
    return selected_indices


def compute_moving_tracks(config, data_loader, interaction_id, articulation_type):
    """Run the step for one interaction; ``articulation_type`` is 'revolute' or 'prismatic'.

    Raises RuntimeError if fewer than ``MIN_PART_TRACKS`` tracks move or are selected; no
    selection is left on disk in that case.
    """
    moving_cfg = config["model"]["moving_tracks"]
    check_options(moving_cfg)

    output_path = Path(config["output"]["output_dir"])
    tracks_path = output_path / config["output"]["tracks"]
    viz_path = output_path / config["output"]["tracks_viz"]
    viz_path.mkdir(parents=True, exist_ok=True)

    frame_ids = get_frame_ids(config, data_loader, interaction_id)

    track_data = np.load(tracks_path / "result.npz")
    coords = track_data["coords"]
    visibs = track_data["visibs"]
    T, N, _ = coords.shape

    # A point is only observed where the tracker reports it visible and it projects
    # into the image in front of the camera.
    pixels_2d, _, valid_2d = load_projected_tracks(config, data_loader, frame_ids)
    raw_vis_count = int((visibs > 0).sum())
    visibs = (visibs > 0) & valid_2d
    print(f"[moving_tracks] Visibility adjusted with FOV reprojection: "
          f"{int(visibs.sum())} / {raw_vis_count} entries retained "
          f"({raw_vis_count - int(visibs.sum())} removed)")

    moving_indices, static_mask = split_tracks(coords, visibs, moving_cfg)
    moving_tracks = coords[:, moving_indices, :]
    moving_visibs = visibs[:, moving_indices]
    moving_pixels = pixels_2d[:, moving_indices]
    N_moving = len(moving_indices)
    print(f"[moving_tracks] Moving tracks: {N_moving}/{N}"
          f" (displaced by more than {moving_cfg['min_displacement']:.3f} m)")

    np.savez(tracks_path / "static_tracks.npz", indices=np.where(static_mask)[0], mask=static_mask)

    # Only a selection of the current run may be there for the next steps.
    (tracks_path / "moving_part_tracks.npz").unlink(missing_ok=True)
    (tracks_path / SELECTION_REPORT_NAME).unlink(missing_ok=True)
    require_part_tracks(
        N_moving, N,
        f"too few tracks are displaced by more than {moving_cfg['min_displacement']:.3f} m "
        "(model.moving_tracks.min_displacement)")

    grouping, rule = moving_cfg["grouping"], moving_cfg["select_by"]
    size_exponent = moving_cfg.get("size_exponent", 1.0)
    consensus_cfg = moving_cfg.get("rigid_consensus", {})
    report = {"configured": {"grouping": grouping, "select_by": rule}, "grouping": grouping, "select_by": rule}

    consistency = None
    if grouping == "rigid":
        consistency = rigid_consistency_matrix(moving_tracks, moving_visibs, consensus_cfg)
        labels = rigid_consensus_clustering(*consistency, consensus_cfg)
    else:
        labels = cluster_by_motion_fit(moving_tracks, articulation_type, moving_cfg["clustering"])

    moving_cluster_id, reason = choose_cluster(
        rule, labels, moving_tracks, moving_visibs, moving_pixels,
        {"size_exponent": size_exponent}, config, frame_ids)
    print(f"[moving_tracks] Cluster selected by '{rule}': {moving_cluster_id}")
    if reason is not None:
        add_substitution_reason(report, reason)

    labels, moving_cluster_id, support_mask = finalize_part_tracks(
        labels, moving_cluster_id, coords, visibs, moving_indices, static_mask,
        consensus_cfg, size_exponent=size_exponent, consistency=consistency, report=report)

    selected_indices = save_selection(
        tracks_path, viz_path, moving_tracks, moving_indices, labels, moving_cluster_id,
        support_mask, N)

    report = selection_report(
        report, visibs, static_mask, moving_indices, selected_indices, support_mask, frame_ids,
        moving_cfg.get("checks", {}))
    with open(tracks_path / SELECTION_REPORT_NAME, "w") as f:
        json.dump(report, f, indent=2)
    if report["substituted"]:
        print(f"[moving_tracks] Configured selection replaced ({report['substitution_reason']}): "
              f"grouping '{report['grouping']}', select_by '{report['select_by']}'")
    if report["suspect"]:
        print(f"[moving_tracks] Warning: the selection is suspect: {'; '.join(report['reasons'])}")

    cuda_cleanup(torch_use=False)
