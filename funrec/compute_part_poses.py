"""Step 9, part_pose: articulation parameters and pose of the moving part in every frame.

The tracks of the part are registered between pairs of frames, and a pose graph over these
registrations is solved for the shared axis (and pivot) and one state per frame. Writes
`part_poses/part_poses.json` and a plot of the states.
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
from tqdm import tqdm

from funrec._ceres import check_part_pgo, part_pgo
from funrec.utils.art_params import ArticulationParams
from funrec.utils.common import get_frame_ids, make_frame_pairs_from_list
from funrec.utils.io import load_moving_part_track_scores, read_track_data
from funrec.utils.moving_tracks import load_selection_report
from funrec.utils.part_pose_estimation import (
    T_to_quat_trans,
    articulation_motion,
    available_threads,
    check_tracks_match_frames,
    continuous_states,
    estimate_prismatic_params_LS,
    estimate_revolute_params_LS,
    extract_3d3d_corrs,
    extrapolate_end_steps,
    find_stationary_tracks,
    largest_linked_group,
    pair_fit_rms,
    part_pose_diagnostics,
    part_pose_estimation,
    pivot_nearest_to_points,
    plot_states,
    quat_trans_to_matrix,
    save_part_poses,
    visibility_settings,
)


def register_one_pair(coords_s, coords_t, config, weights=None):
    """Rigid fit of one frame pair: [success, (4, 4) transformation, (6, 6) information matrix]."""
    success, transform, info = part_pose_estimation(
        coords_s, coords_t,
        config,
        compute_info_matrix=config["model"]["part_pose"]["compute_info_matrix"],
        weights=weights,
    )

    if success:
        return [success, transform, info]
    return [False, np.identity(4), np.identity(6)]


def _register_pair(s, t, frame_id_to_idx, frame_every, moving_coords, moving_visibs, config,
                   exclude=None, scores=None):
    """Worker function for parallel pairwise registration.

    scores: (T, N) visibility scores of the tracks, or None; used as `visibility_settings` says.
    """
    s_timestep = frame_id_to_idx[s]
    t_timestep = frame_id_to_idx[t]
    kpts_3d_s, kpts_3d_t, tracks = extract_3d3d_corrs(
        moving_coords, moving_visibs, s_timestep, t_timestep, exclude=exclude, return_index=True)
    weights = None
    if scores is not None:
        settings = visibility_settings(config)
        pair_scores = scores[s_timestep, tracks] * scores[t_timestep, tracks]
        if settings["order_by_visibility"]:
            order = np.argsort(-pair_scores, kind="stable")
            kpts_3d_s, kpts_3d_t, pair_scores = kpts_3d_s[order], kpts_3d_t[order], pair_scores[order]
        if settings["weight_by_visibility"]:
            weights = pair_scores
    success, T, info = register_one_pair(kpts_3d_s, kpts_3d_t, config, weights=weights)
    is_odometry = (t == s + frame_every)
    return s_timestep, t_timestep, success, T, info, is_odometry


def _new_optimizer(articulation_type, states, axis, pivot=None):
    """Pose graph with one node per frame, initialised with the given states and articulation."""
    if articulation_type == "prismatic":
        optimizer = part_pgo.PrismaticPoseGraphOptimizer()
    else:
        optimizer = part_pgo.RevolutePoseGraphOptimizer()
    for i, state in enumerate(states):
        optimizer.add_node(i, state)
    optimizer.set_articulation_axis(axis)
    if articulation_type == "revolute":
        optimizer.set_articulation_pivot(pivot)
    return optimizer


def _solve_first_graph(articulation_type, states, axis, pivot, measurements, step_measured, part_pose_cfg, num_threads):
    """
    First solve of the pose graph: every registered frame pair is an edge, pairs of non-adjacent
    frames with a switch. An unmeasured frame step only gets a weak prior that the state does
    not change over it: edges between other frames decide it where they exist.

    Returns the optimizer, the confidence of every edge, the frame pairs left in the graph, the
    frames they link to the largest group and the solved states.
    """
    pgo_cfg = part_pose_cfg["pgo"]
    optimizer = _new_optimizer(articulation_type, states, axis, pivot)
    for s_timestep, t_timestep, T, info, is_odometry in measurements:
        quat, trans = T_to_quat_trans(T)
        if is_odometry:
            optimizer.add_edge(s_timestep, t_timestep, quat, trans, info, 1.0, False)
        else:
            optimizer.add_edge(s_timestep, t_timestep, quat, trans, info, 0.75, True)
    for step in np.flatnonzero(~step_measured):
        optimizer.add_state_change_prior(int(step), int(step) + 1, 0.0, pgo_cfg.get("unmeasured_step_weight", 0.01))

    summary = optimizer.optimize(
        max_correspondence_distance=part_pose_cfg["max_correspondence_distance"],
        preference_loop_closure=pgo_cfg["preference_loop_closure"],
        iterations=pgo_cfg["iterations"],
        num_threads=num_threads
    )
    if not summary["usable"]:
        raise RuntimeError(f"Part pose graph optimization failed ({summary['termination']}).")

    confidences = {(s, t): confidence for s, t, confidence in optimizer.get_edge_confidences()}
    graph_edges = [
        (s_timestep, t_timestep) for s_timestep, t_timestep, _, _, is_odometry in measurements
        if is_odometry or confidences[(s_timestep, t_timestep)] > pgo_cfg["prune_confidence_thr"]
    ]
    linked = largest_linked_group(len(step_measured) + 1, graph_edges)
    solved_states = np.array([v for _, v in sorted(optimizer.get_optimized_states(), key=lambda x: x[0])])
    return optimizer, confidences, graph_edges, linked, solved_states


def compute_part_poses(config, data_loader, interaction_id, articulation_type):
    check_part_pgo(part_pgo)

    part_pose_output_path = Path(config["output"]["output_dir"]) / config["output"]["part_poses"]
    part_pose_output_path.mkdir(parents=True, exist_ok=True)

    frame_every = config["video_sequence"]["frame_every"]
    frame_ids = get_frame_ids(config, data_loader, interaction_id)

    window_size = config["model"]["part_pose"]["window_size"]
    long_stride = config["model"]["part_pose"]["long_stride"]
    assert long_stride > window_size

    moving_coords, moving_visibs, _, _ = read_track_data(config)
    check_tracks_match_frames(config, frame_ids, moving_coords.shape[0])

    visibility = visibility_settings(config)
    moving_scores = None
    if (visibility["min_visibility"] is not None
            or visibility["weight_by_visibility"] or visibility["order_by_visibility"]):
        moving_scores = load_moving_part_track_scores(config)
    if visibility["min_visibility"] is not None:
        moving_visibs = moving_scores >= visibility["min_visibility"]

    frames_with_tracks = int(np.count_nonzero(
        (moving_visibs.astype(bool) & np.isfinite(moving_coords).all(axis=-1)).any(axis=1)))
    if frames_with_tracks < 2:
        raise RuntimeError(
            f"The {moving_coords.shape[1]} tracks selected on the moving part are visible in {frames_with_tracks} "
            f"of {len(frame_ids)} frames; its motion needs at least 2. See the checks in tracks/selection.json "
            f"(moving_tracks step).")

    # Tracks without any position that is reported visible and finite carry no information.
    has_observation = (moving_visibs.astype(bool) & np.isfinite(moving_coords).all(axis=-1)).any(axis=0)
    moving_coords = moving_coords[:, has_observation]
    moving_visibs = moving_visibs[:, has_observation]
    if moving_scores is not None:
        moving_scores = moving_scores[:, has_observation]

    all_pairs = make_frame_pairs_from_list(
        frames=frame_ids, window=window_size, long_stride=long_stride,
        max_long_strides=config["model"]["part_pose"]["max_long_strides"])
    frame_id_to_idx = {fid: i for i, fid in enumerate(frame_ids)}

    # Leave out tracks that stay in place while the rest of the selected tracks move.
    stationary_cfg = config["model"]["part_pose"].get("stationary_tracks", {})
    pair_stationary = {}
    num_stationary_tracks = 0
    if stationary_cfg.get("enabled", True):
        stationary, stationary_in_pair = find_stationary_tracks(
            moving_coords, moving_visibs,
            [(frame_id_to_idx[s], frame_id_to_idx[t]) for (s, t) in all_pairs],
            static_thr=stationary_cfg.get("static_thr", 0.01),
            moving_thr=stationary_cfg.get("moving_thr", 0.03),
            max_stationary_fraction=stationary_cfg.get("max_stationary_fraction", 0.3),
        )
        # Keep the full set if hardly anything would be left to register.
        if stationary.any() and np.count_nonzero(~stationary) >= 3:
            num_stationary_tracks = int(np.count_nonzero(stationary))
            print(f"[*] Leaving out {num_stationary_tracks} of {len(stationary)} tracks "
                  "that stay in place while the others move")
            moving_coords = moving_coords[:, ~stationary]
            moving_visibs = moving_visibs[:, ~stationary]
            if moving_scores is not None:
                moving_scores = moving_scores[:, ~stationary]
            stationary_in_pair = stationary_in_pair[:, ~stationary]
        pair_stationary = {
            pair: mask for pair, mask in zip(all_pairs, stationary_in_pair) if mask.any()
        }

    articulation_axis = None
    articulation_pivot = None
    states = None

    # The initialisation uses the observed positions only.
    observed = moving_visibs.astype(bool) & np.isfinite(moving_coords).all(axis=-1)

    # Initial articulation parameters and states
    if articulation_type == "prismatic":
        articulation_axis, states, _, _ = estimate_prismatic_params_LS(moving_coords, mask=observed)
        print(f"[*] Initial params: axis: {articulation_axis}")

    elif articulation_type == "revolute":
        articulation_axis, articulation_pivot, states, _, _ = estimate_revolute_params_LS(moving_coords, mask=observed)
        print(f"[*] Initial params: axis: {articulation_axis} , pivot: {articulation_pivot}")
    else:
        raise ValueError(f"Unknown articulation type {articulation_type}")

    # Register the frame pairs in parallel
    num_threads = available_threads(config["model"].get("num_threads", -1))

    results = []
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(
                _register_pair, s, t, frame_id_to_idx, frame_every,
                moving_coords, moving_visibs, config,
                pair_stationary.get((s, t)), moving_scores
            ): (s, t)
            for (s, t) in all_pairs
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Computing pairwise part poses"):
            results.append(future.result())

    # A consecutive pair whose registration failed carries no measurement of its frame step,
    # so it gets no edge.
    step_measured = np.zeros(len(frame_ids) - 1, dtype=bool)
    measurements = []
    for s_timestep, t_timestep, success, T, info, is_odometry in results:
        if not success:
            if is_odometry:
                print("Warning: Odometry pose estimation failed")
            continue
        if is_odometry:
            step_measured[s_timestep] = True
        measurements.append((s_timestep, t_timestep, T, info, is_odometry))

    if len(measurements) == 0:
        print(f"Warning: no frame pair could be registered ({moving_coords.shape[1]} tracks); "
              "the part is reported as not moving")

    part_pose_cfg = config["model"]["part_pose"]
    pgo_cfg = part_pose_cfg["pgo"]

    # First solve. The edges fix a revolute state up to full turns only. If the solved states are
    # not on one continuous path, the solve is repeated from the states put on one.
    def first_solve(start_states):
        optimizer, confidences, graph_edges, linked, solved_states = _solve_first_graph(
            articulation_type, start_states, articulation_axis, articulation_pivot,
            measurements, step_measured, part_pose_cfg, num_threads
        )
        return (optimizer, confidences, graph_edges, linked, solved_states,
                continuous_states(solved_states, articulation_type, linked))

    optimizer, initial_confidences, initial_graph_edges, linked, solved_states, initial_states = first_solve(states)
    if not np.array_equal(initial_states, solved_states):
        optimizer, initial_confidences, initial_graph_edges, linked, _, initial_states = first_solve(initial_states)

    # Second solve. The first one accepts edges between non-adjacent frames generously, so that
    # they carry the trajectory across unmeasured frame steps. The second one follows the
    # adjacent-frame fits more closely. It starts from the first result and
    #   - drops the edges between non-adjacent frames the first solve switched off and asks
    #     the remaining ones to agree more closely (refine_preference_loop_closure),
    #   - drops a consecutive edge that the first result contradicts by more than the
    #     registration tolerance or that rests on fewer than min_step_points points, and
    #   - keeps the state change of the first result over frame steps left without a
    #     consecutive edge. Up to max_extrapolated_frames frames at either end that nothing
    #     links to the rest continue at the rate of the linked frames next to them instead.
    initial_axis = optimizer.get_articulation_axis()
    initial_pivot = optimizer.get_articulation_pivot() if articulation_type == "revolute" else None

    # The information matrix sums one identity block per fitted point, which gives their number,
    # and the moments of the points, from which pair_fit_rms computes the fit residual. With
    # compute_info_matrix off every edge carries the identity instead, and both tests are skipped.
    has_point_moments = part_pose_cfg["compute_info_matrix"]
    min_step_points = pgo_cfg.get("min_step_points", 10) if has_point_moments else 0

    optimizer = _new_optimizer(articulation_type, initial_states, initial_axis, initial_pivot)
    step_trusted = np.zeros(len(frame_ids) - 1, dtype=bool)
    for s_timestep, t_timestep, T, info, is_odometry in measurements:
        quat, trans = T_to_quat_trans(T)
        if is_odometry:
            predicted = articulation_motion(
                articulation_type, initial_axis, initial_pivot,
                initial_states[t_timestep] - initial_states[s_timestep]
            )
            if np.trace(info[3:, 3:]) / 3.0 < min_step_points:
                continue
            if has_point_moments and pair_fit_rms(T, info, predicted) > part_pose_cfg["max_correspondence_distance"]:
                continue
            optimizer.add_edge(
                s_timestep, t_timestep,
                quat, trans, info,
                1.0, False
            )
            step_trusted[s_timestep] = True
        elif initial_confidences[(s_timestep, t_timestep)] > pgo_cfg["prune_confidence_thr"]:
            optimizer.add_edge(
                s_timestep, t_timestep,
                quat, trans, info,
                1.0, True
            )
    num_rejected_steps = int(np.count_nonzero(step_measured & ~step_trusted))
    if num_rejected_steps > 0:
        print(f"[*] {num_rejected_steps} consecutive registrations have little support or contradict "
              "the other frame pairs and are left out of the refinement")

    extrapolated_changes = extrapolate_end_steps(
        initial_states, linked, pgo_cfg.get("max_extrapolated_frames", 3)
    )
    held_step_weight = pgo_cfg.get("held_step_weight", 1.0)
    for step in np.flatnonzero(~step_trusted):
        optimizer.add_state_change_prior(
            int(step), int(step) + 1,
            extrapolated_changes.get(int(step), initial_states[step + 1] - initial_states[step]),
            held_step_weight
        )

    summary = optimizer.optimize(
        max_correspondence_distance=part_pose_cfg["max_correspondence_distance"],
        preference_loop_closure=pgo_cfg.get("refine_preference_loop_closure", 0.03),
        iterations=pgo_cfg["iterations"],
        num_threads=num_threads
    )
    if not summary["usable"]:
        raise RuntimeError(f"Part pose graph optimization failed ({summary['termination']}).")

    # Optimized articulation and poses
    art_axis = optimizer.get_articulation_axis()
    art_pivot = None
    pivot_distance = None
    if articulation_type == "revolute":
        # The optimizer leaves the pivot anywhere on the hinge line; store the point of the line
        # next to the tracks of the part.
        seen = moving_visibs.astype(bool) & np.isfinite(moving_coords).all(axis=-1)
        track_points = moving_coords[seen]
        art_pivot = pivot_nearest_to_points(optimizer.get_articulation_pivot(), art_axis, track_points)
        pivot_distance = float(np.linalg.norm(track_points.mean(axis=0) - art_pivot))
    refined_states = optimizer.get_optimized_states()
    sorted_refined_states = [v for _, v in sorted(refined_states, key=lambda x: x[0])]
    refined_poses = optimizer.get_optimized_poses()
    sorted_refined_poses = [
        quat_trans_to_matrix(quat, trans)
        for _, quat, trans in sorted(refined_poses, key=lambda x: x[0])
    ]

    refine_art_params = ArticulationParams(
        type=articulation_type,
        axis=art_axis,
        pivot=art_pivot
    )

    # Checks of the result that need no reference; stored next to the poses
    diagnostics = part_pose_diagnostics(
        sorted_refined_states, art_axis, articulation_type,
        [(s, t, T) for s, t, T, _, _ in measurements], step_measured,
        graph_edges=initial_graph_edges,
        pivot_distance=pivot_distance,
        max_pivot_distance=part_pose_cfg.get("max_pivot_distance", 1.0),
        loop_stride=long_stride,
        max_unconfirmed_steps=part_pose_cfg.get("max_unconfirmed_steps", 9)
    )
    # A suspect track selection makes the poses suspect as well.
    selection = load_selection_report(config)
    if selection is not None and selection["suspect"]:
        diagnostics["suspect"] = True
        diagnostics["reasons"] += [f"track selection: {reason}" for reason in selection["reasons"]]
    diagnostics["unobserved_frames"] = [frame_ids[i] for i in diagnostics["unobserved_frames"]]
    diagnostics["num_rejected_steps"] = num_rejected_steps
    diagnostics["num_extrapolated_steps"] = int(sum(not step_trusted[step] for step in extrapolated_changes))
    diagnostics["num_tracks"] = int(moving_coords.shape[1])
    diagnostics["num_stationary_tracks"] = num_stationary_tracks
    diagnostics["pgo_termination"] = summary["termination"]
    diagnostics["pgo_final_cost"] = summary["final_cost"]
    print(
        f"[*] Part pose checks: {diagnostics['num_unmeasured_steps']} unmeasured frame steps, "
        f"{len(diagnostics['unobserved_frames'])} unobserved frames, "
        f"{diagnostics['inconsistent_pair_fraction']:.1%} of the non-adjacent pair fits inconsistent with the states"
    )
    if diagnostics["suspect"]:
        print(f"Warning: part poses are suspect: {'; '.join(diagnostics['reasons'])}")

    save_part_poses(config, frame_ids, sorted_refined_poses, sorted_refined_states, refine_art_params, diagnostics)

    plot_states(config)
