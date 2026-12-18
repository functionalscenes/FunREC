"""Step 4, camera_pose: RoMa matches between frame pairs, RGB-D registration and pose-graph optimization.

Writes `camera_poses/camera_poses.json`, the world->camera pose of every processed frame with the
first one as the identity, and `camera_poses/diagnostics.json`, checks of the poses that need no
reference.
"""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import open3d as o3d
import torch
from tqdm import tqdm

from funrec.utils.common import (
    make_frame_pairs_with_keyframes,
    get_valid_depth_mask,
    align_poses_to_identity,
    cuda_cleanup,
    get_frame_ids,
)
from funrec.utils.io import load_hand_mask, load_object_mask_confidences, load_object_mask
from funrec.utils.cam_pose_estimation import (
    get_roma_matches_batched,
    filter_2d_correspondences,
    pose_estimation,
    bridge_failed_steps,
    pose_graph_residual,
    camera_pose_diagnostics,
    match_weight_combination,
    match_weight_settings,
    mask_weight_map,
    save_camera_poses,
    save_camera_pose_diagnostics,
)
from funrec.utils.correspondences import save_correspondences


def estimate_camera_poses(config, frame_ids, pairs, get_matches, depths, intrinsic,
                          moving_masks=None, weight_maps=None):
    """
    Camera poses of a sequence from the matches of its frame pairs: a rigid fit per pair, then
    pose-graph optimization with the consecutive pairs as odometry and the other pairs as loop
    closures.

    A consecutive pair without a fit is bridged over its neighbouring frames
    (`bridge_failed_steps`): the bridged steps enter the graph with unit information, and the
    pair that was fitted instead enters as a loop closure.

    Args:
        config: pipeline config.
        frame_ids: list of N frame ids, in order.
        pairs: list of (source, target) frame ids; holds every consecutive pair.
        get_matches: callable (source, target) -> (kpts1, kpts2, confidence): (M, 2) pixel
            coordinates with valid depth in both frames and the (M,) confidence of the matches,
            or None for it. Also called for pairs outside `pairs` when bridging.
        depths: {frame_id: (H, W) depth map}.
        intrinsic: (3, 3) camera matrix.
        moving_masks: {frame_id: (H, W) bool} pixels whose matches are left out; None keeps all.
        weight_maps: {frame_id: (H, W) float32} weight of the matches at every pixel, used as
            `model.camera_pose.match_weights` says (see `pose_estimation`); None weighs all 1.

    Returns:
        poses: (N, 4, 4) world->camera, the first one the identity.
        diagnostics: see `camera_pose_diagnostics`.
    """
    cam_cfg = config["model"]["camera_pose"]
    rng = np.random.default_rng(cam_cfg.get("seed", 0))

    def fit_pair(s, t):
        kpts1, kpts2, confidence = get_matches(s, t)
        return pose_estimation(
            depths[s], depths[t],
            kpts1, kpts2,
            intrinsic,
            config,
            source_moving_mask=None if moving_masks is None else moving_masks[s],
            target_moving_mask=None if moving_masks is None else moving_masks[t],
            filter_matches_with_moving_masks=moving_masks is not None,
            use_essential_matrix_fitting=cam_cfg["use_essential_matrix_fitting"],
            compute_info_matrix=cam_cfg["compute_info_matrix"],
            rng=rng,
            confidence=confidence,
            source_weights=None if weight_maps is None else weight_maps[s],
            target_weights=None if weight_maps is None else weight_maps[t],
        )

    # --- Pairwise fits ---
    frame_index = {frame_id: i for i, frame_id in enumerate(frame_ids)}
    fits = {}
    for s, t in tqdm(pairs, desc="Computing pairwise poses"):
        success, trans, info = fit_pair(s, t)
        if success:
            fits[(s, t)] = (trans, info)

    step_pairs = list(zip(frame_ids[:-1], frame_ids[1:]))
    step_transforms, bridges = bridge_failed_steps(
        frame_ids,
        [fits[pair][0] if pair in fits else None for pair in step_pairs],
        fit_pair,
    )
    bridged_pairs = [step_pairs[k] for bridge in bridges for k in bridge["steps"]]
    for s, t in bridged_pairs:
        print(f"Warning: no rigid fit between the consecutive frames {s} and {t}; bridged over their neighbours.")

    # --- Pose graph ---
    pose_graph = o3d.pipelines.registration.PoseGraph()
    trans_odometry = np.identity(4)
    pose_graph.nodes.append(
        o3d.pipelines.registration.PoseGraphNode(trans_odometry)
    )
    for trans in step_transforms:
        trans_odometry = np.dot(trans, trans_odometry)
        pose_graph.nodes.append(
            o3d.pipelines.registration.PoseGraphNode(np.linalg.inv(trans_odometry))
        )

    for s, t in pairs:
        is_step = frame_index[t] == frame_index[s] + 1
        if (s, t) in fits:
            trans, info = fits[(s, t)]
        elif is_step:
            trans, info = step_transforms[frame_index[s]], np.identity(6)
        else:
            continue
        pose_graph.edges.append(
            o3d.pipelines.registration.PoseGraphEdge(
                frame_index[s],
                frame_index[t],
                trans,
                info,
                uncertain=not is_step,
            )
        )
    for bridge in bridges:
        if (bridge["source"], bridge["target"]) not in fits:
            pose_graph.edges.append(
                o3d.pipelines.registration.PoseGraphEdge(
                    frame_index[bridge["source"]],
                    frame_index[bridge["target"]],
                    bridge["transformation"],
                    bridge["information"],
                    uncertain=True,
                )
            )

    num_nodes = len(pose_graph.nodes)
    num_edges = len(pose_graph.edges)
    initial_residual = pose_graph_residual(pose_graph)

    # --- Pose-graph optimization ---
    pgo_options = o3d.pipelines.registration.GlobalOptimizationOption(
        max_correspondence_distance=cam_cfg["max_correspondence_distance"],
        edge_prune_threshold=cam_cfg["pgo"]["prune_confidence_thr"],
        preference_loop_closure=cam_cfg["pgo"]["preference_loop_closure"],
        reference_node=0,
    )

    with o3d.utility.VerbosityContextManager(o3d.utility.VerbosityLevel.Debug):
        o3d.pipelines.registration.global_optimization(
            pose_graph,
            method=o3d.pipelines.registration.GlobalOptimizationLevenbergMarquardt(),
            criteria=o3d.pipelines.registration.GlobalOptimizationConvergenceCriteria(),
            option=pgo_options,
        )

    optimized_poses = [np.linalg.inv(node.pose) for node in pose_graph.nodes]
    optimized_poses = align_poses_to_identity(optimized_poses)

    # global_optimization leaves only the loop closures it did not prune in the graph
    diagnostics = camera_pose_diagnostics(
        num_nodes=num_nodes,
        num_edges=num_edges,
        num_loop_closures_kept=len(pose_graph.edges) - (num_nodes - 1),
        initial_residual=initial_residual,
        bridged_pairs=bridged_pairs,
        max_residual_per_node=cam_cfg.get("suspect_residual_per_node", 5.0),
    )
    return optimized_poses, diagnostics


def load_hand_and_object_masks(config, frame_ids):
    """
    Pixels on a hand or on the interacted object, from the outputs of the hand_segmentation and
    object_segmentation steps.

    Returns:
        masks: {frame_id: (H, W) bool}, or None when no frame has an object mask.
        name: what the masks hold: "hand+object", or "object" when there are no hand masks.
    """
    object_masks = {frame_id: load_object_mask(config, frame_id) for frame_id in frame_ids}
    shapes = [mask.shape for mask in object_masks.values() if mask is not None]
    if not shapes:
        return None, None

    try:
        hand_masks = {frame_id: load_hand_mask(config, frame_id=frame_id) for frame_id in frame_ids}
        name = "hand+object"
    except FileNotFoundError:
        hand_masks = {}
        name = "object"

    masks = {}
    for frame_id in frame_ids:
        mask = np.zeros(shapes[0], dtype=bool)
        for part in (hand_masks.get(frame_id), object_masks[frame_id]):
            if part is not None:
                mask |= part
        masks[frame_id] = mask
    return masks, name


def load_match_weight_maps(config, frame_ids, image_shape):
    """
    Weight of the matches at every pixel of every frame, from the hand masks and the object
    masks of the hand_segmentation and object_segmentation steps, as
    `model.camera_pose.match_weights` says (see `match_weight_settings`): 0 on the hands,
    `object_weight` or the confidence of the frame's object mask on the object, 1 elsewhere.

    Only the masks that are switched on are loaded. Masks that are asked for but not there are left
    out with a warning.

    Returns:
        weights: {frame_id: (H, W) float32}, or None when no mask takes part.
        masks: the masks that take part: "hand+object", "hand", "object" or "none".
    """
    settings = match_weight_settings(config)

    hand_masks = {}
    if settings["use_hand_masks"]:
        try:
            hand_masks = {frame_id: load_hand_mask(config, frame_id=frame_id) for frame_id in frame_ids}
        except FileNotFoundError:
            print("Warning: model.camera_pose.match_weights.use_hand_masks is True, but the hand_segmentation "
                  "step left no masks; matches on hands are not left out.")

    object_masks = {}
    object_weights = {}
    if settings["use_object_masks"]:
        object_masks = {frame_id: load_object_mask(config, frame_id) for frame_id in frame_ids}
        object_masks = {frame_id: mask for frame_id, mask in object_masks.items() if mask is not None}
        if not object_masks:
            print("Warning: model.camera_pose.match_weights.use_object_masks is True, but the object_segmentation "
                  "step left no masks; matches on the object are not weighted down.")
        elif settings["object_weight_source"] == "mask_confidence":
            object_weights = load_object_mask_confidences(config, frame_ids)

    name = "+".join(n for n, masks in (("hand", hand_masks), ("object", object_masks)) if masks) or "none"
    if name == "none":
        return None, name
    weights = {
        frame_id: mask_weight_map(
            image_shape, hand_masks.get(frame_id), object_masks.get(frame_id),
            hand_weight=0.0, object_weight=object_weights.get(frame_id, settings["object_weight"]))
        for frame_id in frame_ids
    }
    return weights, name


def rerun_suspect_with_object_masks(config, frame_ids, poses, diagnostics, estimate):
    """
    Second attempt for camera poses that are flagged as suspect: estimate them again without the
    matches on hands and on the interacted object, and keep the result whose pose graph starts
    from the lower residual per node.

    Only with `model.camera_pose.rerun_suspect_with_object_masks`, and only when the
    object_segmentation step left masks.

    Args:
        poses, diagnostics: result of the first estimation.
        estimate: callable (moving_masks) -> (poses, diagnostics), see `estimate_camera_poses`.

    Returns:
        (poses, diagnostics) of the result that is kept. `diagnostics["masked_rerun"]` records
        whether the rerun took place, both residuals and which result was kept;
        `diagnostics["moving_masks"]` names the masks behind the kept result.
    """
    def keep_first(reason):
        diagnostics["masked_rerun"] = {"performed": False, "reason": reason}
        return poses, diagnostics

    if not config["model"]["camera_pose"].get("rerun_suspect_with_object_masks", False):
        return keep_first("disabled")
    if not diagnostics["suspect"]:
        return keep_first("not suspect")
    masks, mask_name = load_hand_and_object_masks(config, frame_ids)
    if masks is None:
        return keep_first("no object masks")

    print(f"[*] Camera poses are suspect; estimating them again without the matches on {mask_name} masks")
    masked_rerun = {
        "performed": True,
        "kept": False,
        "first_residual_per_node": diagnostics["initial_residual_per_node"],
        "rerun_residual_per_node": None,
    }
    try:
        rerun_poses, rerun_diagnostics = estimate(masks)
    except RuntimeError as e:
        print(f"[*] Rerun failed, keeping the first result: {e}")
        masked_rerun["error"] = str(e)
        diagnostics["masked_rerun"] = masked_rerun
        return poses, diagnostics

    masked_rerun["rerun_residual_per_node"] = rerun_diagnostics["initial_residual_per_node"]
    if masked_rerun["rerun_residual_per_node"] < masked_rerun["first_residual_per_node"]:
        masked_rerun["kept"] = True
        poses, diagnostics = rerun_poses, rerun_diagnostics
        diagnostics["moving_masks"] = mask_name
    print(
        f"[*] Initial residual per node: {masked_rerun['first_residual_per_node']:.2f} first, "
        f"{masked_rerun['rerun_residual_per_node']:.2f} rerun; keeping the "
        f"{'rerun' if masked_rerun['kept'] else 'first result'}"
    )
    diagnostics["masked_rerun"] = masked_rerun
    return poses, diagnostics


def compute_matches_and_camera_poses(config, data_loader, interaction_id):
    from romav2 import RoMaV2

    torch.set_float32_matmul_precision("highest")

    cam_cfg = config["model"]["camera_pose"]
    # RoMa samples its matches with torch's global generator; a fixed seed makes the step repeatable
    torch.manual_seed(cam_cfg.get("seed", 0))

    # --- RoMa setup ---
    roma_setting = config["model"]["matches"].get("roma_setting", "precise")
    num_matches = config["model"]["matches"].get("num_matches", 5000)
    roma_compile = config["model"]["matches"].get("roma_compile", False)
    roma_model = RoMaV2(RoMaV2.Cfg(compile=roma_compile))
    roma_model.apply_setting(roma_setting)

    # --- Output paths ---
    output_path = Path(config["output"]["output_dir"])

    camera_pose_output_path = output_path / Path(config["output"]["camera_poses"])
    camera_pose_output_path.mkdir(parents=True, exist_ok=True)

    save_matches_to_disk = config["model"].get("save_matches_to_disk", False)
    if save_matches_to_disk:
        matches_output_path = output_path / Path(config["output"]["matches"])
        matches_output_path.mkdir(parents=True, exist_ok=True)

    # --- Frame setup ---
    frame_ids = get_frame_ids(config, data_loader, interaction_id)

    all_pairs = make_frame_pairs_with_keyframes(
        frames=frame_ids,
        keyframe_interval=config["model"]["matches"]["keyframe_interval"],
        max_keyframe_gap=config["model"]["matches"]["max_keyframe_gap"],
    )

    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)

    # --- Intrinsics and depth maps ---
    intrinsic = data_loader.get_intrinsic_matrix()

    with ThreadPoolExecutor(max_workers=cam_cfg.get("num_threads", 8)) as executor:
        futures = {
            fid: executor.submit(data_loader.load_depth, frame_id=fid)
            for fid in {frame_id for pair in all_pairs for frame_id in pair}
        }
        depth_cache = {fid: future.result() for fid, future in futures.items()}

    # --- Weights of the matches from the hand and object masks ---
    weight_settings = match_weight_settings(config)
    weight_maps, weight_masks = load_match_weight_maps(
        config, frame_ids, next(iter(depth_cache.values())).shape)
    if weight_maps is not None:
        print(f"[*] Matches are weighted on {weight_masks} masks: {weight_settings}")

    # --- Matches ---
    roma_batch_size = config["model"]["matches"].get("roma_batch_size", 1)

    matches = {}

    def match_pairs(pairs):
        """RoMa matches of `pairs` with valid depth in both frames and their confidence, stored in `matches`."""
        pbar = tqdm(total=len(pairs), desc="Computing matches")

        for batch_start in range(0, len(pairs), roma_batch_size):
            batch_pairs = pairs[batch_start:batch_start + roma_batch_size]

            if weight_settings["object_weight_mode"] == "before_sampling" and weight_maps is not None:
                batch_matches = get_roma_matches_batched(
                    roma_model, data_loader, batch_pairs, num_matches=num_matches,
                    frame_weights=weight_maps, combine_weights=match_weight_combination(weight_settings),
                )
            else:
                batch_matches = get_roma_matches_batched(
                    roma_model, data_loader, batch_pairs, num_matches=num_matches
                )

            for (s, t), (kpts1_t, kpts2_t, confidence_t) in zip(batch_pairs, batch_matches):
                kpts1, kpts2 = kpts1_t.cpu().numpy(), kpts2_t.cpu().numpy()
                confidence = confidence_t.float().cpu().numpy()

                # Keep the matches with valid depth in both frames
                max_depth = config["video_sequence"]["max_depth"]
                valid_depth_mask_s = get_valid_depth_mask(depth_cache[s], max_depth=max_depth)
                valid_depth_mask_t = get_valid_depth_mask(depth_cache[t], max_depth=max_depth)

                kpts1, kpts2, kept = filter_2d_correspondences(
                    kpts1, kpts2,
                    None, None,
                    valid_depth_mask_s, valid_depth_mask_t,
                    return_index=True,
                )
                confidence = confidence[kept]

                if save_matches_to_disk:
                    save_correspondences(
                        out_path=matches_output_path,
                        frame_id1=s, frame_id2=t,
                        kpts1=kpts1, kpts2=kpts2,
                    )

                matches[(s, t)] = (kpts1, kpts2, confidence)
                pbar.update(1)

        pbar.close()

    def get_matches(s, t):
        if (s, t) not in matches:
            match_pairs([(s, t)])
        return matches[(s, t)]

    match_pairs(all_pairs)

    # --- Pairwise poses and pose graph ---
    def estimate(moving_masks):
        return estimate_camera_poses(
            config, frame_ids, all_pairs, get_matches, depth_cache, intrinsic,
            moving_masks=moving_masks, weight_maps=weight_maps,
        )

    poses, diagnostics = estimate(None)
    diagnostics["moving_masks"] = "none"
    poses, diagnostics = rerun_suspect_with_object_masks(config, frame_ids, poses, diagnostics, estimate)
    diagnostics["match_weights"] = {**weight_settings, "masks": weight_masks}

    print(
        f"[*] Camera pose checks: initial pose-graph residual per node {diagnostics['initial_residual_per_node']:.2f}, "
        f"{diagnostics['num_loop_closures_kept']} of {diagnostics['num_loop_closures']} loop closures kept, "
        f"{len(diagnostics['bridged_pairs'])} consecutive pairs bridged"
    )
    if diagnostics["suspect"]:
        print(f"Warning: camera poses are suspect: {'; '.join(diagnostics['reasons'])}")

    # --- Free RoMa model ---
    del roma_model
    cuda_cleanup()

    # --- Save poses and checks ---
    save_camera_poses(config, frame_ids, poses)
    save_camera_pose_diagnostics(config, diagnostics)
