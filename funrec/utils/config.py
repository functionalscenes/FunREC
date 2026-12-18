"""The keys of a config file, and the check that a config holds no others."""
import difflib


def _block(names="", **blocks):
    """A level of the config: the settings in `names`, separated by spaces, and nested blocks."""
    return {**dict.fromkeys(names.split()), **blocks}


_SAM3_VIDEO = _block("propagate_direction")

# Every setting is described in docs/CONFIGURATION.md.
CONFIG_KEYS = _block(
    output=_block(
        "output_dir matches hand_seg object_seg camera_poses tracks tracks_viz oversegmentation part_seg "
        "part_poses articulation_type video_tmp_folder reconstruction"),
    video_sequence=_block("frame_every max_depth min_depth video_type"),
    model=_block(
        "num_threads save_matches_to_disk",
        articulation_type=_block("source gemini_model num_images"),
        hand_segmentation=_block(
            "mode debug hand_query arm_query keyframe_interval confidence_threshold propagation_strategy",
            sam3_video=_SAM3_VIDEO),
        object_segmentation=_block(
            "keyframe_interval confidence_threshold debug text_query prompt_frame",
            sam3_video=_SAM3_VIDEO),
        matches=_block(
            "roma_setting roma_batch_size roma_compile num_matches keyframe_interval max_keyframe_gap"),
        camera_pose=_block(
            "match_cell_size max_correspondence_distance use_essential_matrix_fitting compute_info_matrix "
            "seed num_threads suspect_residual_per_node rerun_suspect_with_object_masks",
            match_weights=_block(
                "use_hand_masks use_object_masks object_weight_source object_weight object_weight_mode "
                "cell_selection order_by_confidence"),
            pgo=_block("prune_confidence_thr preference_loop_closure")),
        oversegmentation=_block(
            "keyframe_interval debug",
            sam=_block(
                "points_per_side points_per_batch pred_iou_thresh box_nms_thresh stability_score_thresh "
                "crop_n_layers crop_n_points_downscale_factor min_mask_region_area allow_tf32")),
        **{"3d_tracks": _block(
            "debug save_viewer_inputs pad_short_slices query_grid_size num_iters resolution_factor "
            "tapip3d_model_path keyframe_interval exclude_hands hand_mask_dilation_kernel_size num_threads "
            "object_bbox_scale query_mode",
            per_segment=_block(
                "query_spacing_px min_points_per_segment max_points_per_segment max_queries_per_keyframe "
                "min_segment_area bbox_overlap_threshold"))},
        moving_tracks=_block(
            "min_displacement displacement static_reference grouping select_by size_exponent",
            clustering=_block("min_cluster_size min_samples min_probability"),
            rigid_consensus=_block(
                "min_motion distance_ratio distance_tol min_co_visible_frames min_agreement min_pairs "
                "min_group_size max_groups max_iterations refine_selected extend_support"),
            checks=_block("min_tracks max_moving_fraction min_visible_tracks max_gap_frames")),
        part_segmentation=_block(
            "keyframe_interval use_support_tracks min_segment_points exclude_hands debug",
            prompt_acceptance=_block("min_moving_share min_moving_coverage min_moving_points"),
            free_space_vote=_block(
                "enabled depth_margin pixel_tolerance pixel_step frame_step min_frames min_share min_pixels"),
            sam3_video=_SAM3_VIDEO),
        part_pose=_block(
            "window_size long_stride max_long_strides max_correspondence_distance compute_info_matrix "
            "min_visibility weight_by_visibility order_by_visibility ransac_max_iterations max_pivot_distance "
            "max_unconfirmed_steps",
            stationary_tracks=_block("enabled static_thr moving_thr max_stationary_fraction"),
            pgo=_block(
                "iterations prune_confidence_thr preference_loop_closure refine_preference_loop_closure "
                "unmeasured_step_weight min_step_points held_step_weight max_extrapolated_frames")),
        reconstruction=_block("exclude_hands cleanup voxel_length sdf_trunc")),
    scene=_block(
        fragments=_block(
            "source gemini_model recording_fps gemini_video_fps gemini_video_height time_format "
            "media_resolution pad_start pad_end max_static_frames min_interaction_frames"),
        alignment=_block(
            "seed keyframe_every min_overlap overlap_depth_tol partners_per_keyframe rounds inlier_threshold "
            "min_inliers min_inlier_ratio max_prior_shift max_prior_turn suspect_prior suspect_link_weight "
            "agree_shift agree_turn min_agreeing_pairs preference_loop_closure refine relocalise rerun_relocalised"),
        reconstruction=_block(
            "voxel_length sdf_trunc max_depth min_frames see_through_every remove_resting_parts "
            "skip_suspect_parts")),
)


def unknown_keys(config, known=None, prefix=""):
    """The keys of `config` that are not settings, as {dotted key: the most similar setting or None}."""
    known = CONFIG_KEYS if known is None else known
    unknown = {}
    for key, value in (config or {}).items():
        path = f"{prefix}{key}"
        if key not in known:
            similar = difflib.get_close_matches(str(key), known, n=1)
            unknown[path] = f"{prefix}{similar[0]}" if similar else None
        elif known[key] is not None and isinstance(value, dict):
            unknown.update(unknown_keys(value, known[key], f"{path}."))
    return unknown


def check_config_keys(config):
    """Raise if the config holds a key that is not a setting. It would otherwise have no effect."""
    unknown = unknown_keys(config)
    if unknown:
        raise ValueError(
            "The config has unknown settings:\n"
            + "\n".join(f"  {key}" + (f" (did you mean {similar}?)" if similar else "")
                        for key, similar in unknown.items())
            + "\nAll settings are listed in docs/CONFIGURATION.md.")
