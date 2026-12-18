"""Step 8, part_segmentation: a mask of the moving part on every processed frame.

On every keyframe, each segment of the oversegmentation step is voted moving or static by the
tracks that project into it: the selected moving-part tracks and their support tracks against the static tracks (moving_tracks step). The union of the moving segments is the
keyframe's mask. Keyframes whose mask passes the acceptance test prompt the SAM 3 tracker, which
propagates the mask through the clip. If no keyframe passes, the tracker is prompted with points
from the selected tracks instead.

Writes to `<output_dir>/<part_seg>/`:
    part_masks.npz   masks (N, H, W) bool and frame_ids (N,), one mask per processed frame
    prompts.json     which keyframes prompted the tracker, whether the point-prompt fallback
                     ran, and the acceptance test's numbers for every voted keyframe
With `debug`, also per-frame mask PNGs and overlays of the tracks, the voted masks and the result.
"""
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.ndimage import binary_fill_holes
from tqdm import tqdm

from toolkit.dataset import num_to_framename

from funrec.utils.common import copy_video_to_tmp_folder, cuda_cleanup, delete_video_tmp_folder, get_frame_ids
from funrec.utils.io import load_camera_poses, load_moving_part_track_indices, load_segment_map, \
    read_track_2d_data, read_track_data
from funrec.utils.part_seg import FreeSpaceCheck, clear_part_seg_outputs, evaluate_mask_prompt, \
    fallback_point_prompt, filter_2d_tracks_on_hand, grow_segments, merge_pass_masks, points_outside, \
    prepare_hand_mask, propagation_passes, remove_small_components, require_selected_tracks, save_supermask_overlay, \
    segments_seen_past, select_fallback_keyframes, supermask_from_points, viz_projected_tracks
from funrec.utils.oversegmentation import instance_map_to_mask_dicts

sys.path.append("third_party/sam3")
from sam3.model_builder import build_sam3_video_model


def build_free_space_check(config, data_loader, frame_ids):
    """The free-space test of the clip (see FreeSpaceCheck), or None if `free_space_vote` is off."""
    free_space_cfg = config["model"]["part_segmentation"]["free_space_vote"]
    if not free_space_cfg["enabled"]:
        return None
    world_to_cam = load_camera_poses(config)
    return FreeSpaceCheck(
        (data_loader.load_depth(frame_id) for frame_id in frame_ids),
        [world_to_cam[frame_id] for frame_id in frame_ids],
        data_loader.K,
        depth_margin=free_space_cfg["depth_margin"],
        pixel_tolerance=free_space_cfg["pixel_tolerance"],
        pixel_step=free_space_cfg["pixel_step"],
        frame_step=free_space_cfg["frame_step"],
        depth_range=(config["video_sequence"]["min_depth"], config["video_sequence"]["max_depth"]),
    )


def vote_keyframe_masks(config, data_loader, frame_ids, debug_dir=None):
    """Vote a mask of the moving part on every keyframe and test whether it may prompt the tracker.

    Returns
        initial_masks       {frame index: (H, W) bool mask} of the keyframes that passed the test
        keyframe_moving_xy  {frame index: (N, 2) visible points of the selected tracks}, for the
                            point-prompt fallback
        keyframe_records    the acceptance test's numbers per voted keyframe, for prompts.json
    With `debug_dir`, an overlay of every accepted mask is written there.
    """
    part_seg_cfg = config["model"]["part_segmentation"]
    acceptance = part_seg_cfg["prompt_acceptance"]
    free_space_cfg = part_seg_cfg["free_space_vote"]
    keyframe_interval = part_seg_cfg["keyframe_interval"]
    min_segment_points = part_seg_cfg.get("min_segment_points", 0)
    exclude_hands = part_seg_cfg["exclude_hands"]

    # Mask voting also uses the support tracks of the moving part (see moving_tracks step).
    use_support_tracks = part_seg_cfg.get("use_support_tracks", True)
    _, moving_visibs, _, static_visibs = read_track_data(config, with_support=use_support_tracks)
    # Columns of the moving-part arrays that hold selected tracks rather than support tracks;
    # the point-prompt fallback uses these only.
    is_selected_track = np.isin(
        load_moving_part_track_indices(config, with_support=use_support_tracks),
        load_moving_part_track_indices(config))

    # 2D projection (pixels + FOV/positive-depth valid) cached in the 3D-tracking step,
    # sliced for the moving-part and static subsets.
    moving_2d_coords, _, moving_valid, static_2d_coords, _, static_valid = read_track_2d_data(
        config, data_loader, frame_ids, with_support=use_support_tracks)
    moving_visibs = moving_visibs & moving_valid
    static_visibs = static_visibs & static_valid

    if debug_dir is not None:
        viz_projected_tracks(config, data_loader, frame_ids, moving_2d_coords, static_2d_coords,
                             moving_visibs, static_visibs)

    free_space = build_free_space_check(config, data_loader, frame_ids)

    H, W = data_loader.load_color(frame_id=frame_ids[0]).shape[:2]
    initial_masks = {}
    keyframe_moving_xy = {}
    keyframe_records = []
    for t in tqdm(range(0, len(frame_ids), keyframe_interval), desc="Creating prompts"):
        frame_id = frame_ids[t]

        visible_moving_xy = moving_2d_coords[t][moving_visibs[t]].astype(np.int32)
        visible_static_xy = static_2d_coords[t][static_visibs[t]].astype(np.int32)
        visible_selected_xy = moving_2d_coords[t][moving_visibs[t] & is_selected_track].astype(np.int32)

        if len(visible_moving_xy) < 2:
            continue

        if exclude_hands:
            hand_mask_t = prepare_hand_mask(config, frame_id=frame_id, dilation_kernel_size=3)
            visible_moving_xy = filter_2d_tracks_on_hand(visible_moving_xy, hand_mask_t)
            visible_selected_xy = filter_2d_tracks_on_hand(visible_selected_xy, hand_mask_t)
            hand_mask = prepare_hand_mask(config, frame_id=frame_id, dilation_kernel_size=0)

        keyframe_moving_xy[t] = visible_selected_xy
        if len(visible_moving_xy) < 2:
            continue

        # The oversegmentation is disjoint; the vote expects one mask dict per segment.
        instance_map, _, _ = load_segment_map(config, frame_id)
        segments = instance_map_to_mask_dicts(instance_map)

        supermask, voted, _ = supermask_from_points(
            segments, visible_moving_xy, visible_static_xy, H, W,
            min_segment_points=min_segment_points,
        )

        record = {"frame_id": int(frame_id)}
        if free_space is not None:
            # Segments the tracks did not vote moving, but which other frames see past, join the
            # mask if they connect to it. Static points on them do not count against the mask.
            seen_past, measured = free_space.frames_seen_past(t)
            moved_ids = segments_seen_past(
                instance_map, seen_past, measured, pixel_step=free_space_cfg["pixel_step"],
                min_frames=free_space_cfg["min_frames"], min_share=free_space_cfg["min_share"],
                min_pixels=free_space_cfg["min_pixels"])
            if exclude_hands:
                # The hand moves too; segments that lie mostly on it are not part of the object.
                on_hand = np.bincount(instance_map[hand_mask], minlength=instance_map.max() + 1)
                area = np.bincount(instance_map.ravel())
                moved_ids = moved_ids[2 * on_hand[moved_ids] < area[moved_ids]]
            voted_ids = np.asarray(voted, dtype=np.int64) + 1  # segment ids start at 1
            added_ids = np.setdiff1d(grow_segments(instance_map, voted_ids, moved_ids), voted_ids)
            added = np.isin(instance_map, added_ids)
            supermask = supermask | added
            visible_static_xy = points_outside(visible_static_xy, added)
            record["free_space_segments"] = int(len(added_ids))

        supermask = remove_small_components(supermask).astype(supermask.dtype)
        supermask = binary_fill_holes(supermask).astype(supermask.dtype)
        if exclude_hands:
            supermask = supermask & ~hand_mask

        use_mask_as_prompt, prompt_metrics = evaluate_mask_prompt(
            supermask, visible_moving_xy, visible_static_xy,
            min_moving_share=acceptance["min_moving_share"],
            min_moving_coverage=acceptance["min_moving_coverage"],
            min_moving_points=acceptance["min_moving_points"],
        )
        keyframe_records.append({**record, "accepted": use_mask_as_prompt, **prompt_metrics})

        if use_mask_as_prompt:
            if debug_dir is not None:
                save_supermask_overlay(data_loader.load_color(frame_id=frame_id), supermask,
                                       Path(debug_dir) / f"{num_to_framename(frame_id)}_supermask.png")
            initial_masks[t] = supermask

    return initial_masks, keyframe_moving_xy, keyframe_records


def compute_part_segmentation(config, data_loader, interaction_id):
    output_path = Path(config["output"]["output_dir"])
    part_seg_out_path = output_path / config["output"]["part_seg"]
    clear_part_seg_outputs(part_seg_out_path)
    part_seg_out_path.mkdir(parents=True, exist_ok=True)

    part_seg_cfg = config["model"]["part_segmentation"]
    debug = part_seg_cfg.get("debug", False)
    propagate_direction = part_seg_cfg["sam3_video"]["propagate_direction"]

    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    N_frames = len(frame_ids)
    H, W = data_loader.load_color(frame_id=frame_ids[0]).shape[:2]

    selection_path = output_path / config["output"]["tracks"] / "moving_part_tracks.npz"
    num_selected = len(np.load(selection_path)["indices"]) if selection_path.exists() else 0
    require_selected_tracks(num_selected, selection_path)

    initial_masks, keyframe_moving_xy, keyframe_records = vote_keyframe_masks(
        config, data_loader, frame_ids, debug_dir=part_seg_out_path / "prompt_viz" if debug else None)

    # Without an accepted keyframe the predictor would have no prompt at all. Fall back to
    # positive point prompts from the selected tracks on the keyframes where most of them
    # are visible.
    fallback = not initial_masks
    fallback_points = {}
    if fallback:
        prompt_keyframes = select_fallback_keyframes({t: len(xy) for t, xy in keyframe_moving_xy.items()})
        fallback_points = {t: fallback_point_prompt(keyframe_moving_xy[t]) for t in prompt_keyframes}
        print("[part_segmentation] Fallback: no keyframe passed the mask-prompt test; prompting SAM 3 with "
              "point prompts from the selected tracks on the keyframes with the most visible ones: "
              + ", ".join(f"frame {frame_ids[t]} ({len(fallback_points[t])} of {len(keyframe_moving_xy[t])} points)"
                          for t in prompt_keyframes))
    else:
        prompt_keyframes = sorted(initial_masks)
    passes = propagation_passes(N_frames, propagate_direction)
    last_prompt_frame = max(prompt_keyframes)

    video_tmp_path = copy_video_to_tmp_folder(config, data_loader, frame_ids)

    part_masks = np.zeros((N_frames, H, W), dtype=bool)
    # The tracker of the SAM 3 video model, with the detector's backbone for the image features.
    sam3_model = build_sam3_video_model(apply_temporal_disambiguation=False)
    video_predictor = sam3_model.tracker
    video_predictor.backbone = sam3_model.detector.backbone
    inference_state = video_predictor.init_state(video_path=str(video_tmp_path))

    part_obj_id = 1
    for frame_idx, initial_mask in initial_masks.items():
        video_predictor.add_new_mask(
            inference_state,
            frame_idx=frame_idx,
            obj_id=part_obj_id,
            mask=torch.from_numpy(initial_mask).float(),
        )
    if fallback:
        video_wh = np.array([inference_state["video_width"], inference_state["video_height"]])
        for frame_idx, points in fallback_points.items():
            video_predictor.add_new_points_or_box(
                inference_state,
                frame_idx=frame_idx,
                obj_id=part_obj_id,
                points=points / video_wh,  # relative coordinates
                labels=np.ones(len(points), dtype=np.int32),
            )

    for pass_idx, (start_frame_idx, reverse) in enumerate(passes):
        for frame_idx, _, _, video_res_masks, _ in video_predictor.propagate_in_video(
            inference_state, start_frame_idx=start_frame_idx, max_frame_num_to_track=N_frames,
            reverse=reverse, propagate_preflight=(pass_idx == 0),
        ):
            mask = np.any((video_res_masks > 0.0).cpu().numpy(), axis=(0, 1))
            mask = remove_small_components(mask).astype(mask.dtype)
            mask = binary_fill_holes(mask).astype(mask.dtype)
            if pass_idx == 1:
                mask = merge_pass_masks(part_masks[frame_idx], mask, frame_idx, last_prompt_frame)
            part_masks[frame_idx] = mask

    np.savez_compressed(
        str(part_seg_out_path / "part_masks.npz"),
        masks=part_masks,
        frame_ids=np.array(frame_ids, dtype=np.int32),
    )
    print(f"[part_segmentation] Saved {N_frames} part masks to {part_seg_out_path / 'part_masks.npz'}")
    with open(part_seg_out_path / "prompts.json", "w") as f:
        json.dump({
            "fallback": fallback,
            "prompt_type": "points" if fallback else "masks",
            "prompt_frame_ids": [int(frame_ids[t]) for t in prompt_keyframes],
            "keyframes": keyframe_records,
        }, f, indent=2)

    if debug:
        for frame_idx, frame_id in enumerate(frame_ids):
            mask = part_masks[frame_idx]
            cv2.imwrite(str(part_seg_out_path / f"{frame_id:05d}_part_mask.png"), mask.astype(np.uint8) * 255)
            save_supermask_overlay(data_loader.load_color(frame_id=frame_id), mask,
                                   part_seg_out_path / "track_viz" / f"{num_to_framename(frame_id)}.png",
                                   color=(0, 255, 0), alpha=0.5)
        print(f"[part_segmentation] Debug: saved per-frame PNGs and visualizations to {part_seg_out_path}")

    delete_video_tmp_folder(config)
    cuda_cleanup()
