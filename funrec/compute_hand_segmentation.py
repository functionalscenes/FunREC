"""Step 1, hand_segmentation: a mask of the person's hand and arm on every processed frame.

The SAM 3 image model detects the text queries on keyframes, and SAM 3 propagates the detections
through the clip. Writes `hand_seg/hand_masks.npz` with `masks` (N, H, W) bool and `frame_ids` (N,).
"""
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from funrec.utils.common import copy_video_to_tmp_folder, cuda_cleanup, delete_video_tmp_folder, get_frame_ids


def _mask_from_state(state):
    """The detections of a Sam3Processor state as one (H, W) bool mask, None if there are none."""
    masks = state.get("masks", None)
    if masks is None or masks.shape[0] == 0:
        return None
    # (n_det, 1, H, W) or (n_det, H, W) -> (H, W)
    union = masks.any(dim=0)
    while union.dim() > 2:
        union = union.squeeze(0)
    return union.detach().cpu().numpy().astype(bool)


def _detect_on_keyframes(processor, data_loader, frame_ids, keyframe_interval, queries):
    """Stage 1: detect all text queries on the keyframes with the SAM 3 image model.

    Each keyframe is encoded once; the queries share its image features.

    Args:
        queries: dict {key -> text_query}

    Returns:
        detected_frames_per_query: {key -> list of frame-local indices with >=1 detection}
        union_masks_per_keyframe:  {frame-local index -> (H, W) bool} union of all query
                                   masks on that keyframe (only keyframes with a detection)
    """
    N_frames = len(frame_ids)
    detected_frames_per_query = {key: [] for key in queries}
    union_masks_per_keyframe = {}

    # The SAM 3 image model runs under bfloat16 autocast.
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        for t in tqdm(range(0, N_frames, keyframe_interval), desc="SAM3 detection (keyframes)"):
            frame_id = frame_ids[t]
            rgb_frame = data_loader.load_color(frame_id=frame_id)
            pil_image = Image.fromarray(rgb_frame)

            # reset_all_prompts() drops the results of a prompt and keeps the image features.
            state = processor.set_image(pil_image)

            frame_union = None
            det_summary = []
            for key, query in queries.items():
                state = processor.set_text_prompt(query, state)
                mask = _mask_from_state(state)
                n_det = 0 if mask is None else int(state["masks"].shape[0])
                det_summary.append(f"{key}:{n_det}")
                if n_det > 0:
                    detected_frames_per_query[key].append(t)
                    frame_union = mask if frame_union is None else (frame_union | mask)
                processor.reset_all_prompts(state)

            if frame_union is not None:
                union_masks_per_keyframe[t] = frame_union
            print(f"  Frame {frame_id:05d} (idx {t}): detections [{', '.join(det_summary)}]")

    return detected_frames_per_query, union_masks_per_keyframe


def _propagate_masks(video_predictor, video_tmp_path, text_query, propagate_direction, detected_frames):
    """Stage 2 (text_per_query): propagate one text query with the SAM 3 video predictor,
    prompted on the keyframes where Stage 1 detected it.

    Returns {frame_local_idx -> (H, W) bool}."""
    response = video_predictor.handle_request({
        "type": "start_session",
        "resource_path": str(video_tmp_path),
    })
    session_id = response["session_id"]

    for pf in detected_frames:
        video_predictor.handle_request({
            "type": "add_prompt",
            "session_id": session_id,
            "frame_index": pf,
            "text": text_query,
        })

    video_masks = {}
    for result in video_predictor.handle_stream_request({
        "type": "propagate_in_video",
        "session_id": session_id,
        "propagation_direction": propagate_direction,
    }):
        frame_idx = result["frame_index"]
        outputs = result["outputs"]
        if outputs is None:
            continue
        out_binary_masks = outputs["out_binary_masks"]
        if out_binary_masks.shape[0] == 0:
            continue
        video_masks[frame_idx] = np.any(out_binary_masks, axis=0)

    video_predictor.handle_request({
        "type": "close_session",
        "session_id": session_id,
    })

    return video_masks


def _propagate_union_seed(tracker, inference_state, union_masks_per_keyframe,
                          propagate_direction, N_frames):
    """Stage 2 (union_seed): propagate the union masks of the keyframes with the SAM 3 tracker.

    The union of all queries is tracked as one object, conditioned on every keyframe with a
    detection.

    ``propagate_direction``: "forward" tracks frames 0 -> N-1, "backward" tracks N-1 -> 0.
    "both" runs the two passes in this order, and the backward one sets the mask of every frame.

    Returns {frame_local_idx -> (H, W) bool}."""
    ann_obj_id = 1  # the union is one tracked object
    for pf in sorted(union_masks_per_keyframe.keys()):
        mask_tensor = torch.from_numpy(union_masks_per_keyframe[pf]).float()
        tracker.add_new_mask(inference_state, frame_idx=pf, obj_id=ann_obj_id, mask=mask_tensor)

    # frame_local_idx -> {obj_id -> (1, H, W) bool}
    tracked = {}
    if propagate_direction in ("both", "forward"):
        for out_frame_idx, out_obj_ids, _, out_video_res_masks, _ in tracker.propagate_in_video(
            inference_state, start_frame_idx=0, max_frame_num_to_track=N_frames,
            reverse=False, propagate_preflight=True,
        ):
            tracked[out_frame_idx] = {
                oid: (out_video_res_masks[i] > 0.0).cpu().numpy()
                for i, oid in enumerate(out_obj_ids)
            }
    if propagate_direction in ("both", "backward"):
        # The preflight runs once, before the first pass.
        for out_frame_idx, out_obj_ids, _, out_video_res_masks, _ in tracker.propagate_in_video(
            inference_state, start_frame_idx=N_frames - 1, max_frame_num_to_track=N_frames,
            reverse=True, propagate_preflight=(propagate_direction == "backward"),
        ):
            tracked[out_frame_idx] = {
                oid: (out_video_res_masks[i] > 0.0).cpu().numpy()
                for i, oid in enumerate(out_obj_ids)
            }

    # One (H, W) mask per frame
    video_masks = {}
    for frame_local_idx, segments in tracked.items():
        masks = list(segments.values())
        if not masks:
            continue
        masks = np.concatenate(masks, axis=0)
        video_masks[frame_local_idx] = np.any(masks, axis=0)
    return video_masks


def compute_hand_segmentation(config, data_loader, interaction_id):
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model.sam3_video_predictor import Sam3VideoPredictor
    from sam3.model_builder import build_sam3_video_model

    output_path = Path(config["output"]["output_dir"])
    hand_seg_out_path = output_path / config["output"]["hand_seg"]
    hand_seg_out_path.mkdir(parents=True, exist_ok=True)

    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    N_frames = len(frame_ids)

    hand_seg_config = config.get("model", {}).get("hand_segmentation", {})
    propagate_direction = hand_seg_config.get("sam3_video", {}).get("propagate_direction", "both")
    keyframe_interval = hand_seg_config.get("keyframe_interval", 10)
    confidence_threshold = hand_seg_config.get("confidence_threshold", 0.5)
    # "text_per_query": propagate every query from its text prompt.
    # "union_seed": propagate the union of the keyframe masks as one object.
    propagation_strategy = hand_seg_config.get("propagation_strategy", "union_seed")
    if propagation_strategy not in ("text_per_query", "union_seed"):
        raise ValueError(
            f"Invalid hand_segmentation propagation_strategy: '{propagation_strategy}'. "
            "Must be 'text_per_query' or 'union_seed'."
        )

    mode = hand_seg_config.get("mode", "both")
    all_queries = {
        "hand": hand_seg_config.get("hand_query", "human hand"),
        "arm": hand_seg_config.get("arm_query", "human arm"),
    }
    if mode == "hand":
        queries = {"hand": all_queries["hand"]}
    elif mode == "arm":
        queries = {"arm": all_queries["arm"]}
    elif mode == "both":
        queries = all_queries
    else:
        raise ValueError(f"Invalid hand_segmentation mode: '{mode}'. Must be 'hand', 'arm', or 'both'.")
    print(f"[hand_segmentation] Mode: '{mode}', queries: {list(queries.keys())}")

    # ---- Stage 1: Detect on keyframes with SAM3 image model ----
    print("[hand_segmentation] Building SAM3 image model...")
    model = build_sam3_image_model(device="cuda", eval_mode=True)
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=confidence_threshold)

    print(f"[hand_segmentation] Stage 1: detecting {list(queries.values())} on keyframes...")
    detected_frames_per_query, union_masks_per_keyframe = _detect_on_keyframes(
        processor, data_loader, frame_ids, keyframe_interval, queries
    )
    n_keyframes = len(range(0, N_frames, keyframe_interval))
    for key, query in queries.items():
        n_detected = len(detected_frames_per_query[key])
        print(f"[hand_segmentation] '{query}': {n_detected}/{n_keyframes} keyframes with detections")

    del model, processor
    cuda_cleanup()

    H, W = data_loader.load_color(frame_id=frame_ids[0]).shape[:2]

    # ---- Stage 2: Propagate over the whole clip ----
    video_tmp_path = copy_video_to_tmp_folder(config, data_loader, frame_ids)

    # per_mask_sets: {key -> {frame_local_idx -> (H, W) bool}}, one set per query with
    # text_per_query and a single one under the key "union" with union_seed.
    if propagation_strategy == "union_seed":
        n_seed = len(union_masks_per_keyframe)
        print(f"[hand_segmentation] Stage 2 (union_seed): mask-seeded SAM3 tracker from "
              f"{n_seed} keyframe union mask(s)...")
        if n_seed == 0:
            print("[hand_segmentation] WARNING: no keyframe detections; skipping propagation")
            union_video_masks = {}
        else:
            # The tracker of the SAM 3 video model, with the detector's backbone for the image features.
            sam3_model = build_sam3_video_model(apply_temporal_disambiguation=False)
            tracker = sam3_model.tracker
            tracker.backbone = sam3_model.detector.backbone
            inference_state = tracker.init_state(video_path=str(video_tmp_path))
            union_video_masks = _propagate_union_seed(
                tracker, inference_state, union_masks_per_keyframe, propagate_direction, N_frames,
            )
            print(f"[hand_segmentation] union_seed: propagated to {len(union_video_masks)} frames")
            del sam3_model, tracker, inference_state
        per_mask_sets = {"union": union_video_masks}
    else:
        video_predictor = Sam3VideoPredictor()
        per_mask_sets = {}
        for key, query in queries.items():
            detected = detected_frames_per_query[key]
            if len(detected) == 0:
                print(f"[hand_segmentation] WARNING: No detections for '{query}', skipping propagation")
                per_mask_sets[key] = {}
                continue

            print(f"[hand_segmentation] Stage 2: propagating '{query}' with prompts on {len(detected)} keyframes...")
            per_mask_sets[key] = _propagate_masks(
                video_predictor, video_tmp_path, query, propagate_direction, detected
            )
            print(f"[hand_segmentation] '{query}': propagated to {len(per_mask_sets[key])} frames")
        del video_predictor

    delete_video_tmp_folder(config)
    cuda_cleanup()

    # ---- Save masks ----
    debug = hand_seg_config.get("debug", False)

    # Union of all mask sets
    union_masks = np.zeros((N_frames, H, W), dtype=bool)
    for key, video_masks in per_mask_sets.items():
        for frame_local_idx in range(N_frames):
            mask = video_masks.get(frame_local_idx, None)
            if mask is not None:
                union_masks[frame_local_idx] |= mask

    frame_ids_arr = np.array(frame_ids, dtype=np.int32)
    np.savez_compressed(
        str(hand_seg_out_path / "hand_masks.npz"),
        masks=union_masks,
        frame_ids=frame_ids_arr,
    )
    print(f"[hand_segmentation] Saved {N_frames} union masks to {hand_seg_out_path / 'hand_masks.npz'}")

    # Debug: also save per-frame PNGs and overlays
    if debug:
        for key, video_masks in per_mask_sets.items():
            mask_dir = hand_seg_out_path / key
            mask_dir.mkdir(parents=True, exist_ok=True)
            viz_dir = hand_seg_out_path / f"track_viz_{key}"
            viz_dir.mkdir(parents=True, exist_ok=True)

            for frame_local_idx in range(N_frames):
                frame_id = frame_ids[frame_local_idx]
                mask = video_masks.get(frame_local_idx, np.zeros((H, W), dtype=bool))
                mask_uint8 = mask.astype(np.uint8) * 255
                cv2.imwrite(str(mask_dir / f"{frame_id:05d}_{key}_mask.png"), mask_uint8)

                rgb_frame = data_loader.load_color(frame_id=frame_id)
                overlay = rgb_frame.copy()
                color = np.array([0, 255, 0]) if key == "hand" else np.array([0, 128, 255])
                overlay[mask] = (overlay[mask] * 0.5 + color * 0.5).astype(np.uint8)
                cv2.imwrite(str(viz_dir / f"{frame_id:05d}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        # Union masks and their overlays
        for frame_local_idx in range(N_frames):
            frame_id = frame_ids[frame_local_idx]
            mask_uint8 = union_masks[frame_local_idx].astype(np.uint8) * 255
            cv2.imwrite(str(hand_seg_out_path / f"{frame_id:05d}_hand_mask.png"), mask_uint8)

        union_viz_dir = hand_seg_out_path / "track_viz_union"
        union_viz_dir.mkdir(parents=True, exist_ok=True)
        for frame_local_idx in range(N_frames):
            frame_id = frame_ids[frame_local_idx]
            mask = union_masks[frame_local_idx]
            rgb_frame = data_loader.load_color(frame_id=frame_id)
            overlay = rgb_frame.copy()
            color = np.array([255, 0, 255])
            overlay[mask] = (overlay[mask] * 0.5 + color * 0.5).astype(np.uint8)
            cv2.imwrite(str(union_viz_dir / f"{frame_id:05d}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))

        print(f"[hand_segmentation] Debug: saved per-frame PNGs and visualizations to {hand_seg_out_path}")
