"""Step 3, object_segmentation: masks of the object the person interacts with.

The SAM 3 image model detects the object label of the articulation_type step on keyframes, and the
SAM 3 video predictor propagates it through the clip. Writes to `object_seg/`:

    instance_masks/{frame}_instance_{i}.png   the detections of a keyframe, most confident first
    {frame}_object_mask.png                   the propagated mask of every frame
    detections.json                           the label and the scores of every keyframe
"""
import json
import shutil
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from funrec.utils.articulation_type import resolve_object_text_query
from funrec.utils.common import copy_video_to_tmp_folder, cuda_cleanup, delete_video_tmp_folder, get_frame_ids
from funrec.utils.io import DETECTION_REPORT_NAME

# Distinct colors for visualizing different instances
INSTANCE_COLORS = [
    (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 0, 0), (0, 128, 0),
    (0, 0, 128), (128, 128, 0), (128, 0, 128), (0, 128, 128),
]


def _draw_instance_overlay(rgb_frame, masks, scores, boxes, alpha=0.5):
    """Draw each instance with a different color, bbox, and confidence score."""
    overlay = rgb_frame.copy()
    H, W = rgb_frame.shape[:2]

    for i in range(len(scores)):
        color = np.array(INSTANCE_COLORS[i % len(INSTANCE_COLORS)])
        mask = masks[i]  # (H, W) bool
        score = scores[i]

        # Mask overlay
        overlay[mask] = (overlay[mask] * (1 - alpha) + color * alpha).astype(np.uint8)

        # Bounding box (x0, y0, x1, y1)
        box = boxes[i]
        x0, y0, x1, y1 = int(box[0]), int(box[1]), int(box[2]), int(box[3])
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color.tolist(), 2)

        # Confidence label
        label = f"#{i} {score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
        cv2.rectangle(overlay, (x0, y0 - th - 6), (x0 + tw, y0), color.tolist(), -1)
        cv2.putText(overlay, label, (x0, y0 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)

    return overlay


def clear_object_seg_outputs(obj_seg_out_path):
    """Remove what an earlier run of this step wrote to `object_seg/`.

    Later steps load `instance_masks/{frame}_instance_{i}.png` for as long as files exist, and
    fall back to `{frame}_object_mask.png`, so only masks of the current run may be there.
    Files this step does not write are left alone.
    """
    obj_seg_out_path = Path(obj_seg_out_path)
    for name in ("instance_masks", "detection_viz", "track_viz"):
        shutil.rmtree(obj_seg_out_path / name, ignore_errors=True)
    for mask_file in obj_seg_out_path.glob("*_object_mask.png"):
        mask_file.unlink()
    (obj_seg_out_path / DETECTION_REPORT_NAME).unlink(missing_ok=True)


def save_keyframe_instances(obj_seg_out_path, frame_id, rgb_frame, masks, scores, boxes, debug=False):
    """Write the instances detected on one keyframe, in the order given.

    Later steps read `instance_masks/{frame}_instance_{i}.png`. With `debug`, an overlay with
    boxes and scores goes to `detection_viz/{frame}.png`.
    """
    obj_seg_out_path = Path(obj_seg_out_path)
    instance_mask_path = obj_seg_out_path / "instance_masks"
    instance_mask_path.mkdir(parents=True, exist_ok=True)

    for i in range(masks.shape[0]):
        cv2.imwrite(str(instance_mask_path / f"{frame_id:05d}_instance_{i}.png"), masks[i].astype(np.uint8) * 255)

    if debug:
        det_viz_path = obj_seg_out_path / "detection_viz"
        det_viz_path.mkdir(parents=True, exist_ok=True)
        overlay = _draw_instance_overlay(rgb_frame, masks, scores, boxes)
        cv2.imwrite(str(det_viz_path / f"{frame_id:05d}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def save_detection_report(obj_seg_out_path, text_query, scores):
    """Write `detections.json`: the text prompt, and on how many keyframes it found the object.

    scores: dict {keyframe ID: confidences of the instances detected there, possibly none}

    The tracking step places its queries around the detections, and over the whole image on
    keyframes without one.
    """
    num_detected = sum(len(s) > 0 for s in scores.values())
    report = {
        "text_query": text_query,
        "num_keyframes": len(scores),
        "num_keyframes_detected": num_detected,
        "detected_fraction": num_detected / max(len(scores), 1),
        "scores": {f"{frame_id:05d}": [round(float(s), 4) for s in frame_scores]
                   for frame_id, frame_scores in scores.items()},
    }
    (Path(obj_seg_out_path) / DETECTION_REPORT_NAME).write_text(json.dumps(report, indent=2))
    print(f"[object_segmentation] Detected '{text_query}' on {num_detected}/{len(scores)} keyframes")
    if num_detected == 0:
        print(f"[object_segmentation] Warning: no keyframe shows a detection of '{text_query}'; "
              f"the tracking step will spread its queries over the whole image")


def save_object_masks(obj_seg_out_path, frame_ids, video_masks, data_loader, debug=False):
    """Write the propagated union masks, `{frame}_object_mask.png`, for `video_masks`
    (index into `frame_ids` -> (H, W) bool). With `debug`, an overlay goes to `track_viz/{frame}.png`."""
    obj_seg_out_path = Path(obj_seg_out_path)
    obj_seg_out_path.mkdir(parents=True, exist_ok=True)
    track_viz_path = obj_seg_out_path / "track_viz"
    if debug:
        track_viz_path.mkdir(parents=True, exist_ok=True)

    for frame_idx, mask in video_masks.items():
        frame_id = frame_ids[frame_idx]
        cv2.imwrite(str(obj_seg_out_path / f"{frame_id:05d}_object_mask.png"), mask.astype(np.uint8) * 255)

        if debug:
            overlay = data_loader.load_color(frame_id=frame_id).copy()
            overlay[mask] = (overlay[mask] * 0.5 + np.array([0, 255, 0]) * 0.5).astype(np.uint8)
            cv2.imwrite(str(track_viz_path / f"{frame_id:05d}.png"), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))


def compute_object_segmentation(config, data_loader, interaction_id):
    from sam3 import build_sam3_image_model
    from sam3.model.sam3_image_processor import Sam3Processor
    from sam3.model.sam3_video_predictor import Sam3VideoPredictor

    output_path = Path(config["output"]["output_dir"])
    obj_seg_out_path = output_path / config["output"]["object_seg"]
    obj_seg_out_path.mkdir(parents=True, exist_ok=True)
    clear_object_seg_outputs(obj_seg_out_path)

    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    N_frames = len(frame_ids)

    obj_seg_config = config["model"]["object_segmentation"]
    keyframe_interval = obj_seg_config.get("keyframe_interval", 5)
    confidence_threshold = obj_seg_config.get("confidence_threshold", 0.5)
    propagate_direction = obj_seg_config.get("sam3_video", {}).get("propagate_direction", "both")
    debug = obj_seg_config.get("debug", False)  # True also writes overlays (detection_viz/, track_viz/)

    # The object label of the articulation_type step, else the config text_query.
    text_query = resolve_object_text_query(config)

    # ---- Stage 1: Detect objects on keyframes with SAM3 image model ----
    print("[object_segmentation] Building SAM3 image model...")
    print(f"[object_segmentation] Text query: '{text_query}', confidence_threshold: {confidence_threshold}")
    model = build_sam3_image_model(device="cuda", eval_mode=True)
    processor = Sam3Processor(model, resolution=1008, device="cuda", confidence_threshold=confidence_threshold)

    keyframes = range(0, N_frames, keyframe_interval)
    keyframe_scores = {frame_ids[t]: [] for t in keyframes}

    for t in tqdm(keyframes, desc="SAM3 keyframe detection"):
        frame_id = frame_ids[t]
        rgb_frame = data_loader.load_color(frame_id=frame_id)  # (H, W, 3) uint8
        pil_image = Image.fromarray(rgb_frame)

        # The SAM 3 image model runs under bfloat16 autocast.
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            state = processor.set_image(pil_image)
            state = processor.set_text_prompt(text_query, state)

        if "masks" not in state or state["masks"].shape[0] == 0:
            print(f"  Frame {frame_id:05d}: no detections")
            continue

        masks = state["masks"].squeeze(1).cpu().float().numpy() > 0  # (N, H, W) bool
        scores = state["scores"].cpu().float().numpy()               # (N,)
        boxes = state["boxes"].cpu().float().numpy()                  # (N, 4) x0,y0,x1,y1

        # Most confident detection first
        order = np.argsort(-scores)
        masks = masks[order]
        scores = scores[order]
        boxes = boxes[order]

        print(f"  Frame {frame_id:05d}: {len(scores)} instances, scores: {scores}")

        save_keyframe_instances(obj_seg_out_path, frame_id, rgb_frame, masks, scores, boxes, debug=debug)
        keyframe_scores[frame_id] = scores.tolist()

    save_detection_report(obj_seg_out_path, text_query, keyframe_scores)

    del model, processor
    cuda_cleanup()

    print("[object_segmentation] Stage 1 complete.")

    # ---- Stage 2: Propagate with SAM3 video predictor ----
    if not any(keyframe_scores.values()):
        print("[object_segmentation] No objects detected. Skipping video propagation.")
        return

    print("[object_segmentation] Building SAM3 video predictor...")
    video_tmp_path = copy_video_to_tmp_folder(config, data_loader, frame_ids)

    video_predictor = Sam3VideoPredictor()

    response = video_predictor.handle_request({
        "type": "start_session",
        "resource_path": str(video_tmp_path),
    })
    session_id = response["session_id"]

    # One text prompt: SAM 3 applies it to all frames during propagation.
    prompt_frame = obj_seg_config.get("prompt_frame", 0)
    video_predictor.handle_request({
        "type": "add_prompt",
        "session_id": session_id,
        "frame_index": prompt_frame,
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

        out_binary_masks = outputs["out_binary_masks"]  # (N, H, W) bool numpy
        if out_binary_masks.shape[0] == 0:
            continue

        union_mask = np.any(out_binary_masks, axis=0)  # (H, W)
        video_masks[frame_idx] = union_mask

    save_object_masks(obj_seg_out_path, frame_ids, video_masks, data_loader, debug=debug)

    video_predictor.handle_request({
        "type": "close_session",
        "session_id": session_id,
    })
    delete_video_tmp_folder(config)
    cuda_cleanup()

    print(f"[object_segmentation] Saved {len(video_masks)} object masks to {obj_seg_out_path}")
