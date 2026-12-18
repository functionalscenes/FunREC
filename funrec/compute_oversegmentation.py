"""Step 5, oversegmentation: SAM 1 splits the keyframes into small segments, stored as instance maps."""
from pathlib import Path

import imageio.v3 as iio
import numpy as np
from tqdm import tqdm

from funrec.utils.common import cuda_cleanup, get_frame_ids
from funrec.utils.oversegmentation import (
    build_sam1_amg,
    clear_oversegmentation_outputs,
    masks_to_instance_map,
    sam1_numerics,
    sam_settings,
    write_overseg_settings,
)

DEVICE = "cuda"


def _save_instance_map_overlay(rgb, instance_map, out_path, alpha=0.5):
    """Save the segments as an overlay on the RGB frame, one color per id."""
    colors = np.random.default_rng(0).integers(
        0, 256, size=(int(instance_map.max()) + 1, 3), dtype=np.uint8
    )
    overlay = rgb.copy()
    seg = instance_map > 0
    overlay[seg] = (
        rgb[seg].astype(np.float32) * (1 - alpha)
        + colors[instance_map[seg]].astype(np.float32) * alpha
    ).astype(np.uint8)
    iio.imwrite(str(out_path), overlay)


def compute_oversegmentation(config, data_loader, interaction_id):
    """Oversegment keyframes with SAM 1's automatic mask generator.

    Writes one disjoint instance map per keyframe to `{frame_id:05d}_segments.npz`, and the
    SAM settings they are made with to `settings.json`. The 3d_tracks step (per-segment query
    sampling) and the part_segmentation step (moving/static voting) read the maps of their
    own keyframes through `funrec.utils.io.load_segment_map`. With `debug`, an overlay per
    keyframe goes to `viz/`.
    """
    output_path = Path(config["output"]["output_dir"])
    overseg_out_path = output_path / config["output"].get("oversegmentation", "oversegmentation")
    overseg_out_path.mkdir(parents=True, exist_ok=True)
    clear_oversegmentation_outputs(overseg_out_path)

    overseg_cfg = config["model"]["oversegmentation"]
    keyframe_interval = overseg_cfg.get("keyframe_interval", 5)
    debug = overseg_cfg.get("debug", False)

    frame_ids = get_frame_ids(config, data_loader, interaction_id)

    allow_tf32 = sam_settings(overseg_cfg.get("sam"))["allow_tf32"]
    sam, mask_generator = build_sam1_amg(overseg_cfg.get("sam", {}), device=DEVICE)
    write_overseg_settings(overseg_out_path, overseg_cfg)

    if debug:
        viz_path = overseg_out_path / "viz"
        viz_path.mkdir(parents=True, exist_ok=True)

    for t in tqdm(range(0, len(frame_ids), keyframe_interval), desc="Oversegmenting keyframes"):
        frame_id = frame_ids[t]
        rgb = data_loader.load_color(frame_id=frame_id)

        with sam1_numerics(DEVICE, allow_tf32):
            masks = mask_generator.generate(rgb)
        instance_map, num_segments, segment_areas = masks_to_instance_map(masks, rgb.shape[:2])

        np.savez_compressed(
            overseg_out_path / f"{frame_id:05d}_segments.npz",
            instance_map=instance_map,
            num_segments=num_segments,
            segment_areas=segment_areas,
            frame_id=np.int64(frame_id),
        )
        print(f"  frame {frame_id}: {num_segments} segments")

        if debug:
            _save_instance_map_overlay(rgb, instance_map, viz_path / f"{frame_id:05d}.png")

    del sam, mask_generator
    cuda_cleanup()
