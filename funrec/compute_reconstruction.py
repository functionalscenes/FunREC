"""Step 10, reconstruction: TSDF fusion of the static scene and of the moving part.

Writes `reconstruction/static.ply` and `reconstruction/part.ply`, both in the world frame of the
first processed frame, with the part in its pose of that frame.
"""
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
from tqdm import tqdm

from funrec.utils.common import get_frame_ids, np_to_o3d_image
from funrec.utils.io import frame_key_to_id, load_camera_poses, load_hand_mask, load_part_mask, load_part_poses
from funrec.utils.mesh_cleanup import (
    DEPTH_EDGE_BAND_PX,
    DEPTH_EDGE_THRESHOLD,
    PART_RULES,
    Frame,
    Fusion,
    cleanup_mode,
    fuse_part_mesh,
    fuse_static_mesh,
)

# Depth range (metres) in which `build_part_depth` looks for depth edges.
EDGE_DEPTH_RANGE = (0.2, 4.0)


def largest_depth_component(
    depth: np.ndarray,
    valid_range=(0.05, 4.0),
    connectivity: int = 8,
    min_pixels: int = 50,
):
    """
    Keep only the largest connected component of valid depth pixels.

    Args:
        depth: (H, W) float32 array of depth values in meters.
        valid_range: (min_depth, max_depth) range to consider as valid.
        connectivity: 4 or 8, the neighbours a pixel connects to.
        min_pixels: minimum area; smaller components are ignored.

    Returns:
        largest_mask: boolean mask of largest valid component
        depth_clean: depth map with only that component kept (others = 0)
    """
    assert depth.ndim == 2
    dmin, dmax = valid_range
    valid = np.isfinite(depth) & (depth > dmin) & (depth < dmax)
    valid = valid.astype(np.uint8)

    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(valid, connectivity, cv2.CV_32S)

    if num_labels <= 1:  # background only
        return np.zeros_like(depth, dtype=bool), np.zeros_like(depth, dtype=np.float32)

    # Largest component; label 0 is the background
    areas = stats[1:, cv2.CC_STAT_AREA]
    max_idx = np.argmax(areas) + 1
    if areas[max_idx - 1] < min_pixels:
        return np.zeros_like(depth, dtype=bool), np.zeros_like(depth, dtype=np.float32)

    largest_mask = (labels == max_idx)

    depth_clean = np.zeros_like(depth, dtype=np.float32)
    depth_clean[largest_mask] = depth[largest_mask]

    return largest_mask, depth_clean


def build_part_depth(
    depth: np.ndarray,
    part_mask: np.ndarray,
    *,
    edge_width_px: int = 20,
    grad_thresh_m_per_px: float = 0.03,
):
    """
    Keep the depth inside `part_mask`, except near its border where the depth changes abruptly.

    Args:
        depth: (H, W) float32 depth in metres.
        part_mask: (H, W) bool.
        edge_width_px: width of the band inside the mask border that is checked, pixels.
        grad_thresh_m_per_px: largest depth gradient that is kept in the band, as cv2.Sobel reports it.

    Returns:
        cleaned_mask: (H, W) bool, the part mask without the removed pixels.
        part_depth: (H, W) float32, the depth of the kept pixels, 0 elsewhere.
    """
    assert depth.dtype == np.float32
    valid = (depth > EDGE_DEPTH_RANGE[0]) & (depth < EDGE_DEPTH_RANGE[1])

    # Pixels inside the mask within edge_width_px of its border
    border_distance = cv2.distanceTransform((part_mask.astype(np.uint8) * 255), cv2.DIST_L2, 3)
    band = (border_distance > 0) & (border_distance <= float(edge_width_px))

    gx = cv2.Sobel(depth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(depth, cv2.CV_32F, 0, 1, ksize=3)
    grad = np.sqrt(gx * gx + gy * gy)

    cleaned_mask = part_mask & ~(band & valid & (grad > grad_thresh_m_per_px))
    part_depth = np.zeros_like(depth, dtype=np.float32)
    part_depth[cleaned_mask] = depth[cleaned_mask]
    return cleaned_mask, part_depth


def _preprocess_frame(frame_id, config, data_loader, cam_poses, part_poses, exclude_hands):
    """Worker: load images from disk and run depth filtering for one frame."""
    cam_pose = cam_poses[frame_key_to_id(frame_id)]
    part_pose = part_poses[frame_key_to_id(frame_id)]["T_part_world"]
    total_pose = cam_pose @ part_pose

    color = data_loader.load_color(frame_id=frame_id)
    depth = data_loader.load_depth(frame_id=frame_id, scale_divisor=1.0)

    if exclude_hands:
        hand_mask = load_hand_mask(config, frame_id=frame_id)
    else:
        hand_mask = np.zeros_like(depth, dtype=bool)
    part_mask = load_part_mask(config, frame_id=frame_id)

    static_mask = ~(hand_mask | part_mask)
    static_depth = np.zeros_like(depth, dtype=np.float32)
    static_depth[static_mask] = depth[static_mask]

    _, part_depth = build_part_depth(
        depth=depth / 1000.,
        part_mask=part_mask,
        edge_width_px=30,
        grad_thresh_m_per_px=0.03,
    )
    part_depth = part_depth * 1000.

    _, clean_depth = largest_depth_component(
        depth=part_depth / 1000.0,
        valid_range=(config["video_sequence"]["min_depth"], config["video_sequence"]["max_depth"]),
        connectivity=8
    )
    part_depth = clean_depth * 1000.

    return frame_id, color, static_depth, part_depth, cam_pose, total_pose


def _fuse_plain(config, data_loader, frame_ids, cam_poses, part_poses, exclude_hands, num_threads):
    """`cleanup: "off"`: the masked depth is fused into one TSDF volume each for the scene and the part."""
    static_volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=config["model"]["reconstruction"]["voxel_length"],
        sdf_trunc=config["model"]["reconstruction"]["sdf_trunc"],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )
    dynamic_volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=config["model"]["reconstruction"]["voxel_length"],
        sdf_trunc=config["model"]["reconstruction"]["sdf_trunc"],
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8
    )

    cam_intr = data_loader.intrinsics
    intrinsic = o3d.camera.PinholeCameraIntrinsic(
        cam_intr.width, cam_intr.height,
        cam_intr.fx, cam_intr.fy,
        cam_intr.cx, cam_intr.cy
    )

    # Load and mask the frames
    preprocessed = {}
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        futures = {
            executor.submit(
                _preprocess_frame, fid, config, data_loader,
                cam_poses, part_poses, exclude_hands
            ): fid
            for fid in frame_ids
        }
        for future in tqdm(as_completed(futures), total=len(futures), desc="Preprocessing frames"):
            result = future.result()
            preprocessed[result[0]] = result

    # Integrate them in frame order
    for frame_id in tqdm(frame_ids, desc="TSDF integration"):
        _, color, static_depth, part_depth, cam_pose, total_pose = preprocessed.pop(frame_id)

        color_o3d        = np_to_o3d_image(color.astype(np.uint8))
        static_depth_o3d = np_to_o3d_image(static_depth.astype(np.float32))
        part_depth_o3d   = np_to_o3d_image(part_depth.astype(np.float32))

        static_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, static_depth_o3d,
            depth_trunc=config["video_sequence"]["max_depth"],
            convert_rgb_to_intensity=False
        )
        part_rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            color_o3d, part_depth_o3d,
            depth_trunc=config["video_sequence"]["max_depth"],
            convert_rgb_to_intensity=False
        )
        static_volume.integrate(static_rgbd, intrinsic, cam_pose)
        dynamic_volume.integrate(part_rgbd, intrinsic, total_pose)

    static_mesh = static_volume.extract_triangle_mesh()
    static_mesh.compute_vertex_normals()
    part_mesh = dynamic_volume.extract_triangle_mesh()
    part_mesh.compute_vertex_normals()
    return static_mesh, part_mesh


def _load_frame(frame_id, config, data_loader, cam_poses, part_poses, exclude_hands):
    """Worker of the clean-up modes: one frame with its masks and the pixels that go into the part mesh."""
    depth = data_loader.load_depth(frame_id=frame_id)
    part_mask = load_part_mask(config, frame_id=frame_id)
    hand_mask = load_hand_mask(config, frame_id=frame_id) if exclude_hands else np.zeros_like(part_mask)
    _, part_depth = build_part_depth(
        depth=depth, part_mask=part_mask,
        edge_width_px=DEPTH_EDGE_BAND_PX, grad_thresh_m_per_px=DEPTH_EDGE_THRESHOLD,
    )
    part_pixels, _ = largest_depth_component(
        depth=part_depth,
        valid_range=(config["video_sequence"]["min_depth"], config["video_sequence"]["max_depth"]),
    )
    return Frame(
        color=data_loader.load_color(frame_id=frame_id).astype(np.uint8),
        depth=depth, part_mask=part_mask, hand_mask=hand_mask, part_pixels=part_pixels,
        cam_pose=cam_poses[frame_id].astype(np.float64),
        part_pose=part_poses["poses"][frame_id]["T_part_world"].astype(np.float64),
    )


def _fuse_clean(config, data_loader, frame_ids, cam_poses, part_poses, exclude_hands, num_threads, rules):
    """`cleanup: "strict"` and `"soft"`: see funrec/utils/mesh_cleanup.py."""
    with ThreadPoolExecutor(max_workers=num_threads) as executor:
        frames = list(tqdm(
            executor.map(
                lambda fid: _load_frame(fid, config, data_loader, cam_poses, part_poses, exclude_hands), frame_ids),
            total=len(frame_ids), desc="Loading frames"))

    cam_intr = data_loader.intrinsics
    fusion = Fusion(
        intrinsics=np.array([[cam_intr.fx, 0, cam_intr.cx], [0, cam_intr.fy, cam_intr.cy], [0, 0, 1]], dtype=np.float64),
        voxel_length=config["model"]["reconstruction"]["voxel_length"],
        sdf_trunc=config["model"]["reconstruction"]["sdf_trunc"],
        max_depth=config["video_sequence"]["max_depth"],
    )
    part_mesh = fuse_part_mesh(frames, part_poses["articulation_type"], fusion, rules)
    static_mesh = fuse_static_mesh(frames, part_mesh, fusion)
    return static_mesh, part_mesh


def _write_mesh(path, mesh, cleanup):
    # Open3D writes no file for an empty mesh and only prints a warning.
    if len(mesh.triangles) == 0:
        hint = "" if cleanup == "off" else ' model.reconstruction.cleanup: "off" keeps surface that the clean-up drops.'
        raise RuntimeError(f"The reconstruction has no surface for {path.name}; {path} was not written.{hint}")
    if not o3d.io.write_triangle_mesh(str(path), mesh, False, True):
        raise RuntimeError(f"Could not write {path}.")


def compute_reconstruction(config, data_loader, interaction_id):
    cleanup = cleanup_mode(config)
    output_path = Path(config["output"]["output_dir"])
    reconstruction_output_path = Path(config["output"]["reconstruction"])
    reconstruction_output_path = output_path / reconstruction_output_path
    reconstruction_output_path.mkdir(parents=True, exist_ok=True)

    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    cam_poses = load_camera_poses(config)
    part_poses = load_part_poses(config)
    exclude_hands = config["model"]["reconstruction"].get("exclude_hands", False)
    num_threads = config["model"].get("num_threads", -1)
    if num_threads == -1:
        num_threads = os.cpu_count()

    if cleanup == "off":
        static_mesh, part_mesh = _fuse_plain(
            config, data_loader, frame_ids, cam_poses, part_poses["poses"], exclude_hands, num_threads)
    else:
        static_mesh, part_mesh = _fuse_clean(
            config, data_loader, frame_ids, cam_poses, part_poses, exclude_hands, num_threads, PART_RULES[cleanup])

    _write_mesh(reconstruction_output_path / "static.ply", static_mesh, cleanup)
    _write_mesh(reconstruction_output_path / "part.ply", part_mesh, cleanup)
