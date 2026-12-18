import gc
import os
import shutil
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import open3d as o3d
import torch

from toolkit.dataset import num_to_framename


def get_frame_ids(config, data_loader, interaction_id) -> List[int]:
    """Frame IDs an interaction is processed on.

    Every ``video_sequence.frame_every``-th frame of the annotated interaction window,
    starting at its first frame. The first returned frame is the origin of all predictions: its camera pose is the
    identity.
    """
    listed = getattr(data_loader, "fragment_frames", None)
    if listed is not None and interaction_id in listed:
        return list(listed[interaction_id])  # scene mode: the frames of the fragment
    interval = data_loader.get_interaction_interval(interaction_id, as_int=True)
    if interval is None:
        available = ", ".join(str(i["interaction_id"]) for i in data_loader.get_interaction_intervals())
        raise ValueError(
            f"Interaction {interaction_id} is not annotated in {data_loader.root} (available: {available})."
        )
    frame_start, frame_end = interval
    video_cfg = config["video_sequence"]
    frame_every = video_cfg["frame_every"]
    if frame_every < 1:
        raise ValueError(f"video_sequence.frame_every must be >= 1, got {frame_every}.")
    return list(range(frame_start, frame_end + 1, frame_every))


def check_interaction_inputs(config, data_loader, interaction_id) -> List[int]:
    """Check that an interaction can be processed, before any model is loaded.

    Raises when the interaction is not annotated, when fewer than two frames are left after
    ``video_sequence.frame_every``, or when a frame to process has no
    color or depth image. Returns the frame IDs that will be processed.
    """
    frame_ids = get_frame_ids(config, data_loader, interaction_id)
    if len(frame_ids) < 2:
        frame_start, frame_end = data_loader.get_interaction_interval(interaction_id, as_int=True)
        video_cfg = config["video_sequence"]
        raise ValueError(
            f"Interaction {interaction_id} of {data_loader.root} has only {len(frame_ids)} frame to "
            f"process (window {frame_start}-{frame_end}, frame_every={video_cfg['frame_every']}); "
            f"at least two are needed."
        )

    missing = []
    for kind, get_path in (("color", data_loader.get_color_filepath), ("depth", data_loader.get_depth_filepath)):
        absent = [fid for fid in frame_ids if not get_path(fid).is_file()]
        if absent:
            shown = ", ".join(num_to_framename(fid) for fid in absent[:10])
            more = f", ... ({len(absent) - 10} more)" if len(absent) > 10 else ""
            missing.append(f"{len(absent)} {kind} frame(s) in {get_path(absent[0]).parent}: {shown}{more}")
    if missing:
        raise FileNotFoundError(
            f"Interaction {interaction_id} of {data_loader.root} cannot be processed, missing "
            + "; ".join(missing)
            + "."
        )
    return frame_ids


def make_frame_pairs_with_keyframes(
    frames: List[int],
    keyframe_interval: int = 5,  # K: keyframes are indices 0, K, 2K, ...
    max_keyframe_gap: Optional[int] = None,  # longest keyframe hop, in multiples of K; None = no limit
) -> List[Tuple[int, int]]:
    """
    Build pairs:
      - Consecutive by index: (frames[i], frames[i+1])
      - Keyframes only: connect frames at indices 0, K, 2K, ... with each other.
        If max_keyframe_gap is provided, only include keyframe pairs whose index-gap is <= max_keyframe_gap*K.
    """
    if not frames:
        return []

    frames = sorted(frames)
    n = len(frames)
    pairs = set()

    # Consecutive pairs
    for i in range(n - 1):
        pairs.add((frames[i], frames[i + 1]))

    # Keyframe pairs
    if keyframe_interval > 0:
        K = keyframe_interval
        key_idxs = list(range(0, n, K))
        for a in range(len(key_idxs)):
            for b in range(a + 1, len(key_idxs)):
                if max_keyframe_gap is not None and (key_idxs[b] - key_idxs[a]) // K > max_keyframe_gap:
                    continue
                pairs.add((frames[key_idxs[a]], frames[key_idxs[b]]))

    return sorted(pairs)


def make_frame_pairs_from_list(
    frames: List[int],
    window: int = 5,        # local window size (W), in *indices*
    long_stride: int = 10,  # long-term hop (K), in *indices*
    max_long_strides: Optional[int] = None,  # longest long-term hop, in multiples of K; None = no limit
) -> List[Tuple[int, int]]:
    """
    Return sorted unique (s, t) with s < t from the given frames,
    using *index-based* windows and long-term hops.

    Args:
        frames (List[int]): Sorted (or unsorted) list of frame IDs.
        window (int): Local window size (W), measured in indices.
        long_stride (int): Long-term hop (K), measured in indices.
        max_long_strides (Optional[int]): Include hops of up to this many K; if None, go until list end.

    Returns:
        List[Tuple[int, int]]: Sorted list of (s, t) frame ID pairs.
    """
    if not frames:
        return []

    frames = sorted(frames)
    n = len(frames)
    pairs = set()

    # Local window: within W indices ahead
    for i in range(n):
        j_max = min(n, i + window + 1)
        for j in range(i + 1, j_max):
            pairs.add((frames[i], frames[j]))

    # Long-term: jumps of K, 2K, ..., mK indices ahead
    if long_stride and long_stride > 0:
        for i in range(n):
            m = 1
            while True:
                if max_long_strides is not None and m > max_long_strides:
                    break
                j = i + m * long_stride
                if j >= n:
                    break
                pairs.add((frames[i], frames[j]))
                m += 1

    return sorted(pairs)


def get_valid_depth_mask(depth, min_depth=1e-4, max_depth=4.0):
    """
    Create a binary mask of valid depth values.

    Args:
        depth (np.ndarray): Depth map (H, W).
        min_depth (float): Minimum valid depth (exclusive).
        max_depth (float): Maximum valid depth (exclusive).

    Returns:
        np.ndarray: Binary mask (1 for valid, 0 for invalid).
    """
    return np.where(
        (depth > min_depth) & (depth < max_depth) & np.isfinite(depth),
        1,
        0
    ).astype(np.uint8)


def to_o3d_pcd(xyz):
    """
    Convert array of 3d points to open3d PointCloud
    xyz:       [N, 3]
    """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(xyz)
    return pcd


def align_poses_to_identity(poses):
    """
    Align a sequence of 4x4 camera poses so that the first pose becomes identity.

    Args:
        poses: (N, 4, 4) numpy array of homogeneous transforms. (assuming w2c)

    Returns:
        aligned: (N, 4, 4) numpy array with aligned[0] == np.eye(4).
    """
    poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[1:] != (4, 4):
        raise ValueError(f"`poses` must have shape (N,4,4), got {poses.shape}.")

    first_inv = np.linalg.inv(poses[0])
    aligned = poses @ first_inv
    # poses[0] @ inv(poses[0]) is the identity only up to rounding
    aligned[0] = np.eye(4)
    return aligned


def np_to_o3d_image(arr):
    """Open3D image from a numpy array."""
    return o3d.geometry.Image(np.ascontiguousarray(arr))


def copy_video_to_tmp_folder(config, data_loader, frame_ids):
    """Put the selected frames in a temporary folder for SAM 3's image-folder loader.

    The frames are linked, or copied where links are not supported. Returns the folder.
    """
    data_rgb_path = data_loader.color_dir
    dst_path = Path(config["output"]["output_dir"]) / config["output"]["video_tmp_folder"]
    dst_path.mkdir(parents=True, exist_ok=True)
    for frame_id in frame_ids:
        filename = f"{num_to_framename(frame_id)}.jpg"
        src = Path(data_rgb_path) / filename
        dst = dst_path / filename
        if dst.is_symlink() or dst.exists():
            dst.unlink()
        try:
            os.symlink(os.path.abspath(src), dst)
        except OSError:
            shutil.copy(src, dst)

    return dst_path


def delete_video_tmp_folder(config):
    """Remove the folder made by `copy_video_to_tmp_folder`."""
    dst_path = Path(config["output"]["output_dir"]) / config["output"]["video_tmp_folder"]
    if dst_path.exists() and dst_path.is_dir():
        shutil.rmtree(dst_path)


def cuda_cleanup(torch_use=True):
    """Fully release Python and CUDA memory."""
    gc.collect()
    if torch_use:
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()
