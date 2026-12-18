import json
import os

import numpy as np

from ...dataset import frame_keyed


def get_frame_initial_and_start_cameras(gt_traj_file, frame_start):
    """Return the GT world-to-camera poses of frame 0 and of ``frame_start``.

    Predictions treat the camera at ``frame_start`` as the identity, while the GT
    annotations are expressed relative to frame 0. The evaluators use this pair to
    map one convention onto the other.
    """
    if not os.path.isfile(gt_traj_file):
        raise FileNotFoundError(f"Camera pose file not found: {gt_traj_file}")

    with open(gt_traj_file, "r") as f:
        poses_w2c = frame_keyed(
            {k: np.array(v, dtype=np.float64) for k, v in json.load(f).items()},
            source=str(gt_traj_file),
        )

    if len(poses_w2c) <= 3:
        raise ValueError(f"Expected more than 3 poses in {gt_traj_file}, got {len(poses_w2c)}")

    for frame in (0, frame_start):
        if frame not in poses_w2c:
            raise KeyError(
                f"{gt_traj_file} has no camera pose for frame {frame:05d}. Frame 0 defines "
                f"the world coordinate system and frame_start is the interaction's origin; "
                f"both are required."
            )

    return poses_w2c[0], poses_w2c[frame_start]
