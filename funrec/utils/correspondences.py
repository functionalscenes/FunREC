import os

import numpy as np


def save_correspondences(out_path, frame_id1, frame_id2, kpts1, kpts2):
    """
    Save the matches between two frames to `{frame_id1}_{frame_id2}.npy`.

    Args:
        out_path (str): Directory to save the file in.
        frame_id1, frame_id2 (int/str): Frame IDs.
        kpts1, kpts2 (ndarray): (N, 2) pixel coordinates; stored as one (N, 2, 2) array.
    """
    np.save(os.path.join(out_path, f"{frame_id1}_{frame_id2}.npy"), np.stack((kpts1, kpts2), axis=1))
