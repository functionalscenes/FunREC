import numpy as np


def transform_points(pts: np.ndarray, tf: np.ndarray) -> np.ndarray:
    """Apply a (4, 4) transformation to (N, 3) points."""
    assert pts.ndim == 2 and pts.shape[1] == 3, f"pts must be (N, 3), got {pts.shape}"
    pts_homo = np.concatenate([pts, np.ones((pts.shape[0], 1))], axis=1).astype(tf.dtype, copy=False)
    return (tf @ pts_homo.T).T[:, :3]
