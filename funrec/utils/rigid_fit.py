"""Robust rigid fit between two sets of matched 3D points, with SupeRansac."""
import numpy as np
import pysuperansac

# Iterations of the fit. It does not stop early, so this is the number it runs.
RANSAC_MAX_ITERATIONS = 1000


def run_superansac_rigid_body_transform(matches_3d, inlier_thr=0.2, max_iterations=RANSAC_MAX_ITERATIONS):
    """
    Rigid motion that takes the source points to the target points.

    Args:
        matches_3d: (N, 6) matched points, [source xyz, target xyz]. The PROSAC sampler draws its
            samples from the first matches first.
        inlier_thr: largest distance of an inlier, in the unit of the points.
        max_iterations: number of iterations.

    Returns:
        T: (4, 4) transformation source -> target, the identity if no motion was found.
        mask: (N, 1) uint8, 1 for the inliers.
    """
    settings = pysuperansac.RANSACSettings()
    settings.inlier_threshold = inlier_thr
    settings.min_iterations = min(1000, max_iterations)
    settings.max_iterations = max_iterations
    settings.confidence = 0.999
    settings.sampler = pysuperansac.SamplerType.PROSAC
    settings.scoring = pysuperansac.ScoringType.MAGSAC
    settings.local_optimization = pysuperansac.LocalOptimizationType.NestedRANSAC
    settings.final_optimization = pysuperansac.LocalOptimizationType.LSQ

    # The points are shifted to non-negative coordinates, as SupeRansac's space partitioning needs.
    shift = np.min(matches_3d, axis=0)
    T1 = np.array([[1,0,0,0], [0,1,0,0], [0,0,1,0], [-shift[0], -shift[1], -shift[2], 1]])
    T2inv = np.array([[1,0,0,0], [0,1,0,0], [0,0,1,0], [shift[3], shift[4], shift[5], 1]])
    shifted = matches_3d - shift

    T, inliers, _, _ = pysuperansac.estimateRigidTransform(
        np.ascontiguousarray(shifted),
        np.max(shifted, axis=0),
        config=settings)

    mask = np.zeros((len(matches_3d), 1), dtype=np.uint8)
    mask[inliers] = 1

    # SupeRansac returns the transposed matrix
    T = np.eye(4) if T is None else (T1 @ T @ T2inv).T
    return T, mask
