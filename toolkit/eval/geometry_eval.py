"""Chamfer distance of the reconstructed moving part."""
import os
from pathlib import Path

import numpy as np
import torch
from pytorch3d.io import load_ply
from pytorch3d.loss import chamfer_distance
from pytorch3d.ops import sample_points_from_meshes
from pytorch3d.structures import Meshes

from .eval_utils.cameras import get_frame_initial_and_start_cameras
from .eval_utils.recon_viz import save_pred_vs_gt

# Seed of the random surface sampling; the evaluator's --seed sets another one.
DEFAULT_SEED = 0

# Points sampled from each mesh before the Chamfer distance is computed.
N_CHAMFER_SAMPLES = 10000


def load_mesh(path):
    p = Path(path)
    if p.suffix.lower() != ".ply":
        raise ValueError(f"Expected a .ply file, got: {p.suffix} ({path})")
    verts, faces = load_ply(path)
    return Meshes(verts=[verts], faces=[faces])


def sample_points_from_vertices(
    meshes,
    num_samples: int = 10000,
) -> torch.Tensor:
    """
    Sample points directly from mesh vertices (even if no faces exist).

    Args:
        meshes: A Meshes object with a batch of N meshes.
        num_samples: Number of samples to draw per mesh.

    Returns:
        samples: (N, num_samples, 3) tensor of sampled vertex positions.
    """
    verts_list = meshes.verts_list()
    device = meshes.device
    N = len(verts_list)

    all_samples = []
    for verts in verts_list:
        num_verts = verts.shape[0]
        if num_verts == 0:
            samples = torch.zeros((num_samples, 3), device=device)
        else:
            # sample with replacement if needed
            replace = num_samples > num_verts
            idx = torch.randint(
                0, num_verts, (num_samples,), device=device
            ) if replace else torch.randperm(num_verts, device=device)[:num_samples]
            samples = verts[idx]
        all_samples.append(samples)

    samples = torch.stack(all_samples, dim=0)
    return samples


def transform_mesh(mesh: Meshes, T_4x4_np: np.ndarray) -> Meshes:
    """Apply a 4x4 (row-vector) rigid transform to a PyTorch3D Meshes."""
    assert T_4x4_np.shape == (4, 4)
    R = torch.from_numpy(T_4x4_np[:3, :3]).float()
    t = torch.from_numpy(T_4x4_np[:3, 3]).float()

    new_verts_list = []
    for V in mesh.verts_list():  # V: (Vtx, 3)
        Rdev = R.to(device=V.device, dtype=V.dtype)
        tdev = t.to(device=V.device, dtype=V.dtype)
        V_new = V @ Rdev.T + tdev  # row-vector convention
        new_verts_list.append(V_new)

    return Meshes(verts=new_verts_list, faces=mesh.faces_list())


def compute_chamfer(recon_pts, gt_pts, device: str = 'cuda'):
    """
    Bidirectional Chamfer distance between two point sets, in m^2.

    pytorch3d returns squared distances and sums the two directions: a 0.5 m gap gives
    0.25 + 0.25 = 0.5.
    """
    with torch.no_grad():
        dist, _ = chamfer_distance(
            recon_pts.to(device), gt_pts.to(device), batch_reduction=None, single_directional=False)
    return dist.item()


def compute_recon_error(pred_mesh, gt_mesh, n_samples=N_CHAMFER_SAMPLES, multiplier=1000.0,
                        seed=DEFAULT_SEED):
    torch.manual_seed(int(seed))
    gt_pts = sample_points_from_meshes(gt_mesh, num_samples=n_samples)
    if pred_mesh.faces_packed().shape[0] > 0:
        pred_pts = sample_points_from_meshes(pred_mesh, num_samples=n_samples)
    else:
        # A PLY with vertices only
        pred_pts = sample_points_from_vertices(pred_mesh, num_samples=n_samples)

    return compute_chamfer(pred_pts, gt_pts, device='cpu') * multiplier


def evaluate_geometry(gt_moving_ply_path, pred_moving_ply_path, gt_traj_file, interaction_id,
                      frame_start, viz=False, viz_dir="eval_viz", seed=DEFAULT_SEED):
    """
    Chamfer distance of the reconstructed moving part against the GT part mesh.

    Bidirectional and in m^2, see compute_chamfer. The static scene is not scored: its GT mesh
    covers the whole recording, of which one interaction sees a small area.

    Returns:
        CD_m (float): moving-part Chamfer distance, m^2.
    """
    cam_w2c_frame_0, cam_w2c_frame_start = get_frame_initial_and_start_cameras(gt_traj_file, frame_start)
    # Relative transform: cam_start -> cam_0 (both W2C)
    T_cam0_from_camStart = cam_w2c_frame_0 @ np.linalg.inv(cam_w2c_frame_start)

    if viz:
        os.makedirs(viz_dir, exist_ok=True)

    pred_moving_mesh = load_mesh(pred_moving_ply_path)
    gt_moving_mesh = load_mesh(gt_moving_ply_path)

    # Apply cam_start -> cam_0 to the PRED mesh
    pred_moving_mesh = transform_mesh(pred_moving_mesh, T_cam0_from_camStart)

    CD_m = compute_recon_error(pred_moving_mesh, gt_moving_mesh, multiplier=1.0, seed=seed)

    if viz:
        save_pred_vs_gt(
            pred_moving_mesh, gt_moving_mesh,
            os.path.join(viz_dir, f"moving_inter{interaction_id}_start{frame_start}_pred_vs_gt.ply"),
        )

    print("\nReconstruction:")
    print(f"CD_m : {float(CD_m):.4f} m^2  (RMS ≈ {np.sqrt(CD_m / 2) * 100:.1f} cm)")

    return float(CD_m)
