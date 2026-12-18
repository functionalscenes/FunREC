import numpy as np
import open3d as o3d
from pytorch3d.structures import Meshes


def save_pred_vs_gt(pred_mesh: Meshes, gt_mesh: Meshes, out_path: str,
                    pred_color=(1.0, 0.0, 0.0), gt_color=(0.0, 0.0, 1.0)):
    """Save the predicted (red) and the GT mesh (blue) together in one .ply."""
    def mesh_to_o3d(mesh, color):
        verts = mesh.verts_list()[0].cpu().numpy()
        faces = mesh.faces_list()[0].cpu().numpy()
        color_arr = np.tile(np.array(color)[None, :], (verts.shape[0], 1))
        m = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(verts),
            o3d.utility.Vector3iVector(faces),
        )
        m.vertex_colors = o3d.utility.Vector3dVector(color_arr)
        return m

    pred_o3d = mesh_to_o3d(pred_mesh, pred_color)
    gt_o3d = mesh_to_o3d(gt_mesh, gt_color)
    combined = pred_o3d + gt_o3d
    combined.compute_vertex_normals()
    o3d.io.write_triangle_mesh(out_path, combined)

