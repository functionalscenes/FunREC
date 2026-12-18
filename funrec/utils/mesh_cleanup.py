"""Fusion of the static and the part mesh with clean-up, for the reconstruction step.

`model.reconstruction.cleanup` picks the rules: "strict", "soft" or "off". With "off" the masked
depth is fused into two TSDF volumes, and this module is not used.

The rules ask of every surface how many frames saw it, whether it lies on the part masks, and
whether cameras look through it.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, List, Optional, Sequence, Tuple

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c
from scipy.spatial import cKDTree


@dataclass(frozen=True)
class PartRules:
    """What a piece of surface needs to stay in the part mesh."""
    min_frames: int  # frames that observed it
    min_mask_vote: float  # share of the frames with a view of it in which it lies on the part mask
    drop_seen_through: bool  # remove it when cameras look through it more often than they see it


CLEANUP_MODES = ("strict", "soft", "off")
PART_RULES = {
    "strict": PartRules(min_frames=3, min_mask_vote=0.35, drop_seen_through=True),
    "soft": PartRules(min_frames=2, min_mask_vote=0.2, drop_seen_through=False),
}

# Depth edges: a pixel near the border of the part mask is left out when the depth changes by more
# than this, in metres per pixel as cv2.Sobel reports it (8 times the true change): 30 mm per pixel.
DEPTH_EDGE_BAND_PX = 30
DEPTH_EDGE_THRESHOLD = 0.24

# Pieces of a mesh
MIN_TRIANGLES = 200  # smaller connected pieces are dropped
LOOSE_AREA_SHARE = 0.05  # a piece of the part under this share of the largest one's area is dropped ...
LOOSE_GAP = 0.02  # ... when it is also further than this from the largest one, metres

# Part mesh
MASK_VOTE_DILATION_PX = 10
HAND_DILATION_PX = 5
MIN_FRAMES_PER_SIDE = 10  # the two sides of a hinged part are fused apart when each is seen this often
PART_SEE_THROUGH_MARGIN = 0.05  # metres, plus SEE_THROUGH_SLOPE times the depth
PART_MIN_SEE_THROUGH = 4  # frames
PART_SEE_THROUGH_RATIO = 2.0  # see-through frames per supporting frame

# Static mesh
STATIC_MASK_DILATION_PX = 3
PART_NEAR_MASK_PX = 25  # depth on the posed part is withheld this close to the part mask
MIN_PART_MOTION = 0.05  # metres; part surface that moves less does not stand for the part in the static tests
STATIC_SEE_THROUGH_MARGIN = 0.03
STATIC_MIN_SEE_THROUGH = 3
STATIC_SEE_THROUGH_RATIO = 0.5

SEE_THROUGH_SLOPE = 0.015
RENDER_SCALE = 4  # the posed part is rendered at 1/4 of the image size
RENDER_REACH_PX = 4  # and compared within this many pixels of the small image


def cleanup_mode(config) -> str:
    """`model.reconstruction.cleanup`, checked. "strict" when a config does not set it."""
    mode = config["model"]["reconstruction"].get("cleanup", "strict")
    if mode not in CLEANUP_MODES:
        # An unquoted `off` is a boolean in YAML.
        hint = ' (write "off" with quotes)' if mode is False else ""
        raise ValueError(
            f"model.reconstruction.cleanup is {mode!r}; it must be one of {', '.join(CLEANUP_MODES)}{hint}."
        )
    return mode


@dataclass
class Frame:
    color: np.ndarray  # (H, W, 3) uint8
    depth: np.ndarray  # (H, W) float32 metres, 0 where there is none
    part_mask: np.ndarray  # (H, W) bool
    hand_mask: np.ndarray  # (H, W) bool
    part_pixels: np.ndarray  # (H, W) bool, the pixels whose depth goes into the part mesh
    cam_pose: np.ndarray  # (4, 4) world -> camera
    part_pose: np.ndarray  # (4, 4) the part in the first frame -> the part in this frame, world coordinates

    @property
    def part_to_camera(self) -> np.ndarray:
        return self.cam_pose @ self.part_pose


@dataclass(frozen=True)
class Fusion:
    """Camera and TSDF settings, the same for both meshes."""
    intrinsics: np.ndarray  # (3, 3)
    voxel_length: float
    sdf_trunc: float
    max_depth: float


# ---------- Masks and meshes ----------

def _ellipse(radius: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))


def dilate(mask: np.ndarray, radius: int) -> np.ndarray:
    return cv2.dilate(mask.astype(np.uint8), _ellipse(radius)) > 0


def fuse(
    images: Iterable[Tuple[np.ndarray, np.ndarray, np.ndarray]], fusion: Fusion, min_frames: int = 1
) -> o3d.geometry.TriangleMesh:
    """TSDF fusion of (color, depth in metres, pose into the camera), then marching cubes.

    Voxels observed in fewer than `min_frames` frames carry no surface.
    """
    device = o3c.Device("CPU:0")
    grid = o3d.t.geometry.VoxelBlockGrid(
        ("tsdf", "weight", "color"), (o3c.float32, o3c.float32, o3c.float32), ((1), (1), (3)),
        fusion.voxel_length, 8, 50000, device,
    )
    intrinsics = o3c.Tensor(fusion.intrinsics.astype(np.float64))
    trunc_voxels = fusion.sdf_trunc / fusion.voxel_length
    fused_any = False
    for color, depth, pose in images:
        if not ((depth > 0) & (depth < fusion.max_depth)).any():
            continue
        depth_image = o3d.t.geometry.Image(o3c.Tensor(np.round(depth * 1000).astype(np.uint16)))
        color_image = o3d.t.geometry.Image(o3c.Tensor(np.ascontiguousarray(color)))
        extrinsics = o3c.Tensor(pose.astype(np.float64))
        try:
            blocks = grid.compute_unique_block_coordinates(
                depth_image, intrinsics, extrinsics, 1000.0, fusion.max_depth, trunc_voxels)
        except RuntimeError as error:
            # A frame whose depth touches no block adds nothing.
            if "No block is touched" not in str(error):
                raise
            continue
        grid.integrate(
            blocks, depth_image, color_image, intrinsics, intrinsics, extrinsics,
            1000.0, fusion.max_depth, trunc_voxels)
        fused_any = True
    if not fused_any:
        return o3d.geometry.TriangleMesh()

    # A voxel needs a weight, which is its number of frames, strictly above the threshold.
    mesh = grid.extract_triangle_mesh(weight_threshold=float(min_frames - 1)).to_legacy()
    mesh.vertex_colors = o3d.utility.Vector3dVector(np.clip(np.asarray(mesh.vertex_colors), 0, 1))
    return mesh


def drop_small_pieces(mesh: o3d.geometry.TriangleMesh, min_triangles: int = MIN_TRIANGLES) -> None:
    """Remove, in place, the connected pieces with fewer than `min_triangles` triangles."""
    if len(mesh.triangles) == 0:
        return
    piece, sizes, _ = mesh.cluster_connected_triangles()
    mesh.remove_triangles_by_mask(np.asarray(sizes)[np.asarray(piece)] < min_triangles)
    mesh.remove_unreferenced_vertices()


def drop_loose_pieces(
    mesh: o3d.geometry.TriangleMesh, area_share: float = LOOSE_AREA_SHARE, gap: float = LOOSE_GAP
) -> None:
    """Remove, in place, the pieces that are both small next to the largest one and apart from it."""
    if len(mesh.triangles) == 0:
        return
    piece, _, areas = mesh.cluster_connected_triangles()
    piece, areas = np.asarray(piece), np.asarray(areas)
    triangles, vertices = np.asarray(mesh.triangles), np.asarray(mesh.vertices)
    largest = int(areas.argmax())
    tree = cKDTree(vertices[np.unique(triangles[piece == largest])])
    loose = np.zeros(len(areas), dtype=bool)
    for i in np.flatnonzero(areas < area_share * areas[largest]):
        loose[i] = tree.query(vertices[np.unique(triangles[piece == i])])[0].min() > gap
    mesh.remove_triangles_by_mask(loose[piece])
    mesh.remove_unreferenced_vertices()


# ---------- Vertices against the frames ----------

def _project(vertices, pose, intrinsics, shape):
    """Vertices inside the image of a frame: their indices, rows, columns and depths."""
    pose, intrinsics = pose.astype(np.float32), intrinsics.astype(np.float32)
    points = vertices @ pose[:3, :3].T + pose[:3, 3]
    z = points[:, 2]
    in_front = np.maximum(z, 1e-6)
    cols = np.round(points[:, 0] / in_front * intrinsics[0, 0] + intrinsics[0, 2]).astype(np.int64)
    rows = np.round(points[:, 1] / in_front * intrinsics[1, 1] + intrinsics[1, 2]).astype(np.int64)
    height, width = shape
    index = np.flatnonzero((z > 0.1) & (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height))
    return index, rows[index], cols[index], z[index]


def _nearest_depth_around(depth):
    """Smallest depth in the 5 x 5 pixels around each pixel; infinite where there is none."""
    return cv2.erode(np.where(depth > 0, depth, np.inf).astype(np.float32), np.ones((5, 5), np.uint8))


def _seen_through(depth, nearest, z, margin):
    """The camera measured something clearly behind the vertex, also in the pixels around it."""
    return (depth > 0) & np.isfinite(nearest) & (z < nearest - (margin + SEE_THROUGH_SLOPE * z))


def _on_surface(depth, z):
    return (depth > 0) & (np.abs(z - depth) < 0.02 + 0.01 * z)


# ---------- Part mesh ----------

def split_by_side(vertices: np.ndarray, frames: Sequence[Frame]) -> Tuple[List[Frame], List[Frame]]:
    """Frames by the side of a flat part that their camera looks at.

    The sides are those of the plane through the part that is perpendicular to its thinnest direction.
    The first frame is in the first group. The plane is fitted to all vertices.
    """
    center = np.median(vertices, axis=0)
    offsets = vertices - center
    normal = np.linalg.eigh(offsets.T @ offsets)[1][:, 0]
    heights = np.array([normal @ (np.linalg.inv(frame.part_to_camera)[:3, 3] - center) for frame in frames])
    with_first = (heights >= 0) == (heights[0] >= 0)
    return (
        [frame for frame, same in zip(frames, with_first) if same],
        [frame for frame, same in zip(frames, with_first) if not same],
    )


def _unsupported_part_vertices(vertices, frames, fusion, rules):
    """Vertices of the part mesh that the masks or the free space of the frames speak against."""
    vertices = np.asarray(vertices, dtype=np.float32)
    on_mask, views, through, support = np.zeros((4, len(vertices)), dtype=np.int32)
    for frame in frames:
        index, rows, cols, z = _project(vertices, frame.part_to_camera, fusion.intrinsics, frame.depth.shape)
        depth = frame.depth[rows, cols]
        hidden = (depth > 0) & (z > depth + 0.03)
        view = ~hidden & ~dilate(frame.hand_mask, HAND_DILATION_PX)[rows, cols]
        views[index[view]] += 1
        on_mask[index[view & dilate(frame.part_mask, MASK_VOTE_DILATION_PX)[rows, cols]]] += 1
        if rules.drop_seen_through:
            nearest = _nearest_depth_around(frame.depth)[rows, cols]
            through[index[_seen_through(depth, nearest, z, PART_SEE_THROUGH_MARGIN)]] += 1
            support[index[_on_surface(depth, z)]] += 1
    unsupported = (views == 0) | (on_mask < rules.min_mask_vote * views)
    if rules.drop_seen_through:
        unsupported |= (through >= PART_MIN_SEE_THROUGH) & (through > PART_SEE_THROUGH_RATIO * support)
    return unsupported


def fuse_part_mesh(
    frames: Sequence[Frame], articulation_type: str, fusion: Fusion, rules: PartRules
) -> o3d.geometry.TriangleMesh:
    """Part mesh in its pose of the first frame."""
    def fuse_frames(subset):
        images = ((f.color, np.where(f.part_pixels, f.depth, 0), f.part_to_camera) for f in subset)
        return fuse(images, fusion, rules.min_frames)

    mesh = fuse_frames(frames)
    # The two sides of a flat revolute part are fused in volumes of their own.
    if articulation_type == "revolute" and len(mesh.vertices) > 100:
        sides = split_by_side(np.asarray(mesh.vertices), frames)
        if min(len(side) for side in sides) >= MIN_FRAMES_PER_SIDE:
            mesh = fuse_frames(sides[0]) + fuse_frames(sides[1])

    if len(mesh.vertices):
        mesh.remove_vertices_by_mask(_unsupported_part_vertices(mesh.vertices, frames, fusion, rules))
    drop_small_pieces(mesh)
    drop_loose_pieces(mesh)
    mesh.compute_vertex_normals()
    return mesh


# ---------- Static mesh ----------

def _posed_part_depths(part_mesh, frames, fusion) -> List[Optional[Tuple[np.ndarray, np.ndarray]]]:
    """Per frame, the nearest and the farthest depth of the moving part around every pixel.

    At 1 / RENDER_SCALE of the image size; nearest > farthest where there is no part. None for
    every frame when no part surface moves by MIN_PART_MOTION.
    """
    vertices = np.asarray(part_mesh.vertices)
    motion = np.zeros(len(vertices))
    for frame in frames:
        moved = vertices @ frame.part_pose[:3, :3].T + frame.part_pose[:3, 3]
        motion = np.maximum(motion, np.linalg.norm(moved - vertices, axis=1))
    moving = o3d.geometry.TriangleMesh(part_mesh)
    moving.remove_vertices_by_mask(motion < MIN_PART_MOTION)
    if len(moving.triangles) == 0:
        return [None] * len(frames)

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(moving))
    intrinsics = fusion.intrinsics.astype(np.float64).copy()
    intrinsics[:2] /= RENDER_SCALE
    reach = _ellipse(RENDER_REACH_PX)
    depths = []
    for frame in frames:
        height, width = (size // RENDER_SCALE for size in frame.depth.shape)
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3c.Tensor(intrinsics), o3c.Tensor(frame.part_to_camera.astype(np.float64)), width, height)
        depth = scene.cast_rays(rays)["t_hit"].numpy()
        hit = np.isfinite(depth)
        nearest = cv2.erode(np.where(hit, depth, 1e3).astype(np.float32), reach)
        farthest = cv2.dilate(np.where(hit, depth, -1e3).astype(np.float32), reach)
        depths.append((nearest, farthest))
    return depths


def _static_pixels(frame, posed):
    """Pixels with depth, without the hand, the part, and what lies on the posed part next to its mask."""
    depth = frame.depth
    static = (depth > 0) & ~dilate(frame.part_mask | frame.hand_mask, STATIC_MASK_DILATION_PX)
    if posed is not None:
        size = (depth.shape[1], depth.shape[0])
        nearest, farthest = (cv2.resize(d, size, interpolation=cv2.INTER_NEAREST) for d in posed)
        on_part = (depth > nearest - (0.03 + 0.01 * nearest)) & (depth < farthest + (0.03 + 0.01 * np.abs(farthest)))
        static &= ~(on_part & dilate(frame.part_mask, PART_NEAR_MASK_PX))
    return static


def _seen_through_static_vertices(vertices, frames, static_pixels, part_depths, fusion):
    """Vertices that cameras look through more often than they confirm them.

    A frame in which the moving part stands at the vertex does not confirm it.
    """
    vertices = np.asarray(vertices, dtype=np.float32)
    through, support = np.zeros((2, len(vertices)), dtype=np.int32)
    for frame, static, posed in zip(frames, static_pixels, part_depths):
        index, rows, cols, z = _project(vertices, frame.cam_pose, fusion.intrinsics, frame.depth.shape)
        depth, nearest = frame.depth[rows, cols], _nearest_depth_around(frame.depth)[rows, cols]
        through[index[_seen_through(depth, nearest, z, STATIC_SEE_THROUGH_MARGIN)]] += 1
        confirmed = static[rows, cols] & _on_surface(depth, z)
        if posed is not None:
            height, width = posed[0].shape
            small = np.minimum(rows // RENDER_SCALE, height - 1), np.minimum(cols // RENDER_SCALE, width - 1)
            margin = 0.03 + 0.01 * z
            confirmed &= ~((z > posed[0][small] - margin) & (z < posed[1][small] + margin))
        support[index[confirmed]] += 1
    return (through >= STATIC_MIN_SEE_THROUGH) & (through > STATIC_SEE_THROUGH_RATIO * support)


def fuse_static_mesh(
    frames: Sequence[Frame], part_mesh: o3d.geometry.TriangleMesh, fusion: Fusion
) -> o3d.geometry.TriangleMesh:
    """Static mesh in world coordinates; `part_mesh` is the result of `fuse_part_mesh`."""
    part_depths = _posed_part_depths(part_mesh, frames, fusion)
    static_pixels = [_static_pixels(frame, posed) for frame, posed in zip(frames, part_depths)]
    mesh = fuse(
        ((f.color, np.where(pixels, f.depth, 0), f.cam_pose) for f, pixels in zip(frames, static_pixels)), fusion)
    if len(mesh.vertices):
        mesh.remove_vertices_by_mask(
            _seen_through_static_vertices(mesh.vertices, frames, static_pixels, part_depths, fusion))
    drop_small_pieces(mesh)
    mesh.compute_vertex_normals()
    return mesh
