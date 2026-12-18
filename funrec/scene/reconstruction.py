"""Scene mode, stage 5: the functional scene in one world frame.

- Parts: the part mesh, part poses and articulation of every dynamic fragment, moved into the scene frame.
- Static scene: the depth of all frames of all fragments, fused with the aligned camera poses. Left
  out are hands, the part that moves in the frame, and every other part where it rests: in frames before
  its interaction as it was at the start of the interaction, in frames after it as it was left.

Written to <output_dir>/<scene_id>/scene/, in the layout of the datasets (docs/DATA.md):
static.ply, camera_poses.json, parts/part_<id>.ply and parts/part_poses_<id>.json.
"""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List

import cv2
import numpy as np
import open3d as o3d
import open3d.core as o3c

from funrec.scene.alignment import CAMERA_POSES_FILE, rigid_fit
from funrec.scene.frames import apply
from funrec.scene.video import fragment_config, fragment_dir, scene_dir
from funrec.utils.io import frame_keyed, load_hand_mask, load_part_mask
from funrec.utils.mesh_cleanup import (
    RENDER_REACH_PX, RENDER_SCALE, STATIC_MASK_DILATION_PX, STATIC_MIN_SEE_THROUGH, STATIC_SEE_THROUGH_MARGIN,
    STATIC_SEE_THROUGH_RATIO, Fusion, _ellipse, _nearest_depth_around, _on_surface, _project, _seen_through,
    dilate, drop_small_pieces, fuse)
from toolkit.dataset import num_to_framename

DEFAULTS = {
    "voxel_length": 0.006,
    "sdf_trunc": 0.03,
    "max_depth": 3.0,       # metres
    "min_frames": 3,        # a voxel needs this many frames to carry surface
    "see_through_every": 3,  # the free-space test uses every n-th frame
    "remove_resting_parts": True,
    "skip_suspect_parts": False,  # True: a part whose poses are marked suspect is not added to the scene
}


def reconstruction_settings(config) -> Dict:
    given = (config.get("scene") or {}).get("reconstruction") or {}
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown keys in scene.reconstruction: {sorted(unknown)}.")
    return {**DEFAULTS, **given}


def _write_mesh(path: Path, mesh) -> None:
    if not o3d.io.write_triangle_mesh(str(path), mesh, False, True):
        raise OSError(f"{path} could not be written.")


def load_scene_poses(path: Path) -> Dict[int, np.ndarray]:
    """World -> camera of every frame."""
    return frame_keyed({k: np.array(v, dtype=np.float64) for k, v in json.loads(path.read_text()).items()}, str(path))


class ScenePart:
    """The part of a dynamic fragment, moved into the scene frame."""

    def __init__(self, config, video_dir, fragment, scene_poses):
        out = fragment_dir(video_dir, fragment)
        self.id, self.fragment = int(fragment["interaction_id"]), fragment
        self.data = json.loads((out / config["output"]["part_poses"] / "part_poses.json").read_text())
        self.mesh = o3d.io.read_triangle_mesh(str(out / config["output"]["reconstruction"] / "part.ply"))
        poses = frame_keyed(self.data["poses"])
        local = load_scene_poses(out / config["output"]["camera_poses"] / "camera_poses.json")

        # The transform is fitted on points of the part, as seen in the frames of the fragment.
        vertices = np.asarray(self.mesh.vertices)
        sample = vertices[np.linspace(0, len(vertices) - 1, 200).astype(int)]
        before, after = [], []
        for f in fragment["frames"]:
            seen = apply(np.array(poses[f]["T_part_world"], dtype=np.float64), sample)
            before.append(seen)
            after.append(apply(np.linalg.inv(scene_poses[f]) @ local[f], seen))
        self.to_scene = rigid_fit(np.concatenate(before), np.concatenate(after))
        self.fit_error = float(np.sqrt(np.mean(np.sum(
            (apply(self.to_scene, np.concatenate(before)) - np.concatenate(after)) ** 2, axis=1))))

        self.mesh.transform(self.to_scene)
        inverse = np.linalg.inv(self.to_scene)
        self.poses = {f: self.to_scene @ np.array(p["T_part_world"], dtype=np.float64) @ inverse
                      for f, p in poses.items()}
        self.states = {f: float(p["state"]) for f, p in poses.items()}
        self.axis = self.to_scene[:3, :3] @ np.array(self.data["articulation_axis"], dtype=np.float64)
        pivot = self.data.get("articulation_pivot")
        self.pivot = None if pivot is None or len(pivot) != 3 else apply(self.to_scene, np.array(pivot, float)[None])[0]

    @property
    def suspect(self) -> bool:
        return bool((self.data.get("diagnostics") or {}).get("suspect", False))

    def pose_at(self, frame: int) -> np.ndarray:
        """Pose of the part in a frame: as it moves in its own fragment, at rest outside."""
        if frame in self.poses:
            return self.poses[frame]
        first, last = min(self.poses), max(self.poses)
        return self.poses[first if frame < first else last]

    def save(self, folder: Path) -> None:
        _write_mesh(folder / f"part_{self.id}.ply", self.mesh)
        (folder / f"part_poses_{self.id}.json").write_text(json.dumps({
            "articulation_type": self.data["articulation_type"],
            "articulation_axis": self.axis.tolist(),
            "articulation_pivot": None if self.pivot is None else self.pivot.tolist(),
            "state_range": [min(self.states.values()), max(self.states.values())],
            "object_label": self.fragment.get("object_label"),
            "description": self.fragment.get("description"),
            "suspect": self.suspect,
            "poses": {num_to_framename(f): {"state": self.states[f], "T_part_world": self.poses[f].tolist()}
                      for f in sorted(self.poses)},
        }, indent=1))


class StaticDepth:
    """Color and static depth of a frame: no hand, no moving part, no part at rest."""

    def __init__(self, config, video, video_dir, parts: List[ScenePart], scene_poses, settings):
        self.video, self.parts, self.poses, self.settings = video, parts, scene_poses, settings
        self.min_depth = config["video_sequence"]["min_depth"]
        self.K = video.get_intrinsic_matrix()
        self.owner = {f: (fragment_config(config, video_dir, fragment), fragment_dir(video_dir, fragment))
                      for fragment in video.fragments for f in fragment["frames"]}
        self.scenes = []
        for part in parts:
            scene = o3d.t.geometry.RaycastingScene(nthreads=1)
            scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(part.mesh))
            self.scenes.append(scene)

    def on_parts(self, frame: int, depth: np.ndarray) -> np.ndarray:
        """Pixels whose depth lies on one of the parts, posed as it stands in this frame."""
        height, width = (size // RENDER_SCALE for size in depth.shape)
        K = self.K.astype(np.float64).copy()
        K[:2] /= RENDER_SCALE
        on = np.zeros(depth.shape, dtype=bool)
        small = cv2.resize(depth, (width, height), interpolation=cv2.INTER_NEAREST)
        for part, scene in zip(self.parts, self.scenes):
            extrinsic = self.poses[frame] @ part.pose_at(frame)
            center = apply(extrinsic, np.asarray(part.mesh.get_center())[None])[0]
            radius = np.linalg.norm(part.mesh.get_max_bound() - part.mesh.get_min_bound()) / 2
            if center[2] < -radius or center[2] - radius > self.settings["max_depth"]:
                continue
            rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
                o3c.Tensor(K), o3c.Tensor(extrinsic), width, height)
            hit = scene.cast_rays(rays, nthreads=1)["t_hit"].numpy()
            found = np.isfinite(hit)
            if not found.any():
                continue
            near = cv2.erode(np.where(found, hit, 1e3).astype(np.float32), _ellipse(RENDER_REACH_PX))
            far = cv2.dilate(np.where(found, hit, -1e3).astype(np.float32), _ellipse(RENDER_REACH_PX))
            margin = 0.03 + 0.01 * np.abs(near)
            mask = (small > 0) & (small > near - margin) & (small < far + margin)
            on |= cv2.resize(dilate(mask, 1).astype(np.uint8), depth.shape[::-1], interpolation=cv2.INTER_NEAREST) > 0
        return on

    def load(self, frame: int):
        """(color, raw depth, static depth), depth in metres and 0 where there is none."""
        config, out = self.owner[frame]
        raw = self.video.load_depth(frame)
        raw[(raw < self.min_depth)] = 0
        moving = np.zeros(raw.shape, dtype=bool)
        if (out / config["output"]["hand_seg"] / "hand_masks.npz").exists():
            moving |= load_hand_mask(config, frame)
        if (out / config["output"]["part_seg"] / "part_masks.npz").exists():
            moving |= load_part_mask(config, frame)
        drop = raw > self.settings["max_depth"]
        if moving.any():
            drop |= dilate(moving, STATIC_MASK_DILATION_PX)
        if self.parts and self.settings["remove_resting_parts"]:
            drop |= self.on_parts(frame, raw)
        return self.video.load_color(frame), raw, np.where(drop, 0, raw).astype(np.float32)


def _in_order(load, frames, workers=8, ahead=32):
    """load(frame) of every frame, in order, with a bounded number of frames in memory."""
    with ThreadPoolExecutor(workers) as executor:
        for i in range(0, len(frames), ahead):
            yield from zip(frames[i:i + ahead], executor.map(load, frames[i:i + ahead]))


def fuse_scene(source: StaticDepth, frames: List[int], poses, fusion: Fusion, settings) -> o3d.geometry.TriangleMesh:
    mesh = fuse(((color, static, poses[f]) for f, (color, _, static) in _in_order(source.load, frames)),
                fusion, settings["min_frames"])
    if len(mesh.vertices) == 0:
        return mesh
    # Surface that cameras look through more often than they confirm it (see mesh_cleanup)
    vertices = np.asarray(mesh.vertices, dtype=np.float32)
    through, support = np.zeros((2, len(vertices)), dtype=np.int32)

    def test(frame):
        _, raw, static = source.load(frame)
        index, rows, cols, z = _project(vertices, poses[frame], fusion.intrinsics, raw.shape)
        seen = _seen_through(raw[rows, cols], _nearest_depth_around(raw)[rows, cols], z, STATIC_SEE_THROUGH_MARGIN)
        return index[seen], index[_on_surface(static[rows, cols], z)]

    for _, (seen, confirmed) in _in_order(test, frames[::settings["see_through_every"]], ahead=16):
        through[seen] += 1
        support[confirmed] += 1
    mesh.remove_vertices_by_mask((through >= STATIC_MIN_SEE_THROUGH) & (through > STATIC_SEE_THROUGH_RATIO * support))
    drop_small_pieces(mesh)
    mesh.compute_vertex_normals()
    return mesh


def compute_scene_reconstruction(config, video, video_dir: Path) -> Dict:
    settings = reconstruction_settings(config)
    out = scene_dir(video_dir)
    poses = load_scene_poses(out / CAMERA_POSES_FILE)
    folder = out / "parts"
    folder.mkdir(exist_ok=True)
    for old in folder.glob("part_*"):
        old.unlink()

    parts, missing = [], []
    for fragment in video.fragments:
        if fragment["type"] != "dynamic":
            continue
        if not (fragment_dir(video_dir, fragment) / config["output"]["reconstruction"] / "part.ply").exists():
            missing.append(int(fragment["interaction_id"]))
            continue
        part = ScenePart(config, video_dir, fragment, poses)
        if part.suspect and settings["skip_suspect_parts"]:
            missing.append(part.id)
            continue
        part.save(folder)
        parts.append(part)
        print(f"[scene_reconstruction] part {part.id}: {part.data['articulation_type']}, "
              f"fragment fits the scene to {part.fit_error * 1000:.0f} mm" + (", suspect" if part.suspect else ""))
    if missing:
        print(f"[scene_reconstruction] interactions without a part: {missing}")

    fusion = Fusion(video.get_intrinsic_matrix().astype(np.float64), settings["voxel_length"],
                    settings["sdf_trunc"], settings["max_depth"])
    source = StaticDepth(config, video, video_dir, parts, poses, settings)
    mesh = fuse_scene(source, sorted(poses), poses, fusion, settings)
    if len(mesh.triangles) == 0:
        raise RuntimeError("The scene has no static surface.")
    _write_mesh(out / "static.ply", mesh)
    print(f"[scene_reconstruction] static.ply: {len(mesh.vertices)} vertices, {len(parts)} parts")
    return {"parts": {p.id: {"fit_error_m": p.fit_error, "suspect": p.suspect} for p in parts},
            "without_part": missing, "vertices": len(mesh.vertices)}
