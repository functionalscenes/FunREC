"""Frames of a scene with their fragment poses and the pixels that show the static scene."""
from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np

from funrec.scene.video import FragmentVideo, fragment_config, fragment_dir
from funrec.utils.io import load_camera_poses, load_object_mask
from funrec.utils.mesh_cleanup import dilate

MAX_HIDDEN = 0.6  # share of the image; a part mask that covers more is not used
PIXEL_STEP = 4  # the small depth maps hold every 4th pixel per axis


def apply(T: np.ndarray, points: np.ndarray) -> np.ndarray:
    return points @ T[:3, :3].T + T[:3, 3]


def rotation_deg(R: np.ndarray) -> float:
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


def _read_masks(path: Path) -> Optional[Dict[int, np.ndarray]]:
    if not path.exists():
        return None
    with np.load(path) as data:
        return dict(zip((int(f) for f in data["frame_ids"]), data["masks"]))


class SceneFrames:
    """Depth, masks and fragment poses of every processed frame.

    A frame that two fragments share belongs to the later one; `seams` keeps its pose in the earlier one.
    """

    def __init__(self, config: Dict, video: FragmentVideo, video_dir: Path, mask_dilation: int = 8):
        self.video, self.config, self.video_dir = video, config, video_dir
        self.K = video.get_intrinsic_matrix()
        self.shape = (video.intrinsics.height, video.intrinsics.width)
        self.min_depth = config["video_sequence"]["min_depth"]
        self.max_depth = config["video_sequence"]["max_depth"]
        self.fragments = video.fragments
        self.fragment_of: Dict[int, int] = {}
        self.local: Dict[int, np.ndarray] = {}  # camera -> fragment
        self.seams: List[np.ndarray] = []  # fragment k+1 -> fragment k
        self.small: Dict[int, np.ndarray] = {}  # static depth, every PIXEL_STEP-th pixel, metres
        self.masked: Dict[int, np.ndarray] = {}  # packed (H, W) bool: hand or part, dilated

        self.suspect = set()  # fragments flagged as suspect by the camera_pose step
        self.mask_dilation = mask_dilation
        self._read = (None, None)  # (fragment, its hand masks)

        poses = []
        for k, fragment in enumerate(self.fragments):
            path = fragment_dir(video_dir, fragment, original=True) / config["output"]["camera_poses"] / "camera_poses.json"
            if not path.exists():
                raise FileNotFoundError(
                    f"Fragment {fragment['fragment_id']} ({fragment['type']}, frames {fragment['frames'][0]}-"
                    f"{fragment['frames'][-1]}) has no camera poses: {path} is missing. Every fragment needs them.")
            w2c = load_camera_poses(fragment_config(config, video_dir, fragment, original=True))
            diagnostics = path.with_name("diagnostics.json")
            if diagnostics.exists() and json.loads(diagnostics.read_text()).get("suspect"):
                self.suspect.add(k)
            poses.append({f: np.linalg.inv(w2c[f].astype(np.float64)) for f in fragment["frames"]})
        for k, (a, b) in enumerate(zip(self.fragments[:-1], self.fragments[1:])):
            frame = a["frames"][-1]
            if frame != b["frames"][0]:
                raise ValueError(f"Fragments {k} and {k + 1} share no frame ({frame}, {b['frames'][0]}).")
            self.seams.append(poses[k][frame] @ np.linalg.inv(poses[k + 1][frame]))
        for k, fragment in enumerate(self.fragments):
            for frame in fragment["frames"]:
                self.fragment_of[frame], self.local[frame] = k, poses[k][frame]
        self.frame_ids = sorted(self.fragment_of)

        for k, fragment in enumerate(self.fragments):
            out = fragment_dir(video_dir, fragment, original=True)
            hand = _read_masks(out / config["output"]["hand_seg"] / "hand_masks.npz")
            part = _read_masks(out / config["output"]["part_seg"] / "part_masks.npz")

            self._mask_fragment(k, lambda f: [m[f] for m in (hand, part) if m is not None])

        rows, cols = np.mgrid[0:self.shape[0]:PIXEL_STEP, 0:self.shape[1]:PIXEL_STEP]
        self.rays = np.stack([(cols - self.K[0, 2]) / self.K[0, 0], (rows - self.K[1, 2]) / self.K[1, 1],
                              np.ones(rows.shape)], axis=-1)

    def _mask_fragment(self, k: int, masks_of) -> None:
        def load(frame):
            depth = self.video.load_depth(frame)
            masked = np.zeros(self.shape, dtype=bool)
            for mask in masks_of(frame):
                masked |= mask
            if masked.any():
                masked = dilate(masked, self.mask_dilation)
            static = np.where(masked | (depth < self.min_depth) | (depth > self.max_depth), 0, depth)
            return np.packbits(masked), static[::PIXEL_STEP, ::PIXEL_STEP].astype(np.float32)

        own = [f for f in self.fragments[k]["frames"] if self.fragment_of[f] == k]
        with ThreadPoolExecutor(8) as executor:
            for frame, (masked, small) in zip(own, executor.map(load, own)):
                self.masked[frame], self.small[frame] = masked, small

    def widen_masks(self, k: int) -> None:
        """Masks for a fragment whose camera poses are replaced: hand, object region and part together.

        The part masks are left out where the masks together would hide more than MAX_HIDDEN of the image.
        """
        hand, part = self._read_fragment_masks(k)

        def masks_of(frame):
            masks = [self.object_mask(frame)] + ([hand[frame]] if hand is not None else [])
            if part is not None and np.mean(np.any(masks + [part[frame]], axis=0)) <= MAX_HIDDEN:
                masks.append(part[frame])
            return masks

        self._mask_fragment(k, masks_of)

    def hand_and_object_mask(self, frame: int) -> np.ndarray:
        k = self.fragment_of[frame]
        if k != self._read[0]:
            self._read = (k, self._read_fragment_masks(k)[0])
        mask = self.object_mask(frame)
        return dilate(mask if self._read[1] is None else mask | self._read[1][frame], self.mask_dilation)

    def _read_fragment_masks(self, k: int):
        out = fragment_dir(self.video_dir, self.fragments[k], original=True)
        return (_read_masks(out / self.config["output"]["hand_seg"] / "hand_masks.npz"),
                _read_masks(out / self.config["output"]["part_seg"] / "part_masks.npz"))

    def mask(self, frame: int) -> np.ndarray:
        """(H, W) bool: hand or moving part."""
        return np.unpackbits(self.masked[frame], count=self.shape[0] * self.shape[1]).reshape(self.shape).astype(bool)

    def object_mask(self, frame: int) -> np.ndarray:
        """(H, W) bool: region of the object that the fragment is about, empty if it has none."""
        fragment = self.fragments[self.fragment_of[frame]]
        mask = None
        if fragment["type"] == "dynamic":
            mask = load_object_mask(
                fragment_config(self.config, self.video_dir, fragment, original=True), frame)
        return np.zeros(self.shape, dtype=bool) if mask is None else mask

    def fragment_poses(self, k: int) -> Dict[int, np.ndarray]:
        """Camera -> fragment for all frames of a fragment, also the last one, which the next fragment owns."""
        poses = {f: self.local[f] for f in self.fragments[k]["frames"] if self.fragment_of[f] == k}
        last = self.fragments[k]["frames"][-1]
        if last not in poses:
            poses[last] = self.seams[k] @ self.local[last]
        return poses

    def replace_poses(self, k: int, poses: Dict[int, np.ndarray]) -> None:
        """New camera -> fragment poses for a fragment; the links to its neighbours follow."""
        ids = self.fragments[k]["frames"]
        if k > 0:
            self.seams[k - 1] = self.seams[k - 1] @ self.local[ids[0]] @ np.linalg.inv(poses[ids[0]])
        if k < len(self.seams):
            self.seams[k] = poses[ids[-1]] @ np.linalg.inv(self.local[ids[-1]])
        for f in ids:
            if self.fragment_of[f] == k:
                self.local[f] = poses[f]

    def points(self, frame: int, step: int = 1, drop_edges: bool = False) -> np.ndarray:
        """Static points of a frame in camera coordinates."""
        z = self.small[frame]
        ok = z > 0
        if drop_edges:  # pixels next to a depth jump
            near = cv2.erode(np.where(ok, z, 0), np.ones((3, 3), np.uint8))
            far = cv2.dilate(z, np.ones((3, 3), np.uint8))
            ok = ok & (near > 0) & (far - near < 2 * (0.015 + 0.02 * z))
        ok, z, rays = ok[::step, ::step], z[::step, ::step], self.rays[::step, ::step]
        return rays[ok] * z[ok][:, None]

    def speed(self) -> Dict[int, float]:
        """Rotation speed of the camera at every frame, degrees per frame step."""
        out = {}
        for fragment in self.fragments:
            frames = [f for f in fragment["frames"] if f in self.local]
            for i, f in enumerate(frames):
                near = [g for g in (frames[i - 1] if i else None, frames[i + 1] if i + 1 < len(frames) else None)
                        if g is not None and self.fragment_of[g] == self.fragment_of[f]]
                angles = [rotation_deg(self.local[g][:3, :3].T @ self.local[f][:3, :3]) / abs(g - f) for g in near]
                if self.fragment_of[f] == self.fragments.index(fragment):
                    out[f] = max(angles) if angles else 0.0
        return out
