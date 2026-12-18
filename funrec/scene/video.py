"""A video seen as a list of fragments, in the form that the pipeline steps expect.

The steps ask their data loader for frames, images and intrinsics and name what they work on by
an interaction id. `FragmentVideo` answers with the fragments of scene mode, so that every step runs
on a fragment exactly as it does on an annotated interaction. It reads no annotation.
"""
from __future__ import annotations

import copy
from pathlib import Path
from typing import Dict, List

from toolkit.dataset import Dataset

STATIC_ID_OFFSET = 1000  # static fragments are addressed by this plus their fragment id
SCENE_DIR = "scene"
RELOCALISED_DIR = "relocalised_fragments"


class FragmentVideo(Dataset):
    """Frames and intrinsics of a recording, plus its fragments."""

    def __init__(self, root: str | Path, fragments: List[Dict] = ()):
        self._open_video(root)
        self.fragments = list(fragments)
        self.poses_w2c = {}
        self._part_pose_cache = {}
        self.interactions = [
            {"interaction_id": unit_id(f), "frame_start": f["frames"][0], "frame_end": f["frames"][-1],
             "description": f.get("description", "")}
            for f in self.fragments]
        self.fragment_frames = {unit_id(f): f["frames"] for f in self.fragments}
        self._interactions_by_frame = self._index_interactions_by_frame()


def unit_id(fragment: Dict) -> int:
    """The id under which the steps address a fragment."""
    if fragment["type"] == "dynamic":
        return int(fragment["interaction_id"])
    return STATIC_ID_OFFSET + int(fragment["fragment_id"])


def scene_dir(video_dir: Path) -> Path:
    return Path(video_dir) / SCENE_DIR


def relocalised_dir(video_dir: Path, fragment: Dict) -> Path:
    return scene_dir(video_dir) / RELOCALISED_DIR / str(fragment["interaction_id"])


def fragment_dir(video_dir: Path, fragment: Dict, original: bool = False) -> Path:
    """Outputs of a fragment. A dynamic fragment has the folder of the single-interaction mode.

    When the alignment relocalised its camera poses and the later steps have been run again with them, that
    result is in a folder of its own and is returned instead, unless the original is asked for.
    """
    if fragment["type"] != "dynamic":
        return scene_dir(video_dir) / "static_fragments" / str(fragment["fragment_id"])
    relocalised = relocalised_dir(video_dir, fragment)
    if not original and relocalised.exists():
        return relocalised
    return Path(video_dir) / str(fragment["interaction_id"])


def fragment_config(config: Dict, video_dir: Path, fragment: Dict, original: bool = False) -> Dict:
    config = copy.deepcopy(config)
    config["output"]["output_dir"] = fragment_dir(video_dir, fragment, original)
    return config
