"""Scene mode: reconstruct a whole recording.

    python scripts/run_scene.py --config configs/config_real.yaml \\
        --dataset_path /path/to/dataset --scene_id <scene_id>

Stages, in order:
  fragments              split the video into static and dynamic fragments (Gemini)
  static_fragments       hand masks and camera poses of every static fragment
  dynamic_fragments      the single-interaction pipeline on every dynamic fragment
  alignment              one world frame for all fragments, then joint refinement of the camera poses
  relocalised_fragments  the later steps once more for dynamic fragments that the alignment relocalised
  scene_reconstruction   static scene mesh, part meshes and articulations in that frame

A dynamic fragment writes to <output_dir>/<scene_id>/<interaction_id>/, as scripts/run_system.py does;
everything that belongs to the scene is in <output_dir>/<scene_id>/scene/. A fragment that is already
complete is not computed again, and a fragment that fails does not stop the others.
"""
from __future__ import annotations

import datetime
import json
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal, Optional, Sequence, Tuple

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")  # before the first import that uses it, see run_system.py
sys.path.insert(0, str(Path(__file__).resolve().parent))

import tyro
import yaml

from run_system import STEP_REGISTRY, git_state, run_step, steps_to_skip
from toolkit.dataset import Dataset
from funrec.scene.fragments import compute_fragments, fragment_settings, load_fragments
from funrec.scene.video import FragmentVideo, fragment_config, fragment_dir, relocalised_dir, scene_dir, unit_id
from funrec.utils.articulation_type import articulation_result_path, save_articulation_result
from funrec.utils.common import check_interaction_inputs
from funrec.utils.config import check_config_keys

StageName = Literal["fragments", "static_fragments", "dynamic_fragments", "alignment", "relocalised_fragments",
                    "scene_reconstruction"]
STAGES: Tuple[StageName, ...] = (
    "fragments", "static_fragments", "dynamic_fragments", "alignment", "relocalised_fragments", "scene_reconstruction")

STATIC_STEPS = ("hand_segmentation", "camera_pose")
# The fragment stage has already asked for the type and the label, so articulation_type is not run.
DYNAMIC_STEPS = tuple(s for s in STEP_REGISTRY if s != "articulation_type")
# What depends on the camera poses; the steps before are linked from the original fragment.
RELOCALISED_STEPS = DYNAMIC_STEPS[DYNAMIC_STEPS.index("camera_pose") + 1:]
RELOCALISED_INPUTS = ("hand_seg", "object_seg", "oversegmentation", "articulation_type")
LAST_OUTPUT = {"static": "camera_poses/camera_poses.json", "dynamic": "reconstruction/part.ply"}


@dataclass
class Args:
    """Run FunREC on a whole recording and bring all its parts into one scene."""
    config: Annotated[Path, tyro.conf.arg(help="Path to the YAML config file (required).")]
    dataset_path: Annotated[Path, tyro.conf.arg(help="Root path of the dataset (required).")]
    scene_id: Annotated[str, tyro.conf.arg(help="Scene ID, the name of the scene's folder in the dataset (required).")]
    stages: Annotated[Sequence[StageName], tyro.conf.arg(help="Stages to run.")] = STAGES
    fragment_source: Annotated[
        Optional[Literal["gemini", "annotation"]],
        tyro.conf.arg(help="Where the interactions come from: 'gemini', or the annotated intervals and types of "
                           "the dataset ('annotation'). Default: scene.fragments.source.")] = None
    output_dir: Annotated[
        Optional[Path], tyro.conf.arg(help="Results go to <output_dir>/<scene_id>/. Default: output.output_dir "
                                           "of the config.")] = None


def run_fragments(config, video, video_dir, kind):
    """Every fragment of one kind through its steps. Returns one record per fragment."""
    records = []
    for fragment in (f for f in video.fragments if f["type"] == kind):
        name = f"{kind} fragment {fragment['fragment_id']}" + (
            f" (interaction {fragment['interaction_id']})" if kind == "dynamic" else "")
        record = {"fragment_id": fragment["fragment_id"], "type": kind, "steps": []}
        records.append(record)
        out = fragment_dir(video_dir, fragment, original=True)
        # An annotated interval can lack a type. Its cameras take part in the scene, its part is not
        # reconstructed.
        has_type = "articulation_type" in fragment
        steps = DYNAMIC_STEPS if has_type else STATIC_STEPS
        if (out / LAST_OUTPUT["dynamic" if has_type else "static"]).exists():
            print(f"[scene] {name}: already done")
            record["status"] = "already done"
            continue
        frag_config = fragment_config(config, video_dir, fragment, original=True)
        out.mkdir(parents=True, exist_ok=True)
        check_interaction_inputs(frag_config, video, unit_id(fragment))
        if has_type and not articulation_result_path(frag_config).exists():
            save_articulation_result(
                frag_config, fragment["articulation_type"], fragment["object_label"], "scene_fragments")
        print(f"\n[scene] {name}: frames {fragment['frames'][0]}-{fragment['frames'][-1]}")
        skip = steps_to_skip(config["video_sequence"].get("video_type", "real"))
        for step in steps:
            if step in skip:
                continue
            result = run_step(step, STEP_REGISTRY[step], frag_config, video.root, video, unit_id(fragment))
            record["steps"].append(result)
            if result["status"] != "ok":
                break
        record["status"] = "ok" if all(s["status"] == "ok" for s in record["steps"]) else "error"
    return records


def run_relocalised_fragments(config, video, video_dir):
    """The steps after camera_pose for the fragments whose camera poses the alignment replaced."""
    records = []
    for fragment in video.fragments:
        if fragment["type"] != "dynamic" or not relocalised_dir(video_dir, fragment).exists():
            continue
        record = {"fragment_id": fragment["fragment_id"], "interaction_id": fragment["interaction_id"], "steps": []}
        records.append(record)
        out, original = relocalised_dir(video_dir, fragment), fragment_dir(video_dir, fragment, original=True)
        if "articulation_type" not in fragment:  # only its cameras are used
            record["status"] = "ok"
            continue
        if (out / LAST_OUTPUT["dynamic"]).exists():
            record["status"] = "already done"
            continue
        for key in RELOCALISED_INPUTS:
            name = config["output"].get(key, key)
            if not (out / name).exists():
                (out / name).symlink_to((original / name).resolve(), target_is_directory=True)
        print(f"\n[scene] interaction {fragment['interaction_id']} again, with relocalised camera poses")
        for step in RELOCALISED_STEPS:
            if step == "oversegmentation":
                continue
            result = run_step(step, STEP_REGISTRY[step], fragment_config(config, video_dir, fragment), video.root,
                              video, unit_id(fragment))
            record["steps"].append(result)
            if result["status"] != "ok":
                break
        record["status"] = "ok" if all(s["status"] == "ok" for s in record["steps"]) else "error"
    return records


def run(args: Args) -> None:
    config = yaml.safe_load(args.config.read_text()) or {}
    check_config_keys(config)
    if args.fragment_source:
        config.setdefault("scene", {}).setdefault("fragments", {})["source"] = args.fragment_source
    data_path = args.dataset_path / args.scene_id
    video_dir = Path(args.output_dir or config["output"]["output_dir"]) / args.scene_id
    out = scene_dir(video_dir)
    out.mkdir(parents=True, exist_ok=True)

    log = {"started": datetime.datetime.now().astimezone().isoformat(timespec="seconds"),
           "scene_id": args.scene_id, "stages": {}, "git": git_state(), "config": config}
    failed = []
    try:
        for stage in STAGES:
            if stage not in args.stages:
                continue
            print(f"\n##### scene stage: {stage} #####")
            t0 = time.perf_counter()
            record = {}
            if stage == "fragments":
                source = fragment_settings(config)["source"]
                loader = Dataset(data_path) if source == "annotation" else FragmentVideo(data_path)
                compute_fragments(config, loader, out)
            else:
                video = FragmentVideo(data_path, load_fragments(out)["fragments"])
                if stage in ("static_fragments", "dynamic_fragments"):
                    record["fragments"] = run_fragments(config, video, video_dir, stage.split("_")[0])
                    failed += [f"{stage} {r['fragment_id']}" for r in record["fragments"] if r["status"] == "error"]
                elif stage == "relocalised_fragments":
                    record["fragments"] = run_relocalised_fragments(config, video, video_dir)
                    failed += [f"{stage} {r['fragment_id']}" for r in record["fragments"] if r["status"] == "error"]
                elif stage == "alignment":
                    from funrec.scene.alignment import compute_alignment
                    record.update(compute_alignment(config, video, video_dir))
                else:
                    from funrec.scene.reconstruction import compute_scene_reconstruction
                    record.update(compute_scene_reconstruction(config, video, video_dir))
            record["seconds"] = time.perf_counter() - t0
            log["stages"][stage] = record
            print(f"##### {stage}: {record['seconds']:.0f} s #####")
    finally:
        with open(out / "run_log.jsonl", "a") as f:
            f.write(json.dumps(log, default=str) + "\n")
    if failed:
        print(f"[scene] Finished with failed fragments: {', '.join(failed)}")
        raise SystemExit(1)


if __name__ == "__main__":
    run(tyro.cli(Args))
