from __future__ import annotations

import datetime
import json
import os
import subprocess
import time
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Sequence, Literal, Annotated

# One OpenBLAS thread makes the rigid fits of SupeRansac repeatable. OpenBLAS reads the variable when
# it is loaded, so it is set before the first import that uses it. A value set by the user wins.
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import torch
import tyro
import yaml

from toolkit.dataset import Dataset

from funrec.compute_hand_segmentation import compute_hand_segmentation
from funrec.compute_articulation_type import compute_articulation_type
from funrec.compute_object_segmentation import compute_object_segmentation
from funrec.compute_camera_poses import compute_matches_and_camera_poses
from funrec.compute_oversegmentation import compute_oversegmentation
from funrec.compute_3d_tracks import compute_3d_tracks
from funrec.compute_moving_tracks import compute_moving_tracks
from funrec.compute_part_segmentation import compute_part_segmentation
from funrec.compute_part_poses import compute_part_poses
from funrec.compute_reconstruction import compute_reconstruction
from funrec.utils.articulation_type import check_gemini_key, load_articulation_type
from funrec.utils.common import check_interaction_inputs
from funrec.utils.config import check_config_keys
from funrec.utils.mesh_cleanup import cleanup_mode
from funrec.utils.oversegmentation import check_keyframe_intervals

# ------------------------- STEP IMPLEMENTATIONS -------------------------
def step_hand_segmentation(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_hand_segmentation(config, data_loader, interaction_id)


def step_articulation_type(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_articulation_type(config, data_loader, interaction_id)


def step_object_segmentation(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_object_segmentation(config, data_loader, interaction_id)


def step_camera_pose(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_matches_and_camera_poses(config, data_loader, interaction_id)


def step_oversegmentation(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_oversegmentation(config, data_loader, interaction_id)


def step_3d_tracks(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_3d_tracks(config, data_loader, interaction_id)


def step_moving_tracks(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    articulation_type = load_articulation_type(config)
    compute_moving_tracks(config, data_loader, interaction_id, articulation_type)


def step_part_segmentation(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_part_segmentation(config, data_loader, interaction_id)


def step_part_pose(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    articulation_type = load_articulation_type(config)
    compute_part_poses(config, data_loader, interaction_id, articulation_type)


def step_reconstruction(config: Dict[str, Any], data_path: Path, data_loader: Dataset, interaction_id: int) -> None:
    compute_reconstruction(config, data_loader, interaction_id)


# Registry and type for steps
StepName = Literal[
    "hand_segmentation",
    "articulation_type",
    "object_segmentation",
    "camera_pose",
    "oversegmentation",
    "3d_tracks",
    "moving_tracks",
    "part_segmentation",
    "part_pose",
    "reconstruction",
]

STEP_REGISTRY: Dict[StepName, Callable[[Dict[str, Any], Path, Dataset, int], None]] = {
    "hand_segmentation": step_hand_segmentation,
    "articulation_type": step_articulation_type,
    "object_segmentation": step_object_segmentation,
    "camera_pose": step_camera_pose,
    "oversegmentation": step_oversegmentation,
    "3d_tracks": step_3d_tracks,
    "moving_tracks": step_moving_tracks,
    "part_segmentation": step_part_segmentation,
    "part_pose": step_part_pose,
    "reconstruction": step_reconstruction,
}

# The steps that run when --steps is not given.
DEFAULT_STEPS: List[StepName] = list(STEP_REGISTRY)

# Steps that do not apply to a video_sequence.video_type (no hand in view in synthetic sequences).
SKIPPED_STEPS: Dict[str, set] = {"synthetic": {"hand_segmentation"}}


def steps_to_skip(video_type: str) -> set:
    return SKIPPED_STEPS.get(video_type, set())


# ------------------------------ UTILITIES ------------------------------
def fmt_seconds(s: float) -> str:
    ms = int(round((s - int(s)) * 1000))
    sec = int(s) % 60
    mins = (int(s) // 60) % 60
    hrs = int(s) // 3600
    if hrs:
        return f"{hrs}:{mins:02d}:{sec:02d}.{ms:03d}"
    return f"{mins}:{sec:02d}.{ms:03d}"


@contextmanager
def preserve_autocast_state() -> Iterator[None]:
    """Restore the thread's autocast settings when the block exits, also on error."""
    saved = {d: (torch.is_autocast_enabled(d), torch.get_autocast_dtype(d)) for d in ("cpu", "cuda")}
    cache_enabled = torch.is_autocast_cache_enabled()
    try:
        yield
    finally:
        for device, (enabled, dtype) in saved.items():
            torch.set_autocast_enabled(device, enabled)
            torch.set_autocast_dtype(device, dtype)
        torch.set_autocast_cache_enabled(cache_enabled)
        torch.clear_autocast_cache()


# Steps that run with TF32 matrix products. All other steps run in full precision.
TF32_STEPS = {"hand_segmentation", "object_segmentation"}


@contextmanager
def step_tf32(name: str) -> Iterator[None]:
    """Switch TF32 matrix products off for a step outside TF32_STEPS, and restore the setting on exit."""
    matmul = torch.backends.cuda.matmul
    before = matmul.allow_tf32
    if name not in TF32_STEPS:
        matmul.allow_tf32 = False
    try:
        yield
    finally:
        matmul.allow_tf32 = before


def apply_articulation_source(config: Dict[str, Any], source: Optional[str]) -> None:
    """Let --articulation_source override model.articulation_type.source."""
    if source is None:
        return
    model = config.setdefault("model", {})
    if not isinstance(model.get("articulation_type"), dict):
        model["articulation_type"] = {}
    model["articulation_type"]["source"] = source


def run_step(
    name: StepName,
    func: Callable[[Dict[str, Any], Path, Dataset, int], None],
    config: Dict[str, Any],
    data_path: Path,
    data_loader: Dataset,
    interaction_id: int,
) -> Dict[str, Any]:
    print(f"\n=== [{name}] START ===")
    t0 = time.perf_counter()
    status = "ok"
    error: Optional[str] = None
    try:
        with preserve_autocast_state(), step_tf32(name):
            func(config, data_path, data_loader, interaction_id)
    except Exception as e:
        status = "error"
        error = "".join(traceback.format_exception(type(e), e, e.__traceback__))
        print(f"[{name}] ERROR:\n{error}")
    dt = time.perf_counter() - t0
    print(f"=== [{name}] END ({fmt_seconds(dt)}) | status: {status} ===")
    return {"step": name, "seconds": dt, "status": status, "error": error}


RUN_LOG = "run_log.jsonl"


def git_state() -> Dict[str, Any]:
    """Commit of the code that produced the outputs, and whether it had uncommitted changes."""
    repo = Path(__file__).resolve().parents[1]
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=repo, capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], cwd=repo,
                                    capture_output=True, text=True, check=True).stdout.strip())
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}
    return {"commit": commit, "dirty": dirty}


def append_run_log(output_dir: Path, entry: Dict[str, Any]) -> None:
    """Append one line per invocation to <output_dir>/run_log.jsonl: config, code version, step statuses."""
    with open(output_dir / RUN_LOG, "a") as f:
        f.write(json.dumps(entry, default=str) + "\n")


# --------------------------------- Tyro ---------------------------------
@dataclass
class Args:
    """Run FunREC, or some of its steps, on one interaction of a scene."""

    config: Annotated[
        Path,
        tyro.conf.arg(help="Path to the YAML config file (required).")
    ]
    dataset_path: Annotated[
        Path,
        tyro.conf.arg(help="Root path of the dataset (required).")
    ]
    scene_id: Annotated[
        str,
        tyro.conf.arg(help="Scene ID, the name of the scene's folder in the dataset (required).")
    ]
    interaction_id: Annotated[
        int,
        tyro.conf.arg(help="Interaction ID within the scene; IDs start at 1 (required).")
    ]
    steps: Annotated[
        Sequence[StepName],
        tyro.conf.arg(help="Steps to perform.")  # choices auto-inferred from Literal/Enum
    ] = tuple(DEFAULT_STEPS)
    articulation_source: Annotated[
        Optional[Literal["gemini", "annotation", "saved"]],
        tyro.conf.arg(help="Where the articulation_type step takes the articulation type and the object "
                           "label from. 'gemini' asks Gemini. 'annotation' uses the ground-truth type and a "
                           "part noun from the interaction description, with no API call. 'saved' reads "
                           "type and label from predicted_interactions.json in the recording's folder. "
                           "Default: model.articulation_type.source of the config.")
    ] = None
    output_dir: Annotated[
        Optional[Path],
        tyro.conf.arg(help="Directory the results are written to, as <output_dir>/<scene_id>/<interaction_id>/. "
                           "Default: output.output_dir of the config.")
    ] = None


def run(args: Args) -> None:
    # Load config
    if not args.config.is_file():
        raise FileNotFoundError(f"Config file not found: {args.config}")
    with args.config.open("r") as f:
        config: Dict[str, Any] = yaml.safe_load(f) or {}
    check_config_keys(config)

    dataset_path = args.dataset_path
    scene_id = str(args.scene_id)
    data_path = dataset_path / scene_id

    apply_articulation_source(config, args.articulation_source)

    # Check the settings before any model is loaded
    if "articulation_type" in args.steps:
        check_gemini_key(config)
    check_keyframe_intervals(config, args.steps)
    if "reconstruction" in args.steps:
        cleanup_mode(config)  # raises on an unknown value

    data_loader = Dataset(data_path)

    interaction_id = int(args.interaction_id)
    check_interaction_inputs(config, data_loader, interaction_id)  # unknown interaction or missing frames: stop here

    # Results go to <output_dir>/<scene_id>/<interaction_id>/
    output_dir = Path(args.output_dir or config["output"]["output_dir"]) / scene_id / str(interaction_id)
    config["output"]["output_dir"] = output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Config file    : {args.config}")
    print(f"Dataset path   : {dataset_path}")
    print(f"Scene id       : {scene_id}")
    print(f"Interaction id : {interaction_id}")
    print(f"Data path      : {data_path}")
    print(f"Output path    : {output_dir}")
    print(f"Steps          : {', '.join(args.steps)}")

    video_type = config.get("video_sequence", {}).get("video_type", "real")
    skip_steps = steps_to_skip(video_type)

    # Run selected steps with timing; the steps after a failed one are not run
    started = datetime.datetime.now().astimezone().isoformat(timespec="seconds")
    wall_t0 = time.perf_counter()
    results: List[Dict[str, Any]] = []
    failed = False
    for name in args.steps:
        if failed:
            results.append({"step": name, "seconds": 0.0, "status": "not run", "error": None})
            continue
        if name in skip_steps:
            print(f"\n=== [{name}] SKIPPED (video_type='{video_type}') ===")
            results.append({"step": name, "seconds": 0.0, "status": "skipped", "error": None})
            continue
        func = STEP_REGISTRY[name]  # type: ignore[index]
        res = run_step(name, func, config, data_path, data_loader, interaction_id)
        results.append(res)
        failed = res["status"] != "ok"
    wall_dt = time.perf_counter() - wall_t0

    append_run_log(output_dir, {
        "started": started,
        "scene_id": scene_id,
        "interaction_id": interaction_id,
        "dataset_path": str(dataset_path),
        "config_file": str(args.config),
        "config": config,
        "git": git_state(),
        "steps": results,
        "wall_seconds": wall_dt,
    })

    # Print timing summary
    print("\n================= RUNTIME SUMMARY =================")
    name_width = max(12, max(len(str(r["step"])) for r in results))
    status_width = 8
    print(f"{'Step':{name_width}}  {'Status':{status_width}}  {'Duration'}")
    print("-" * (name_width + status_width + 13))
    for r in results:
        print(f"{r['step']:{name_width}}  {r['status']:{status_width}}  {fmt_seconds(r['seconds'])}")
    print("-" * (name_width + status_width + 13))
    total = sum(r["seconds"] for r in results)
    print(f"{'Total (sum steps)':{name_width}}  {'':{status_width}}  {fmt_seconds(total)}")
    print(f"{'Wall time':{name_width}}  {'':{status_width}}  {fmt_seconds(wall_dt)}")
    print("===================================================\n")

    if any(r["status"] not in ("ok", "skipped") for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    run(tyro.cli(Args))
