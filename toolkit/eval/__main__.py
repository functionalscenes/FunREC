#!/usr/bin/env python3
"""Evaluate predictions against the ground truth: `python -m toolkit.eval --help`.

An interaction counts as a failure if
- its prediction folder is missing,
- one of the predicted files that the selected tasks need is missing,
- its articulation type is wrong, or
- its evaluation raises, for example because a GT frame has no prediction. This stops the run
  unless --continue_on_error is given.
"""
import argparse
import json
import math
import os
import traceback
from collections import defaultdict

import numpy as np
from tqdm import tqdm

from ..dataset import STATUS_INCLUDED, Dataset
from ..interaction_lists import read_interaction_list, read_scene_list, read_split
from .part_pose_eval import DEFAULT_SEED

# The task evaluators are imported after the arguments are parsed, so that the optional
# dependencies (evo for camera_pose, pytorch3d for reconstruction) are only needed for their tasks.


def _gather_required_assets(cur_pred_path, tasks, pred_rel):
    """Return a list of (name, abs_path, is_dir_expected) required for the chosen tasks."""
    req = []
    if "articulation" in tasks or "part_pose" in tasks:
        req.append(("part_poses",
                    os.path.join(cur_pred_path, pred_rel["part_poses"]),
                    False))
    if "segmentation" in tasks:
        req.append(("part_masks",
                    os.path.join(cur_pred_path, pred_rel["part_masks"]),
                    True))
    if "camera_pose" in tasks:
        req.append(("camera_poses",
                    os.path.join(cur_pred_path, pred_rel["camera_poses"]),
                    False))
    if "reconstruction" in tasks:
        req.append(("part_mesh",
                    os.path.join(cur_pred_path, pred_rel["part_mesh"]),
                    False))
    return req


def _json_safe(obj):
    """Replace NaN/inf with null so the results file is valid JSON, not Python's
    NaN/Infinity extension that strict parsers reject."""
    if isinstance(obj, dict):
        return {k: _json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_json_safe(v) for v in obj]
    if isinstance(obj, (float, np.floating)):
        return float(obj) if math.isfinite(float(obj)) else None
    if isinstance(obj, (np.integer,)):
        return int(obj)
    return obj


def main():
    # This file lives in toolkit/eval/, so eval_utils/ sits beside it.
    CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))

    # Default path to the JSON file
    DEFAULT_PRED_RELATIVE_PATHS = os.path.join(CURRENT_DIR, "eval_utils", "PRED_RELATIVE_PATH.json")

    parser = argparse.ArgumentParser()
    parser.add_argument("--gt_dir", required=True, help="Path to ground truth data")
    parser.add_argument("--pred_dir", required=True, help="Path to predictions")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument(
        "--split",
        help=(
            "Split to evaluate, e.g. realfun4d_test.json: a JSON list of interactions. Only the "
            "listed interactions are evaluated."
        ),
    )
    selection.add_argument(
        "--scene_list_txt",
        help="Text file with one scene ID per line; all interactions of these scenes are evaluated.",
    )
    parser.add_argument(
        "--exclude_list_txt",
        default=None,
        help=(
            "Interactions to leave out of the evaluation, one '<scene> <interaction_id> [reason]' "
            "per line. They are not scored, do not count as failures, and are listed with their "
            "reason in the output."
        ),
    )
    parser.add_argument(
        "--only_included",
        action="store_true",
        help=(
            "Leave out interactions whose 'status' in interaction_annotations.json is not "
            "'included'. They are reported like the entries of --exclude_list_txt."
        ),
    )
    parser.add_argument(
        "--tasks",
        nargs="+",
        default=["segmentation", "camera_pose", "articulation", "part_pose", "reconstruction"],
        help=(
            'List of tasks to evaluate. Available tasks: '
            '"camera_pose", "segmentation", "articulation", "part_pose", "reconstruction"'
        ),
    )
    parser.add_argument("--frame_every", type=int, default=1, help="Take one every 'frame_every' frames")
    parser.add_argument(
        "--seed",
        type=int,
        default=DEFAULT_SEED,
        help=(
            "Seed for the mesh surface sampling behind ADD, ADD-S and the Chamfer distances."
        ),
    )
    parser.add_argument(
        "--continue_on_error",
        action="store_true",
        help=(
            "Record the exception and carry on when an interaction fails to evaluate, "
            "instead of aborting the whole run."
        ),
    )
    parser.add_argument(
        "--type_mismatch",
        choices=["penalize", "exclude"],
        default="penalize",
        help=(
            "What to do with an interaction whose predicted articulation type is wrong. "
            "'penalize' (default) keeps it in the evaluation with its articulation position, "
            "state and range errors set to the caps in art_eval.py, and scores it normally on "
            "the other tasks. 'exclude' drops those metrics and skips the other tasks for it. "
            "The articulation type error and the mismatch count are reported either way."
        ),
    )
    parser.add_argument(
        "--save_results_path",
        default=None,
        help="Path to save results JSON (if not provided, results are only printed)",
    )
    parser.add_argument(
        "--pred_relative_paths_json",
        default=DEFAULT_PRED_RELATIVE_PATHS,
        help="Path to JSON file containing relative prediction paths (default: eval_utils/PRED_RELATIVE_PATH.json)",
    )
    parser.add_argument(
        "--viz",
        action="store_true",
        help="Write figures for each interaction to --viz_dir.",
    )
    parser.add_argument(
        "--viz_dir",
        default=None,
        help=(
            "Directory for the figures written by --viz. Defaults to 'eval_viz' beside "
            "--save_results_path, or ./eval_viz if that is not given."
        ),
    )

    args = parser.parse_args()

    # Read pred paths
    with open(args.pred_relative_paths_json, "r") as f:
        PRED_RELATIVE_PATHS = json.load(f)

    # Read scenes, and with --split the interactions to evaluate
    if args.split:
        selection_path = args.split
        split_interactions = read_split(args.split)
        scenes = list(dict.fromkeys(scene for scene, _ in split_interactions))
    else:
        selection_path = args.scene_list_txt
        split_interactions = None
        scenes = read_scene_list(args.scene_list_txt)

    gt_paths = [os.path.join(args.gt_dir, scene) for scene in scenes]
    pred_paths = [os.path.join(args.pred_dir, scene) for scene in scenes]

    # A scene missing from --gt_dir stops the run at that scene; say so before any is evaluated.
    missing_scenes = [scene for scene, gt_path in zip(scenes, gt_paths) if not os.path.isdir(gt_path)]
    if missing_scenes and not args.continue_on_error:
        parser.error(
            f"{len(missing_scenes)} of {len(scenes)} scenes in {selection_path} are not found "
            f"in {args.gt_dir}: {', '.join(missing_scenes)}"
        )

    def annotated_ids(scene):
        """Interaction IDs annotated in a scene, None if its annotations are not found."""
        annotations_path = os.path.join(args.gt_dir, scene, "interaction_annotations.json")
        if not os.path.isfile(annotations_path):
            return None
        with open(annotations_path, "r") as f:
            return {int(seg["interaction_id"]) for seg in json.load(f)}

    if split_interactions is not None:
        ids_per_scene = {scene: annotated_ids(scene) for scene in scenes}
        unknown = [
            f"{scene} {interaction_id}"
            for scene, interaction_id in split_interactions
            if ids_per_scene[scene] is not None and interaction_id not in ids_per_scene[scene]
        ]
        if unknown:
            parser.error(
                f"{args.split} lists interactions that are not annotated in their scene: " + ", ".join(unknown)
            )
        split_interactions = set(split_interactions)

    # Interactions left out on request: {(scene, interaction_id): reason}.
    exclude_list = read_interaction_list(args.exclude_list_txt) if args.exclude_list_txt else {}
    # An entry that names no annotated interaction is a mistake in the list; entries for
    # scenes that are not evaluated are fine, the same list serves any subset of scenes.
    unknown_exclusions = []
    for scene, interaction_id in exclude_list:
        ids = annotated_ids(scene) if scene in scenes else None
        if ids is not None and interaction_id not in ids:
            unknown_exclusions.append(f"{scene} {interaction_id}")
    if unknown_exclusions:
        parser.error(
            f"{args.exclude_list_txt} lists interactions that are not annotated in their scene: "
            + ", ".join(unknown_exclusions)
        )
    other_scene_exclusions = sum(scene not in scenes for scene, _ in exclude_list)
    if other_scene_exclusions:
        print(
            f"[Info] {other_scene_exclusions} entries of {args.exclude_list_txt} are for scenes "
            f"that are not in {selection_path}."
        )
    excluded_interactions = []  # what was actually left out, in evaluation order
    not_included_evaluated = []  # status other than 'included', evaluated because --only_included is off
    seg_no_gt_mask = []  # interactions whose label is in none of their GT masks

    frame_every = args.frame_every
    if frame_every < 1:
        parser.error(f"--frame_every must be >= 1, got {frame_every}")
    penalize_type_mismatch = args.type_mismatch == "penalize"

    VIZ_errors = args.viz
    if args.viz_dir is not None:
        viz_dir = args.viz_dir
    elif args.save_results_path is not None:
        viz_dir = os.path.join(os.path.dirname(os.path.abspath(args.save_results_path)), "eval_viz")
    else:
        viz_dir = "eval_viz"

    # Import only what the selected tasks need (see the note beside the imports above).
    importing = None
    try:
        if "segmentation" in args.tasks:
            importing = "segmentation"
            from .seg_eval import evaluate_part_masks
        if "camera_pose" in args.tasks:
            importing = "camera_pose"
            from .cam_pose_eval import evaluate_camera_pose
        if "articulation" in args.tasks:
            importing = "articulation"
            from .art_eval import evaluate_articulation
        if "part_pose" in args.tasks:
            importing = "part_pose"
            from .part_pose_eval import evaluate_part_pose
        if "reconstruction" in args.tasks:
            importing = "reconstruction"
            from .geometry_eval import evaluate_geometry
    except ImportError as exc:
        raise SystemExit(
            f"[Error] The {importing} task needs the Python package '{exc.name}', which is not installed "
            f"in this environment. Install the evaluation dependencies with `bash install.sh --eval`, "
            f"or leave {importing} out of --tasks."
        ) from None

    all_results = {}

    # ---- Failure accounting
    failure_missing_pred_count = 0
    failure_art_type_mismatch_count = 0
    failure_missing_asset_count = 0
    failure_exception_count = 0
    total_count = 0

    # Iterate through the scenes
    for scene_id, gt_path, pred_path in tqdm(
        zip(scenes, gt_paths, pred_paths), total=len(scenes), desc="Evaluating scenes"
    ):
        result = {}

        try:
            ds = Dataset(gt_path)
            interaction_intervals = ds.get_interaction_intervals(as_int=True)
        except Exception as exc:
            if not args.continue_on_error:
                raise
            print(f"[Error] Could not load scene '{scene_id}': {exc!r}")
            all_results[scene_id] = {"error": "scene_load_failed", "exception": repr(exc)}
            continue

        # Figures are written under a per-scene subdirectory: the filenames carry only the
        # interaction ID and start frame, which collide across scenes.
        scene_viz_dir = os.path.join(viz_dir, scene_id)

        # Iterate through the interactions IDs of the scene
        for i, interaction_interval in enumerate(interaction_intervals):
            interaction_id = interaction_interval["interaction_id"]
            if split_interactions is not None and (scene_id, interaction_id) not in split_interactions:
                continue

            # Interactions left out on request are neither scored nor counted.
            status = interaction_interval["status"]
            exclusion_reason = None
            if (scene_id, interaction_id) in exclude_list:
                exclusion_reason = (
                    exclude_list[(scene_id, interaction_id)]
                    or f"listed in {os.path.basename(args.exclude_list_txt)}"
                )
            elif status != STATUS_INCLUDED:
                if args.only_included:
                    exclusion_reason = f"status '{status}'"
                    if interaction_interval["reason"]:
                        exclusion_reason += f": {interaction_interval['reason']}"
                else:
                    not_included_evaluated.append(f"{scene_id}/{interaction_id}")
            if exclusion_reason is not None:
                excluded_interactions.append(
                    {"scene": scene_id, "interaction_id": interaction_id, "reason": exclusion_reason}
                )
                continue

            total_count += 1  # count all evaluated interactions

            frame_start = interaction_interval["start"]
            frame_end = interaction_interval["end"]

            result[interaction_id] = {}

            cur_pred_path = os.path.join(pred_path, str(interaction_id))

            print(f"[*] Evaluating {scene_id}, interaction {interaction_id} ({frame_start}-{frame_end})")

            # --- Case 1: prediction folder missing -> failure & skip
            if not os.path.exists(cur_pred_path):
                print(
                    f"[Warning] Missing prediction for scene '{scene_id}', interaction {interaction_id} "
                    f"(expected folder: {cur_pred_path})"
                )
                failure_missing_pred_count += 1
                result[interaction_id] = {"error": "missing_prediction"}
                continue  # Skip to next interaction

            # --- Case 2: check that all required predicted assets exist for the selected tasks
            missing_assets = []
            for name, abs_path, expect_dir in _gather_required_assets(cur_pred_path, args.tasks, PRED_RELATIVE_PATHS):
                if expect_dir:
                    if not os.path.isdir(abs_path) or (len(os.listdir(abs_path)) == 0):
                        missing_assets.append((name, abs_path))
                else:
                    if not os.path.isfile(abs_path):
                        missing_assets.append((name, abs_path))

            if missing_assets:
                failure_missing_asset_count += 1
                result[interaction_id] = {
                    "error": "missing_predicted_asset",
                    "missing_assets": [{ "key": k, "path": p } for k, p in missing_assets],
                }
                print(
                    f"[Warning] Missing assets for scene '{scene_id}', interaction {interaction_id}: "
                    + ", ".join([f"{k} -> {p}" for k, p in missing_assets])
                )
                continue  # Skip to next interaction

            # --- Articulation is evaluated first: under the 'exclude' policy a type
            #     mismatch skips the remaining tasks for this interaction.
            task = None  # the task being evaluated, named in the result if it raises
            try:
                art_type_mismatch = False
                if "articulation" in args.tasks:
                    task = "articulation"
                    part_pose_gt_filepath = ds.root / "parts" / f"part_poses_{interaction_id}.json"
                    part_pose_pred_filepath = os.path.join(
                        cur_pred_path, PRED_RELATIVE_PATHS["part_poses"]
                    )
                    # The hinge position error is measured over the part's extent along the hinge.
                    gt_part_mesh_path = ds.root / "parts" / f"part_{interaction_id}.ply"
                    cam_pose_gt_filepath = ds.camera_pose_filepath

                    (
                        art_gt_type,
                        art_type_error,
                        art_orientation_error,
                        art_position_error,
                        art_position_error_line_line,
                        art_range_error,
                        art_state_error,
                    ) = evaluate_articulation(
                        part_pose_gt_filepath,
                        part_pose_pred_filepath,
                        gt_part_mesh_path,
                        cam_pose_gt_filepath,
                        interaction_id,
                        frame_start,
                        frame_end,
                        frame_every=frame_every,
                        viz=VIZ_errors,
                        viz_dir=scene_viz_dir,
                        penalize_type_mismatch=penalize_type_mismatch,
                    )

                    # GT type, for the averages per joint type
                    result[interaction_id]["art_gt_type"] = art_gt_type

                    # The average of the type error is the error rate over all interactions.
                    # On a mismatch, evaluate_articulation has capped or dropped the metrics
                    # below according to --type_mismatch.
                    result[interaction_id]["art_type_error"] = art_type_error
                    result[interaction_id]["art_orientation_error"] = art_orientation_error
                    result[interaction_id]["art_position_error"] = art_position_error
                    result[interaction_id]["art_position_error_line_line"] = art_position_error_line_line
                    result[interaction_id]["art_range_error"] = art_range_error
                    result[interaction_id]["art_state_error"] = art_state_error

                    if art_type_error == 1:
                        failure_art_type_mismatch_count += 1
                        art_type_mismatch = True
                        action = (
                            "articulation errors capped; still scored on the other tasks"
                            if penalize_type_mismatch
                            else "articulation errors dropped; skipping the other tasks"
                        )
                        print(
                            f"[Warning] Articulation type mismatch for scene '{scene_id}', interaction "
                            f"{interaction_id} (GT {art_gt_type}) — {action}."
                        )
                        result[interaction_id]["error"] = "articulation_type_mismatch"

                # Under the 'exclude' policy a type mismatch also removes the interaction from
                # the remaining tasks; under 'penalize' it is scored like any other.
                if art_type_mismatch and not penalize_type_mismatch:
                    continue

                if "segmentation" in args.tasks:
                    task = "segmentation"
                    masks_gt_dir = ds.masks_dir
                    masks_pred_dir = os.path.join(cur_pred_path, PRED_RELATIVE_PATHS["part_masks"])
                    mean_iou, has_gt_mask = evaluate_part_masks(
                        masks_gt_dir,
                        masks_pred_dir,
                        interaction_id,
                        frame_start,
                        frame_end,
                        frame_every=frame_every,
                    )
                    result[interaction_id]["mean_iou"] = mean_iou
                    if not has_gt_mask:
                        # Nothing to score against: mean_iou is None and stays out of the mean.
                        result[interaction_id]["seg_no_gt_mask"] = True
                        seg_no_gt_mask.append(f"{scene_id}/{interaction_id}")

                if "camera_pose" in args.tasks:
                    task = "camera_pose"
                    cam_pose_gt_filepath = ds.camera_pose_filepath
                    cam_pose_pred_filepath = os.path.join(
                        cur_pred_path, PRED_RELATIVE_PATHS["camera_poses"]
                    )
                    cam_metrics = evaluate_camera_pose(
                        cam_pose_gt_filepath,
                        cam_pose_pred_filepath,
                        interaction_id,
                        frame_start,
                        frame_end,
                        frame_every=frame_every,
                        viz=VIZ_errors,
                        viz_dir=scene_viz_dir,
                    )
                    # ate, ate_aligned, rpe_trans, rpe_rot
                    result[interaction_id].update(cam_metrics)

                if "part_pose" in args.tasks:
                    task = "part_pose"
                    gt_moving_ply_path = ds.root / "parts" / f"part_{interaction_id}.ply"

                    part_pose_gt_filepath = ds.root / "parts" / f"part_poses_{interaction_id}.json"
                    part_pose_pred_filepath = os.path.join(
                        cur_pred_path, PRED_RELATIVE_PATHS["part_poses"]
                    )

                    cam_pose_gt_filepath = ds.camera_pose_filepath

                    (
                        mean_add_errors,
                        mean_adi_errors,
                        auc_add,
                        auc_adi,
                    ) = evaluate_part_pose(
                        part_pose_gt_filepath,
                        part_pose_pred_filepath,
                        gt_moving_ply_path,
                        cam_pose_gt_filepath,
                        interaction_id,
                        frame_start,
                        frame_end,
                        frame_every=frame_every,
                        viz=VIZ_errors,
                        viz_dir=scene_viz_dir,
                        seed=args.seed,
                    )

                    result[interaction_id]["mean_add_errors"] = mean_add_errors
                    result[interaction_id]["mean_adi_errors"] = mean_adi_errors
                    result[interaction_id]["auc_add"] = auc_add
                    result[interaction_id]["auc_adi"] = auc_adi

                if "reconstruction" in args.tasks:
                    task = "reconstruction"
                    gt_moving_ply_path = ds.root / "parts" / f"part_{interaction_id}.ply"
                    pred_moving_ply_path = os.path.join(cur_pred_path, PRED_RELATIVE_PATHS["part_mesh"])

                    cam_pose_gt_filepath = ds.camera_pose_filepath

                    result[interaction_id]["CD_m"] = evaluate_geometry(
                        gt_moving_ply_path,
                        pred_moving_ply_path,
                        cam_pose_gt_filepath,
                        interaction_id,
                        frame_start,
                        viz=VIZ_errors,
                        viz_dir=scene_viz_dir,
                        seed=args.seed,
                    )

            except Exception as exc:
                # Recorded as a failure. The metrics of the tasks that finished before the
                # failing one are kept and count in the averages.
                if not args.continue_on_error:
                    raise
                failure_exception_count += 1
                print(
                    f"[Error] Evaluation failed for scene '{scene_id}', interaction "
                    f"{interaction_id}, task {task}: {exc!r}"
                )
                traceback.print_exc()
                result[interaction_id].update({
                    "error": "evaluation_exception",
                    "failed_task": task,
                    "exception": repr(exc),
                })

        all_results[scene_id] = result

    # --- Report what was left out, and what was not scored for lack of ground truth ---
    if excluded_interactions:
        print(f"\n[Summary] Left out of the evaluation: {len(excluded_interactions)} interactions")
        for entry in excluded_interactions:
            print(f"  {entry['scene']}/{entry['interaction_id']}: {entry['reason']}")
    if not_included_evaluated:
        print(
            f"\n[Warning] {len(not_included_evaluated)} evaluated interactions have a status other than "
            f"'{STATUS_INCLUDED}' in their annotations ({', '.join(not_included_evaluated)}). "
            f"Pass --only_included to leave them out."
        )
    if seg_no_gt_mask:
        print(
            f"\n[Summary] Segmentation: {len(seg_no_gt_mask)} interactions have no ground-truth mask "
            f"(their label is in none of their GT masks) and are not part of the mean_iou average: "
            f"{', '.join(seg_no_gt_mask)}"
        )

    # --- Report failure rates ---
    failure_count = (
        failure_missing_pred_count
        + failure_art_type_mismatch_count
        + failure_missing_asset_count
        + failure_exception_count
    )
    failure_rate = (failure_count / total_count * 100.0) if total_count > 0 else 0.0
    print(
        f"\n[Summary] Failures: {failure_count}/{total_count} ({failure_rate:.2f}%) "
        f"| missing_pred: {failure_missing_pred_count}, "
        f"missing_asset: {failure_missing_asset_count}, "
        f"art_type_mismatch: {failure_art_type_mismatch_count}, "
        f"exception: {failure_exception_count}"
    )
    # The averages below are over the interactions that produced a metric. Failures are not
    # part of them, so they are to be read together with the failure rate.

    # --- Global averages across ALL scenes & interaction ids ---
    global_metric_values = defaultdict(list)
    per_type_metric_values = defaultdict(lambda: defaultdict(list))  # per-type articulation accumulators

    # A revolute state is an angle and a prismatic state a displacement, so a single
    # average over both types would add radians to metres. These are reported only in
    # their per-type form (art_state_error_revolute, art_state_error_prismatic, ...).
    # art_position_error and art_position_error_line_line need no such treatment: they are
    # None for prismatic GT, so their averages are already revolute-only and in metres.
    TYPE_DEPENDENT_METRICS = {"art_state_error", "art_range_error"}

    def _is_finite_number(val):
        return (
            isinstance(val, (int, float, np.number))
            and not isinstance(val, bool)
            and math.isfinite(float(val))
        )

    def _safe_add(metric, val):
        if not _is_finite_number(val):
            return
        global_metric_values[metric].append(val)

    # Collect global + per-type articulation metrics
    for scene_dict in all_results.values():
        for interaction_dict in scene_dict.values():
            if not isinstance(interaction_dict, dict):
                continue  # a scene-level error entry, not an interaction
            gt_type = interaction_dict.get("art_gt_type", None)
            for metric_name, metric_val in interaction_dict.items():
                if metric_name == "art_gt_type":
                    continue
                # Non-numeric entries ("error") and metrics dropped for this interaction
                # (None, e.g. a type mismatch under the 'exclude' policy) are skipped by
                # both accumulators, so they never reach np.mean.
                if metric_name not in TYPE_DEPENDENT_METRICS:
                    _safe_add(metric_name, metric_val)
                if (
                    gt_type in ("revolute", "prismatic")
                    and metric_name.startswith("art_")
                    and _is_finite_number(metric_val)
                ):
                    per_type_metric_values[metric_name][gt_type].append(metric_val)

    # Compute averages
    global_avg = {}
    for m, vals in global_metric_values.items():
        # keep only numeric values (floats, ints, numpy scalars)
        numeric_vals = [
            float(v)
            for v in vals
            if isinstance(v, (int, float, np.number)) and math.isfinite(float(v))
        ]
        if len(numeric_vals) > 0:
            global_avg[m] = float(np.mean(numeric_vals))

    # Add per-type articulation averages directly into global_avg
    for metric_name, typed_vals in per_type_metric_values.items():
        for gt_type, vals in typed_vals.items():
            if len(vals) > 0:
                global_avg[f"{metric_name}_{gt_type}"] = float(np.mean(vals))

    # ---- Add failure stats to global averages
    global_avg["failure_rate_percent"] = float(failure_rate)
    global_avg["failure_count"] = int(failure_count)
    global_avg["failure_missing_prediction_count"] = int(failure_missing_pred_count)
    global_avg["failure_missing_asset_count"] = int(failure_missing_asset_count)
    global_avg["failure_articulation_type_mismatch_count"] = int(failure_art_type_mismatch_count)
    global_avg["failure_exception_count"] = int(failure_exception_count)
    global_avg["total_interactions"] = int(total_count)
    if exclude_list or args.only_included:
        global_avg["excluded_interactions"] = len(excluded_interactions)
    if seg_no_gt_mask:
        global_avg["seg_no_gt_mask_count"] = len(seg_no_gt_mask)

    print("\n=== Global Averages (across all scenes & interaction ids) ===")
    for k, v in global_avg.items():
        if k.startswith("art_position_error_line_line"):
            continue  # kept in the results file only
        if isinstance(v, float):
            print(f"{k}: {v:.4f}")
        else:
            print(f"{k}: {v}")

    # Save results if requested
    if args.save_results_path:
        output = {
            "per_scene_per_interaction": all_results,
            "global_avg": global_avg,
        }
        if exclude_list or args.only_included:
            output["excluded_interactions"] = excluded_interactions
        with open(args.save_results_path, "w") as f:
            json.dump(_json_safe(output), f, indent=2, allow_nan=False)
        print(f"\n[OK] Results written to: {args.save_results_path}")


if __name__ == "__main__":
    main()
