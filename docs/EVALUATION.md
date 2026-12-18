# Evaluation

The evaluator compares predictions with the ground truth of RealFun4D and OmniFun4D. It does not
depend on the pipeline, so it can score [any method](#scoring-another-method) that writes its results
in the expected format.

- [Quick start](#quick-start)
- [Test splits](#test-splits)
- [Frame sampling](#frame-sampling)
- [Expected files](#expected-files)
- [Metrics](#metrics)
- [Failures](#failures)
- [Options](#options)
- [Results file](#results-file)
- [Scoring another method](#scoring-another-method)
- [Troubleshooting](#troubleshooting)

## Quick start

Two of the five tasks need extra packages: `camera_pose` needs **evo** and `reconstruction` needs
**pytorch3d**. Install both with:

```bash
bash install.sh --eval
```

Download the [test splits](#test-splits):

```bash
python toolkit/download.py --splits --output_dir data
```

Then score the predictions for RealFun4D:

```bash
python -m toolkit.eval \
  --gt_dir data/RealFun4D \
  --pred_dir output \
  --split data/splits/realfun4d_test.json \
  --frame_every 2 \
  --save_results_path result.json
```

or for OmniFun4D:

```bash
python -m toolkit.eval \
  --gt_dir data/OmniFun4D \
  --pred_dir output \
  --split data/splits/omnifun4d_test.json \
  --frame_every 2 \
  --save_results_path result.json
```

All five tasks run by default. Use `--tasks` to select some of them, for example
`--tasks segmentation articulation part_pose`, which needs no extra packages.

The evaluator expects a prediction for **every** interaction of the split and counts a missing one as a
failure. Run the pipeline on each of them first, see [USAGE.md](USAGE.md#quick-start).

## Test splits

The benchmark scores a fixed test split of each dataset, 60 interactions each. The splits are available
at <https://cvg-data.inf.ethz.ch/funrec/splits/>, and `python toolkit/download.py --splits` downloads
both to `data/splits/`:

| Dataset | Split file |
|---|---|
| RealFun4D | `realfun4d_test.json` |
| OmniFun4D | `omnifun4d_test.json` |

A split is a JSON list with one entry per interaction:

```json
[
  {
    "scene_id": "04da820a68",
    "interaction_id": 1,
    "articulation_type": "revolute",
    "description": "Open the white cabinet door on the right side of the shower"
  }
]
```

`--split` evaluates exactly these interactions. To evaluate other scenes, pass `--scene_list_txt` with
one scene ID per line instead; every annotated interaction of these scenes is then evaluated.

## Frame sampling

`--frame_every` selects the frames to score. It must match the frames that were predicted: 2 for
both shipped configs, or `video_sequence.frame_every` of a changed config.

The scored frames are `frame_start`, and then every `frame_every`-th frame up to `frame_end`. Each is
compared with the prediction for the same frame number.

**Every scored frame must have a prediction.** A missing frame is an error, so that a method cannot
improve its score by predicting fewer frames. Additional predicted frames are ignored.

## Expected files

`--gt_dir` and `--pred_dir` both contain one folder per scene. Predictions have one more level, for the
interaction:

```
<gt_dir>/<scene_id>/                  <pred_dir>/<scene_id>/<interaction_id>/
├── interaction_annotations.json      ├── part_seg/part_masks.npz
├── masks/XXXXX.png                   ├── camera_poses/camera_poses.json
├── scene/camera_poses.json           ├── part_poses/part_poses.json
└── parts/                            └── reconstruction/part.ply
    ├── part_poses_<id>.json
    └── part_<id>.ply
```

The pipeline writes exactly this layout. Only the files of the selected tasks are needed:

| Task | Predicted file |
|---|---|
| `segmentation` | `part_seg/part_masks.npz`, or one PNG per frame in `part_seg/` |
| `camera_pose` | `camera_poses/camera_poses.json` |
| `articulation`, `part_pose` | `part_poses/part_poses.json` |
| `reconstruction` | `reconstruction/part.ply` |

The ground-truth files are described in [DATA.md](DATA.md), and the predicted ones
[below](#scoring-another-method).

## Metrics

Lower is better for all metrics except `mean_iou`, `auc_add` and `auc_adi`.

### Segmentation

| Metric | Unit | Meaning |
|---|---|---|
| `mean_iou` | 0–1 | Intersection over union of the predicted and the true part mask, averaged over frames |

The metric compares binary masks. Every frame has the same weight, however large the
part appears in it. Frames in which both masks are empty are skipped.

### Camera pose

| Metric | Unit | Meaning |
|---|---|---|
| `ate` | m | Absolute trajectory error: RMSE of the camera positions, with both trajectories starting from the same first camera and no further alignment |
| `ate_aligned` | m | The same after a Sim(3) alignment (rotation, translation and scale). For comparison with methods that have no metric scale |
| `rpe_trans` | m | Relative pose error between consecutive scored frames, translation |
| `rpe_rot` | **deg** | Relative pose error between consecutive scored frames, rotation |

### Articulation

| Metric | Unit | Meaning |
|---|---|---|
| `art_type_error` | 0 or 1 | 1 if the joint type is wrong. The average is the error rate |
| `art_orientation_error` | **rad** | Angle between the predicted and the true axis, ignoring its sign (0 to π/2) |
| `art_position_error` | m | Distance between the predicted hinge line and the true hinge, measured along the extent of the part. Revolute only |
| `art_state_error` | rad or m | Mean error of the state over all scored frames |
| `art_range_error` | rad or m | Error of the total range of motion |

The states of revolute and prismatic parts have different units, so their averages are reported
separately, for example as `art_state_error_revolute` (rad) and `art_state_error_prismatic` (m).

`art_position_error` is measured along the part, not as the shortest distance between the two
lines: two lines that are slightly tilted against each other can pass close to one another far away
from the part, even if the hinge is wrong at the part itself.

### Part pose

| Metric | Unit | Meaning |
|---|---|---|
| `mean_add_errors` | m | ADD: mean distance between points on the part under the predicted and the true pose |
| `mean_adi_errors` | m | ADD-S: the same, but each point is compared with the closest one. Tolerates symmetric shapes |
| `auc_add`, `auc_adi` | 0–1 | Area under the accuracy curve for thresholds up to 0.1 m |

### Reconstruction

| Metric | Unit | Meaning |
|---|---|---|
| `CD_m` | **m²** | Chamfer distance between the predicted and the true mesh of the moving part |

The Chamfer distance is the sum of the mean *squared* distances in both directions. The evaluator also prints an approximate RMS distance in centimetres.


## Failures

An interaction counts as a failure in four cases. The cause is stored under `error` in the results file:

| `error` | Cause |
|---|---|
| `missing_prediction` | There is no folder for the interaction |
| `missing_predicted_asset` | The folder exists, but a required file is missing |
| `articulation_type_mismatch` | The joint type is wrong |
| `evaluation_exception` | The evaluation raised an error, for example because of a missing frame. Recorded only with `--continue_on_error`; otherwise the run stops |

> **Read the averages together with `failure_rate_percent`.** Each average covers only the interactions
> for which the metric could be computed. A method that fails on the difficult interactions can
> therefore have better averages.

With `--continue_on_error`, a scene whose ground truth cannot be loaded is recorded as
`scene_load_failed`. Its interactions do not enter the averages or the failure rate.

### Wrong joint type

An angle cannot be compared with a distance, so the position, state and range errors are undefined when
the predicted joint type is wrong. `--type_mismatch` sets what happens then:

- **`penalize`** (default) sets these errors to fixed values and scores the other tasks as usual. The
  values are 0.25 m for the position and π/2 rad for state and range if the part is revolute, and 0.25 m
  for state and range if it is prismatic.
- **`exclude`** leaves these errors out of the averages and skips the remaining tasks for the
  interaction.

In both cases the type error and the orientation error are still reported, and the interaction counts as
a failure.

## Options

| Option | Default | Meaning |
|---|---|---|
| `--gt_dir` | required | Dataset root |
| `--pred_dir` | required | Root of the predictions |
| `--split` | `--split` or `--scene_list_txt` is required | Split file; only its interactions are evaluated, see [Test splits](#test-splits) |
| `--scene_list_txt` | | Text file with one scene ID per line; all interactions of these scenes are evaluated |
| `--tasks` | all five | `segmentation`, `camera_pose`, `articulation`, `part_pose`, `reconstruction` |
| `--frame_every` | 1 | Score every N-th frame, see [Frame sampling](#frame-sampling) |
| `--only_included` | off | Skip interactions that the annotations mark as `excluded` |
| `--exclude_list_txt` | none | Skip the interactions in this file, one `<scene_id> <interaction_id> [reason]` per line |
| `--type_mismatch` | `penalize` | How to score a wrong joint type, see [above](#wrong-joint-type) |
| `--continue_on_error` | off | Record an error and go on instead of stopping |
| `--save_results_path` | none | Write the results to this JSON file. Without it they are only printed |
| `--seed` | 0 | Seed for sampling points on the meshes (ADD, ADD-S and Chamfer distance) |
| `--viz` | off | Write figures for each interaction |
| `--viz_dir` | `eval_viz/` next to the results file | Folder for these figures |
| `--pred_relative_paths_json` | built in | Where the predicted files are, see [Scoring another method](#scoring-another-method) |

Interactions left out by `--only_included` or `--exclude_list_txt` are neither scored nor counted as
failures. They are listed in the output with their reason.

## Results file

```json
{
  "per_scene_per_interaction": {
    "04da820a68": {
      "1": {
        "art_gt_type": "revolute",
        "art_type_error": 0,
        "art_orientation_error": 0.0052,
        "mean_iou": 0.898,
        "ate": 0.0041
      }
    },
    "09120884a7": {
      "1": {"error": "missing_prediction"}
    }
  },
  "global_avg": {
    "mean_iou": 0.898,
    "art_state_error_revolute": 0.065,
    "failure_rate_percent": 50.0,
    "failure_count": 1,
    "failure_missing_prediction_count": 1,
    "total_interactions": 2
  },
  "excluded_interactions": []
}
```

The example is shortened.

- `per_scene_per_interaction` holds the metrics of every interaction. `art_gt_type` is the true joint
  type, which is useful for grouping the results.
- `global_avg` holds the averages over all interactions, and the failure counts.
- `excluded_interactions` lists what was left out on request. It is present only with `--only_included`
  or `--exclude_list_txt`.
- Values that could not be computed are `null`.

## Scoring another method

Write the results of your method in the formats below, in the folders shown under
[Expected files](#expected-files).

**World frame.** Express all predictions in the camera of the first scored frame
(`frame_start`). The pose of this camera is the identity, and the part is in its rest
position, with state 0. Lengths are in metres and angles in radians.

| File | Format |
|---|---|
| Masks | One PNG per frame with the size of the color image, in which the part is non-zero. The file name starts with the frame number, for example `00100.png`. Alternatively one `part_masks.npz` with `masks` (N, H, W) and `frame_ids` (N) |
| Camera poses | JSON as in [DATA.md](DATA.md#camera-poses): world-to-camera matrices by frame number |
| Part poses | JSON as in [DATA.md](DATA.md#part-poses): type, axis, pivot (revolute only), and `state` and `T_part_world` by frame number |
| Part mesh | PLY file of the part in its rest position. A point cloud without faces also works |

If your files have other names, copy `toolkit/eval/eval_utils/PRED_RELATIVE_PATH.json`, change the
paths, and pass the copy with `--pred_relative_paths_json`. The paths are relative to
`<pred_dir>/<scene_id>/<interaction_id>/`:

```json
{
  "part_masks": "part_seg/",
  "camera_poses": "camera_poses/camera_poses.json",
  "part_poses": "part_poses/part_poses.json",
  "part_mesh": "reconstruction/part.ply"
}
```

Frame numbers are compared as integers, so `100` and `00100` are the same frame. A JSON file that
contains the same frame twice is rejected.

The metrics can also be called from Python. `toolkit.eval` provides `evaluate_mean_iou`,
`evaluate_camera_pose`, `evaluate_articulation`, `evaluate_part_pose` and `evaluate_geometry`.

## Troubleshooting

**`... GT frames ... have no prediction`.** `--frame_every` does not match the predictions, see [Frame sampling](#frame-sampling). If they do match, the prediction is incomplete.

**`The camera_pose task needs the Python package 'evo'`** (or `reconstruction` and `pytorch3d`). Run
`bash install.sh --eval`, or leave the task out of `--tasks`.

**Many interactions are reported as `missing_prediction`.** `--pred_dir` has no results for them. Run the
pipeline on every interaction of the split, and check that `--pred_dir` is its output folder.

**One interaction stops the whole evaluation.** Add `--continue_on_error` to record the error and go on.
