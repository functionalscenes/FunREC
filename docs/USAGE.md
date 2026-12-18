# Running the FunREC system

- [Before you start](#before-you-start)
- [Quick start](#quick-start)
- [Command-line options](#command-line-options)
- [The ten steps](#the-ten-steps)
- [Articulation type and object label](#articulation-type-and-object-label)
- [Output](#output)
- [Configuration](#configuration)
- [Running on custom data](#running-on-custom-data)
- [Troubleshooting](#troubleshooting)

## Before you start

1. Install FunREC and download the model checkpoints, as described in [INSTALL.md](../INSTALL.md).
2. Set the `GEMINI_API_KEY` environment variable. One step asks Gemini what kind of joint the part
   has. To run without a key, see
   [Articulation type and object label](#articulation-type-and-object-label).
3. Activate the environment and run every command from the repository root.

Hardware:

| | Minimum | Recommended |
|---|---|---|
| GPU | NVIDIA with bfloat16 support (Ampere or newer), 24 GB, e.g. RTX 3090 or RTX 4090 | 48 GB or more, e.g. A40, L40S, A100 or H100 |
| CPU | 4 cores | 8 cores |
| Host memory | 32 GB | 64 GB |

The shipped configs fit on a 24 GB GPU, also for 1920×1080 video. If a step runs out of GPU memory,
see [Troubleshooting](#troubleshooting).

## Quick start

Download the sample scene (0.7 GB), reconstruct it, and visualize the result:

```bash
# Download the sample
python toolkit/download.py --sample

# Run FunREC on the whole scene
python scripts/run_scene.py \
  --config configs/config_real.yaml \
  --dataset_path data/RealFun4D \
  --scene_id 89e5194e49

# Or run FunREC on a single interaction, which is faster than the whole recording
# python scripts/run_system.py \
#   --config configs/config_real.yaml \
#   --dataset_path data/RealFun4D \
#   --scene_id 89e5194e49 \
#   --interaction_id 1

# 4D visualizer
python -m toolkit.viz.viewer_4d --scene data/RealFun4D/89e5194e49 --pred output

# Interactive scene visualizer
python -m toolkit.viz.viewer_interactive --scene data/RealFun4D/89e5194e49 --pred output
```

Without a Gemini key, add `--fragment_source annotation` to the whole-scene command, or
`--articulation_source annotation` to the single-interaction command. The interactions and joint
types then come from the ground truth, and the labels from the interaction descriptions.

The first run takes longer, because it also downloads the SAM 3 and RoMaV2 weights.

The whole scene is in `output/89e5194e49/scene/`: the static mesh `static.ply`, and each part with its
joint in `parts/` (see [Scene files](CONFIGURATION.md#scene-files)). For a single interaction, the two
meshes are `output/89e5194e49/1/reconstruction/static.ply` and `part.ply`, and the joint is in
`output/89e5194e49/1/part_poses/part_poses.json`.

Each dataset has its own config:

| Dataset | Config |
|---|---|
| RealFun4D, and other real recordings | `configs/config_real.yaml` |
| OmniFun4D (synthetic) | `configs/config_synthetic.yaml` |

## Command-line options

`scripts/run_system.py` processes one interaction of one scene.

| Option | Required | Meaning |
|---|---|---|
| `--config` | yes | YAML config file |
| `--dataset_path` | yes | Dataset root, the folder that holds one folder per scene |
| `--scene_id` | yes | Scene ID, the name of the scene's folder |
| `--interaction_id` | yes | Interaction in that scene. IDs start at 1 |
| `--steps` | no | Steps to run, separated by spaces. Default: all ten |
| `--articulation_source` | no | `gemini`, `annotation` or `saved`, see [below](#articulation-type-and-object-label). Default: the value in the config |
| `--output_dir` | no | Where results are written. Default: `output.output_dir` in the config, which is `output/` |

## The ten steps

The steps run in this order. Each one saves its result to its own folder, and later steps read it
from there.

| | Step | What it does | Folder |
|---|---|---|---|
| 1 | `hand_segmentation` | Segments the person's hands and arms (SAM 3). Skipped with the synthetic config | `hand_seg/` |
| 2 | `articulation_type` | Finds the joint type, revolute or prismatic, and a short label of the object (Gemini) | `articulation_type/` |
| 3 | `object_segmentation` | Segments the object named by the label (SAM 3) | `object_seg/` |
| 4 | `camera_pose` | Estimates the camera trajectory from dense matches (RoMaV2) and a pose graph | `camera_poses/` |
| 5 | `oversegmentation` | Splits keyframes into small segments (SAM 1) | `oversegmentation/` |
| 6 | `3d_tracks` | Tracks points on and around the object in 3D (TAPIP3D) | `tracks/` |
| 7 | `moving_tracks` | Separates static from moving tracks and selects those of the moving part | `tracks/`, `tracks_viz/` |
| 8 | `part_segmentation` | Segments the moving part in every processed frame (SAM 3) | `part_seg/` |
| 9 | `part_pose` | Estimates the joint axis, the pivot, and the state of the part in every processed frame | `part_poses/` |
| 10 | `reconstruction` | Fuses the depth maps into a static mesh and a part mesh | `reconstruction/` |

### Running selected steps

`--steps` runs only the steps you name, in the order you name them:

```bash
python scripts/run_system.py \
  --config configs/config_real.yaml \
  --dataset_path data/RealFun4D \
  --scene_id 04da820a68 \
  --interaction_id 1 \
  --steps part_pose reconstruction
```

- The results of the earlier steps must already be in the output folder. `camera_pose` is an
  exception: without hand and object masks it prints a warning and runs without them.
- After you rerun a step, rerun the steps that follow it too. They are not updated automatically.
- When a step fails, the remaining steps are not run and the command exits with status 1.

## Articulation type and object label

Step 2 provides two pieces of information that later steps depend on: the joint type (`revolute` or
`prismatic`) and a short label such as "drawer". `--articulation_source` sets where they come
from:

| Source | Where the values come from | Use it for |
|---|---|---|
| `gemini` (default) | Gemini, from frames of the interaction (`model.articulation_type.num_images`). Needs `GEMINI_API_KEY`, and sends those frames to Google | Any recording |
| `annotation` | The ground-truth joint type, and a label taken from the interaction's description | Development without API calls |
| `saved` | The scene's [`predicted_interactions.json`](#a-single-interaction): an earlier answer of Gemini, or values you wrote yourself | Your own recordings, without API calls |

The step writes the values and their source to `articulation_type/result.json`.

## Output

Results are written to `<output_dir>/<scene_id>/<interaction_id>/`. These are the main files:

```
output/<scene_id>/<interaction_id>/
├── reconstruction/
│   ├── static.ply              mesh of the static scene
│   └── part.ply                mesh of the moving part
├── part_poses/
│   ├── part_poses.json         joint type, axis, pivot, and the part's state and pose per frame
│   └── state_plot.jpg          plot of the state over time
├── camera_poses/
│   ├── camera_poses.json       camera pose per frame
│   └── diagnostics.json        quality checks of the camera poses
├── part_seg/
│   ├── part_masks.npz          mask of the moving part per frame
│   └── prompts.json            keyframes that the masks were propagated from
├── tracks/
│   ├── result.npz              all 3D point tracks
│   └── selection.json          quality checks of the selected tracks
├── articulation_type/
│   └── result.json             joint type, object label and their source
└── run_log.jsonl               one line per run: config, code version, status and time of each step
```

**Coordinates.** Lengths are in metres. The world frame is the camera of the first processed frame,
so the first camera pose is the identity. Both meshes are in this frame, and the part mesh shows the
part as it is in that first frame. The JSON files use the same format as the ground truth, described
in [DATA.md](DATA.md#camera-poses).

**Which frames are processed.** Both configs use every second frame of the interaction. Output files
keep the frame numbers of the recording.

## Configuration

The settings of the pipeline are in the YAML file that you pass to `--config`. See
[CONFIGURATION.md](CONFIGURATION.md) for the structure of the file, our proposed settings, and the settings you are most likely to
change.

## Running on custom data

You can run FunREC on your own RGB-D recordings as follows.

### Preparing a recording

Put each recording in a folder of its own:

```
my_dataset/my_scene/
├── color/00000.jpg, 00001.jpg, ...
├── depth/00000.png, 00001.png, ...
└── intrinsic.json
```

- **Frames** are numbered with five digits, from `00000` and without gaps. The color and the depth image
  of a frame have the same number.
- **Color** images are JPEG files without lens distortion.
- **Depth** images are 16-bit PNG files in millimetres, with 0 where there is no measurement. They must be
  aligned with the color images and have the same size.
- **`intrinsic.json`** holds the image size and the focal lengths and principal point in pixels. See the
  [example](DATA.md#intrinsics).

Then reconstruct [single interactions](#a-single-interaction) or [the whole recording](#the-whole-recording).

### A single interaction

`run_system.py` reads when each interaction starts and ends from a file `predicted_interactions.json` in
the folder of the recording:

```json
{
  "interactions": [
    {"interaction_id": 1, "frame_start": "00039", "frame_end": "00195",
     "articulation_type": "prismatic", "object_label": "drawer"}
  ]
}
```

Each interval should contain the motion of a single part. There are two ways to get the file:

- **From scene mode.** [Scene mode](#the-whole-recording) finds the interactions with Gemini and writes
  them, with the joint type and label of each part, to `output/my_scene/scene/predicted_interactions.json`.
  Copy that file into `my_dataset/my_scene/`.
- **Manually.** Write the file yourself. This needs no Gemini key. `articulation_type` is `revolute` or
  `prismatic`, and `object_label` is a short name of the part, such as `drawer` or `door`.

Then run the pipeline with the real config, once for each interaction:

```bash
python scripts/run_system.py \
  --config configs/config_real.yaml \
  --dataset_path my_dataset \
  --scene_id my_scene \
  --interaction_id 1 \
  --articulation_source saved
```

`--articulation_source saved` takes the joint type and label from the file, without calling Gemini.
Without it, Gemini determines them from the frames of the interval, and the file needs only
`interaction_id`, `frame_start` and `frame_end`.

### The whole recording

[Scene mode](CONFIGURATION.md#scene-mode) finds the interactions itself and returns one scene with all parts. It needs no
`predicted_interactions.json`, but it needs `GEMINI_API_KEY` and the `ffmpeg` program, and it sends the
video to Google.

Copy `configs/config_real.yaml`, set `scene.fragments.recording_fps` to the frame rate of your recording, and
pass the copy:

```bash
python scripts/run_scene.py \
  --config configs/my_config.yaml \
  --dataset_path my_dataset \
  --scene_id my_scene
```

The frame rate matters. Gemini gives times in seconds, and a wrong value moves every interaction to the
wrong frames.

### Viewing the result

The [viewers](VISUALIZATION.md#recordings-without-ground-truth) show the predictions together with your
video:

```bash
python -m toolkit.viz.viewer_4d --scene my_dataset/my_scene --pred output
```

The [evaluator](EVALUATION.md) compares predictions with ground truth, so it cannot score such a recording.

### Settings to check

The real config is set for RealFun4D. Check these values for your camera:

| Setting | Default | When to change it |
|---|---|---|
| `scene.fragments.recording_fps` | 15 | Always set it to the frame rate of your recording (scene mode only) |
| `video_sequence.frame_every` | 2 | Raise it for a higher frame rate. At 30 frames per second, 4 gives the same spacing as in RealFun4D |
| `video_sequence.max_depth` | 4.0 | Depth beyond this many metres is ignored. Raise it if your scene is larger and your sensor is reliable at that range |

## Troubleshooting

**`No Gemini API key`.** Set `GEMINI_API_KEY`, or choose another
[source](#articulation-type-and-object-label).

**CUDA out of memory.** Lower `model.matches.roma_batch_size` (for example to 2) or
`model.oversegmentation.sam.points_per_batch` (for example to 64), depending on the step that fails.

**`No articulation_type result at ...`.** The steps you selected need the output of
`articulation_type`. Run that step first.

**`Interaction N is not annotated in ...`.** The scene has no interaction with this ID. The message
lists the IDs that exist.

**`FileNotFoundError: .../scene/camera_poses.json`.** For a recording of your own, add a
[`predicted_interactions.json`](#a-single-interaction) to its folder, and remove
`interaction_annotations.json` if there is one. For a scene of the datasets, the download is incomplete.

**`[moving_tracks] No moving part found`.** Too few tracks move. Check that the interval contains the
motion, and that the object masks in `object_seg/` cover the right object.

**SAM 3 fails with a 401 or "gated repo" error.** You need access to the model on Hugging Face, see
[INSTALL.md](../INSTALL.md#4-download-the-model-checkpoints).
