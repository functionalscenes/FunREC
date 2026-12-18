# Datasets and data format

FunREC comes with two datasets of people opening and closing doors, drawers and other articulated
parts. Both use the same folder layout and file formats, described on this page.

- [The datasets](#the-datasets)
- [Download](#download)
- [Scene layout](#scene-layout)
- [Conventions](#conventions)
- [File formats](#file-formats)
- [Loading a scene in Python](#loading-a-scene-in-python)

## The datasets

| | RealFun4D | OmniFun4D |
|---|---|---|
| Content | Real indoor scenes, recorded with an RGB-D camera | Synthetic indoor scenes, rendered with [OmniGibson](https://github.com/StanfordVL/OmniGibson) |
| Scenes | 60 | 12 |
| Interactions | 351 | 127 |
| Joint types | 161 revolute, 190 prismatic | 77 revolute, 50 prismatic |
| Frames | 100,052 | 36,552 |
| Resolution | 1920×1080 | 1280×720 |
| Download size | 74 GB | 16 GB |

An **interaction** is a range of frames in which one part moves. A scene is one continuous video and
usually contains several interactions.

## Download

`toolkit/download.py` fetches the datasets from <https://cvg-data.inf.ethz.ch/funrec/>. It needs only
Python 3.12 or newer, not the FunREC environment.

```bash
# one scene to try FunREC on (0.7 GB)
python toolkit/download.py --sample

# full datasets
python toolkit/download.py --dataset realfun4d --output_dir data
python toolkit/download.py --dataset omnifun4d --output_dir data

# selected scenes
python toolkit/download.py --dataset realfun4d --output_dir data --scenes 04da820a68

# list the scenes and their sizes without downloading
python toolkit/download.py --dataset realfun4d --list

# test splits of both datasets, for the evaluation
python toolkit/download.py --splits --output_dir data
```

Scenes are unpacked to `data/RealFun4D/<scene_id>/` and `data/OmniFun4D/<scene_id>/`, and every
download is verified against a checksum. If a download is interrupted, run the same command again: it
skips finished scenes and resumes partial ones. The test splits are written to
`data/splits/realfun4d_test.json` and `data/splits/omnifun4d_test.json`, see
[EVALUATION.md](EVALUATION.md#test-splits).

| Option | Default | Meaning |
|---|---|---|
| `--dataset` | required, unless `--sample` or `--splits` is given | `realfun4d` or `omnifun4d` |
| `--sample` | off | Download the sample, scene `89e5194e49` of RealFun4D with four interactions |
| `--splits` | off | Download the test splits of both datasets to `<output_dir>/splits/` |
| `--output_dir` | `data` | Where the dataset folder is created |
| `--scenes` | all | Only these scene IDs, separated by spaces |
| `--list` | off | Print the scenes and their sizes, download nothing |
| `--workers` | 4 | Number of scenes downloaded at the same time |
| `--keep_tars` | off | Keep the downloaded archives. Needs twice the space |

## Scene layout

```
<scene_id>/
├── color/XXXXX.jpg                        color images
├── depth/XXXXX.png                        depth maps, aligned with the color images
├── masks/XXXXX.png                        moving parts, hands and body
├── intrinsic.json                         camera intrinsics
├── interaction_annotations.json           frame range and description of each interaction
├── scene/
│   ├── camera_poses.json                  camera pose of every frame
│   └── static.ply                         mesh of the static scene
└── parts/
    ├── part_<interaction_id>.ply          mesh of the moving part
    └── part_poses_<interaction_id>.json   joint, and the part's pose per frame
```

`XXXXX` is the frame number with five digits, starting at `00000`. Excluded interactions may have no
files in `parts/`, and a scene without any part has no `parts/` folder.

## Conventions

| | |
|---|---|
| Units | Metres and radians. Only the depth images are stored in millimetres |
| World frame | The camera of frame `00000`, so its pose is the identity |
| Camera axes | x to the right, y down, z forward (as in OpenCV) |
| Camera poses | World-to-camera, as 4×4 matrices in row order |
| Part poses | 4×4 matrices that move the part mesh from its rest position to its position in a frame |
| State of a part | Rotation angle in radians (revolute) or displacement in metres (prismatic). 0 is the rest position |

The **rest position** of a part is its position at the start of the interaction. The part mesh is
stored in this position, in world coordinates.

## File formats

### Color and depth

Color images are 8-bit JPEG files. Depth maps are 16-bit PNG files of the same size, in
**millimetres**. A value of 0 means that there is no measurement.

### Masks

Each mask is an 8-bit PNG file that labels the dynamic content of the frame:

| Value | Meaning |
|---|---|
| 0 | Static background |
| 1–252 | Moving part. The value is the interaction ID |
| 253 | Right hand |
| 254 | Left hand |
| 255 | Other body parts |

### Intrinsics

`intrinsic.json` holds the image size and the pinhole parameters in pixels. Color and depth share
them.

```json
{
  "width": 1920,
  "height": 1080,
  "fx": 918.64,
  "fy": 918.45,
  "cx": 956.39,
  "cy": 549.57
}
```

### Interaction annotations

`interaction_annotations.json` is a list with one entry per interaction. The frame range includes both
ends.

```json
[
  {
    "interaction_id": 1,
    "frame_start": "00100",
    "frame_end": "00314",
    "description": "Open the door of the tall built-in refrigerator in the kitchen cabinet column",
    "status": "included"
  },
  ...,
  {
    "interaction_id": 4,
    "frame_start": "00778",
    "frame_end": "00942",
    "description": "Pull down the drop-down door of the built-in oven under the induction hob",
    "status": "excluded",
    "reason": "sensor_depth_failure"
  }
]
```

`status` and `reason` occur only in RealFun4D. An interaction is `excluded` when the depth sensor
failed on it. RealFun4D was recorded with an Azure Kinect RGB-D camera, whose time-of-flight depth
sensor is known to return missing or unreliable depth on transparent, reflective and very dark
surfaces. The evaluator skips these interactions with `--only_included`, and so does
[`get_interaction_intervals`](TOOLKIT.md#interactions) with `only_included=True`. An entry without a status counts
as included.

### Camera poses

`scene/camera_poses.json` maps each frame number to a world-to-camera matrix:

```json
{
  "00000": [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0]
  ],
  "00001": [
    [0.99999, 0.00052, -0.00111, -0.00085],
    [-0.00052, 0.99999, 0.00061, -0.00002],
    [0.00111, -0.00061, 0.99999, 0.00104],
    [0.0, 0.0, 0.0, 1.0]
  ]
}
```

A world point `p` is at `R p + t` in the camera, where `R` is the upper left 3×3 block and `t` the last
column. Invert the matrix to get the position of the camera in the world.

### Part poses

`parts/part_poses_<interaction_id>.json` describes the joint of a part and its motion:

| Field | Meaning |
|---|---|
| `articulation_type` | `revolute` (a hinge, such as a door) or `prismatic` (a slider, such as a drawer) |
| `articulation_axis` | Direction of the hinge or of the sliding motion, in world coordinates |
| `articulation_pivot` | A point on the hinge, in world coordinates. Ignore it for prismatic parts |
| `poses` | For each frame, the `state` of the part and its pose `T_part_world` |

```json
{
  "articulation_type": "revolute",
  "articulation_axis": [-0.141, 0.984, 0.109],
  "articulation_pivot": [-0.414, -0.716, 1.070],
  "poses": {
    "00000": {
      "state": 0.0,
      "T_part_world": [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0]
      ]
    }
  }
}
```

To place a part in a frame, apply `T_part_world` to the vertices of `part_<interaction_id>.ply`. The
result is in world coordinates. In RealFun4D, every frame of the video has an entry. In OmniFun4D,
entries start at the first frame of the interaction and cover only a part of the video.

### Meshes

`scene/static.ply` and `parts/part_<interaction_id>.ply` are triangle meshes in world coordinates. The
meshes of RealFun4D also have vertex colors and normals.

## Loading a scene in Python

`toolkit/dataset.py` reads this layout. It does not depend on the rest of FunREC.
[TOOLKIT.md](TOOLKIT.md) lists everything it can load.

```python
from toolkit.dataset import Dataset

scene = Dataset("data/RealFun4D/04da820a68")

color = scene.load_color(100)           # (H, W, 3) uint8
depth = scene.load_depth(100)           # (H, W) float32, in metres
mask = scene.load_mask(100)             # (H, W) uint8
pose = scene.get_camera_pose(100)       # (4, 4) world-to-camera
K = scene.get_intrinsic_matrix()        # (3, 3)

for interaction in scene.get_interaction_intervals(as_int=True, only_included=True):
    joint = scene.get_part_articulation_params(interaction["interaction_id"])
    print(interaction["start"], interaction["end"], joint.articulation_type, joint.axis)
```
