# Toolkit

`toolkit/` is the development kit of the RealFun4D and OmniFun4D datasets. It downloads, loads and
displays scenes, and evaluates predictions. It does not import the FunREC pipeline, so you can use it
with any other method.

| Part | Use it to | Documentation |
|---|---|---|
| `toolkit/download.py` | Download the datasets | [DATA.md](DATA.md#download) |
| `toolkit/dataset.py` | Load a scene in Python | [This page](#loading-a-scene) |
| `toolkit/eval/` | Score predictions against the ground truth | [EVALUATION.md](EVALUATION.md) |
| `toolkit/viz/` | View scenes and predictions in the browser | [VISUALIZATION.md](VISUALIZATION.md) |

- [Loading a scene](#loading-a-scene)
- [Frames](#frames)
- [Interactions](#interactions)
- [Parts](#parts)
- [Masks](#masks)
- [Example: points in world coordinates](#example-points-in-world-coordinates)

## Loading a scene

Run Python from the root of the repository, and pass the folder of one scene:

```python
from toolkit.dataset import Dataset

scene = Dataset("data/RealFun4D/04da820a68")

print(len(scene))             # number of frames
print(scene.frame_ids[:3])    # [0, 1, 2]
```

The loader needs `numpy` and `imageio`. Open3D is needed only for the methods that return point clouds
or RGB-D images.

[DATA.md](DATA.md) describes the files of a scene and the [conventions](DATA.md#conventions) for units,
axes and poses.

## Frames

A frame can be given as a number (`100`) or as its name on disk (`"00100"`).

| Call | Returns |
|---|---|
| `scene.load_color(frame)` | Color image, (H, W, 3) `uint8` |
| `scene.load_depth(frame)` | Depth in **metres**, (H, W) `float32`. 0 means no measurement |
| `scene.load_mask(frame)` | Mask, (H, W) `uint8`. See [Masks](#masks) |
| `scene.get_camera_pose(frame)` | World-to-camera matrix, (4, 4) |
| `scene.get_intrinsic_matrix()` | Camera matrix, (3, 3) |
| `scene.interactions_for_frame(frame)` | IDs of the interactions that include this frame |
| `scene.read_rgbd_image(frame)` | Open3D RGB-D image, without depth beyond 4 m (`max_depth`) |

`scene[i]` loads everything for the `i`-th frame at once, as a dictionary with the keys `frame_id`,
`color`, `depth`, `mask`, `pose_w2c`, `intrinsic` and `active_interactions`.

## Interactions

```python
for interaction in scene.get_interaction_intervals(as_int=True, only_included=True):
    print(interaction["interaction_id"], interaction["start"], interaction["end"],
          interaction["description"])
```

| Option | Default | Meaning |
|---|---|---|
| `as_int` | `False` | Return `start` and `end` as numbers instead of names such as `"00100"` |
| `only_included` | `False` | Leave out [excluded](DATA.md#interaction-annotations) interactions |

Both `start` and `end` belong to the interaction. `scene.get_interaction_interval(interaction_id)`
returns them for a single interaction.

## Parts

Each interaction moves one part, which has the same ID as the interaction.

| Call | Returns |
|---|---|
| `scene.list_part_ids()` | IDs of all parts with annotations |
| `scene.get_part_articulation_params(part_id)` | The joint: `articulation_type`, `axis` (unit length) and `pivot` (`None` for prismatic parts) |
| `scene.get_part_pose(part_id, frame)` | Dictionary with `state` and `T_part_world`, or `None` if the frame has no entry |
| `scene.load_part_pcd(part_id)` | Vertices of the part mesh in its rest position, as an Open3D point cloud |
| `scene.load_static_scene_pcd()` | Vertices of the static mesh, as an Open3D point cloud |

To load the meshes with their faces, read the files at `scene.get_part_pcd_path(part_id)` and
`scene.get_static_pcd_path()`.

## Masks

These functions turn a mask into a boolean image:

| Call | Selects |
|---|---|
| `Dataset.mask_is_background(mask)` | Static background |
| `Dataset.mask_is_interaction(mask)` | All moving parts |
| `Dataset.mask_interaction_id(mask, part_id)` | One moving part |
| `Dataset.mask_is_right_hand(mask)`, `Dataset.mask_is_left_hand(mask)` | The right or left hand |
| `Dataset.mask_is_other_body(mask)` | Other body parts |

## Example: points in world coordinates

This example lifts the part pixels of one frame to 3D, and moves the part mesh to its position in the
same frame. The two sets of points lie on the same surface.

```python
import numpy as np

part_id = 1
start, end = scene.get_interaction_interval(part_id, as_int=True)
frame = (start + end) // 2

# pixels of the part with a depth measurement, in world coordinates
depth = scene.load_depth(frame)
part = Dataset.mask_interaction_id(scene.load_mask(frame), part_id)
v, u = np.nonzero(part & (depth > 0))
rays = np.linalg.inv(scene.get_intrinsic_matrix()) @ np.stack([u, v, np.ones_like(u)])
camera_to_world = np.linalg.inv(scene.get_camera_pose(frame))
observed = (camera_to_world[:3, :3] @ (rays * depth[v, u]) + camera_to_world[:3, 3:]).T

# vertices of the part mesh, moved from the rest position to this frame
vertices = np.asarray(scene.load_part_pcd(part_id).points)
T = scene.get_part_pose(part_id, frame)["T_part_world"]
moved = vertices @ T[:3, :3].T + T[:3, 3]
```
