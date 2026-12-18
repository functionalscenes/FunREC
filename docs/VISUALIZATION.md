# Visualization

FunREC has two viewers that run in the browser. They show the ground truth of a scene and the predictions
of the pipeline. They also work for your own recordings, which have predictions only.

| Viewer | Use it to |
|---|---|
| [4D viewer](#4d-viewer) | Play the recording in 3D, with the moving parts, the camera and the person |
| [Interactive viewer](#interactive-viewer) | Open and close the parts with the mouse |

- [Starting a viewer](#starting-a-viewer)
- [Showing predictions](#showing-predictions)
- [Recordings without ground truth](#recordings-without-ground-truth)
- [4D viewer](#4d-viewer)
- [Interactive viewer](#interactive-viewer)
- [Appearance](#appearance)
- [Options](#options)
- [Viewing from another computer](#viewing-from-another-computer)
- [Inspecting a single step](#inspecting-a-single-step)
- [Troubleshooting](#troubleshooting)

## Starting a viewer

Pass the folder of a scene from RealFun4D or OmniFun4D:

```bash
python -m toolkit.viz.viewer_4d --scene data/RealFun4D/04da820a68
python -m toolkit.viz.viewer_interactive --scene data/RealFun4D/04da820a68
```

Then open the printed address, normally <http://localhost:8080>. A bar shows the progress while the
scene loads. Press Ctrl+C in the terminal to stop the viewer.

The viewers are part of the core installation and need no GPU. A scene opens faster the second time,
because the prepared meshes are cached.

To move the view, drag with the left mouse button to rotate, drag with the right button to pan, and
scroll to zoom.

## Showing predictions

Add `--pred` with the output folder of the pipeline:

```bash
python -m toolkit.viz.viewer_4d --scene data/RealFun4D/04da820a68 --pred output
```

The viewer opens with the predictions. Use **Showing** in the panel to switch between *Prediction* and
*Ground truth*.

- `--pred` can be the output folder, the folder of one scene, or the folder of one interaction.
- Only finished interactions are shown, which are those with camera poses, part poses and both meshes.
- Each prediction is aligned with the ground truth at its first camera only.
- `--scene` is always needed. The video, the depth and the mask of the person come from the dataset.

## Recordings without ground truth

For [your own recording](USAGE.md#running-on-custom-data), pass its folder and the output folder of the
pipeline:

```bash
python -m toolkit.viz.viewer_4d --scene my_dataset/my_scene --pred output
python -m toolkit.viz.viewer_interactive --scene my_dataset/my_scene --pred output
```

- The output of [scene mode](CONFIGURATION.md#scene-mode) is shown as one scene with all its parts.
- Interactions that were reconstructed one by one are shown one at a time. Choose the interaction under
  **Showing**. Each of them has its own coordinate frame, and without ground truth their positions relative
  to each other are not known.
- **Depth points** shows the person together with everything else in the frame.

## 4D viewer

The 4D viewer plays the recording and moves each part as it moved in the video. It starts at the first
frame when the page has loaded. The panel shows the
current video frame, a timeline of the interactions, and the state of the active part as a curve.

**Playback**

| Control | Effect |
|---|---|
| Play | Start or pause. Shortcut: Space |
| Frame | Jump to a frame. Shift+→ and Shift+← move by one frame |
| Frames / s | Playback speed |
| Interaction | Play the whole recording or a single interaction |

**View**

| Control | Effect |
|---|---|
| Camera | *Free*: you control the view. *Follow the parts*: the view moves to the next part when it starts to move. *Recording camera*: look through the camera that took the video |
| Hand | Show the hands and body of the person as 3D points. Needs the masks of RealFun4D |
| Depth points | Show the rest of the current video frame as 3D points |
| Camera path | Show the trajectory of the camera |
| Axis and range | Show the joint axis and the range of motion of the active part |

Predictions have camera poses only within the interactions. Between them the video continues, while the
camera and the 3D points are hidden.

## Interactive viewer

Drag a door or drawer to move it. It follows its joint and stops at the limits of the motion seen in the
recording.

| Control | Effect |
|---|---|
| Selected | Choose a part and move the view to it. You can also click a part in the scene |
| Angle / Distance | Set how far the selected part is open |
| Play this part | Open and close the selected part repeatedly |
| Set to: Open, Closed | Move all parts. Shortcuts: O and C |
| Play all | Open and close all parts repeatedly |
| Axis and range | Show the joint axis and the range of motion of the selected part |

## Appearance

Both viewers have these controls:

| Control | Effect |
|---|---|
| Surface | *Captured* shows the recorded colors, *Clay* a plain material. Only for colored meshes |
| Color the parts | Tint each part with its own color |
| Cut above (m) | Hide everything above this height over the floor, to look into a room from above. A detected ceiling is hidden from the start |

## Options

| Option | Default | Meaning |
|---|---|---|
| `--scene` | required | Scene folder of the dataset, or the folder of your own recording |
| `--pred` | none | Predictions to show. Required for a recording without ground truth |
| `--interactions` | all | Show only these interactions, for example `--interactions 1 3` |
| `--port` | 8080 | Port of the page. If it is taken, the next free one is used |
| `--host` | `127.0.0.1` | Address to listen on. `0.0.0.0` accepts connections from other computers |
| `--max-triangles` | 1500000 | Larger static meshes are simplified to about this size |
| `--cache-dir` | `~/.cache/funrec/viewer` | Folder for the prepared meshes |
| `--fps` | 30 | Initial playback speed (4D viewer only) |

## Viewing from another computer

If the viewer runs on a remote machine, forward its port over SSH. Run this on your own computer:

```bash
ssh -L 8080:localhost:8080 <user>@<remote-machine>
```

Then open <http://localhost:8080>. This is safer than `--host 0.0.0.0`, which makes the page available
to everyone who can reach the machine. On a slow connection, a lower `--max-triangles` makes the scene
load faster.

## Inspecting a single step

When a result looks wrong, the intermediate results can show where it went wrong. Set `debug: True` for a
step in the config, for example under `model.part_segmentation`, and run the step again. It then writes
images to its output folder:

| Step | Setting | Images |
|---|---|---|
| `hand_segmentation` | `model.hand_segmentation.debug` | `hand_seg/track_viz_union/`: hand and arm masks |
| `object_segmentation` | `model.object_segmentation.debug` | `object_seg/detection_viz/` and `object_seg/track_viz/`: detected and propagated object masks |
| `oversegmentation` | `model.oversegmentation.debug` | `oversegmentation/viz/`: segments of each keyframe |
| `3d_tracks` | `model.3d_tracks.debug` | `tracks/query_viz/`: points from which tracks start |
| `part_segmentation` | `model.part_segmentation.debug` | `part_seg/projected_tracks_viz/`, `prompt_viz/` and `track_viz/`: tracks, voted masks and final part masks |

Two steps always write something to look at:

- `tracks_viz/` contains point clouds of the tracks, colored by group, at several moments.
- `part_poses/state_plot.jpg` shows the estimated state of the part over time.

All meshes and point clouds are `.ply` files, which MeshLab, CloudCompare and Blender can open.

## Troubleshooting

**`No predictions for scene ...`.** No finished interaction was found under `--pred`. Check that the
`reconstruction` step has run, and that the scene folder has the same name in the dataset and in the
output.

**`... has no ground truth`.** Add `--pred` with the output folder of the pipeline.

**`... has no interaction with a part to show`.** All interactions of this scene are excluded, so it has
no part meshes.

**The page does not load.** Check the port in the address that the viewer printed. It differs from
8080 if that port was taken.
