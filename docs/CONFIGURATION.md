# Configuration

Every run is controlled by one YAML file, which you pass to `--config`. Two are included:

| Config | Use it for |
|---|---|
| `configs/config_real.yaml` | RealFun4D and other real recordings |
| `configs/config_synthetic.yaml` | OmniFun4D |

The default values in these files are the settings we propose. To change some of them, edit a copy:

```bash
cp configs/config_real.yaml configs/my_config.yaml

python scripts/run_system.py \
  --config configs/my_config.yaml \
  --dataset_path data/RealFun4D \
  --scene_id 89e5194e49 \
  --interaction_id 1
```

**Start here**

- [Structure of a config](#structure-of-a-config)
- [Common settings](#common-settings)

**All settings**

- [Output folders](#output-folders) · `output`
- [Video sequence](#video-sequence) · `video_sequence`
- [Pipeline steps](#pipeline-steps) · `model`
  1. [Hand segmentation](#1-hand-segmentation)
  2. [Articulation type](#2-articulation-type)
  3. [Object segmentation](#3-object-segmentation)
  4. [Camera poses](#4-camera-poses)
  5. [Oversegmentation](#5-oversegmentation)
  6. [3D tracks](#6-3d-tracks)
  7. [Moving tracks](#7-moving-tracks)
  8. [Part segmentation](#8-part-segmentation)
  9. [Part poses](#9-part-poses)
  10. [Reconstruction](#10-reconstruction)
- [Scene mode](#scene-mode) · `scene`
  - [Stages](#stages)
  - [Finding the interactions](#finding-the-interactions)
  - [Aligning the fragments](#aligning-the-fragments)
  - [Fusing the scene](#fusing-the-scene)
  - [Scene files](#scene-files)
- [Additional settings](#additional-settings)
- [Settings in the paper's version](#settings-in-the-papers-version)

## Structure of a config

```yaml
output:            # settings for the result folders
video_sequence:    # settings for the input video
model:             # settings for the pipeline that reconstructs one interaction
  hand_segmentation:
  articulation_type:
  object_segmentation:
  matches:
  camera_pose:
  oversegmentation:
  3d_tracks:
  moving_tracks:
  part_segmentation:
  part_pose:
  reconstruction:
scene:             # settings for scene mode, which reconstructs a whole recording
  fragments:
  alignment:
  reconstruction:
```

On this page, a dot stands for one level of nesting: `model.matches.roma_setting` is the key
`roma_setting` in the block `matches` of the section `model`. A setting that the pipeline does not know, for
example a misspelled one, stops the run before the first step.

## Common settings

These are the settings you are most likely to change:

| Setting | Effect |
|---|---|
| `video_sequence.frame_every` | Process every N-th frame of the video sequence |
| `video_sequence.min_depth`, `max_depth` | Depth range to use, in metres |
| `model.matches.roma_batch_size` | Lower it when `camera_pose` runs out of GPU memory |
| `model.reconstruction.voxel_length` | Resolution of the meshes, in metres |
| `model.reconstruction.cleanup` | How strictly stray surface, e.g. from depth camera noise, is removed from the meshes: `strict`, `soft` or `off` |
| `model.<step>.debug` | Write images for inspecting/debugging a step, see [VISUALIZATION.md](VISUALIZATION.md#inspecting-a-single-step) |

Keep `model.3d_tracks.keyframe_interval` and `model.part_segmentation.keyframe_interval` at
multiples of `model.oversegmentation.keyframe_interval`. The pipeline checks this before it starts.

---

# All settings

The tables below list every setting with its default. Where the two configs differ, the default is
given as real / synthetic, for example `4.0` / `10.0`.

## Output folders

`output`

| Setting | Default | Meaning |
|---|---|---|
| `output_dir` | `"output"` | Folder that all results are written to, as `<output_dir>/<scene_id>/<interaction_id>/`. A relative path starts at the folder you run the command from. `--output_dir` overrides it |

The other keys name the subfolder of each result:

| Setting | Default | Content |
|---|---|---|
| `hand_seg` | `"hand_seg"` | Hand masks |
| `articulation_type` | `"articulation_type"` | Joint type and object label |
| `object_seg` | `"object_seg"` | Object masks |
| `camera_poses` | `"camera_poses"` | Camera poses and their checks |
| `oversegmentation` | `"oversegmentation"` | Segments of the keyframes |
| `tracks` | `"tracks"` | 3D tracks and the selection of the moving part |
| `tracks_viz` | `"tracks_viz"` | Point clouds of the grouped tracks |
| `part_seg` | `"part_seg"` | Masks of the moving part |
| `part_poses` | `"part_poses"` | Joint parameters and part poses |
| `reconstruction` | `"reconstruction"` | Static mesh and part mesh |
| `matches` | `"matches"` | Pixel matches, written only with [`save_matches_to_disk`](#additional-settings) |
| `video_tmp_folder` | `"video_tmp"` | Temporary frames for SAM 3, deleted after use |

[USAGE.md](USAGE.md#output) describes the files in these folders.

## Video sequence

`video_sequence`

| Setting | Default | Meaning |
|---|---|---|
| `frame_every` | `2` | Process every N-th frame of the interaction, starting at its first frame. The [evaluator](EVALUATION.md#frame-sampling) needs the same value |
| `max_depth` | `4.0` / `10.0` | Depth beyond this is ignored by the camera poses and the meshes, in metres |
| `min_depth` | `0.2` | Depth closer than this is ignored in the part mesh and in scene mode, in metres |
| `video_type` | `"real"` / `"synthetic"` | Kind of recording. `synthetic` skips the hand segmentation and tells Gemini that no person is visible |

## Pipeline steps

`model`

One setting is shared by two steps:

| Setting | Default | Meaning |
|---|---|---|
| `num_threads` | `8` / `-1` | CPU threads of `part_pose` and `reconstruction`. `-1` uses all available CPUs |

### 1. Hand segmentation

`model.hand_segmentation`

SAM 3 detects hands and arms on keyframes and then propagates the masks through the video. Later steps
use them to ignore the person.

| Setting | Default | Meaning |
|---|---|---|
| `mode` | `"both"` | What to segment: `hand`, `arm` or `both` |
| `hand_query` | `"human hand"` | Text prompt for hands |
| `arm_query` | `"human arm"` | Text prompt for arms |
| `keyframe_interval` | `10` | Detect on every N-th processed frame |
| `confidence_threshold` | `0.5` | Lowest confidence of a detection that is kept |
| `propagation_strategy` | `"union_seed"` | How detections are propagated. `union_seed` tracks hands and arms together as one mask. `text_per_query` tracks each text prompt separately |
| `sam3_video.propagate_direction` | `"backward"` | Direction of the propagation: `forward`, `backward` or `both`. Use `both` with `text_per_query` |
| `debug` | `False` | Also write the masks and overlays as images |

### 2. Articulation type

`model.articulation_type`

This step finds the joint type of the part and a short label of the object.

| Setting | Default | Meaning |
|---|---|---|
| `source` | `"gemini"` | Where type and label come from: `gemini`, `annotation` or `saved`, see [USAGE.md](USAGE.md#articulation-type-and-object-label). `--articulation_source` overrides it |
| `gemini_model` | `"gemini-3.8-flash"` | Gemini model to use |
| `num_images` | `8` | Number of frames sent to Gemini, spread evenly over the interaction |

The API key is not part of the config. It is read from the `GEMINI_API_KEY` environment variable.

### 3. Object segmentation

`model.object_segmentation`

SAM 3 segments the object named by the label. The masks show the later steps where to look for the
moving part.

| Setting | Default | Meaning |
|---|---|---|
| `keyframe_interval` | `5` | Detect on every N-th processed frame. Normally equal to `3d_tracks.keyframe_interval` |
| `confidence_threshold` | `0.5` | Lowest confidence of a detection that is kept |
| `sam3_video.propagate_direction` | `"both"` | Direction of the propagation: `forward`, `backward` or `both` |
| `debug` | `False` | Also write overlays of the detected and the propagated masks |

### 4. Camera poses

`model.matches` and `model.camera_pose`

The `camera_pose` step matches pairs of frames with RoMaV2, estimates the camera motion of each pair from
the matches and the depth maps, and combines all pairs in a pose graph.

**Matching** · `model.matches`

| Setting | Default | Meaning |
|---|---|---|
| `roma_setting` | `"fast"` / `"base"` | Image resolution of the matcher, from low to high: `turbo`, `fast`, `base`, `precise`. `mega1500` selects RoMaV2's benchmark setting |
| `roma_batch_size` | `8` | Frame pairs matched at once. Lower it to use less GPU memory |
| `num_matches` | `5000` | Matches sampled per frame pair |
| `keyframe_interval` | `10` | Every N-th processed frame is also matched with other keyframes, in addition to the pairs of consecutive frames |
| `max_keyframe_gap` | `null` / `1` | Longest distance between two matched keyframes, in multiples of `keyframe_interval`. `null` matches all keyframes with each other |

**Pose estimation** · `model.camera_pose`

| Setting | Default | Meaning |
|---|---|---|
| `match_cell_size` | `[16, 16]` | Keep one match per image cell of this size, in pixels |
| `max_correspondence_distance` | `0.01` | Largest 3D distance between two matched points that still agree with a camera motion, in metres |
| `use_essential_matrix_fitting` | `False` | Filter the matches with an essential matrix before the 3D fit |
| `compute_info_matrix` | `True` | Weight each frame pair in the pose graph by its matched points. `False` gives all pairs the same weight |
| `seed` | `0` | Random seed of the match sampling |
| `num_threads` | `8` | CPU threads that load the depth maps |
| `suspect_residual_per_node` | `5.0` | Mark the poses as suspect in `camera_poses/diagnostics.json` when the pose graph starts with a higher error per frame than this |
| `rerun_suspect_with_object_masks` | `False` | Estimate suspect poses a second time without the matches on hands and object, and keep the result with the lower error |

**Pose graph** · `model.camera_pose.pgo`

| Setting | Default | Meaning |
|---|---|---|
| `prune_confidence_thr` | `0.25` | Remove keyframe pairs whose confidence falls below this during the optimization |
| `preference_loop_closure` | `1.0` | Trust in keyframe pairs compared with consecutive frames. Higher values trust them more |

**Matches on hands and objects** · `model.camera_pose.match_weights`

Hands and the moving part do not follow the camera motion. These settings limit their influence.

| Setting | Default | Meaning |
|---|---|---|
| `use_hand_masks` | `True` / `False` | Leave out matches that touch a hand in either frame |
| `use_object_masks` | `True` / `False` | Give matches that touch the object in either frame a lower weight |
| `object_weight_source` | `"fixed"` | Where that weight comes from. `fixed` uses `object_weight`. `mask_confidence` uses the confidence of the object masks in the two frames |
| `object_weight` | `0.25` | Weight for `fixed`, from 0 to 1. `0.0` leaves out all matches on the object |
| `object_weight_mode` | `"drop"` | What the weight does, see below |
| `cell_selection` | `"random"` | Which match a cell of `match_cell_size` keeps: `random`, or the one with the highest `confidence` |
| `order_by_confidence` | `True` / `False` | Let the 3D fit try the most confident matches first (PROSAC) |

| `object_weight_mode` | Effect |
|---|---|
| `"drop"` | Keeps only this share of the matches on the object, and scales their confidence |
| `"scale"` | Keeps all matches and scales their confidence. Needs `order_by_confidence: True` or `cell_selection: "confidence"` |
| `"before_sampling"` | Scales the confidence before the matches are sampled, so that fewer are sampled on the object |

### 5. Oversegmentation

`model.oversegmentation`

SAM 1 splits each keyframe into small segments. Step 6 places its points on them, and step 8 uses them to
build the mask of the moving part.

| Setting | Default | Meaning |
|---|---|---|
| `keyframe_interval` | `5` | Segment every N-th processed frame. `3d_tracks.keyframe_interval` and `part_segmentation.keyframe_interval` must be multiples of it |
| `debug` | `False` | Also write one overlay per keyframe |

**Mask generator** · `model.oversegmentation.sam`

Rerun this step after you change one of these values.

| Setting | Default | Meaning |
|---|---|---|
| `points_per_side` | `32` | Point prompts along each side of the image. More points find smaller segments |
| `points_per_batch` | `256` | Prompts processed at once. Lower it to use less GPU memory |
| `pred_iou_thresh` | `0.7` | Lowest mask quality, as predicted by SAM, that is kept |
| `stability_score_thresh` | `0.85` | Lowest stability of a mask that is kept. A stable mask hardly changes with the threshold that turns it into a binary mask |
| `box_nms_thresh` | `0.6` | Overlap above which two masks count as duplicates |
| `crop_n_layers` | `1` | Layers of image crops that are segmented in addition to the full image. `0` turns them off |
| `crop_n_points_downscale_factor` | `2` | Factor by which each crop layer reduces `points_per_side` |
| `min_mask_region_area` | `100` | Remove holes and separate pieces of a mask that are smaller than this, in pixels |
| `allow_tf32` | `False` | Use lower-precision matrix products (TF32) |

### 6. 3D tracks

`model.3d_tracks`

TAPIP3D tracks points on and around the object through the whole interaction.

| Setting | Default | Meaning |
|---|---|---|
| `keyframe_interval` | `5` | Start new tracks on every N-th processed frame |
| `query_mode` | `"per_segment"` | Where tracks start. `per_segment` spreads the points over the segments of step 5 inside the object boxes. `bbox_grid` places a regular grid in each box |
| `object_bbox_scale` | `1.2` / `1.5` | Enlarge the boxes around the object masks by this factor |
| `query_grid_size` | `16` | Points per side of the grid for `bbox_grid`. Also sets the grid of extra points over the whole image that supports the tracker |
| `exclude_hands` | `True` / `False` | Start no tracks on the hand masks |
| `hand_mask_dilation_kernel_size` | `16` | Widen the hand masks with a kernel of this size, in pixels |
| `num_iters` | `6` | Refinement iterations of the tracker |
| `resolution_factor` | `1` / `2` | Number of pixels the tracker works on, relative to its base resolution of 512×384 |
| `tapip3d_model_path` | `"third_party/tapip3d/checkpoints/tapip3d_final.pth"` | Checkpoint of the tracker |
| `pad_short_slices` | `False` | Track keyframes within 8 frames of the start or end in that direction too, by padding the video |
| `num_threads` | `8` | CPU threads that prepare the images |
| `debug` | `False` | Also write an overlay of the starting points per keyframe |
| `save_viewer_inputs` | `False` | Also store the resized video and depth in `tracks/result.npz` |

**Points per segment** · `model.3d_tracks.per_segment`

These settings apply to `query_mode: "per_segment"`. Pixels are counted at the resolution of the tracker.

| Setting | Default | Meaning |
|---|---|---|
| `query_spacing_px` | `32` / `8` | Distance between neighbouring points, in pixels |
| `min_points_per_segment` | `3` | Fewest points per segment and object box |
| `max_points_per_segment` | `50` | Most points per segment and object box |
| `max_queries_per_keyframe` | `512` | Most points per keyframe |
| `min_segment_area` | `100` | Smallest segment that receives points, in pixels |
| `bbox_overlap_threshold` | `0.3` | Share of a segment that must lie inside the object box |

### 7. Moving tracks

`model.moving_tracks`

This step separates moving from static tracks and selects the tracks of the moving part.

**Moving or static**

| Setting | Default | Meaning |
|---|---|---|
| `min_displacement` | `0.02` | A track is moving when its displacement exceeds this, in metres |
| `displacement` | `"mean"` | Displacement of a track over the frames in which it is visible: `mean` or `max` |
| `static_reference` | `"first_visible"` | Position the displacement is measured from: the first frame in which the track is visible (`first_visible`), or the first frame of the interaction (`first_frame`) |

**Selecting the part**

The moving tracks are divided into groups, and one group is selected as the moving part.

| Setting | Default | Meaning |
|---|---|---|
| `grouping` | `"rigid"` | How the tracks are grouped. `rigid` finds tracks that move together as one rigid body. `hdbscan` finds clusters of tracks with similar motion |
| `select_by` | `"motion"` | Which group is the part: the one with the largest motion (`motion`), or the one that overlaps the object masks most (`object_mask`) |
| `size_exponent` | `1.0` | For `select_by: "motion"`: influence of the group size. `0` ignores the size |

**Rigid groups** · `model.moving_tracks.rigid_consensus`

Two points on the same rigid body keep their distance while they move. These settings define when two
tracks pass this test, and how groups are built from it.

| Setting | Default | Meaning |
|---|---|---|
| `min_motion` | `0.02` | Compare two tracks only if both move at least this much while visible together, in metres |
| `min_co_visible_frames` | `3` | Compare two tracks only if both are visible in at least this many frames |
| `distance_ratio` | `0.3` | Largest change of their distance, as a fraction of their motion |
| `distance_tol` | `0.02` | Largest change of their distance, in metres. Both limits must hold |
| `min_agreement` | `0.5` | A track joins a group if it passes the test with this share of the members it is compared with |
| `min_pairs` | `3` | A track joins a group only if it is compared with at least this many members |
| `min_group_size` | `5` | Smallest group |
| `max_groups` | `8` | Largest number of groups |
| `max_iterations` | `5` | Rounds in which the members of a group are updated |
| `refine_selected` | `True` | After the selection, drop tracks that do not move with the part and add those that do |
| `extend_support` | `True` | Also save support tracks. They are at rest while visible, but their predicted positions follow the part. Step 8 uses them |

**Clustering** · `model.moving_tracks.clustering`

These settings apply to `grouping: "hdbscan"`.

| Setting | Default | Meaning |
|---|---|---|
| `min_cluster_size` | `2` | Smallest cluster (HDBSCAN) |
| `min_samples` | `10` | Neighbours that define a dense region (HDBSCAN). Higher values leave more tracks without a cluster |
| `min_probability` | `0.25` | Lowest membership probability of a track that stays in its cluster |

**Checks** · `model.moving_tracks.checks`

The selection is marked as suspect in `tracks/selection.json` when one of these limits is violated. The
selection itself does not change.

| Setting | Default | Meaning |
|---|---|---|
| `min_tracks` | `15` | Fewest selected tracks |
| `max_moving_fraction` | `0.7` | Largest share of all tracks that may be moving |
| `min_visible_tracks` | `3` | Fewest selected tracks that must be visible for a frame to observe the part |
| `max_gap_frames` | `10` | Most consecutive processed frames that may not observe the part |

### 8. Part segmentation

`model.part_segmentation`

On keyframes, the tracks vote for the segments that belong to the moving part. SAM 3 then propagates the
resulting masks to every processed frame.

| Setting | Default | Meaning |
|---|---|---|
| `keyframe_interval` | `5` | Vote on every N-th processed frame |
| `use_support_tracks` | `True` | Let the support tracks of step 7 vote too |
| `min_segment_points` | `4` | A segment can join the mask only if it contains at least this many track points |
| `exclude_hands` | `True` / `False` | Remove the hands from the masks and ignore track points on them |
| `sam3_video.propagate_direction` | `"both"` | Direction of the propagation: `forward`, `backward` or `both` |
| `debug` | `False` | Also write the masks and overlays of the tracks, the voted masks and the result |

**Accepting a mask** · `model.part_segmentation.prompt_acceptance`

A voted mask is passed to SAM 3 only if it meets all three conditions. If no keyframe does, SAM 3
receives points from the selected tracks instead.

| Setting | Default | Meaning |
|---|---|---|
| `min_moving_share` | `0.8` | Share of the track points inside the mask that belong to the moving part |
| `min_moving_coverage` | `0.8` | Share of the moving part's track points that lie inside the mask |
| `min_moving_points` | `2` | Number of the moving part's track points inside the mask |

**Free-space vote** · `model.part_segmentation.free_space_vote`

This optional second vote uses depth instead of tracks, for plain surfaces such as the floor of a drawer.
If other frames look through the place where a surface was, the surface must have moved.

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `False` | Add segments that have moved by this test and connect to the voted mask |
| `depth_margin` | `0.05` | Another frame looks through a point if it measures a depth more than this behind it, in metres |
| `pixel_tolerance` | `0.01` | Distance around the projected point within which this must hold, as a fraction of the focal length |
| `pixel_step` | `4` | Test every N-th pixel in each direction |
| `frame_step` | `1` | Compare with every N-th processed frame |
| `min_frames` | `5` | A pixel has moved if at least this many frames look through it |
| `min_share` | `0.5` | A segment has moved if at least this share of its tested pixels has moved |
| `min_pixels` | `80` | Smallest area that the tested pixels of a segment must cover, in image pixels |

### 9. Part poses

`model.part_pose`

This step estimates the joint and the state of the part in every processed frame. It fits the rigid motion
between pairs of frames, then solves for the axis, the pivot and all states together in two rounds.

| Setting | Default | Meaning |
|---|---|---|
| `window_size` | `5` | Compare each processed frame with the next N ones |
| `long_stride` | `10` | Also compare frames that are a multiple of this many processed frames apart. Must be larger than `window_size` |
| `max_long_strides` | `1` / `null` | Longest of these additional pairs, in multiples of `long_stride`. `null` sets no limit |
| `max_correspondence_distance` | `0.01` | Largest distance between a tracked point and its position after the fitted motion, in metres |
| `compute_info_matrix` | `True` | Weight each frame pair by its points. `False` gives all pairs the same weight |
| `min_visibility` | `null` | Use a track only in frames where its visibility score is at least this, from 0 to 1. `null` uses the tracker's own limit of 0.9 |
| `weight_by_visibility` | `True` | Give points with a higher visibility score more weight |
| `order_by_visibility` | `True` | Let the rigid fit try the points with the highest visibility scores first (PROSAC) |
| `ransac_max_iterations` | `1000` | Iterations of the robust fit of each frame pair |
| `max_pivot_distance` | `1.0` | Mark the result as suspect if the hinge is further than this from the tracks, in metres |
| `max_unconfirmed_steps` | `9` | Mark the result as suspect if no fit between distant frames confirms the motion over more consecutive frame steps than this |

The last two settings only affect the `suspect` flag in `part_poses/part_poses.json`.

**Stationary tracks** · `model.part_pose.stationary_tracks`

| Setting | Default | Meaning |
|---|---|---|
| `enabled` | `True` | Leave out selected tracks that stay in place while the others move |
| `static_thr` | `0.01` | A track that moves less than this between two frames is at rest, in metres |
| `moving_thr` | `0.03` | A track that moves more than this between two frames has moved, in metres |
| `max_stationary_fraction` | `0.3` | Leave out a track that is at rest in more than this share of the frame pairs in which the part moves |

**Pose graph** · `model.part_pose.pgo`

| Setting | Default | Meaning |
|---|---|---|
| `iterations` | `4000` | Most iterations of the solver, in each round |
| `prune_confidence_thr` | `0.25` | After the first round, remove pairs of non-adjacent frames whose confidence is not above this |
| `preference_loop_closure` | `1.0` | First round: trust in pairs of non-adjacent frames. Higher values trust them more |
| `refine_preference_loop_closure` | `0.03` | The same for the second round. Lower values require these pairs to agree more closely |
| `unmeasured_step_weight` | `0.01` | First round: weight of the assumption that the part does not move between two frames without a fit |
| `min_step_points` | `10` | Second round: fewest points that the fit of two consecutive frames must rest on |
| `held_step_weight` | `1.0` | Second round: weight that keeps the result of the first round between two consecutive frames without a usable fit |
| `max_extrapolated_frames` | `3` | If at most this many frames at the start or the end have no measurement, continue the motion of their neighbours. `0` turns this off |

### 10. Reconstruction

`model.reconstruction`

The depth maps are fused into two meshes, one of the static scene and one of the moving part.

| Setting | Default | Meaning |
|---|---|---|
| `cleanup` | `"strict"` | How strictly stray surface is removed from both meshes. `strict` keeps part surface that is seen in at least 3 frames, lies on the part mask in 35 % of them, and is not looked through by the cameras. `soft` only asks for 2 frames and 20 %. `off` fuses the masked depth without any removal. Keep the quotes around `"off"`, because YAML reads a bare `off` as `False` |
| `voxel_length` | `0.005` | Size of a voxel, in metres. Smaller voxels give finer meshes and need more memory |
| `sdf_trunc` | `0.025` | Distance around the measured surface within which depth is averaged, in metres. Usually a few voxels |
| `exclude_hands` | `True` / `False` | Leave the hands out of the static mesh |

## Scene mode

`scene`

`scripts/run_system.py` reconstructs one interaction. `scripts/run_scene.py` takes the whole recording and
returns one functional scene: the static mesh, every part that was moved with its joint, and all camera
poses in one coordinate frame.

```bash
python scripts/run_scene.py \
  --config configs/config_real.yaml \
  --dataset_path data/RealFun4D \
  --scene_id 89e5194e49
```

It needs `GEMINI_API_KEY` and the `ffmpeg` program. These options are specific to scene mode:

| Option | Meaning |
|---|---|
| `--fragment_source` | `gemini` or `annotation`, overrides `scene.fragments.source`. `annotation` needs neither Gemini nor `ffmpeg` |
| `--stages` | Stages to run, separated by spaces. Default: all six |

### Stages

Scene mode divides the recording into **fragments**. A dynamic fragment contains one interaction, and a
static fragment the video between two interactions. Neighbouring fragments share one frame.

| | Stage | What it does | Settings |
|---|---|---|---|
| 1 | `fragments` | Sends the video to Gemini, which lists the interactions with their start, end, joint type and label. Divides the recording into fragments | `scene.fragments` |
| 2 | `static_fragments` | Segments the hands and estimates the camera poses of each static fragment | `model` |
| 3 | `dynamic_fragments` | Runs the [pipeline steps](#pipeline-steps) on each interaction, except `articulation_type`. The results go to the same folders as those of `run_system.py` | `model` |
| 4 | `alignment` | Brings all fragments into one coordinate frame and refines the camera poses | `scene.alignment` |
| 5 | `relocalised_fragments` | Runs the steps after `camera_pose` again for interactions whose camera poses stage 4 has relocalised | `model` |
| 6 | `scene_reconstruction` | Moves all parts and joints into the scene and fuses the static mesh from all frames | `scene.reconstruction` |

Gemini's answer is saved, and it is used again as long as the settings of the request stay the same.
Finished fragments are not computed again either. After you change a setting in `model`, write to a new
folder with `--output_dir`.

### Finding the interactions

`scene.fragments`

| Setting | Default | Meaning |
|---|---|---|
| `source` | `"gemini"` | Where the interactions come from. `gemini` finds them in the video. `annotation` takes them from the dataset |
| `recording_fps` | `15` | Frame rate of the recording. **Set it for your own recordings**, because Gemini answers in seconds |
| `gemini_video_fps` | `5` | Frames per second of the video sent to Gemini |
| `gemini_video_height` | `480` | Height of that video, in pixels |
| `time_format` | `"timestamp"` | How Gemini gives times: as minutes and seconds (`timestamp`), or as frame numbers written into the images (`frame_number`) |
| `media_resolution` | `"low"` | Detail at which Gemini reads each frame: `low`, `medium` or `high` |
| `pad_start` | `15` / `0` | Frames of the recording added before each interaction that Gemini finds. They never reach into the neighbouring interaction |
| `pad_end` | `15` / `0` | The same after each interaction |
| `max_static_frames` | `60` | Longest static fragment, in processed frames. Longer ones are divided |

### Aligning the fragments

`scene.alignment`

The alignment works in four parts:

1. **Chain.** The frames that neighbouring fragments share give the first position of every fragment.
2. **Loop closures.** Keyframes of different fragments that see the same place are matched with RoMaV2 and
   fitted in 3D. The keyframe pairs of two fragments have to agree. A pose graph then moves the fragments,
   each as one rigid piece.
3. **Refinement.** The fragments are cut into short rigid chunks, and the poses of all chunks are optimized
   together, so that surfaces and matches coincide.
4. **Relocalisation.** If the camera poses of an interaction do not fit the rest of the scene, its frames are
   located again one by one, using the other fragments. Parts 2 and 3 are then repeated once.

| Setting | Default | Meaning |
|---|---|---|
| `preference_loop_closure` | `5.0` | Trust in loop closures compared with the shared frames. Higher values trust them more |
| `refine` | `True` | Do the refinement (part 3) |
| `relocalise` | `True` | Do the relocalisation (part 4) |
| `rerun_relocalised` | `True` | Do stage 5 for the relocalised interactions. With `False`, the static mesh uses the relocalised camera poses, and the parts keep their first result |

The matches use the settings in `model.matches`.

### Fusing the scene

`scene.reconstruction`

The static mesh contains the depth of all frames, without the hands and without the parts.

| Setting | Default | Meaning |
|---|---|---|
| `voxel_length` | `0.006` | Size of a voxel, in metres |
| `max_depth` | `3.0` / `10.0` | Depth beyond this is not fused, in metres |
| `remove_resting_parts` | `True` | Leave out each part also while it is at rest, where it was before and after its interaction |
| `skip_suspect_parts` | `False` | Leave parts whose poses are marked as suspect out of the scene |

### Scene files

Scene mode writes these files to `<output_dir>/<scene_id>/scene/`:

| File | Content |
|---|---|
| `static.ply` | Static mesh |
| `parts/part_<id>.ply` | Mesh of each part |
| `parts/part_poses_<id>.json` | Joint and poses of each part |
| `camera_poses.json` | Camera pose of every processed frame |
| `predicted_interactions.json` | Interactions found by Gemini, including the added frames |
| `gemini_answer.json`, `fragments.json` | Gemini's answer, and the fragments made from it |
| `alignment.json` | Report of the alignment: linked fragments, relocalisations, and the distance between matched points |
| `camera_poses_<stage>.json` | Camera poses after each part of the alignment |
| `static_fragments/`, `relocalised_fragments/` | Results of stages 2 and 5 |
| `run_log.jsonl` | One line per run: config, code version, status and time of each stage |

The first four have the same [layout as the datasets](DATA.md#scene-layout).

## Additional settings

These settings are not in the two config files. Add one to your copy to change its built-in default.

| Setting | Default | Meaning |
|---|---|---|
| `model.save_matches_to_disk` | `False` | Save the pixel matches of `camera_pose` to the `matches` folder |
| `model.matches.roma_compile` | `False` | Compile RoMaV2 with `torch.compile` |
| `model.object_segmentation.text_query` | none | Text prompt for the object when step 2 has not run |
| `model.object_segmentation.prompt_frame` | `0` | Processed frame on which SAM 3 receives the text prompt for the propagation |

<details>
<summary><b>Scene mode</b>: more settings for the fragments, the alignment and the mesh</summary>

<br>

`scene.fragments`

| Setting | Default | Meaning |
|---|---|---|
| `gemini_model` | same as `model.articulation_type.gemini_model` | Gemini model that finds the interactions |
| `min_interaction_frames` | `15` | Ignore interactions shorter than this, in frames of the recording |

`scene.alignment`

| Setting | Default | Meaning |
|---|---|---|
| `seed` | `0` | Random seed |
| `rounds` | `2` | Matching rounds. Each one uses the poses of the previous one to find overlapping keyframes |
| `keyframe_every` | `8` | Choose one keyframe out of N processed frames |
| `partners_per_keyframe` | `8` | Most keyframes that each keyframe is matched with |
| `min_overlap` | `0.25` | Match two keyframes only if they share at least this much of the scene |
| `overlap_depth_tol` | `0.5` | Depth tolerance when this overlap is computed, in metres |
| `inlier_threshold` | `0.03` | Largest distance between two matched points that agree, in metres |
| `min_inliers` | `150` | Fewest agreeing matches of a keyframe pair |
| `min_inlier_ratio` | `0.4` | Lowest share of agreeing matches of a keyframe pair |
| `max_prior_shift` | `[0.25, 0.05]` | Reject a keyframe pair that moves a fragment further than this from its position in the chain, in metres: a fixed amount, plus an amount for each fragment between the two |
| `max_prior_turn` | `[10.0, 2.0]` | The same for the rotation, in degrees |
| `suspect_prior` | `[1.0, 45.0]` | Extra tolerance for fragments with suspect camera poses, in metres and degrees |
| `suspect_link_weight` | `0.01` | Weight of the shared frames of a fragment with suspect camera poses |
| `min_agreeing_pairs` | `2` | Fewest keyframe pairs that must agree to link two fragments that are not neighbours |
| `agree_shift` | `0.05` | Two keyframe pairs agree if they differ by at most this, in metres |
| `agree_turn` | `3.0` | The same for the rotation, in degrees |

`scene.reconstruction`

| Setting | Default | Meaning |
|---|---|---|
| `sdf_trunc` | `0.03` | Distance around the measured surface within which depth is averaged, in metres |
| `min_frames` | `3` | Surface must be seen in at least this many frames |
| `see_through_every` | `3` | Use every N-th frame to find surface that cameras look through |

</details>

## Settings in the paper's version

Some of the default settings go beyond the method described in the paper, further improving the results. These values bring the pipeline to the [paper's version](https://arxiv.org/abs/2604.05621):

| Setting | Default | Paper |
|---|---|---|
| `model.camera_pose.match_weights.object_weight_source` | `fixed` | `mask_confidence` |
| `model.camera_pose.match_weights.object_weight_mode` | `drop` | `scale` |
| `model.moving_tracks.grouping` | `rigid` | `hdbscan` |
| `model.moving_tracks.select_by` | `motion` | `object_mask` (real), `motion` (synthetic) |
| `model.moving_tracks.rigid_consensus.refine_selected` | `True` | `False` |
| `model.moving_tracks.rigid_consensus.extend_support` | `True` | `False` |
| `scene.alignment.refine` | `True` | `False` |
| `scene.alignment.relocalise` | `True` | `False` |

In the synthetic config, the two `match_weights` settings take effect only with `use_object_masks: True`
and `order_by_confidence: True` in the same block.
