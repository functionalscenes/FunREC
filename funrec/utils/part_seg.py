import shutil
from pathlib import Path

import cv2
import imageio
import numpy as np

from funrec.utils.io import num_to_framename, load_hand_mask

# What the part_segmentation step writes into its output folder: the two files later steps and
# the evaluator read, and what `debug` adds.
PART_SEG_FILES = ("part_masks.npz", "prompts.json")
PART_SEG_DEBUG_DIRS = ("projected_tracks_viz", "prompt_viz", "track_viz")
PART_SEG_DEBUG_GLOB = "*_part_mask.png"
PROPAGATE_DIRECTIONS = ("both", "forward", "backward")


def viz_projected_tracks(
    config,
    data_loader,
    frame_ids,
    moving_2d_tracks,         # shape (T, Nm, 2)
    static_2d_tracks,         # shape (T, Ns, 2)
    moving_2d_visibs,         # shape (T, Nm) bool
    static_2d_visibs,         # shape (T, Ns) bool
    point_radius=3,
    thickness=-1,
    show_counts=False,
):
    """
    Draw 2D points on each image:
      - moving_2d_tracks[t]: (Nm, 2) pixel coords for frame t
      - static_2d_tracks[t]: (Ns, 2) pixel coords for frame t
      - moving_2d_visibs[t]: (Nm,) visibility booleans for frame t
      - static_2d_visibs[t]: (Ns,) visibility booleans for frame t

    Saves: <output_dir>/<part_seg>/<projected_tracks_viz>/<frame_name>.png
    """
    output_path = Path(config["output"]["output_dir"])
    part_seg_out_path = Path(config["output"]["part_seg"])
    projected_tracks_viz_path = output_path / part_seg_out_path / "projected_tracks_viz"
    projected_tracks_viz_path.mkdir(parents=True, exist_ok=True)

    T = len(frame_ids)
    assert moving_2d_tracks.shape[:2] == moving_2d_visibs.shape[:2] == (T, moving_2d_tracks.shape[1]), \
        "moving shapes mismatch"
    assert static_2d_tracks.shape[:2] == static_2d_visibs.shape[:2] == (T, static_2d_tracks.shape[1]), \
        "static shapes mismatch"

    # OpenCV BGR colors
    GREEN = (0, 255, 0)
    RED   = (0, 0, 255)
    BLACK = (0, 0, 0)

    for t, frame_id in enumerate(frame_ids):
        frame_name = num_to_framename(frame_id)

        # Expect HxWx3 RGB uint8 or float in [0,1]. Convert to uint8 BGR for OpenCV.
        rgb_t = data_loader.load_color(frame_name)  # H x W x 3 (RGB)
        img = (rgb_t * 255).astype(np.uint8) if rgb_t.dtype != np.uint8 else rgb_t.copy()
        img_bgr = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        H, W = img_bgr.shape[:2]

        def select_drawable(pts_t, vis_t):
            """Return pts filtered by visibility, finiteness, and image bounds."""
            if pts_t is None or vis_t is None or len(pts_t) == 0:
                return np.empty((0, 2), dtype=np.float32)
            pts = np.asarray(pts_t, dtype=np.float32)
            vis = np.asarray(vis_t, dtype=bool)
            if pts.ndim != 2 or pts.shape[1] != 2:
                return np.empty((0, 2), dtype=np.float32)
            # build mask
            mask = vis & np.isfinite(pts).all(axis=1)
            if mask.any():
                u, v = pts[:, 0], pts[:, 1]
                mask &= (u >= 0) & (u < W) & (v >= 0) & (v < H)
            return pts[mask]

        mv = select_drawable(moving_2d_tracks[t], moving_2d_visibs[t])
        st = select_drawable(static_2d_tracks[t], static_2d_visibs[t])

        # Draw points
        for (u, v) in mv:
            cv2.circle(img_bgr, (int(round(u)), int(round(v))), point_radius, GREEN, thickness, lineType=cv2.LINE_AA)
        for (u, v) in st:
            cv2.circle(img_bgr, (int(round(u)), int(round(v))), point_radius, RED, thickness, lineType=cv2.LINE_AA)

        # Optional legend / counts
        if show_counts:
            overlay = img_bgr.copy()
            cv2.rectangle(overlay, (10, 10), (260, 70), BLACK, -1)
            img_bgr = cv2.addWeighted(overlay, 0.4, img_bgr, 0.6, 0)
            cv2.putText(img_bgr, f"moving: {len(mv)}", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, GREEN, 2, cv2.LINE_AA)
            cv2.putText(img_bgr, f"static: {len(st)}", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.7, RED,   2, cv2.LINE_AA)

        out_file = projected_tracks_viz_path / f"{frame_name}.png"
        cv2.imwrite(str(out_file), img_bgr)


def points_in_image(xy, H, W):
    """Pixel indices (x, y) of the points that round to a pixel of an H x W image.

    xy: (N, 2) pixel coordinates (x, y), float or int. Points outside the image are left out.
    """
    xy = np.asarray(xy)
    if xy.size == 0:
        return np.empty((0,), dtype=np.int64), np.empty((0,), dtype=np.int64)
    xy = np.rint(xy).astype(np.int64)
    x, y = xy[:, 0], xy[:, 1]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    return x[inside], y[inside]


def supermask_from_points(masks, moving_xy, static_xy, H, W, min_segment_points=0):
    """Vote every segment moving or static by the track points that project into it.

    masks: list of dicts, each with masks[i]["segmentation"] as HxW bool array.
    moving_xy, static_xy: (Nm, 2) and (Ns, 2) arrays in (x, y); points outside the image do
      not vote.
    min_segment_points: a segment qualifies only if the number of points (moving + static)
      inside it is at least this.
    Returns:
      combined_mask: HxW bool array (union of the qualifying segments)
      selected_idx: list of indices of the segments that qualified
      per_mask_counts: list of tuples (moving points, static points) per segment
    """
    mx, my = points_in_image(moving_xy, H, W)
    sx, sy = points_in_image(static_xy, H, W)

    selected_idx = []
    per_mask_counts = []

    for i, m in enumerate(masks):
        seg = m["segmentation"]
        move_in = int(seg[my, mx].sum()) if mx.size else 0
        static_in = int(seg[sy, sx].sum()) if sx.size else 0
        per_mask_counts.append((move_in, static_in))
        if move_in > static_in and (move_in + static_in) >= min_segment_points:
            selected_idx.append(i)

    if selected_idx:
        combined_mask = np.any(
            np.stack([masks[i]["segmentation"] for i in selected_idx], axis=0),
            axis=0
        )
    else:
        combined_mask = np.zeros((H, W), dtype=bool)

    return combined_mask, selected_idx, per_mask_counts


def evaluate_mask_prompt(mask, moving_xy, static_xy, min_moving_share, min_moving_coverage, min_moving_points):
    """Decide whether a keyframe's voted mask is good enough to prompt the tracker with.

    The mask is accepted if it holds at least `min_moving_points` moving-part points, at least
    the share `min_moving_coverage` of the keyframe's moving-part points, and if the moving-part
    points make up at least the share `min_moving_share` of all track points inside it.
    mask: (H, W) bool. moving_xy, static_xy: (N, 2) integer pixel coordinates (x, y); points
    outside the image do not count.
    Returns (accepted, metrics); the metrics are what `prompts.json` records per keyframe.
    """
    H, W = mask.shape

    def count(points):
        if points is None or np.size(points) == 0:
            return 0, 0
        xy = np.asarray(points, dtype=np.int64)
        x, y = xy[:, 0], xy[:, 1]
        inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
        return int(mask[y[inside], x[inside]].sum()), int(inside.sum())

    moving_in, moving_points = count(moving_xy)
    static_in, static_points = count(static_xy)
    points_in = moving_in + static_in
    moving_share = moving_in / points_in if points_in > 0 else 0.0
    moving_coverage = moving_in / moving_points if moving_points > 0 else 0.0

    accepted = (
        points_in > 0
        and moving_in >= min_moving_points
        and moving_share >= min_moving_share
        and (moving_points == 0 or moving_coverage >= min_moving_coverage)
    )
    metrics = {
        "moving_in": moving_in,
        "static_in": static_in,
        "moving_points": moving_points,
        "static_points": static_points,
        "moving_share": moving_share,
        "moving_coverage": moving_coverage,
    }
    return bool(accepted), metrics


class FreeSpaceCheck:
    """Find surfaces that cannot have been static, from depth maps and camera poses alone.

    A static surface stays where it is, so every other frame sees it at the same place or sees
    something closer in front of it. If another frame measures a depth clearly behind a point
    of a keyframe's surface, the camera looks through the place where the surface was: it has
    moved.

    depths: one (H, W) depth map in metres per processed frame (an iterable; only reduced
        copies are kept). world_to_cam: (N, 4, 4) camera poses. K: (3, 3) intrinsics.
    depth_margin: the other frame's depth must exceed the point's depth by more than this.
    pixel_tolerance: a point counts as seen past only if the depth is larger everywhere within
        this distance of its projection, given as a fraction of the focal length (0.01 is
        1 cm at 1 m).
    pixel_step: test every pixel_step-th pixel per axis. frame_step: use every frame_step-th
        frame as evidence. depth_range: (min, max) of a valid depth value.
    """

    def __init__(self, depths, world_to_cam, K, depth_margin, pixel_tolerance, pixel_step,
                 depth_range, frame_step=1):
        self.world_to_cam = np.asarray(world_to_cam, dtype=np.float64)
        self.fx, self.fy, self.cx, self.cy = K[0][0], K[1][1], K[0][2], K[1][2]
        self.depth_margin = depth_margin
        self.step = int(pixel_step)
        self.depth_min, self.depth_max = depth_range
        # A look-up lands on the nearest tested pixel, up to half a step from the projection.
        radius = int(round(pixel_tolerance * self.fx)) + self.step // 2
        kernel = np.ones((2 * radius + 1, 2 * radius + 1), dtype=np.uint8)
        self.grid_depth = []
        self.evidence_frames = []
        self.depth_floor = []  # per evidence frame: smallest valid depth around each tested pixel
        for i, depth in enumerate(depths):
            depth = np.asarray(depth, dtype=np.float32)
            self.image_hw = depth.shape
            self.grid_depth.append(depth[::self.step, ::self.step])
            if i % frame_step == 0:
                valid = (depth > self.depth_min) & (depth < self.depth_max)
                floor = np.where(valid, depth, np.float32(np.inf))
                if radius > 0:
                    floor = cv2.erode(floor, kernel, borderType=cv2.BORDER_CONSTANT, borderValue=float("inf"))
                self.evidence_frames.append(i)
                self.depth_floor.append(floor[::self.step, ::self.step])
        if len(self.grid_depth) != len(self.world_to_cam):
            raise ValueError(
                f"{len(self.grid_depth)} depth maps but {len(self.world_to_cam)} camera poses."
            )

    def frames_seen_past(self, t):
        """For the tested pixels of frame `t`: in how many evidence frames they are seen past.

        Returns (seen_past, measured), two integer arrays over the tested pixel grid
        (rows 0, step, 2*step, ... of the image): the number of other frames that measure a
        depth clearly behind the pixel's surface, and the number of other frames in which the
        surface's position has a depth measurement at all.
        """
        z = self.grid_depth[t].astype(np.float64)
        grid_shape = z.shape
        H, W = self.image_hw
        ys, xs = np.mgrid[0:H:self.step, 0:W:self.step]
        valid = (z > self.depth_min) & (z < self.depth_max)
        ys, xs, z = ys[valid], xs[valid], z[valid]
        cam = np.stack([(xs - self.cx) / self.fx * z, (ys - self.cy) / self.fy * z, z], axis=1)
        cam_to_world = np.linalg.inv(self.world_to_cam[t])
        world = cam @ cam_to_world[:3, :3].T + cam_to_world[:3, 3]

        seen_past = np.zeros(len(world), dtype=np.int32)
        measured = np.zeros(len(world), dtype=np.int32)
        for frame, floor in zip(self.evidence_frames, self.depth_floor):
            if frame == t:
                continue
            pose = self.world_to_cam[frame]
            other = world @ pose[:3, :3].T + pose[:3, 3]
            depth = other[:, 2]
            in_front = depth > self.depth_min
            safe_depth = np.where(in_front, depth, 1.0)
            u = np.rint((other[:, 0] / safe_depth * self.fx + self.cx) / self.step).astype(np.int64)
            v = np.rint((other[:, 1] / safe_depth * self.fy + self.cy) / self.step).astype(np.int64)
            inside = in_front & (u >= 0) & (u < floor.shape[1]) & (v >= 0) & (v < floor.shape[0])
            behind = np.full(len(world), np.inf, dtype=np.float32)
            behind[inside] = floor[v[inside], u[inside]]
            has_depth = np.isfinite(behind)
            measured += has_depth
            seen_past += has_depth & (behind > depth + self.depth_margin)

        out_seen = np.zeros(grid_shape, dtype=np.int32)
        out_measured = np.zeros(grid_shape, dtype=np.int32)
        out_seen[valid] = seen_past
        out_measured[valid] = measured
        return out_seen, out_measured


def segments_seen_past(instance_map, seen_past, measured, pixel_step, min_frames, min_share, min_pixels):
    """Segments whose surface cannot have been static (see FreeSpaceCheck).

    A pixel is tested if at least `min_frames` other frames measure a depth where its surface
    was, and it has moved if at least `min_frames` of them see past it. A segment is reported
    if its tested pixels cover at least `min_pixels` image pixels and at least the share
    `min_share` of them has moved. Returns the sorted segment ids.
    """
    labels = instance_map[::pixel_step, ::pixel_step]
    num = int(instance_map.max()) + 1
    tested = measured >= min_frames
    moved = tested & (seen_past >= min_frames)
    n_tested = np.bincount(labels[tested], minlength=num)
    n_moved = np.bincount(labels[moved], minlength=num)
    enough = n_tested * pixel_step * pixel_step >= min_pixels
    reported = enough & (n_moved >= min_share * np.maximum(n_tested, 1)) & (n_moved > 0)
    reported[0] = False
    return np.flatnonzero(reported)


def grow_segments(instance_map, seed_ids, candidate_ids, reach=5):
    """The seed segments plus every candidate segment connected to them through candidates.

    Two segments are connected if they have pixels within `reach` pixels of each other along
    a row or a column. Returns the sorted segment ids; without seeds nothing is added.
    """
    grown = set(int(i) for i in seed_ids)
    candidates = set(int(i) for i in candidate_ids) - grown
    if not grown or not candidates:
        return np.array(sorted(grown), dtype=np.int64)
    relevant = np.where(np.isin(instance_map, list(grown | candidates)), instance_map, 0)
    neighbours = {}
    for shift in range(1, reach + 1):
        for a, b in ((relevant[:, :-shift], relevant[:, shift:]), (relevant[:-shift, :], relevant[shift:, :])):
            touching = (a != b) & (a > 0) & (b > 0)
            for i, j in np.unique(np.stack([a[touching], b[touching]], axis=1), axis=0):
                neighbours.setdefault(int(i), set()).add(int(j))
                neighbours.setdefault(int(j), set()).add(int(i))
    frontier = list(grown)
    while frontier:
        for neighbour in neighbours.get(frontier.pop(), ()):
            if neighbour in candidates and neighbour not in grown:
                grown.add(neighbour)
                frontier.append(neighbour)
    return np.array(sorted(grown), dtype=np.int64)


def points_outside(points_xy, mask):
    """The points (x, y) that do not lie on a True pixel of `mask`; (N, 2) integer array in, subset out."""
    points_xy = np.asarray(points_xy)
    if points_xy.size == 0:
        return points_xy
    H, W = mask.shape
    x, y = points_xy[:, 0], points_xy[:, 1]
    inside = (x >= 0) & (x < W) & (y >= 0) & (y < H)
    on_mask = np.zeros(len(points_xy), dtype=bool)
    on_mask[inside] = mask[y[inside], x[inside]]
    return points_xy[~on_mask]


def propagation_passes(num_frames, direction):
    """Tracker passes over the clip as (start frame index, reverse) pairs, in the order to run.

    "both" runs a forward pass from the first frame and then a backward pass from the last
    frame (see merge_pass_masks for how the two are combined); "forward" and "backward" run
    one of them.
    """
    if direction not in PROPAGATE_DIRECTIONS:
        raise ValueError(
            f"model.part_segmentation.sam3_video.propagate_direction must be one of "
            f"{', '.join(PROPAGATE_DIRECTIONS)}, got {direction!r}."
        )
    passes = []
    if direction in ("both", "forward"):
        passes.append((0, False))
    if direction in ("both", "backward"):
        passes.append((num_frames - 1, True))
    return passes


def merge_pass_masks(forward_mask, backward_mask, frame_idx, last_prompt_frame):
    """The mask of a frame that both the forward and the backward tracker pass cover.

    Up to the last prompted frame the mask of the backward pass is used, which reaches the frame
    from a prompt ahead of it. After the last prompted frame the backward pass has not seen a
    prompt yet while the forward pass has, and the union of the two masks is used.
    """
    if frame_idx > last_prompt_frame:
        return forward_mask | backward_mask
    return backward_mask


def clear_part_seg_outputs(part_seg_out_path):
    """Remove what an earlier run of the step wrote to `part_seg/`.

    The evaluator prefers per-frame PNGs over `part_masks.npz`, so only PNGs of the current run
    may be there. Files the step does not write are left alone. A folder that is a symbolic link
    is not emptied: the link is replaced by a new folder.
    """
    part_seg_out_path = Path(part_seg_out_path)
    if part_seg_out_path.is_symlink():
        part_seg_out_path.unlink()
        part_seg_out_path.mkdir(parents=True)
        return
    if not part_seg_out_path.is_dir():
        return
    for name in PART_SEG_FILES:
        (part_seg_out_path / name).unlink(missing_ok=True)
    for name in PART_SEG_DEBUG_DIRS:
        shutil.rmtree(part_seg_out_path / name, ignore_errors=True)
    for mask_file in part_seg_out_path.glob(PART_SEG_DEBUG_GLOB):
        mask_file.unlink()


def require_selected_tracks(num_selected_tracks, selection_path):
    """Raise if the moving_tracks step selected no moving-part tracks."""
    if num_selected_tracks == 0:
        raise RuntimeError(
            f"No moving-part tracks were selected in the 'moving_tracks' step ({selection_path} "
            "is missing or empty); the moving part cannot be segmented."
        )


def select_fallback_keyframes(visible_counts, num_keyframes=3, min_points=2):
    """Keyframes for the point-prompt fallback of part segmentation.

    visible_counts: {keyframe index: number of visible moving-part track points}.
    Returns the `num_keyframes` keyframes with the most visible points (the earlier one on
    ties), in temporal order, ignoring keyframes with fewer than `min_points`. Raises if no
    keyframe qualifies.
    """
    ranked = sorted((t for t, n in visible_counts.items() if n >= min_points),
                    key=lambda t: (-visible_counts[t], t))
    if not ranked:
        raise RuntimeError(
            f"No keyframe has at least {min_points} visible moving-part track points to prompt "
            "the part segmentation with."
        )
    return sorted(ranked[:num_keyframes])


def fallback_point_prompt(moving_xy, max_points=8):
    """Positive point prompt for one keyframe from its visible moving-part track points.

    Points farther from the median point than twice the median distance are dropped as
    outliers; the rest are thinned by farthest-point sampling, starting
    from the point closest to their mean, to at most `max_points` well-spread points.
    moving_xy: (N, 2) pixel coordinates (x, y). Returns (M, 2) float, M <= max_points.
    """
    xy = np.asarray(moving_xy, dtype=np.float64)
    if len(xy) > 2:
        dist = np.linalg.norm(xy - np.median(xy, axis=0), axis=1)
        xy = xy[dist <= 2 * np.median(dist)]
    if len(xy) <= max_points:
        return xy
    chosen = [int(np.argmin(np.linalg.norm(xy - xy.mean(axis=0), axis=1)))]
    dist = np.linalg.norm(xy - xy[chosen[0]], axis=1)
    while len(chosen) < max_points:
        chosen.append(int(np.argmax(dist)))
        dist = np.minimum(dist, np.linalg.norm(xy - xy[chosen[-1]], axis=1))
    return xy[chosen]


def save_supermask_overlay(rgb_frame, supermask, out_path, color=(0, 255, 0), alpha=0.5):
    """
    Overlay a boolean supermask on top of an RGB frame and save.
    """
    overlay = rgb_frame.copy()

    if np.any(supermask):
        # Fill mask
        overlay[supermask] = (
            overlay[supermask].astype(np.float32) * (1 - alpha)
            + np.array(color, dtype=np.float32) * alpha
        ).astype(np.uint8)

        # Draw border
        contours, _ = cv2.findContours(supermask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        cv2.drawContours(overlay, contours, -1, (255, 0, 0), 2)  # red border

    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    imageio.imwrite(str(out_path), overlay)
    return overlay


def remove_small_components(
    mask: np.ndarray,
    min_size: int = 50,    # pixels
    connectivity: int = 8,  # 4 or 8
) -> np.ndarray:
    """
    The mask (bool) without its connected components of fewer than `min_size` pixels.
    """
    m = (mask > 0).astype(np.uint8)
    if m.sum() == 0:
        return m.astype(bool)

    _, labels, stats, _ = cv2.connectedComponentsWithStats(m, connectivity)
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = areas >= max(1, min_size)
    keep[0] = False  # the background

    return keep[labels]


def prepare_hand_mask(config, frame_id: int | str, dilation_kernel_size = 0):
    """The hand mask of a frame as an (H, W) bool array, dilated with an elliptic kernel of
    `dilation_kernel_size` pixels if that is larger than 0."""
    hand_mask = load_hand_mask(config, frame_id, use_cv2=True)
    if dilation_kernel_size > 0:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dilation_kernel_size, dilation_kernel_size))
        hand_mask = cv2.dilate(hand_mask, kernel, iterations=1)
    return hand_mask > 127


def filter_2d_tracks_on_hand(tracks_xy: np.ndarray, hand_mask: np.ndarray) -> np.ndarray:
    """
    Filters out 2D track points (int32) that fall inside the hand mask.

    Args:
        tracks_xy (np.ndarray): Array of shape (N, 2), dtype=int32, with (x, y) pixel coordinates.
        hand_mask (np.ndarray): Boolean array of shape (H, W) where True indicates hand regions.

    Returns:
        np.ndarray: Filtered tracks_xy array (subset of input) containing only points outside the hand mask.
    """
    # Get image dimensions
    H, W = hand_mask.shape

    # Ensure all points are within the image bounds
    in_bounds = (
        (tracks_xy[:, 0] >= 0) & (tracks_xy[:, 0] < W) &
        (tracks_xy[:, 1] >= 0) & (tracks_xy[:, 1] < H)
    )

    tracks_xy_in = tracks_xy[in_bounds]

    # Remove points inside the hand mask
    not_in_hand = ~hand_mask[tracks_xy_in[:, 1], tracks_xy_in[:, 0]]

    # Return filtered points
    return tracks_xy_in[not_in_hand]


