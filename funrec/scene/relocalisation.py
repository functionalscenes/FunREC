"""Scene mode: relocalise dynamic fragments whose camera poses do not fit the rest of the scene.

Frames of a fragment are matched to keyframes of the other fragments, which show the same place with
the part at rest and whose poses are known by now. This gives their camera pose in the scene without
the tracking of the fragment.

1. Check: every n-th frame of every dynamic fragment is located this way. If the located cameras do
   not fit the tracked ones under one rigid transform, the fragment is relocalised.
2. Relocalisation: all its frames are located, from both ends (which neighbouring fragments share) inwards.
   The tracked motion between consecutive frames is kept where it agrees.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np
import open3d as o3d

from funrec.scene.frames import SceneFrames, apply, rotation_deg

CHECK_EVERY = 8  # frames of a fragment per located frame
REFERENCES = 4  # keyframes of other fragments per frame
MIN_OVERLAP = 0.25
MIN_INLIERS = 150
# A fragment is relocalised if the median misfit of its located frames is above MAX_MISFIT, or if more than the share
# MAX_OUTLIERS of them is off by more than twice that ("suspect": the camera_pose step flagged the fragment).
MAX_MISFIT = (0.04, 4.0)  # metres, degrees
MAX_OUTLIERS = {"sound": 0.25, "suspect": 0.15}
MIN_LOCATED = 4  # frames, for a verdict
MIN_LOCATED_SHARE = 0.5  # a relocalisation that locates fewer of the frames is not used
# Two located frames n steps apart fit together if the motion between them differs by at most this much from the
# tracked motion (base, per step), or is small in itself (per step, for at most 3 steps).
STEP_SHIFT, STEP_TURN = (0.04, 0.03), (3.0, 2.0)  # metres, degrees
SMALL_STEP = (0.08, 8.0)  # metres, degrees


def fit_cameras(a: List[np.ndarray], b: List[np.ndarray]) -> np.ndarray:
    """Rigid transform that maps cameras a onto cameras b, robust to a minority that does not fit."""
    anchors = np.array([[0, 0, 0], [0, 0, 1.5], [1, 0, 1], [0, 1, 1.0]])
    best, best_cost = None, np.inf
    for x, y in zip(a, b):
        T = y @ np.linalg.inv(x)
        cost = np.median([np.linalg.norm(apply(T @ p, anchors) - apply(q, anchors), axis=1).mean() for p, q in zip(a, b)])
        if cost < best_cost:
            best, best_cost = T, cost
    return best


def misfit(tracked: Dict[int, np.ndarray], located: Dict[int, np.ndarray], suspect: bool = False) -> Dict:
    ids = sorted(located)
    T = fit_cameras([tracked[f] for f in ids], [located[f] for f in ids])
    shift = np.array([np.linalg.norm((T @ tracked[f])[:3, 3] - located[f][:3, 3]) for f in ids])
    turn = np.array([rotation_deg((T @ tracked[f])[:3, :3].T @ located[f][:3, :3]) for f in ids])
    far = np.mean((shift > 2 * MAX_MISFIT[0]) | (turn > 2 * MAX_MISFIT[1]))
    max_far = MAX_OUTLIERS["suspect" if suspect else "sound"]
    bad = np.median(shift) > MAX_MISFIT[0] or np.median(turn) > MAX_MISFIT[1] or far > max_far
    return {"located": len(ids), "shift_m": float(np.median(shift)), "turn_deg": float(np.median(turn)),
            "share_far": float(far), "bad": bool(bad)}


class Locator:
    def __init__(self, frames: SceneFrames, matcher, poses: Dict[int, np.ndarray], keyframes: List[int]):
        self.frames, self.matcher, self.poses = frames, matcher, poses
        self.keyframes = keyframes
        height, width = frames.small[keyframes[0]].shape
        self.K = frames.K.copy()
        self.K[:2] *= width / frames.shape[1]
        self.size = (height, width)

    def references(self, frame: int, pose: np.ndarray, exclude: set) -> List[int]:
        """Keyframes outside the excluded fragments that see the static points of a frame held at `pose`."""
        points = apply(pose, self.frames.points(frame, 8))
        if len(points) < 50:
            return []
        shares = []
        for g in self.keyframes:
            if self.frames.fragment_of[g] in exclude or rotation_deg(pose[:3, :3].T @ self.poses[g][:3, :3]) > 60:
                continue
            p = apply(np.linalg.inv(self.poses[g]), points)
            p = p[p[:, 2] > 0.1]
            u = (p[:, 0] / p[:, 2] * self.K[0, 0] + self.K[0, 2]).astype(int)
            v = (p[:, 1] / p[:, 2] * self.K[1, 1] + self.K[1, 2]).astype(int)
            inside = (u >= 0) & (u < self.size[1]) & (v >= 0) & (v < self.size[0])
            d = self.frames.small[g][v[inside], u[inside]]
            share = np.count_nonzero((d > 0) & (np.abs(d - p[inside, 2]) < 0.5)) / len(points)
            if share >= MIN_OVERLAP:
                shares.append((share, g))
        return [g for _, g in sorted(shares, reverse=True)[:REFERENCES]]

    def locate(self, requests: Dict[int, tuple]) -> Dict[int, Dict]:
        """{frame: (predicted pose, largest shift, largest turn)} -> {frame: pose and its matches}.

        Frames that are not found this way are tried again without the part mask.
        """
        pairs = {f: self.references(f, r[0], r[3]) for f, r in requests.items()}
        out: Dict[int, Dict] = {}
        for without_part_mask in (False, True):
            pending = [(f, g) for f, refs in pairs.items() if f not in out for g in refs]
            if not pending:
                break
            if without_part_mask:
                for f in {f for f, _ in pending}:
                    self.matcher.depths.pop(f, None)
                    self.matcher.hidden[f] = self.frames.hand_and_object_mask(f)
            by_frame: Dict[int, List] = {}
            for fit in self.matcher.fit(pending):
                by_frame.setdefault(fit["s"], []).append(fit)
            for f, fits in by_frame.items():
                pose = self._combine(fits, *requests[f][:3])
                if pose is not None:
                    out[f] = pose
        for f in self.matcher.hidden:
            self.matcher.depths.pop(f, None)
        self.matcher.hidden = {}
        return out

    def _combine(self, fits, predicted, max_shift, max_turn) -> Optional[Dict]:
        from funrec.utils.cam_pose_estimation import run_superansac_rigid_body_transform

        src = np.concatenate([fit["src"] for fit in fits])
        tgt = np.concatenate([apply(self.poses[fit["t"]], fit["tgt"]) for fit in fits])
        of = np.concatenate([np.full(len(fit["src"]), i) for i, fit in enumerate(fits)])
        T, inlier = run_superansac_rigid_body_transform(np.hstack([src, tgt]), inlier_thr=0.03)
        inlier = inlier.astype(bool).ravel()
        if inlier.sum() < MIN_INLIERS:
            return None
        T = np.asarray(T, dtype=np.float64)
        agreeing = sum(inlier[of == i].sum() >= 0.5 * np.sum(of == i) for i in range(len(fits)))
        shift, turn = np.linalg.norm(T[:3, 3] - predicted[:3, 3]), rotation_deg(T[:3, :3].T @ predicted[:3, :3])
        # The fits are compared with each other and with the prediction
        if shift > 3 * max_shift or turn > 3 * max_turn:
            return None
        if agreeing < (2 if shift <= max_shift and turn <= max_turn else 3):
            return None
        return {"pose": T, "points": src[inlier]}


def check_fragment(locator: Locator, frames: SceneFrames, k: int, tracked: Dict[int, np.ndarray],
                   exclude: set) -> Dict:
    """Does the fragment's own tracking agree with the rest of the scene?"""
    ids = sorted(tracked)[::CHECK_EVERY]
    located = locator.locate({f: (locator.poses[f], 1.0, 45.0, exclude | {k}) for f in ids})
    if len(located) < MIN_LOCATED:
        return {"located": len(located), "bad": None}
    return misfit(tracked, {f: r["pose"] for f, r in located.items()}, k in frames.suspect)


def _between(A, B, w):
    from scipy.spatial.transform import Rotation, Slerp

    T = np.eye(4)
    T[:3, :3] = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))(w).as_matrix()
    T[:3, 3] = (1 - w) * A[:3, 3] + w * B[:3, 3]
    return T


def consistent_frames(ids: List[int], tracked: Dict[int, np.ndarray], poses: Dict[int, np.ndarray]) -> List[int]:
    """Positions in `ids` of the longest series of located frames without a jump between successive ones.

    `poses` is keyed by position. The first and the last one come from the neighbouring fragments and stay.
    """
    at = sorted(poses)
    best = {at[0]: (1, None)}
    for n, j in enumerate(at[1:], start=1):
        options = []
        for i in at[:n]:
            if i not in best:
                continue
            step = np.linalg.inv(tracked[ids[i]]) @ tracked[ids[j]]
            seen = np.linalg.inv(poses[i]) @ poses[j]
            gap = j - i
            as_tracked = (np.linalg.norm(step[:3, 3] - seen[:3, 3]) <= STEP_SHIFT[0] + STEP_SHIFT[1] * gap
                          and rotation_deg(step[:3, :3].T @ seen[:3, :3]) <= STEP_TURN[0] + STEP_TURN[1] * gap)
            small = (np.linalg.norm(seen[:3, 3]) <= SMALL_STEP[0] * min(gap, 3)
                     and rotation_deg(seen[:3, :3]) <= SMALL_STEP[1] * min(gap, 3))
            if as_tracked or small:
                options.append((best[i][0] + 1, i))
        if options:
            best[j] = max(options)
    last = at[-1]
    if last not in best:  # nothing connects the two ends: keep the longest series from the first one, and the last
        last = max((j for j in best), key=lambda j: best[j][0])
    chain = []
    while last is not None:
        chain.append(last)
        last = best[last][1]
    return sorted(set(chain) | {at[-1]})


def relocalise_fragment(locator: Locator, tracked: Dict[int, np.ndarray], first: np.ndarray, last: np.ndarray,
                    exclude: set) -> tuple[Optional[Dict[int, np.ndarray]], Dict]:
    """Camera poses of a fragment in the scene. `first` and `last` are known from its neighbours."""
    ids = sorted(tracked)
    n = len(ids)
    located: Dict[int, Dict] = {}
    anchors = {0: first, n - 1: last}
    fronts = {+1: 0, -1: n - 1}  # last index with a pose, going forward and backward
    known = dict(anchors)
    i = 0
    while 0 + i <= n - 1 - i:
        requests = {}
        for direction, j in ((+1, i), (-1, n - 1 - i)):
            at = fronts[direction]
            predicted = known[at] @ np.linalg.inv(tracked[ids[at]]) @ tracked[ids[j]]
            steps = abs(j - at)
            requests[ids[j]] = (predicted, 0.10 + 0.02 * steps, 8.0 + steps, exclude)
        for f, r in locator.locate(requests).items():
            j = ids.index(f)
            located[f] = r
            known[j] = r["pose"]
            fronts[+1 if j == i else -1] = j
        i += 1
    keep = consistent_frames(ids, tracked, known)
    located = {ids[j]: located[ids[j]] for j in keep if ids[j] in located}
    report = {"frames": n, "located": len(located), "dropped": len(known) - len(keep)}
    known = {j: known[j] for j in keep}
    if len(located) < MIN_LOCATED_SHARE * n:
        return None, report

    # Frames that were not located follow the tracked motion, corrected between their located neighbours.
    at = sorted(known)
    start = {}
    for j, f in enumerate(ids):
        b = next(x for x in at if x >= j)
        a = b if b == j else max(x for x in at if x < j)
        fix = [known[x] @ np.linalg.inv(tracked[ids[x]]) for x in (a, b)]
        start[f] = known[j] if j in known else _between(*fix, (j - a) / (b - a)) @ tracked[f]
    return _smooth(ids, tracked, start, located), report


def _smooth(ids, tracked, start, located):
    """Smooth the located poses with the tracked steps that agree with them."""
    from funrec.scene.alignment import information

    reg = o3d.pipelines.registration
    graph = reg.PoseGraph()
    graph.nodes.append(reg.PoseGraphNode(np.eye(4)))
    ball = np.random.default_rng(0).uniform([-1, -1, 0.5], [1, 1, 2.5], (1000, 3))
    for f in ids:
        graph.nodes.append(reg.PoseGraphNode(start[f]))
    for j, f in enumerate(ids, start=1):
        points = located[f]["points"] if f in located else ball[:20]
        info = information(points) * min(1.0, 500 / len(points))
        graph.edges.append(reg.PoseGraphEdge(0, j, np.linalg.inv(start[f]), info, uncertain=False))
    for j, (f, g) in enumerate(zip(ids[:-1], ids[1:]), start=1):
        step = np.linalg.inv(tracked[g]) @ tracked[f]
        seen = np.linalg.inv(start[g]) @ start[f]
        if (np.linalg.norm(step[:3, 3] - seen[:3, 3]) < 0.03 and rotation_deg(step[:3, :3].T @ seen[:3, :3]) < 2.0):
            graph.edges.append(reg.PoseGraphEdge(j, j + 1, step, information(ball), uncertain=False))
    reg.global_optimization(
        graph, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
        reg.GlobalOptimizationOption(max_correspondence_distance=0.03, edge_prune_threshold=0.25, reference_node=0))
    world = np.linalg.inv(np.asarray(graph.nodes[0].pose))
    return {f: world @ np.asarray(graph.nodes[j].pose) for j, f in enumerate(ids, start=1)}
