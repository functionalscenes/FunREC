"""Scene mode, stage 4: one world frame for all fragments.

1. Chain: neighbouring fragments share a frame, whose two poses give the transform between them.
2. Loop closures: keyframes of different fragments that look at the same place under the current
   poses are matched with RoMa, lifted to 3D on the static pixels and fitted with SupeRansac. The
   frame pairs of two fragments have to agree on one transform.
3. Fragment pose graph over chain and loop closures, with every fragment rigid.
4. Joint refinement (`scene.alignment.refine`): fragments are cut into short rigid chunks, and all
   chunk poses are solved together so that surfaces and matches coincide.
5. Relocalisation (`scene.alignment.relocalise`): dynamic fragments whose camera poses do not fit the
   rest of the scene are located again (relocalisation.py), and steps 2 to 4 are repeated once.

Output: scene/camera_poses.json (world -> camera for every processed frame, the first frame is the
identity) and scene/alignment.json (report).
"""
from __future__ import annotations

import json
import shutil
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import open3d as o3d

from funrec.scene.frames import SceneFrames, apply, rotation_deg
from funrec.scene.refinement import refine_chunks
from funrec.scene.relocalisation import Locator, check_fragment, relocalise_fragment
from funrec.scene.video import RELOCALISED_DIR, relocalised_dir, scene_dir
from toolkit.dataset import num_to_framename

CAMERA_POSES_FILE = "camera_poses.json"
REPORT_FILE = "alignment.json"

DEFAULTS = {
    "seed": 0,
    "keyframe_every": 8,          # processed frames per keyframe; the one that turns slowest is taken
    "min_overlap": 0.25,          # share of a keyframe's static points that the other keyframe sees
    "overlap_depth_tol": 0.5,     # metres, tolerance of the depth test under the poses of the chain
    "partners_per_keyframe": 8,   # other keyframes matched per keyframe, at most 2 of one fragment
    "rounds": 2,                  # matching rounds; each one looks for overlaps under the poses of the last
    "inlier_threshold": 0.03,     # metres, rigid fit between two frames
    "min_inliers": 150,
    "min_inlier_ratio": 0.4,
    "max_prior_shift": [0.25, 0.05],  # metres: base and per fragment hop; a fit further from the chain is dropped
    "max_prior_turn": [10.0, 2.0],    # degrees: base and per fragment hop
    "suspect_prior": [1.0, 45.0],     # metres and degrees added when the chain runs through a fragment with suspect cameras
    "suspect_link_weight": 0.01,      # of the shared frames of such a fragment in the pose graph
    "agree_shift": 0.05,          # metres, frame pairs of two fragments that agree
    "agree_turn": 3.0,            # degrees
    "min_agreeing_pairs": 2,
    "preference_loop_closure": 5.0,
    "refine": True,
    "relocalise": True,           # locate the frames of fragments that do not fit the rest of the scene again
    "rerun_relocalised": True,    # run the later steps of relocalised fragments again, with their new cameras
}


def alignment_settings(config) -> Dict:
    given = (config.get("scene") or {}).get("alignment") or {}
    unknown = set(given) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown keys in scene.alignment: {sorted(unknown)}.")
    return {**DEFAULTS, **given}


# ------------------------------ candidates ------------------------------
def pick_keyframes(frames: SceneFrames, every: int) -> List[int]:
    speed, keyframes = frames.speed(), []
    for k in range(len(frames.fragments)):
        own = [f for f in frames.frame_ids if frames.fragment_of[f] == k]
        for i in range(0, len(own), every):
            keyframes.append(min(own[i:i + every], key=lambda f: speed[f]))
    return keyframes


def overlaps(frames: SceneFrames, keyframes: List[int], poses: Dict[int, np.ndarray], depth_tol: float) -> np.ndarray:
    """(N, N) share of the static points of keyframe i that keyframe j sees."""
    step, n = 8, len(keyframes)
    points = [apply(poses[f], frames.points(f, step)) for f in keyframes]
    w2c = [np.linalg.inv(poses[f]) for f in keyframes]
    height, width = frames.small[keyframes[0]].shape
    K = frames.K.copy()
    K[:2] *= width / frames.shape[1]
    out = np.zeros((n, n))
    for j, f in enumerate(keyframes):
        depth = frames.small[f]
        for i in range(n):
            if i == j or len(points[i]) < 50:
                continue
            p = apply(w2c[j], points[i])
            p = p[p[:, 2] > 0.1]
            u = (p[:, 0] / p[:, 2] * K[0, 0] + K[0, 2]).astype(int)
            v = (p[:, 1] / p[:, 2] * K[1, 1] + K[1, 2]).astype(int)
            inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
            d = depth[v[inside], u[inside]]
            out[i, j] = np.count_nonzero((d > 0) & (np.abs(d - p[inside, 2]) < depth_tol)) / len(points[i])
    return out


def pick_pairs(frames, keyframes, poses, settings, done) -> List:
    share = overlaps(frames, keyframes, poses, settings["overlap_depth_tol"])
    share = np.minimum(share, share.T)
    pairs = set()
    for i, f in enumerate(keyframes):
        per_fragment = defaultdict(int)
        chosen = 0
        for j in np.argsort(-share[i]):
            if share[i, j] < settings["min_overlap"] or chosen >= settings["partners_per_keyframe"]:
                break
            g = keyframes[j]
            k = frames.fragment_of[g]
            # pairs whose viewing directions differ by more than 60 degrees are skipped
            turn = rotation_deg(poses[f][:3, :3].T @ poses[g][:3, :3])
            if k == frames.fragment_of[f] or per_fragment[k] >= 2 or turn > 60:
                continue
            per_fragment[k] += 1
            chosen += 1
            pairs.add((min(f, g), max(f, g)))
    return sorted(pairs - done)


# ------------------------------ matching ------------------------------
class Matcher:
    def __init__(self, config, frames: SceneFrames, settings):
        import torch
        from romav2 import RoMaV2

        torch.set_float32_matmul_precision("highest")
        torch.manual_seed(settings["seed"])
        cfg = config["model"]["matches"]
        self.batch, self.num = cfg.get("roma_batch_size", 1), cfg.get("num_matches", 5000)
        self.roma = RoMaV2(RoMaV2.Cfg(compile=False))
        self.roma.apply_setting(cfg.get("roma_setting", "fast"))
        self.cell = tuple(config["model"]["camera_pose"]["match_cell_size"])
        self.frames, self.settings = frames, settings
        self.rng = np.random.default_rng(settings["seed"])
        self.depths: Dict[int, np.ndarray] = {}
        self.hidden: Dict[int, np.ndarray] = {}  # {frame: (H, W) bool hidden} in place of the static mask

    def static_depth(self, frame):
        if frame not in self.depths:
            if len(self.depths) > 200:  # bounds the memory
                self.depths.clear()
            depth = self.frames.video.load_depth(frame)
            hidden = self.hidden[frame] if frame in self.hidden else self.frames.mask(frame)
            depth[hidden | (depth < self.frames.min_depth) | (depth > self.frames.max_depth)] = 0
            self.depths[frame] = depth
        return self.depths[frame]

    def fit(self, pairs) -> List[Dict]:
        """Rigid fits camera s -> camera t with their inlier points, for the pairs that have one."""
        from funrec.utils.cam_pose_estimation import (
            get_roma_matches_batched, lift_pairs_to_3d, run_superansac_rigid_body_transform,
            uniform_correspondence_sampling)

        out = []
        for i in range(0, len(pairs), self.batch):
            batch = pairs[i:i + self.batch]
            matches = get_roma_matches_batched(self.roma, self.frames.video, batch, num_matches=self.num)
            for (s, t), (k1, k2, confidence) in zip(batch, matches):
                k1, k2, confidence = (x.float().cpu().numpy() for x in (k1, k2, confidence))
                depth_s, depth_t = self.static_depth(s), self.static_depth(t)
                height, width = depth_s.shape

                def at(depth, k):
                    return depth[np.clip(k[:, 1].astype(int), 0, height - 1), np.clip(k[:, 0].astype(int), 0, width - 1)]

                ok = (at(depth_s, k1) > 0) & (at(depth_t, k2) > 0)
                k1, k2, confidence = k1[ok], k2[ok], confidence[ok]
                k1, k2, kept = uniform_correspondence_sampling(k1, k2, depth_s.shape, cell_size=self.cell, rng=self.rng)
                order = np.argsort(-confidence[kept], kind="stable")
                if len(order) < self.settings["min_inliers"]:
                    continue
                src, tgt, _, _ = lift_pairs_to_3d(k1[order], k2[order], depth_s, depth_t, self.frames.K,
                                                  max_depth=self.frames.max_depth)
                if len(src) < self.settings["min_inliers"]:
                    continue
                T, inlier = run_superansac_rigid_body_transform(
                    np.hstack([src, tgt]), inlier_thr=self.settings["inlier_threshold"])
                inlier = inlier.astype(bool).ravel()
                n = int(inlier.sum())
                if n < self.settings["min_inliers"] or n < self.settings["min_inlier_ratio"] * len(src):
                    continue
                out.append({"s": s, "t": t, "T": np.asarray(T), "src": src[inlier], "tgt": tgt[inlier],
                            "ratio": n / len(src)})
        return out


# ------------------------------ fragment pose graph ------------------------------
def rigid_fit(src: np.ndarray, tgt: np.ndarray) -> np.ndarray:
    a, b = src.mean(0), tgt.mean(0)
    U, _, Vt = np.linalg.svd((src - a).T @ (tgt - b))
    R = Vt.T @ np.diag([1, 1, np.sign(np.linalg.det(Vt.T @ U.T))]) @ U.T
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, b - R @ a
    return T


def information(src: np.ndarray) -> np.ndarray:
    """Open3D's information matrix of matched points, G'G with G = [-[p]x | I]."""
    x, y, z = src.T
    o, e = np.zeros(len(src)), np.ones(len(src))
    rows = [np.stack(r, 1) for r in ((o, z, -y, e, o, o), (-z, o, x, o, e, o), (y, -x, o, o, o, e))]
    return sum(r.T @ r for r in rows)


def loop_edges(frames: SceneFrames, fits: List[Dict], chain: List[np.ndarray], settings, report) -> List[Dict]:
    """One edge per pair of fragments whose frame pairs agree. Marks the fits that support an edge."""
    by_pair = defaultdict(list)
    for fit in fits:
        i, j = frames.fragment_of[fit["s"]], frames.fragment_of[fit["t"]]
        fit["edge"] = False
        fit["T_ij"] = frames.local[fit["t"]] @ fit["T"] @ np.linalg.inv(frames.local[fit["s"]])
        fit["src_i"], fit["tgt_j"] = apply(frames.local[fit["s"]], fit["src"]), apply(frames.local[fit["t"]], fit["tgt"])
        by_pair[(i, j)].append(fit)

    edges = []
    for (i, j), group in sorted(by_pair.items()):
        center = np.concatenate([f["src_i"] for f in group]).mean(0)

        def differ(A, B):
            return (np.linalg.norm(apply(A, center[None]) - apply(B, center[None])), rotation_deg(A[:3, :3].T @ B[:3, :3]))

        prior, hops = np.linalg.inv(chain[j]) @ chain[i], j - i
        max_shift = settings["max_prior_shift"][0] + settings["max_prior_shift"][1] * hops
        max_turn = settings["max_prior_turn"][0] + settings["max_prior_turn"][1] * hops
        through = [k for k in frames.suspect if i <= k <= j]
        if through:  # through a fragment with suspect camera poses: a wider prior, and one more agreeing pair
            max_shift, max_turn = max_shift + settings["suspect_prior"][0], max_turn + settings["suspect_prior"][1]
        near = []
        for f in group:
            shift, turn = differ(f["T_ij"], prior)
            if shift <= max_shift and turn <= max_turn:
                near.append(f)
        best = []
        for f in near:
            agree = [g for g in near if differ(f["T_ij"], g["T_ij"])[0] <= settings["agree_shift"]
                     and differ(f["T_ij"], g["T_ij"])[1] <= settings["agree_turn"]]
            if len(agree) > len(best):
                best = agree
        record = {"fragments": [i, j], "fits": len(group), "near_chain": len(near), "agreeing": len(best)}
        report.append(record)
        # Neighbours are linked by their shared frame already, so one pair is enough for them.
        needed = 1 if hops == 1 else settings["min_agreeing_pairs"] + (1 if through else 0)
        if len(best) < needed:
            continue
        src, tgt = (np.concatenate([f[key] for f in best]) for key in ("src_i", "tgt_j"))
        T = rigid_fit(src, tgt)
        record["shift_from_chain_m"], record["turn_from_chain_deg"] = map(float, differ(T, prior))
        for f in best:
            f["edge"] = True
        edges.append({"i": i, "j": j, "T": T, "info": information(tgt)})
    return edges


def solve_fragments(frames: SceneFrames, chain, edges, settings) -> List[np.ndarray]:
    reg = o3d.pipelines.registration
    graph = reg.PoseGraph()
    for pose in chain:
        graph.nodes.append(reg.PoseGraphNode(pose))
    for k, seam in enumerate(frames.seams):  # fragment k -> k+1, as certain as 1000 matches around the shared camera
        rng = np.random.default_rng(0)
        shared = frames.fragments[k]["frames"][-1]
        weight = settings["suspect_link_weight"] if {k, k + 1} & frames.suspect else 1.0
        points = apply(frames.local[shared], rng.uniform([-1, -1, 0.5], [1, 1, 2.5], (1000, 3)))
        graph.edges.append(reg.PoseGraphEdge(k, k + 1, np.linalg.inv(seam), information(points) * weight, uncertain=False))
    for e in edges:
        graph.edges.append(reg.PoseGraphEdge(e["i"], e["j"], e["T"], e["info"], uncertain=True))
    if edges:
        reg.global_optimization(
            graph, reg.GlobalOptimizationLevenbergMarquardt(), reg.GlobalOptimizationConvergenceCriteria(),
            reg.GlobalOptimizationOption(
                max_correspondence_distance=settings["inlier_threshold"], edge_prune_threshold=0.25,
                preference_loop_closure=settings["preference_loop_closure"], reference_node=0))
    return [np.asarray(node.pose) for node in graph.nodes]


# ------------------------------ stage ------------------------------
def frame_poses(frames: SceneFrames, fragment_poses) -> Dict[int, np.ndarray]:
    return {f: fragment_poses[frames.fragment_of[f]] @ frames.local[f] for f in frames.frame_ids}


def save_poses(path: Path, poses: Dict[int, np.ndarray]) -> None:
    """Camera -> world in, world -> camera out, with the first frame as the world frame."""
    first = poses[min(poses)]
    path.write_text(json.dumps(
        {num_to_framename(f): (np.linalg.inv(poses[f]) @ first).tolist() for f in sorted(poses)}))


def match_distance(fits, poses) -> Dict:
    """How far matched points of different fragments lie apart, metres; the median of every frame pair."""
    if not fits:
        return {"pairs": 0}
    d = [np.median(np.linalg.norm(apply(poses[f["s"]], f["src"]) - apply(poses[f["t"]], f["tgt"]), axis=1)) for f in fits]
    return {"pairs": len(d), "median": float(np.median(d)), "p90": float(np.percentile(d, 90))}


def chain_poses(frames: SceneFrames) -> List[np.ndarray]:
    """Fragment -> world along the shared frames."""
    chain = [np.eye(4)]
    for seam in frames.seams:
        chain.append(chain[-1] @ seam)
    return chain


def _save_relocalised(config, video_dir, fragment, poses) -> None:
    path = relocalised_dir(video_dir, fragment) / config["output"]["camera_poses"] / "camera_poses.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    save_poses(path, poses)


def relocalise_fragments(frames, matcher, poses, keyframes, report):
    """Relocalise the dynamic fragments whose camera poses do not fit the rest of the scene.

    Returns the poses of all frames, or None when no fragment is relocalised.
    """
    locator = Locator(frames, matcher, poses, keyframes)
    dynamic = [k for k, f in enumerate(frames.fragments) if f["type"] == "dynamic"]
    report["relocalisation"] = {}
    bad = set()
    for k in dynamic:
        check = check_fragment(locator, frames, k, frames.fragment_poses(k), set())
        report["relocalisation"][k] = {"interaction_id": frames.fragments[k]["interaction_id"], "check": check}
        if check["bad"]:
            bad.add(k)
        elif check["bad"] is None and k in frames.suspect:
            bad.add(k)
    out, relocalised = dict(poses), False
    for k in sorted(bad):
        frames.widen_masks(k)
    matcher.depths.clear()
    for k in sorted(bad):
        fragment, tracked = frames.fragments[k], frames.fragment_poses(k)
        ids = fragment["frames"]
        new, record = relocalise_fragment(locator, tracked, poses[ids[0]], poses[ids[-1]], bad)
        report["relocalisation"][k]["relocalisation"] = {**record, "used": new is not None}
        print(f"[alignment] interaction {fragment['interaction_id']}: relocalisation located "
              f"{record['located']} of {record['frames']} frames" + ("" if new else ", not used"))
        if new is None:
            continue
        relocalised = True
        frames.replace_poses(k, new)
        frames.suspect.discard(k)
        out.update({f: p for f, p in new.items() if frames.fragment_of[f] == k})
    return out if relocalised else None


def compute_alignment(config, video, video_dir: Path) -> Dict:
    from funrec.utils.common import cuda_cleanup

    settings = alignment_settings(config)
    out = scene_dir(video_dir)
    o3d.utility.set_verbosity_level(o3d.utility.VerbosityLevel.Error)
    t0 = time.perf_counter()
    shutil.rmtree(out / RELOCALISED_DIR, ignore_errors=True)  # of an earlier alignment
    frames = SceneFrames(config, video, video_dir)
    print(f"[alignment] {len(frames.frame_ids)} frames in {len(frames.fragments)} fragments, "
          f"loaded in {time.perf_counter() - t0:.0f} s")

    report = {"settings": settings, "fragments": len(frames.fragments), "frames": len(frames.frame_ids), "rounds": []}
    chain = chain_poses(frames)
    stages = {"chain": frame_poses(frames, chain)}
    keyframes = pick_keyframes(frames, settings["keyframe_every"])
    matcher = Matcher(config, frames, settings)
    fits, done = [], set()

    def register(poses, rounds):
        chain = chain_poses(frames)
        for _ in range(rounds):
            pairs = pick_pairs(frames, keyframes, poses, settings, done)
            done.update(pairs)
            new = matcher.fit(pairs)
            fits.extend(new)
            pair_report = []
            edges = loop_edges(frames, fits, chain, settings, pair_report)
            poses = frame_poses(frames, solve_fragments(frames, chain, edges, settings))
            report["rounds"].append({"pairs_matched": len(pairs), "fits": len(new), "fragment_pairs": pair_report,
                                     "edges": [[e["i"], e["j"]] for e in edges]})
            print(f"[alignment] {len(pairs)} frame pairs matched, {len(new)} fitted, "
                  f"{len(edges)} fragment pairs linked")
        return poses, edges

    def refine(poses):
        supported = [f for f in fits if f["edge"]]
        return refine_chunks(frames, poses, supported, seed=settings["seed"]) if settings["refine"] else poses

    poses, edges = register(stages["chain"], settings["rounds"])
    stages["fragments"] = poses
    final = refine(poses)
    if settings["relocalise"]:
        stages["before_relocalisation"] = final
        relocalised = relocalise_fragments(frames, matcher, final, keyframes, report)
        if relocalised:
            # Chunks of a relocalised fragment start where its frames were located
            poses, edges = register(relocalised, 1)
            final = refine(poses)
            # The later steps of a relocalised fragment run again with its refined cameras
            for k, record in report["relocalisation"].items():
                if settings["rerun_relocalised"] and record.get("relocalisation", {}).get("used"):
                    fragment = frames.fragments[k]
                    _save_relocalised(config, video_dir, fragment, {f: final[f] for f in fragment["frames"]})
    stages["refined" if settings["refine"] else "relocalised"] = final
    del matcher.roma
    cuda_cleanup()
    supported = [f for f in fits if f["edge"]]
    report["match_distance"] = {name: match_distance(supported, p) for name, p in stages.items()}
    linked = {k for e in edges for k in (e["i"], e["j"]) if abs(e["i"] - e["j"]) > 1}
    report["fragments_without_loop_closure"] = sorted(set(range(len(frames.fragments))) - linked)
    report["seconds"] = time.perf_counter() - t0

    report["used"] = list(stages)[-1]
    for name, p in stages.items():
        save_poses(out / f"camera_poses_{name}.json", p)
    save_poses(out / CAMERA_POSES_FILE, final)
    (out / REPORT_FILE).write_text(json.dumps(report, indent=1))
    d = report["match_distance"][report["used"]]
    print("[alignment] matched points apart: " + (
        f"median {d['median'] * 100:.1f} cm, 90 % under {d['p90'] * 100:.1f} cm" if d["pairs"] else "no matches"))
    return {"match_distance": report["match_distance"], "seconds": report["seconds"]}
