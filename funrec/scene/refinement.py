"""Joint refinement of the camera poses of a scene, after the fragments have been registered.

The unknowns are one pose per chunk of at most CHUNK_FRAMES frames (fewer where the camera moves fast).
Minimised together:

- dense:    points of overlapping chunks against the surface of the other, point to plane. It makes
            surfaces coincide and leaves sliding along a plane free;
- matches:  RoMa matches between frames of different fragments, across the viewing ray. They fix the
            sliding;
- odometry: the transform between consecutive chunks, from the fragments and their shared frames.
"""
from __future__ import annotations

import os
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

import numpy as np
import open3d as o3d
from scipy import sparse
from scipy.spatial import cKDTree

from funrec.scene.frames import SceneFrames, apply, rotation_deg

CHUNK_FRAMES, CHUNK_TURN, CHUNK_SHIFT = 10, 12.0, 0.25  # processed frames, degrees, metres
VOXEL = 0.02
MAX_DENSE_DEPTH = 3.0
WEIGHT_MATCHES, WEIGHT_ODOMETRY = 50.0, 300.0
SUSPECT_TRUST = 0.01
SLOW_TURN = 1.0  # degrees per raw frame (15 per second at 15 fps); faster frames count less
MAX_MATCHES = 400  # per frame pair
# search distance (m), points per chunk, width of the match kernel (m)
LEVELS = [(0.30, 4000, 0.30), (0.20, 4000, 0.20), (0.12, 6000, 0.12), (0.08, 8000, 0.08), (0.05, 12000, 0.06),
          (0.035, 20000, 0.05)]
ITERATIONS = 4  # per level


def _tukey(r, width):
    return np.where(np.abs(r) < width, (1 - (r / width) ** 2) ** 2, 0.0)


def _exp(xi):
    w, v = xi[:3], xi[3:]
    angle = np.linalg.norm(w)
    W = np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])
    if angle < 1e-9:
        R, V = np.eye(3) + W, np.eye(3) + W / 2
    else:
        R = np.eye(3) + np.sin(angle) / angle * W + (1 - np.cos(angle)) / angle ** 2 * W @ W
        V = np.eye(3) + (1 - np.cos(angle)) / angle ** 2 * W + (angle - np.sin(angle)) / angle ** 3 * W @ W
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, V @ v
    return T


def _point_jacobian(X):
    """d (exp(xi) X) / d xi, (N, 3, 6)."""
    J = np.zeros((len(X), 3, 6))
    J[:, 0, 1], J[:, 0, 2] = X[:, 2], -X[:, 1]
    J[:, 1, 0], J[:, 1, 2] = -X[:, 2], X[:, 0]
    J[:, 2, 0], J[:, 2, 1] = X[:, 1], -X[:, 0]
    J[:, :, 3:] = np.eye(3)
    return J


class Chunks:
    def __init__(self, frames: SceneFrames, poses: Dict[int, np.ndarray], seed: int):
        self.frames, self.members = frames, []
        for k in range(len(frames.fragments)):
            current: List[int] = []
            for f in (f for f in frames.frame_ids if frames.fragment_of[f] == k):
                if current:
                    step = np.linalg.inv(frames.local[current[0]]) @ frames.local[f]
                    if (len(current) >= CHUNK_FRAMES or rotation_deg(step[:3, :3]) > CHUNK_TURN
                            or np.linalg.norm(step[:3, 3]) > CHUNK_SHIFT):
                        self.members.append(current)
                        current = []
                current.append(f)
            if current:
                self.members.append(current)
        self.n = len(self.members)
        self.fragment = np.array([frames.fragment_of[m[0]] for m in self.members])
        self.T = np.stack([poses[m[0]] for m in self.members])  # chunk -> world
        self.local = {f: np.linalg.inv(frames.local[m[0]]) @ frames.local[f] for m in self.members for f in m}
        self.chunk_of = {f: c for c, m in enumerate(self.members) for f in m}

        self.odometry = []  # chunk c+1 -> chunk c
        for c in range(self.n - 1):
            a, b = self.members[c][0], self.members[c + 1][0]
            between = np.eye(4)
            for k in range(self.fragment[c], self.fragment[c + 1]):
                between = between @ frames.seams[k]
            self.odometry.append(np.linalg.inv(frames.local[a]) @ between @ frames.local[b])

        rng = np.random.default_rng(seed)
        with ThreadPoolExecutor(8) as executor:
            clouds = list(executor.map(self._cloud, self.members))
        self.P, self.N = [c[0] for c in clouds], [c[1] for c in clouds]
        self.trees = [cKDTree(p) if len(p) else None for p in self.P]
        self.order = [rng.permutation(len(p)) for p in self.P]
        half = 0.5
        self.anchors = np.array([[x, y, 1.5 + z] for x in (-half, half) for y in (-half, half) for z in (-half, half)])

    def _cloud(self, members):
        used = members[::2] if len(members) >= 6 else members
        points = []
        for f in used:
            p = self.frames.points(f, drop_edges=True)
            points.append(apply(self.local[f], p[p[:, 2] < MAX_DENSE_DEPTH]))
        P = np.concatenate(points)
        if len(P) < 500:
            return np.zeros((0, 3)), np.zeros((0, 3))
        key = np.floor(P / VOXEL).astype(np.int64)
        key -= key.min(0)
        size = key.max(0) + 1
        _, inverse, count = np.unique((key[:, 0] * size[1] + key[:, 1]) * size[2] + key[:, 2],
                                      return_inverse=True, return_counts=True)
        center = np.stack([np.bincount(inverse, P[:, a]) for a in range(3)], 1) / count[:, None]
        center = center[count >= (3 if len(used) >= 3 else 2)]  # a voxel needs several points
        if len(center) < 50:
            return np.zeros((0, 3)), np.zeros((0, 3))
        cloud = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(center))
        cloud.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=0.07, max_nn=40))
        cloud.orient_normals_towards_camera_location(np.mean([self.local[f][:3, 3] for f in used], axis=0))
        return center, np.asarray(cloud.normals).copy()

    def overlapping(self, voxel=0.25, max_partners=24, min_share=0.08, min_voxels=12):
        """Chunk pairs that see the same place: neighbours in time and the best chunk of every other fragment."""
        rows, cols, keys = [], [], {}
        for c in range(self.n):
            p = apply(self.T[c], self.P[c][self.order[c][:8000]])
            for key in map(tuple, np.unique(np.floor(p / voxel).astype(np.int64), axis=0)):
                rows.append(c)
                cols.append(keys.setdefault(key, len(keys)))
        A = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(self.n, max(1, len(keys))))
        shared = (A @ A.T).toarray()
        size = np.maximum(np.diag(shared), 1)
        pairs = set()
        for a in range(self.n):
            for b in (a + d for d in (1, 2, 4, 8)):
                if b < self.n and shared[a, b] >= min_voxels:
                    pairs.add((a, b))
            best = []
            for k in np.unique(self.fragment):
                if k != self.fragment[a]:
                    members = np.flatnonzero(self.fragment == k)
                    b = members[np.argmax(shared[a, members])]
                    if shared[a, b] >= min_voxels and shared[a, b] >= min_share * size[a]:
                        best.append((shared[a, b], b))
            for _, b in sorted(best, reverse=True)[:max_partners]:
                pairs.add((min(a, b), max(a, b)))
        return sorted(pairs)

    def poses(self):
        return {f: self.T[c] @ self.local[f] for f, c in self.chunk_of.items()}


def _dense_term(chunks: Chunks, a: int, b: int, reach: float, count: int):
    pick = chunks.order[a][:count]
    to_b = np.linalg.inv(chunks.T[b]) @ chunks.T[a]
    p, n = apply(to_b, chunks.P[a][pick]), chunks.N[a][pick] @ to_b[:3, :3].T
    distance, index = chunks.trees[b].query(p, distance_upper_bound=reach)
    found = np.flatnonzero(np.isfinite(distance))
    found = found[(n[found] * chunks.N[b][index[found]]).sum(1) > np.cos(np.radians(35))]
    if len(found) < 50:
        return None
    p, q, normal = p[found], chunks.P[b][index[found]], chunks.N[b][index[found]]
    r = ((p - q) * normal).sum(1)
    w = _tukey(r, reach / 2)
    normal = normal @ chunks.T[b][:3, :3].T
    J = np.concatenate([np.cross(apply(chunks.T[b], p), normal), normal], axis=1)
    return (J * w[:, None]).T @ J, J.T @ (w * r)


def _prepare_matches(chunks: Chunks, fits: List[Dict], seed: int):
    rng = np.random.default_rng(seed)
    speed = chunks.frames.speed()
    out = []
    for fit in fits:
        a, b = chunks.chunk_of[fit["s"]], chunks.chunk_of[fit["t"]]
        if a == b:
            continue
        src, tgt, w = fit["src"], fit["tgt"], np.ones(len(fit["src"]))
        # The matches on one big plane get at most the weight of the matches off it.
        _, plane = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(src)).segment_plane(0.015, 3, 200)
        on, off = len(plane), len(src) - len(plane)
        if on > off:
            w[plane] = max(off / on, 0.15) if off >= 30 else 0.15
        if len(src) > MAX_MATCHES:
            keep = rng.choice(len(src), MAX_MATCHES, replace=False)
            src, tgt, w = src[keep], tgt[keep], w[keep]
        w = w / (1 + (max(speed[fit["s"]], speed[fit["t"]]) / SLOW_TURN) ** 2)
        La, Lb = chunks.local[fit["s"]], chunks.local[fit["t"]]
        out.append((a, b, apply(La, src), apply(Lb, tgt), w, La[:3, 3], Lb[:3, 3]))
    return out


def _match_term(chunks: Chunks, matches, width: float, H, g):
    for a, b, p, q, weight, cam_a, cam_b in matches:
        P, Q = apply(chunks.T[a], p), apply(chunks.T[b], q)
        ray = sum(d / np.linalg.norm(d, axis=1, keepdims=True)
                  for d in (P - apply(chunks.T[a], cam_a[None]), Q - apply(chunks.T[b], cam_b[None])))
        ray /= np.linalg.norm(ray, axis=1, keepdims=True)
        across = np.eye(3)[None] - ray[:, :, None] * ray[:, None, :]
        e = np.einsum("nij,nj->ni", across, P - Q)
        robust = _tukey(np.linalg.norm(e, axis=1), width)
        if (robust > 0).mean() < 0.3:  # this pair contradicts everything else: not in this iteration
            continue
        w = robust * weight * WEIGHT_MATCHES
        Ja = np.einsum("nij,njk->nik", across, _point_jacobian(P))
        Jb = -np.einsum("nij,njk->nik", across, _point_jacobian(Q))
        _add(H, g, a, b, Ja, Jb, e, w)


def _add(H, g, a, b, Ja, Jb, e, w):
    sa, sb = slice(6 * a, 6 * a + 6), slice(6 * b, 6 * b + 6)
    H[sa, sa] += np.einsum("n,nki,nkj->ij", w, Ja, Ja)
    H[sb, sb] += np.einsum("n,nki,nkj->ij", w, Jb, Jb)
    cross = np.einsum("n,nki,nkj->ij", w, Ja, Jb)
    H[sa, sb] += cross
    H[sb, sa] += cross.T
    g[sa] += np.einsum("n,nki,nk->i", w, Ja, e)
    g[sb] += np.einsum("n,nki,nk->i", w, Jb, e)


def refine_chunks(frames: SceneFrames, poses: Dict[int, np.ndarray], fits: List[Dict], seed: int = 0):
    """Refined camera -> world poses of all frames."""
    t0 = time.perf_counter()
    chunks = Chunks(frames, poses, seed)
    matches = _prepare_matches(chunks, fits, seed)
    usable = {c for c in range(chunks.n) if chunks.trees[c] is not None}
    n = chunks.n
    # The tracked motion inside a fragment with suspect cameras holds its chunks together only weakly
    trust = [SUSPECT_TRUST if {chunks.fragment[c], chunks.fragment[c + 1]} & frames.suspect else 1.0 for c in range(n - 1)]
    with ThreadPoolExecutor(min(16, os.cpu_count() or 8)) as executor:
        for reach, count, width in LEVELS:
            pairs = [(a, b) for a, b in chunks.overlapping() if a in usable and b in usable]
            for _ in range(ITERATIONS):
                H, g = np.zeros((6 * n, 6 * n)), np.zeros(6 * n)
                directed = pairs + [(b, a) for a, b in pairs]
                terms = executor.map(lambda ab: _dense_term(chunks, *ab, reach, count), directed)
                for (a, b), term in zip(directed, terms):
                    if term is None:
                        continue
                    G, h = term
                    sa, sb = slice(6 * a, 6 * a + 6), slice(6 * b, 6 * b + 6)
                    H[sa, sa] += G
                    H[sb, sb] += G
                    H[sa, sb] -= G
                    H[sb, sa] -= G
                    g[sa] += h
                    g[sb] -= h
                for c, Z in enumerate(chunks.odometry):
                    P, Q = apply(chunks.T[c] @ Z, chunks.anchors), apply(chunks.T[c + 1], chunks.anchors)
                    _add(H, g, c, c + 1, _point_jacobian(P), -_point_jacobian(Q), P - Q,
                         np.full(len(P), WEIGHT_ODOMETRY * trust[c]))
                _match_term(chunks, matches, width, H, g)
                H[:6, :6] += 1e9 * np.eye(6)  # the first chunk stays in place
                H += 1e-4 * np.diag(np.diag(H)) + 1e-6 * np.eye(6 * n)
                update = np.linalg.solve(H, -g).reshape(n, 6)
                for c in range(n):
                    chunks.T[c] = _exp(update[c]) @ chunks.T[c]
    moved = [np.linalg.norm(chunks.T[c][:3, 3] - poses[m[0]][:3, 3]) for c, m in enumerate(chunks.members)]
    print(f"[alignment] refined {n} chunks with {len(matches)} frame pairs in {time.perf_counter() - t0:.0f} s; "
          f"cameras moved {np.median(moved) * 100:.1f} cm (median), {np.max(moved) * 100:.1f} cm (largest)")
    return chunks.poses()
