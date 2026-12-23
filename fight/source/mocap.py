"""Reads Carnegie Mellon motion-capture clips (skeleton .glb files) into plain numpy arrays.

Everything is converted to Blender's axes: Z is up, and at rest the performer faces -Y with their left at +X."""
import json
import os
import struct
import numpy as np

COMP = {5126: np.float32, 5123: np.uint16, 5121: np.uint8, 5125: np.uint32}
SIZE = {"SCALAR": 1, "VEC3": 3, "VEC4": 4, "MAT4": 16}


# ------------------------------------------------------------ quaternions (w, x, y, z)
def qmul(a, b):
    aw, ax, ay, az = np.moveaxis(np.asarray(a), -1, 0)
    bw, bx, by, bz = np.moveaxis(np.asarray(b), -1, 0)
    return np.stack([aw * bw - ax * bx - ay * by - az * bz, aw * bx + ax * bw + ay * bz - az * by,
                     aw * by - ax * bz + ay * bw + az * bx, aw * bz + ax * by - ay * bx + az * bw], -1)


def qinv(q):
    return np.asarray(q) * np.array([1, -1, -1, -1])


def qrot(q, v):
    q, v = np.asarray(q), np.asarray(v)
    u, w = q[..., 1:], q[..., :1]
    t = 2 * np.cross(u, v)
    return v + w * t + np.cross(u, t)


def qnorm(q):
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


def qaxis(axis, angle):
    """Rotation of `angle` radians about `axis`."""
    axis = np.asarray(axis, float)
    axis = axis / np.linalg.norm(axis, axis=-1, keepdims=True)
    h = np.asarray(angle)[..., None] / 2
    return np.concatenate([np.cos(h), np.sin(h) * axis], -1)


def qbetween(a, b):
    """Shortest rotation that turns direction a into direction b."""
    a = a / np.linalg.norm(a, axis=-1, keepdims=True)
    b = b / np.linalg.norm(b, axis=-1, keepdims=True)
    w = 1 + np.sum(a * b, -1, keepdims=True)
    return qnorm(np.concatenate([np.maximum(w, 1e-8), np.cross(a, b)], -1))


def slerp(a, b, t):
    d = np.sum(a * b, -1, keepdims=True)
    b = np.where(d < 0, -b, b)
    d = np.clip(np.abs(d), 0, 1)
    th = np.arccos(d)
    t = np.asarray(t)[..., None] if np.ndim(t) < np.ndim(a) else np.asarray(t)
    s = np.sin(th)
    near = s < 1e-4
    s = np.where(near, 1, s)
    out = np.where(near, a * (1 - t) + b * t, (np.sin((1 - t) * th) * a + np.sin(t * th) * b) / s)
    return qnorm(out)


Y_TO_Z = qaxis([1, 0, 0], np.pi / 2)


class Clip:
    """names, parent, offset[J,3], rot[F,J,4] (local), root[F,3], fps. `mirror` swaps left and right."""

    def __init__(self, path, mirror=False):
        raw = open(path, "rb").read()
        n = struct.unpack("<I", raw[12:16])[0]
        j = json.loads(raw[20:20 + n])
        blob = raw[28 + n:]

        def acc(i):
            a = j["accessors"][i]
            v = j["bufferViews"][a["bufferView"]]
            k = SIZE[a["type"]]
            x = np.frombuffer(blob, COMP[a["componentType"]], a["count"] * k, v.get("byteOffset", 0) + a.get("byteOffset", 0))
            return x.reshape(a["count"], k).astype(np.float64)

        nodes = j["nodes"]
        self.names = [x["name"] for x in nodes]
        self.parent = [-1] * len(nodes)
        for i, x in enumerate(nodes):
            for c in x.get("children", []):
                self.parent[c] = i
        self.offset = np.array([x.get("translation", [0, 0, 0]) for x in nodes], float)
        anim = j["animations"][0]
        t = acc(anim["samplers"][0]["input"])[:, 0]
        self.F, self.fps = len(t), round((len(t) - 1) / t[-1])
        self.rot = np.tile([1.0, 0, 0, 0], (self.F, len(nodes), 1))
        self.root = np.tile(self.offset[0], (self.F, 1))
        for ch in anim["channels"]:
            v = acc(anim["samplers"][ch["sampler"]]["output"])
            i, p = ch["target"]["node"], ch["target"]["path"]
            if p == "rotation":
                self.rot[:, i] = v[:, [3, 0, 1, 2]]
            elif i == 0:
                self.root = v
        self.offset[0] = 0
        self.idx = {n: i for i, n in enumerate(self.names)}
        if mirror:
            self._mirror()

    def _mirror(self):
        swap = [self.idx[("r" + n[1:]) if n[0] == "l" and ("r" + n[1:]) in self.idx else
                         ("l" + n[1:]) if n[0] == "r" and ("l" + n[1:]) in self.idx else n] for n in self.names]
        self.rot = self.rot[:, swap] * [1, 1, -1, -1]
        self.offset = self.offset[swap] * [-1, 1, 1]
        self.root = self.root * [-1, 1, 1]

    def world(self, frames=None):
        """World rotations and joint positions, in Blender axes."""
        rot = self.rot if frames is None else self.rot[frames]
        root = self.root if frames is None else self.root[frames]
        R, P = np.zeros_like(rot), np.zeros(rot.shape[:2] + (3,))
        for i, p in enumerate(self.parent):
            if p < 0:
                R[:, i], P[:, i] = rot[:, i], root
            else:
                R[:, i] = qmul(R[:, p], rot[:, i])
                P[:, i] = P[:, p] + qrot(R[:, p], self.offset[i])
        P = np.stack([P[..., 0], -P[..., 2], P[..., 1]], -1)
        R = qmul(qmul(Y_TO_Z, R), qinv(Y_TO_Z))
        return R, P

    def rest(self):
        P = np.zeros((len(self.names), 3))
        for i, p in enumerate(self.parent):
            P[i] = self.offset[i] + (P[p] if p >= 0 else 0)
        return np.stack([P[:, 0], -P[:, 2], P[:, 1]], -1)
