"""Shared maths and sculpting tools. 1 unit = 1 metre.

Shapes are "distance fields": functions that answer "how far is this point from the surface?"
(negative = inside). Distance fields are easy to melt together, like clay. `sculpt` turns one into a mesh."""
import os
from concurrent.futures import ThreadPoolExecutor
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.dirname(HERE)                                      # animations/fight
BUILD = os.environ.get("FIGHT_BUILD", os.path.join(OUT, "build"))   # working files, not committed
os.makedirs(BUILD, exist_ok=True)
A = lambda *v: np.array(v, np.float32)


# ------------------------------------------------------------ colour and maths
def rgb(h):
    """'#RRGGBB' to linear RGB, which is what Blender calculates with."""
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, c, w):
    return np.exp(-((x - c) / w) ** 2)


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def unit(v):
    v = np.asarray(v, float)
    return v / (np.linalg.norm(v, axis=-1, keepdims=True) + 1e-12)


def noise(p, scale, seed=0):
    """Smooth 3D value noise in -1..1."""
    q = np.asarray(p, np.float32) * scale + 100.0
    i = np.floor(q).astype(np.int64)
    f = (q - i).astype(np.float32)
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = (i[:, 0] + dx) * 374761393 + (i[:, 1] + dy) * 668265263 + (i[:, 2] + dz) * 2147483647 + seed * 1274126177
                h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
                v = ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * v
    return out.astype(np.float32)


# ------------------------------------------------------------ distance fields
def ball(p, c, r):
    return np.linalg.norm(p - A(*c), axis=1) - r


def egg(p, c, r):
    """Ellipsoid with radii r = (x, y, z)."""
    q = p - A(*c)
    k0 = np.linalg.norm(q / A(*r), axis=1)
    k1 = np.linalg.norm(q / (A(*r) ** 2), axis=1) + 1e-9
    return k0 * (k0 - 1) / k1


def pill(p, a, b, ra, rb=None):
    """Capsule from a to b, radius ra at a and rb at b."""
    a, b = A(*a), A(*b)
    rb = ra if rb is None else rb
    ab = b - a
    t = np.clip((p - a) @ ab / (ab @ ab + 1e-12), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t)


def box(p, c, half, r=0.0, rot=None):
    q = p - A(*c)
    if rot is not None:
        q = q @ np.asarray(rot, np.float32)                 # columns of rot are the box axes
    q = np.abs(q) - (A(*half) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def along(p, a, b):
    """Position along a->b (0..1, unclamped), distance from that line, and angle around it."""
    a, b = A(*a), A(*b)
    ab = b - a
    L = np.linalg.norm(ab)
    d = ab / L
    q = p - a
    s = q @ d
    r = q - s[:, None] * d
    ref = A(0, -1, 0) - (A(0, -1, 0) @ d) * d
    ref = ref / np.linalg.norm(ref)
    side = np.cross(d, ref)
    return s / L, np.linalg.norm(r, axis=1), np.arctan2(r @ side, r @ ref)


def axes(d, up):
    """Rotation whose columns are (side, d, normal), with the normal as close to `up` as possible."""
    d = unit(d)
    n = unit(np.asarray(up, float) - np.dot(up, d) * d)
    return np.stack([np.cross(d, n), d, n], 1)


# ------------------------------------------------------------ turning a field into a mesh
def par(f, p, chunk=40000):
    if len(p) <= chunk:
        return f(p)
    with ThreadPoolExecutor(4) as pool:
        return np.concatenate(list(pool.map(lambda i: f(p[i:i + chunk]), range(0, len(p), chunk))))


def sculpt(f, lo, hi, step):
    """Mesh the zero surface of f. A coarse pass finds where the surface is, a fine pass traces it."""
    from skimage.measure import marching_cubes
    B = 6
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    nb = np.ceil((hi - lo) / (step * B)).astype(int)
    shape = nb * B + 1
    ctr = np.stack(np.meshgrid(*[np.arange(n) for n in nb], indexing="ij"), -1).reshape(-1, 3)
    d = par(f, (lo + (ctr + .5) * B * step).astype(np.float32))
    vol = np.repeat(np.repeat(np.repeat(np.sign(d).reshape(nb), B, 0), B, 1), B, 2).astype(np.float32)
    vol = np.pad(vol, ((0, 1),) * 3, mode="edge")
    near = ctr[np.abs(d) < B * step * 1.35]
    off = np.stack(np.meshgrid(*[np.arange(B + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    idx = np.unique(((near[:, None] * B + off[None]).reshape(-1, 3) * [shape[1] * shape[2], shape[2], 1]).sum(1))
    ijk = np.stack(np.unravel_index(idx, shape), 1)
    vol.ravel()[idx] = par(f, (lo + ijk * step).astype(np.float32))
    vol = np.pad(vol, 1, constant_values=1.0)
    v, t, _, _ = marching_cubes(vol, 0.0)
    v = lo + (v - 1) * step
    # slide each vertex exactly onto the surface: removes the stair-steps
    for _ in range(2):
        e = step * .5
        g = np.stack([par(f, (v + o).astype(np.float32)) - par(f, (v - o).astype(np.float32)) for o in np.eye(3) * e], 1)
        g /= np.linalg.norm(g, axis=1, keepdims=True) + 1e-9
        v = v - g * np.clip(par(f, v.astype(np.float32)), -step * .5, step * .5)[:, None]
    return v.astype(np.float32), t[:, ::-1].astype(np.int32)


def sheet(f, nu, nv, thick=0.004):
    """A cloth-like sheet: f(u, v) -> point, for u and v in 0..1. Returned as a closed shell of quads."""
    U, V = np.meshgrid(np.linspace(0, 1, nu), np.linspace(0, 1, nv), indexing="ij")
    P = np.stack(f(U.ravel(), V.ravel()), 1).reshape(nu, nv, 3)
    n = unit(np.cross(np.gradient(P, axis=0), np.gradient(P, axis=1)))
    v = np.concatenate([(P + n * thick / 2).reshape(-1, 3), (P - n * thick / 2).reshape(-1, 3)])
    i = np.arange(nu * nv).reshape(nu, nv)
    a, b, c, d = i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]
    q = np.stack([a, b, c, d], -1).reshape(-1, 4)
    N = nu * nv
    rim = np.concatenate([i[:, 0], i[-1, 1:], i[::-1, -1][1:], i[0, ::-1][1:]])
    side = np.stack([rim[:-1], rim[:-1] + N, rim[1:] + N, rim[1:]], 1)
    uv = np.tile(np.stack([U.ravel(), V.ravel()], 1), (2, 1))
    return v.astype(np.float32), np.concatenate([q, q[:, ::-1] + N, side]).astype(np.int32), uv


def tube(path, radii, sides=8, flat=1.0, up=(0, 0, 1)):
    """A tapered tube through the points of `path`. flat < 1 squashes it into a ribbon-like lock."""
    path = np.asarray(path, float)
    n = len(path)
    T = unit(np.gradient(path, axis=0))
    up = np.broadcast_to(np.asarray(up, float), T.shape)
    N = unit(up - (up * T).sum(1, keepdims=True) * T)
    S = np.cross(T, N)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    r = np.broadcast_to(radii, n)[:, None, None]
    v = path[:, None] + r * (np.cos(a)[None, :, None] * S[:, None] + flat * np.sin(a)[None, :, None] * N[:, None])
    i = np.arange(n * sides).reshape(n, sides)
    j = np.roll(i, -1, 1)
    q = np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4)
    v = np.concatenate([v.reshape(-1, 3), path[:1], path[-1:]])
    k = n * sides
    caps = np.concatenate([np.stack([j[0], i[0], np.full(sides, k), np.full(sides, k)], 1),
                           np.stack([i[-1], j[-1], np.full(sides, k + 1), np.full(sides, k + 1)], 1)])
    return v.astype(np.float32), np.concatenate([q, caps]).astype(np.int32)


def join(parts):
    """Merge (verts, faces, *per-vertex arrays) tuples into one."""
    n, F = 0, []
    for p in parts:
        f = p[1] if p[1].shape[1] == 4 else np.concatenate([p[1], p[1][:, 2:]], 1)   # triangles as degenerate quads
        F.append(f + n)
        n += len(p[0])
    return (np.concatenate([p[0] for p in parts]), np.concatenate(F),
            *[np.concatenate([p[k] for p in parts]) for k in range(2, len(parts[0]))])


# ------------------------------------------------------------ rotations
def Rx(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def Ry(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def Rz(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def Raxis(ax, a):
    x, y, z = unit(ax)
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K


def Rbetween(a, b):
    """Smallest rotation turning direction a into direction b."""
    a, b = unit(a), unit(b)
    c = np.cross(a, b)
    s, d = np.linalg.norm(c), np.dot(a, b)
    if s < 1e-7:
        return np.eye(3) if d > 0 else Raxis(np.cross(a, [0.3, 0.9, 0.2]), np.pi)
    return Raxis(c, np.arctan2(s, d))


def Rmix(A_, B_, t):
    """Blend two rotations."""
    D = A_.T @ B_
    ang = np.arccos(np.clip((np.trace(D) - 1) / 2, -1, 1))
    if ang < 1e-6:
        return A_
    if ang > np.pi - 1e-3:
        w, v = np.linalg.eigh((D + D.T) / 2)
        return A_ @ Raxis(v[:, -1], ang * t)
    ax = np.array([D[2, 1] - D[1, 2], D[0, 2] - D[2, 0], D[1, 0] - D[0, 1]])
    return A_ @ Raxis(ax, ang * t)
