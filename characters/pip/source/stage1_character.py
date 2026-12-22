"""Stage 1, character-artist: block out proportions and check the silhouette."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *
import pip_shape as S


def surface_nets(f, lo, hi, h):
    """Turn a distance function into a quad mesh. Only evaluates near the surface."""
    lo, B = np.asarray(lo, np.float32), 24
    nb = np.ceil((np.asarray(hi) - lo) / h / B).astype(int)
    n = nb * B + 1
    centre = np.stack(np.meshgrid(*[(np.arange(k) + .5) * B * h for k in nb], indexing="ij"), -1).reshape(-1, 3) + lo
    d = par(f, centre)
    vol = np.repeat(np.repeat(np.repeat(np.sign(d).reshape(nb), B, 0), B, 1), B, 2).astype(np.float32)
    vol = np.pad(vol, ((0, 1),) * 3, mode="edge")
    near = np.abs(d) < B * h * 1.35 + .012
    g = np.stack(np.meshgrid(*[np.arange(B + 1)] * 3, indexing="ij"), -1).reshape(-1, 3)
    ids = np.stack(np.unravel_index(np.flatnonzero(near), nb), 1) * B
    def fill(i):
        idx = (ids[i:i + 6, None] + g[None]).reshape(-1, 3)
        vol[idx[:, 0], idx[:, 1], idx[:, 2]] = f(lo + idx.astype(np.float32) * h)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        list(pool.map(fill, range(0, len(ids), 6)))
    neg = vol < 0
    acc, cnt = np.zeros((*(n - 1), 3), np.float32), np.zeros(n - 1, np.uint8)
    corners = [(0, 0), (1, 0), (0, 1), (1, 1)]
    crossings = []
    for ax in range(3):
        a = [slice(None)] * 3; b = [slice(None)] * 3
        a[ax], b[ax] = slice(0, -1), slice(1, None)
        e = np.argwhere(neg[tuple(a)] != neg[tuple(b)])
        step = np.eye(3, dtype=int)[ax]
        v0, v1 = vol[tuple(e.T)], vol[tuple((e + step).T)]
        pt = e.astype(np.float32); pt[:, ax] += v0 / (v0 - v1)
        o1, o2 = [k for k in range(3) if k != ax]
        for c1, c2 in corners:
            cell = e.copy(); cell[:, o1] -= c1; cell[:, o2] -= c2
            np.add.at(acc, tuple(cell.T), pt); np.add.at(cnt, tuple(cell.T), 1)
        crossings.append((ax, o1, o2, e, v0 < 0))
    used = np.flatnonzero(cnt)
    index = np.full(cnt.size, -1, np.int64); index[used] = np.arange(len(used))
    verts = acc.reshape(-1, 3)[used] / cnt.ravel()[used][:, None] * h + lo
    quads = []
    for ax, o1, o2, e, inside in crossings:
        ring = []
        for c1, c2 in ((0, 0), (1, 0), (1, 1), (0, 1)):
            cell = e.copy(); cell[:, o1] -= c1; cell[:, o2] -= c2
            ring.append(index[np.ravel_multi_index(tuple(cell.T), cnt.shape)])
        q = np.stack(ring, 1)
        flip = inside if ax != 1 else ~inside
        q[flip] = q[flip][:, ::-1]
        quads.append(q)
    return verts, np.concatenate(quads)


BOUNDS = ((-.40, -.20, -.02), (.40, .20, .80))


def run():
    reset()
    f = lambda p: S.body(p)
    v, q = surface_nets(f, *BOUNDS, .005)
    v = S.snap(f, v, 3)
    ob = make_quads("SM_Char_Pip_Blockout", v, q, "COL_Blockout")
    print(f"[1] blockout: {len(v)} verts, height without hat {v[:,2].max():.3f} m")
    save("1_blockout")
    return ob


if __name__ == "__main__":
    run()
    studio((500, 640), 16)
    ps = [shoot(os.path.join(BUILD, f"b{a}.png"), a) or os.path.join(BUILD, f"b{a}.png") for a in (0, 40, 90, 180)]
    montage(ps, os.path.join(BUILD, "preview_1.png"))
