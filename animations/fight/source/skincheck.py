"""Bend every part through the whole fight and look for skin that is pulled like chewing gum.

    python skincheck.py            both fighters, every 5th frame"""
import pickle, sys
from multiprocessing import Pool
import numpy as np
import rig
from kit import BUILD
import glob, os

STEP = int(sys.argv[1]) if len(sys.argv) > 1 and __name__ == "__main__" else 5


def look(path):
    kind, part = os.path.basename(path)[:-4].split("_", 1)
    S, P = rig.solver(kind), dict(np.load(path))
    W, names = rig.weights(P, S)
    motion = pickle.load(open(f"{BUILD}/motion.pkl", "rb"))
    motion = (motion["hero"], motion["rival"])[kind == "rival"] if isinstance(motion, dict) else motion[kind == "rival"]
    v, f = P["v"].astype(np.float32), P["f"]
    e = np.unique(np.sort(np.concatenate([f[:, [i, (i + 1) % f.shape[1]]] for i in range(f.shape[1])]), 1), axis=0)
    e = e[(W[e[:, 0]] != W[e[:, 1]]).any(1)]                       # edges whose two ends move alike can't stretch
    if not len(e):
        return f"{kind}/{part}: rigid"
    use = np.unique(e)
    back = np.zeros(len(v), int)
    back[use] = np.arange(len(use))
    e, v, W = back[e], v[use], W[use]
    rest = np.linalg.norm(v[e[:, 0]] - v[e[:, 1]], axis=1)
    worst, when = np.zeros(len(e)), np.zeros(len(e), int)
    h = np.c_[v, np.ones(len(v), np.float32)]
    for i in range(0, len(motion), STEP):
        out = np.zeros_like(v)
        for j, n in enumerate(names):
            m = W[:, j] > 0
            if m.any():
                out[m] += W[m, j:j + 1] * (h[m] @ np.asarray(motion[i][n], np.float32).T)[:, :3]
        r = np.linalg.norm(out[e[:, 0]] - out[e[:, 1]], axis=1)
        s = np.where(r - rest > .003, r / np.maximum(rest, .002), 0)
        up = s > worst
        worst[up], when[up] = s[up], i + 1
    bad = np.nonzero(worst > 3)[0]
    s = f"{kind}/{part}: worst stretch {worst.max():.1f}x, {len(bad)} edges over 3x"
    if len(bad):
        c = v[e[bad, 0]]
        cells = {}
        for k, key in enumerate(map(tuple, np.round(c / .08).astype(int))):
            cells.setdefault(key, []).append(k)
        for key, ks in sorted(cells.items(), key=lambda x: -len(x[1]))[:6]:
            w = max(ks, key=lambda k: worst[bad[k]])
            s += f"\n    {len(ks):5d} near {np.round(c[ks].mean(0), 2)}  up to {worst[bad[w]]:.1f}x at frame {when[bad[w]]}"
    return s


if __name__ == "__main__":
    files = sorted(glob.glob(f"{BUILD}/hero_*.npz") + glob.glob(f"{BUILD}/rival_*.npz"), key=os.path.getsize, reverse=True)
    with Pool(4) as pool:
        for r in pool.imap(look, files):
            print(r, flush=True)
