"""Builds a human body from MakeHuman's public-domain (CC0) data: one base mesh plus "targets",
which are lists of how far each point moves to make the body taller, more muscular, older and so on.

Everything comes back in Blender's axes and metres: Z up, facing -Y, the person's left at +X."""
import functools
import glob
import gzip
import json
import os
import numpy as np

DATA = os.environ.get("FIGHT_DATA", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "build", "data"))
MPFB = os.path.join(DATA, "mpfb", "data")            # base mesh, targets, skeleton
MH = os.path.join(DATA, "makehuman", "data")         # skins, eyes, hair, clothes
BODY = 13380                                         # the first points are the body; the rest are helpers


def to_blender(v):
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], -1) * 0.1


@functools.cache
def base():
    """points, faces, uv coordinates, uv index per face corner, group name per face."""
    v, vt, f, ft, g, cur = [], [], [], [], [], ""
    for line in open(os.path.join(MPFB, "3dobjs", "base.obj")):
        p = line.split()
        if not p:
            continue
        if p[0] == "v":
            v.append([float(x) for x in p[1:4]])
        elif p[0] == "vt":
            vt.append([float(x) for x in p[1:3]])
        elif p[0] in "go":
            cur = p[1] if len(p) > 1 else cur
        elif p[0] == "f":
            c = [x.split("/") for x in p[1:]]
            f.append([int(x[0]) - 1 for x in c])
            ft.append([int(x[1]) - 1 if len(x) > 1 and x[1] else 0 for x in c])
            g.append(cur)
    return np.array(v), f, np.array(vt), ft, np.array(g)


@functools.cache
def target(name):
    path = os.path.join(MPFB, "targets", name + ".target.gz")
    rows = [r.split() for r in gzip.open(path, "rt") if r.strip() and r[0] not in "#\""]
    a = np.array(rows, float).reshape(-1, 4)          # some targets are empty: they are the default shape
    return a[:, 0].astype(int), a[:, 1:4]


def add(v, name, amount):
    if amount:
        i, d = target(name)
        v[i] += d * amount


def pair(value, low, mid, high):
    """0..1 slider to blend weights, e.g. 0.75 is half `mid` and half `high`."""
    return {low: max(0, 1 - 2 * value), mid: 1 - abs(2 * value - 1), high: max(0, 2 * value - 1)}


def morph(spec):
    """spec: race weights, age/muscle/weight/height/proportions sliders (0..1), and named detail targets."""
    v = base()[0].copy()
    ages = {"young": 1 - max(0, spec["age"] * 2 - 1), "old": max(0, spec["age"] * 2 - 1)}
    muscle = pair(spec["muscle"], "minmuscle", "averagemuscle", "maxmuscle")
    weight = pair(spec["weight"], "minweight", "averageweight", "maxweight")
    total = sum(spec["race"].values())
    for a, wa in ages.items():
        for r, wr in spec["race"].items():
            add(v, f"macrodetails/{r}-male-{a}", wa * wr / total)
        for m, wm in muscle.items():
            for w, ww in weight.items():
                k = wa * wm * ww
                if k <= 0:
                    continue
                add(v, f"macrodetails/universal-male-{a}-{m}-{w}", k)
                h = spec["height"] * 2 - 1
                add(v, f"macrodetails/height/male-{a}-{m}-{w}-{'max' if h > 0 else 'min'}height", k * abs(h))
                p = spec["proportions"] * 2 - 1
                add(v, f"macrodetails/proportions/male-{a}-{m}-{w}-{'ideal' if p > 0 else 'uncommon'}proportions", k * abs(p))
    for name, amount in spec.get("detail", {}).items():
        add(v, name, amount)
    return v


def expression(race, name):
    """Face movement (e.g. 'mouth-open') as offsets for every point, in Blender axes."""
    d = np.zeros_like(base()[0])
    add(d, f"expression/units/{race}/{name}", 1.0)
    return to_blender(d)


# ------------------------------------------------------------ skeleton
def joint(v, name):
    _, f, _, _, g = base()
    ids = sorted({i for k in np.flatnonzero(g == name) for i in f[k]})
    return v[ids].mean(0)


def skeleton(v):
    """{bone: (head, tail, parent)} in Blender axes, for the game-engine rig (Unreal mannequin names)."""
    bones = json.load(open(os.path.join(MPFB, "rigs", "standard", "rig.game_engine.json")))
    bones = bones.get("bones", bones)
    out = {}
    for name, b in bones.items():
        ends = []
        for e in ("head", "tail"):
            s = b[e]
            if s["strategy"] == "CUBE":
                ends.append(joint(v, s["cube_name"]))
            elif s["strategy"] == "MEAN":
                ends.append(v[s["vertex_indices"]].mean(0))
            elif s["strategy"] == "VERTEX":
                ends.append(v[s["vertex_index"]])
            else:
                raise ValueError(s["strategy"])
        out[name] = (*to_blender(np.array(ends)), b["parent"] or None)
    return out


@functools.cache
def weights():
    w = json.load(open(os.path.join(MPFB, "rigs", "standard", "weights.game_engine.json")))["weights"]
    names = [n for n in w if w[n]]
    m = np.zeros((len(base()[0]), len(names)), np.float32)
    for k, n in enumerate(names):
        a = np.array(w[n])
        m[a[:, 0].astype(int), k] = a[:, 1]
    s = m.sum(1, keepdims=True)
    return names, np.divide(m, s, out=np.zeros_like(m), where=s > 0)


# ------------------------------------------------------------ fitted extras (eyes, brows, shoes, hair...)
def fit(v, folder):
    """Loads a MakeHuman clothes-style asset and wraps it onto body `v`.
    Returns dict: co, faces, uv, uvi, w (bone weights), folder."""
    path = glob.glob(os.path.join(MH, folder, "*.mhclo"))[0]
    scale, refs, on = np.ones(3), [], False
    denominators = {}
    for line in open(path, errors="ignore"):
        p = line.split()
        if not p or p[0][0] == "#":
            continue
        if p[0] in ("x_scale", "y_scale", "z_scale"):
            denominators["xyz".index(p[0][0])] = (int(p[1]), int(p[2]), float(p[3]))
        elif p[0] == "verts":
            on = True
        elif p[0] == "delete_verts":
            on = False
        elif on and p[0].isdigit():
            refs.append([float(x) for x in p] if len(p) > 1 else [float(p[0]), 0, 1, 1, 0, 0, 0, 0, 0])
    for ax, (a, b, d) in denominators.items():
        scale[ax] = abs(v[a, ax] - v[b, ax]) / d
    r = np.array(refs)
    i, w, off = r[:, :3].astype(int), r[:, 3:6], r[:, 6:9]
    co = (v[i] * w[..., None]).sum(1) + off * scale
    z = np.load(path.replace(".mhclo", ".npz"))
    bw = (weights()[1][i] * np.clip(w, 0, 1)[..., None]).sum(1)
    bw /= np.maximum(bw.sum(1, keepdims=True), 1e-6)
    faces = [list(dict.fromkeys(q)) for q in z["fvert"].tolist()]
    uvi = [q[:len(f)] for q, f in zip(z["fuvs"].tolist(), faces)]
    return dict(co=to_blender(co), faces=faces, uv=z["texco"], uvi=uvi, w=bw, folder=os.path.dirname(path))
