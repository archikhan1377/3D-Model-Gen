"""The starting point: MakeHuman's public-domain (CC0) human mesh. It already has good face topology:
rings of faces around the eyes and mouth. Everything that makes it *this* head comes later."""
import functools, glob, gzip, os
import numpy as np
from common import DATA

BODY = 13380            # the first points are the body, the rest are helper shapes


@functools.cache
def base():
    """points, faces, uv coordinates, uv index per corner, group per face"""
    v, vt, f, ft, g, cur = [], [], [], [], [], ""
    for line in open(os.path.join(DATA, "3dobjs", "base.obj")):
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


def add(v, name, amount):
    """Targets are lists of how far each point moves, e.g. nose/nose-hump-incr."""
    rows = [r.split() for r in gzip.open(os.path.join(DATA, "targets", name + ".target.gz"), "rt") if r.strip() and r[0] not in "#\""]
    a = np.array(rows, float).reshape(-1, 4)
    v[a[:, 0].astype(int)] += a[:, 1:4] * amount


def human(race, targets):
    v = base()[0].copy()
    total = sum(race.values())
    for r, w in race.items():
        add(v, f"macrodetails/{r}-male-young", w / total)
    add(v, "macrodetails/universal-male-young-averagemuscle-averageweight", 1)
    for n, w in targets.items():
        add(v, n, w)
    return np.stack([v[:, 0], -v[:, 2], v[:, 1]], -1) * .1        # Blender axes, metres
