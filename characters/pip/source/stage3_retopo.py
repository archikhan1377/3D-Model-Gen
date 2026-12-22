"""Stage 3, retopology: a light, clean mesh made for bending.

The body is one closed mesh built from rings of points, with extra rings at the elbows,
knees, wrists and hips. It is split once, then pulled onto the sculpt's base form."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from collections import Counter
import numpy as np
from pip_common import *
import bmesh
import pip_shape as S
from pip_parts import PARTS, grid
from stage2_sculpt import facing

J = S.J
TORSO, ARM, HAND, LEG, FOOT, HEAD = range(6)


def cage():
    """Half of the body cage (Pip's left). Returns verts, faces, regions, seams, locked verts."""
    V, F, R, seams, lock = [], [], [], set(), set()

    def vert(p):
        V.append(np.asarray(p, float)); return len(V) - 1

    def face(f, region):
        F.append(tuple(f)); R.append(region)

    def seam(ids, closed=False):
        for a, b in zip(ids, ids[1:] + (ids[:1] if closed else [])):
            seams.add(frozenset((a, b)))

    def bridge(a, b, region, closed=True):
        n = len(a)
        for i in range(n if closed else n - 1):
            face((a[i], a[(i + 1) % n], b[(i + 1) % n], b[i]), region)

    # ---- torso and head: half rings from front (0) to back (8)
    even = np.radians(np.arange(9) * 22.5)
    faceward = np.radians([0, 14, 30, 50, 74, 100, 127, 154, 180])     # more columns on the face
    rows = [  # height, radius, locked, region
        (.232, .124, 0, TORSO), (.216, .1335, 1, TORSO), (.2068, .1425, 1, TORSO), (.2125, .1512, 1, TORSO), (.229, .1500, 1, TORSO),
        (.257, .143, 0, TORSO), (.287, .133, 0, TORSO), (.3165, .1245, 1, TORSO), (.3455, .1205, 1, TORSO),
        (.384, .118, 0, TORSO), (.424, .108, 0, TORSO), (.462, .086, 0, TORSO), (.487, .060, 0, TORSO), (.504, .049, 1, TORSO),
        (.516, .066, 0, HEAD), (.530, .108, 0, HEAD), (.553, .142, 0, HEAD), (.583, .162, 0, HEAD), (.611, .166, 1, HEAD),
        (.639, .164, 0, HEAD), (.668, .156, 0, HEAD), (.697, .144, 0, HEAD), (.727, .120, 0, HEAD), (.753, .084, 0, HEAD)]
    T = []
    for z, r, l, reg in rows:
        ang = faceward if reg == HEAD else even
        ids = [vert((r * np.sin(a), -r * np.cos(a) * .88, z)) for a in ang]
        for i in (0, 8):
            V[ids[i]][0] = 0
        if l:
            lock.update(ids)
        T.append(ids)
    A0 = 9                                                              # the arm grows out of rows 9 to 11
    for k in range(len(T) - 1):
        for i in range(8):
            if k in (A0, A0 + 1) and i in (3, 4):
                continue
            face((T[k][i], T[k][i + 1], T[k + 1][i + 1], T[k + 1][i]), rows[k + 1][3])
    for k in (0, 2, 13, 22):
        seam(T[k])                                                      # cavity, hem, neck, crown under the hat
    seam([t[8] for t in T[:23]])                                        # straight down the back
    top = T[-1]                                                         # close the crown with quads, no star
    g = {(0, 0): top[0], (1, 0): top[1], (2, 0): top[2], (2, 1): top[3], (2, 2): top[4], (2, 3): top[5], (2, 4): top[6], (1, 4): top[7], (0, 4): top[8]}
    for a in (0, 1):
        for b in (1, 2, 3):
            g[a, b] = vert((a * .030, -.052 + b * .026, .772))
    for a in (0, 1):
        for b in range(4):
            face((g[a, b], g[a + 1, b], g[a + 1, b + 1], g[a, b + 1]), HEAD)

    # ---- arm: rings of 8, starting at the hole in the torso
    a, b, c = T[A0], T[A0 + 1], T[A0 + 2]
    ring = [a[3], a[4], a[5], b[5], c[5], c[4], c[3], b[3]]
    phi = np.radians([-45, -90, -135, 180, 135, 90, 45, 0])             # 0 = front, 90 = up
    seam(ring, True)
    d1, d2, dh = S.axis(J["shoulder"], J["elbow"]), S.axis(J["elbow"], J["wrist"]), S.HAND_X
    mid = S.axis(np.zeros(3), d1 + d2)
    L1 = np.linalg.norm(J["elbow"] - J["shoulder"])
    sh, el, wr = J["shoulder"], J["elbow"], J["wrist"]
    spec = [  # centre, direction, front radius, up radius, locked, region
        (sh + d1 * .034, d1, .047, .047, 0, ARM), (sh + d1 * L1 * .60, d1, .045, .045, 0, ARM),
        (el - d1 * .019, mid, .043, .043, 1, ARM), (el, mid, .043, .043, 1, ARM), (el + d2 * .019, mid, .043, .043, 1, ARM),
        (wr - d2 * .043, d2, .045, .045, 0, ARM), (wr - d2 * .0235, d2, .046, .046, 1, ARM), (wr - d2 * .004, d2, .0465, .0465, 1, ARM),
        (wr - d2 * .003, d2, .0375, .0375, 1, ARM), (wr - d2 * .011, d2, .0275, .0275, 1, HAND),
        (wr + dh * .012, dh, .026, .025, 0, HAND), (wr + dh * .027, dh, .036, .027, 0, HAND), (wr + dh * .052, dh, .041, .030, 0, HAND),
        (wr + dh * .076, dh, .034, .025, 0, HAND), (wr + dh * .091, dh, .019, .014, 0, HAND)]
    A = [ring]
    for cen, dr, rf, ru, l, reg in spec:
        fr = np.array([0, -1, 0]) + dr * dr[1]; fr /= np.linalg.norm(fr)
        up = np.cross(fr, dr); up *= np.sign(up[2]); up /= np.linalg.norm(up)
        ids = [vert(cen + fr * rf * np.cos(p) + up * ru * np.sin(p)) for p in phi]
        if l:
            lock.update(ids)
        prev = A[-1]
        thumb_here = len(A) == 13                                       # leave the thumb hole open
        for i in range(8):
            if not (thumb_here and i in (6, 7)):
                face((prev[i], prev[(i + 1) % 8], ids[(i + 1) % 8], ids[i]), reg)
        A.append(ids)
    tip = vert(wr + dh * .0985)
    e = A[-1]
    for i in (1, 3, 5, 7):
        face((tip, e[i], e[(i + 1) % 8], e[(i + 2) % 8]), HAND)
    seam([r[1] for r in A[:11]])                                        # under the sleeve
    seam(A[8], True); seam(A[10], True)
    seam([r[3] for r in A[10:]] + [tip] + [r[7] for r in A[:12:-1]])    # around the edge of the mitten
    seam([r[7] for r in A[10:13]])
    # thumb
    p, q = A[12], A[13]
    hole = [p[6], p[7], p[0], q[0], q[7], q[6]]
    ta, tb = J["thumb_a"], J["thumb_b"]
    td = S.axis(ta, tb)
    side = -dh + td * (dh @ td); side /= np.linalg.norm(side)
    upv = np.cross(td, side); upv *= np.sign(upv[2])
    prev = hole
    TH = [hole]
    for t, r in ((.45, .0150), (.92, .0140), (1.24, .0085)):
        cen = ta + (tb - ta) * t
        ids = [vert(cen + (side * w + upv * u) * r) for w, u in ((.72, .72), (1, 0), (.72, -.72), (-.72, -.72), (-1, 0), (-.72, .72))]
        bridge(prev, ids, HAND)
        prev = ids; TH.append(ids)
    face((prev[0], prev[1], prev[4], prev[5]), HAND); face((prev[1], prev[2], prev[3], prev[4]), HAND)
    seam([r[1] for r in TH] + [r[4] for r in TH[::-1]])

    # ---- leg: rings of 12, starting under the tunic
    mids = [vert((0, y, .236)) for y in (-.052, 0, .052)]
    ring = T[0] + mids[::-1]
    seam(ring, True)
    ang = np.radians(-30 + 30 * np.arange(12))
    spec = [  # height, centre x, centre y, radius x, radius y, locked, region
        (.213, .066, .000, .053, .053, 0, LEG), (.192, .067, -.002, .052, .052, 0, LEG), (.174, .068, -.005, .050, .050, 1, LEG),
        (.160, .069, -.006, .049, .049, 1, LEG), (.147, .070, -.003, .048, .048, 1, LEG), (.1385, .071, .003, .0455, .0455, 1, LEG),
        (.1335, .071, .006, .0500, .0500, 1, FOOT), (.124, .071, .006, .0535, .0535, 1, FOOT), (.1135, .071, .006, .0480, .0480, 1, FOOT),
        (.094, .072, .007, .045, .045, 0, FOOT), (.074, .073, -.003, .047, .057, 0, FOOT), (.052, .076, -.020, .052, .079, 0, FOOT),
        (.030, .077, -.027, .053, .087, 0, FOOT), (.0105, .077, -.028, .050, .083, 1, FOOT), (.0, .077, -.028, .0445, .0765, 1, FOOT)]
    L = [ring]
    for z, cx, cy, rx, ry, l, reg in spec:
        ids = [vert((cx + rx * np.sin(t), cy - ry * np.cos(t), z)) for t in ang]
        if l:
            lock.update(ids)
        bridge(L[-1], ids, reg)
        L.append(ids)
    seam([r[10] for r in L[:7]]); seam(L[6], True)
    seam([r[7] for r in L[6:]]); seam(L[15], True)
    o = L[-1]                                                           # flat sole made of quads
    g = {(0, 0): o[0], (1, 0): o[1], (2, 0): o[2], (3, 0): o[3], (3, 1): o[4], (3, 2): o[5], (3, 3): o[6], (2, 3): o[7], (1, 3): o[8], (0, 3): o[9], (0, 2): o[10], (0, 1): o[11]}
    P = lambda k: V[g[k]]
    for i in (1, 2):
        for j in (1, 2):
            s, t = i / 3, j / 3
            p = ((1 - s) * P((0, j)) + s * P((3, j)) + (1 - t) * P((i, 0)) + t * P((i, 3))) / 2
            g[i, j] = vert(p); lock.add(g[i, j])
    for i in range(3):
        for j in range(3):
            face((g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1]), FOOT)
    return np.array(V), F, R, seams, lock


def mirror(V, F, R, seams, lock):
    n = len(V)
    centre = np.abs(V[:, 0]) < 1e-9
    to = np.where(centre, np.arange(n), 0)
    to[~centre] = n + np.arange((~centre).sum())
    W = V[~centre] * [-1, 1, 1]
    F2 = [tuple(to[i] for i in f[::-1]) for f in F]
    return (np.vstack([V, W]), F + F2, R + R, seams | {frozenset(int(to[i]) for i in s) for s in seams},
            lock | {int(to[i]) for i in lock})


def split(V, F, R, seams, lock):
    """Cut every face into quads once, carrying seams, regions and locks along."""
    V, new, mid = list(V), [], {}

    def m(a, b):
        k = frozenset((a, b))
        if k not in mid:
            V.append((V[a] + V[b]) / 2); mid[k] = len(V) - 1
            if a in lock and b in lock:
                lock.add(mid[k])
        return mid[k]
    regs = []
    for f, r in zip(F, R):
        V.append(np.mean([V[i] for i in f], 0)); c = len(V) - 1
        if all(i in lock for i in f):
            lock.add(c)
        for i in range(len(f)):
            new.append((f[i], m(f[i], f[(i + 1) % len(f)]), c, m(f[i - 1], f[i]))); regs.append(r)
    s2 = set()
    for s in seams:
        a, b = tuple(s)
        s2 |= {frozenset((a, mid[s])), frozenset((mid[s], b))}
    return np.array(V), new, regs, s2, lock


def nose_loops(V, F, R, lock):
    """Swap the 4x4 block of faces over the nose for rings of quads, so it reads as round."""
    x0, y0, z0 = 0, -.168, .611
    c = int(np.argmin(np.linalg.norm(V - [x0, y0, z0], axis=1)))
    inner = {i for f in F if c in f for i in f}
    block = [k for k, f in enumerate(F) if inner & set(f)]
    assert len(block) == 16
    nxt = {}
    edges = {(F[k][i], F[k][(i + 1) % 4]) for k in block for i in range(4)}
    for a, b in edges:
        if (b, a) not in edges:
            nxt[a] = b
    ring = [next(iter(nxt))]
    while len(ring) < 16:
        ring.append(nxt[ring[-1]])
    a0 = [np.arctan2(V[i][0] - x0, V[i][2] - z0) for i in ring]
    corner = int(np.argmin([abs(((a - np.pi / 4 + np.pi) % (2 * np.pi)) - np.pi) for a in a0]))
    ring = ring[corner:] + ring[:corner]
    way = np.sign(np.sin(np.arctan2(V[ring[1]][0] - x0, V[ring[1]][2] - z0) - np.pi / 4))
    ang = np.pi / 4 + way * np.arange(16) * np.pi / 8
    V, F, R = list(V), [f for k, f in enumerate(F) if k not in set(block)], [r for k, r in enumerate(R) if k not in set(block)]
    prev = ring
    for rad in (.0300, .0225, .0150):
        ids = []
        for a in ang:
            V.append(np.array([x0 + rad * np.sin(a), y0, z0 + rad * .88 * np.cos(a)])); ids.append(len(V) - 1); lock.add(ids[-1])
        for i in range(16):
            F.append((prev[i], prev[(i + 1) % 16], ids[(i + 1) % 16], ids[i])); R.append(HEAD)
        prev = ids
    g = {}
    for i in range(4):
        g[i, 0], g[4, i], g[4 - i, 4], g[0, 4 - i] = prev[i], prev[4 + i], prev[8 + i], prev[12 + i]
    for i in (1, 2, 3):
        for j in (1, 2, 3):
            p = (V[g[i, 0]] * (4 - j) + V[g[i, 4]] * j + V[g[0, j]] * (4 - i) + V[g[4, j]] * i) / 8
            V.append(p); g[i, j] = len(V) - 1; lock.add(g[i, j])
    for i in range(4):
        for j in range(4):
            F.append((g[i, j], g[i + 1, j], g[i + 1, j + 1], g[i, j + 1])); R.append(HEAD)
    return np.array(V), F, R, lock


def tidy(V, F, seams, lock):
    """Drop points no face uses."""
    used = np.unique(np.array(F))
    to = np.full(len(V), -1); to[used] = np.arange(len(used))
    return (V[used], [tuple(int(to[i]) for i in f) for f in F],
            {frozenset(int(to[i]) for i in s) for s in seams}, {int(to[i]) for i in lock if to[i] >= 0})


def relax(V, F, lock, rounds=14):
    """Slide points along the surface until spacing is even, then stick them to the sculpt."""
    n = len(V)
    E = np.array(list({tuple(sorted((f[i], f[i - 1]))) for f in F for i in range(4)}))
    deg = np.bincount(E.ravel(), minlength=n)[:, None]
    move = np.full((n, 1), .5); move[list(lock)] = 0
    f = lambda p: S.body(p)
    V = S.snap(f, V.astype(np.float32), 8)
    for _ in range(rounds):
        s = np.zeros_like(V)
        np.add.at(s, E[:, 0], V[E[:, 1]]); np.add.at(s, E[:, 1], V[E[:, 0]])
        V = S.snap(f, V + move * (s / deg - V), 3)
    return V


def mark(ob, seams):
    ev = np.empty(len(ob.data.edges) * 2, np.int32); ob.data.edges.foreach_get("vertices", ev)
    flags = [frozenset(e) in seams for e in ev.reshape(-1, 2).tolist()]
    ob.data.edges.foreach_set("use_seam", flags)
    assert sum(flags) == len(seams), (ob.name, sum(flags), len(seams))


def outward(ob):
    bm = bmesh.new(); bm.from_mesh(ob.data)
    bmesh.ops.recalc_face_normals(bm, faces=bm.faces)
    bm.to_mesh(ob.data); bm.free(); ob.data.update()


def run():
    load("2_sculpt")
    V, F, R, seams, lock = split(*mirror(*cage()))
    V = S.snap(lambda p: S.body(p), V, 8)
    V, F, R, lock = nose_loops(V, F, R, lock)
    V, F, seams, lock = tidy(V, F, seams, lock)
    V = relax(V, F, lock)
    V[:, 2] = np.maximum(V[:, 2], 0)
    body = make_mesh("LP_Body", V, F, "COL_LowPoly")
    shade_smooth(body)
    at = body.data.attributes.new("region", "INT", "FACE")
    at.data.foreach_set("value", np.array(R, np.int32))
    outward(body); mark(body, seams)

    for part in PARTS:
        P, Q, extra, U, W = grid(part, part["low"], False)
        ob = make_mesh("LP_" + part["part"], P, [tuple(q) for q in Q.tolist()] + extra, "COL_LowPoly")
        shade_smooth(ob); outward(ob)
        nu, nv = part["low"][0], len(part["low"][1]) if not isinstance(part["low"][1], int) else part["low"][1]
        s = set()
        for r in part["rings"]:
            s |= {frozenset((r * nu + k, r * nu + (k + 1) % nu)) for k in range(nu)}
        for c in part["lines"]:
            s |= {frozenset((r * nu + c, r * nu + nu + c)) for r in range(nv - 1)}
            if part["torus"]:
                s.add(frozenset(((nv - 1) * nu + c, c)))
        mark(ob, s)
    report()
    save("3_retopo")


def report():
    total = 0
    for ob in collection("COL_LowPoly").objects:
        bm = bmesh.new(); bm.from_mesh(ob.data)
        kinds = Counter(len(f.verts) for f in bm.faces)
        bad = sum(1 for e in bm.edges if len(e.link_faces) > 2)
        opened = sum(1 for e in bm.edges if len(e.link_faces) == 1)
        total += tris(ob)
        if ob.name == "LP_Body":
            print(f"[3] body: {len(bm.verts)} verts, faces {dict(kinds)}, open edges {opened}, bad edges {bad}, volume {bm.calc_volume():.4f}")
            assert opened == bad == 0
        bm.free()
    print(f"[3] game mesh: {total:,} triangles")
    for ob in [*collection("COL_LowPoly").objects, *collection("COL_HighPoly").objects]:
        assert facing(ob) > 0, f"{ob.name} is inside out"


if __name__ == "__main__":
    run()
