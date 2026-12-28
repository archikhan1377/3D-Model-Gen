"""Stage 4, hair. Three layers:
1. a dark cap that gives the hair its volume, so no skin shines through
2. fill-in locks that follow a flow field: everything grows away from the whorl at the back of the crown
3. hero locks, placed by hand so the spikes sit where they are in the pictures"""
import cv2
import numpy as np
from scipy.spatial import cKDTree
from common import *
from stage2_sculpt import Clay
from stage3_paint import HAIRLINE_F, HAIRLINE_S, TEXTURES, Canvas, Skin, hexs, write
from mathutils.bvhtree import BVHTree

rng = np.random.default_rng(12)
WHORL = np.array([.036, .088, .216])


def at(f=None, s=None, x=None):
    """A 3D point from its place in the front picture and in the side picture (or x in millimetres and the side picture)."""
    y, zs = side(*s)
    if f is None:
        return np.array([x * 1e-3, y, zs])
    xx, zf = front(*f)
    return np.array([xx, y, (zs + zf) / 2])


#          width and thickness in mm, then the path from root to tip
HERO = [
    # swept to his right: these make the left edge in the front picture ...
    (18, 5.5, [at((640, 152), (760, 200)), at((560, 162), (700, 208)), at((468, 194), (650, 235)), at((388, 213), (630, 255))]),
    (17, 5.0, [at((520, 185), (760, 235)), at((440, 226), (715, 270)), at((385, 285), (690, 335)), at((347, 350), (680, 410))]),
    (15, 4.6, [at((455, 215), (800, 290)), at((400, 270), (775, 340)), at((375, 330), (755, 410)), at((372, 398), (740, 480))]),
    # ... and these make the front edge in the side picture
    (18, 5.5, [at((665, 160), (690, 200)), at((628, 165), (590, 208)), at((590, 185), (495, 243)), at((560, 203), (413, 257))]),
    (17, 5.0, [at((620, 172), (650, 232)), at((575, 205), (545, 268)), at((528, 262), (448, 325)), at((497, 332), (388, 410))]),
    (12, 4.0, [at((655, 200), (610, 262)), at((590, 236), (515, 305)), at((540, 285), (455, 368)), at((510, 340), (433, 452))]),
    (9, 3.4, [at((754, 216), (800, 285)), at((760, 252), (715, 335)), at((733, 288), (655, 375)), at((684, 311), (592, 407))]),
    (13, 5.0, [at((752, 235), (1035, 330)), at((752, 192), (1050, 268)), at((735, 160), (1035, 225)), at((710, 130), (1000, 191))]),
    (10, 4.0, [at((752, 226), (1025, 328)), at((785, 210), (1075, 312)), at((815, 211), (1115, 322)), at((841, 231), (1156, 358))]),
    (17, 5.0, [at((725, 172), (880, 215)), at((655, 143), (770, 196)), at((590, 134), (680, 192)), at((545, 127), (617, 158))]),
    (15, 4.6, [at((735, 205), (1015, 275)), at((712, 180), (940, 218)), at((685, 155), (858, 171))]),
    (15, 4.6, [at((770, 232), (905, 330)), at((822, 276), (885, 385)), at((852, 314), (870, 432)), at((876, 350), (852, 470))]),
    (14, 4.6, [at((800, 262), (820, 350)), at((842, 320), (800, 430)), at((858, 380), (790, 520)), at((846, 452), (790, 600))]),
    (13, 4.4, [at((420, 262), (820, 350)), at((382, 325), (800, 430)), at((371, 385), (790, 520)), at((386, 452), (790, 600))]),
    (16, 4.8, [at(None, (1070, 365), 18), at(None, (1130, 440), 20), at(None, (1158, 497), 18), at(None, (1188, 548), 14)]),
    (14, 4.6, [at(None, (1080, 370), -22), at(None, (1138, 455), -26), at(None, (1160, 530), -24), at(None, (1172, 590), -20)]),
    (14, 4.4, [at(None, (1128, 480), 30), at(None, (1147, 565), 32), at(None, (1150, 625), 28), at(None, (1138, 676), 24)]),
    (15, 4.4, [at(None, (1135, 500), 2), at(None, (1150, 590), 4), at(None, (1140, 660), 4), at(None, (1112, 728), 2)]),
    # fringe
    (17, 4.4, [at((640, 185), (640, 262)), at((560, 225), (550, 305)), at((490, 275), (505, 365)), at((436, 330), (520, 440))]),
    (17, 4.6, [at((600, 172), (640, 238)), at((505, 212), (540, 285)), at((430, 275), (490, 370)), at((388, 350), (560, 455))]),
    (14, 4.2, [at((700, 200), (690, 290)), at((655, 228), (570, 325)), at((605, 250), (500, 372)), at((575, 268), (478, 402))]),
    (13, 4.0, [at((735, 205), (730, 290)), at((712, 236), (630, 320)), at((675, 250), (545, 345)), at((632, 262), (490, 384))]),
    (12, 4.0, [at((765, 225), (800, 300)), at((772, 262), (735, 340)), at((772, 295), (705, 385)), at((779, 330), (690, 440))]),
    (12, 4.0, [at((470, 215), (720, 265)), at((432, 255), (690, 330)), at((424, 300), (660, 390)), at((432, 345), (660, 440))]),
    # body of the quiff, so the front is a solid mass in the side picture
    (22, 6.5, [at((690, 158), (720, 196)), at((650, 163), (610, 205)), at((615, 185), (520, 243)), at((580, 222), (436, 300))]),
    (21, 6.5, [at((660, 170), (700, 215)), at((618, 188), (600, 235)), at((575, 226), (505, 285)), at((540, 280), (418, 372))]),
    (18, 5.5, [at((690, 185), (690, 235)), at((650, 205), (590, 262)), at((612, 240), (500, 318)), at((585, 290), (446, 402))]),
    (19, 5.5, [at((715, 160), (770, 192)), at((670, 152), (690, 190)), at((620, 158), (605, 205)), at((560, 172), (512, 243))]),
    # his left temple
    (13, 3.6, [at((752, 228), (840, 300)), at((768, 250), (760, 335)), at((778, 285), (722, 385)), at((786, 335), (700, 452))]),
    (13, 3.6, [at((745, 222), (800, 295)), at((752, 240), (740, 315)), at((752, 258), (690, 340)), at((748, 280), (640, 366))]),
    (12, 3.4, [at((770, 262), (840, 370)), at((785, 310), (765, 420)), at((795, 355), (722, 470)), at((797, 392), (700, 512))]),
    (13, 3.6, [at((458, 262), (820, 370)), at((444, 310), (765, 420)), at((436, 355), (722, 470)), at((432, 392), (700, 512))]),
    (14, 3.8, [at((505, 228), (690, 285)), at((466, 256), (625, 330)), at((444, 296), (585, 385)), at((432, 345), (560, 446))]),
    (13, 3.8, [at((480, 235), (740, 290)), at((444, 262), (680, 335)), at((428, 305), (650, 395)), at((424, 358), (668, 462))]),
    # sideburns
    (7.5, 2.6, [at((838, 380), (764, 545)), at((834, 430), (768, 592)), at((824, 475), (771, 640)), at((813, 512), (770, 694))]),
    (7.5, 2.6, [at((389, 380), (764, 545)), at((393, 430), (768, 592)), at((403, 475), (771, 640)), at((414, 512), (770, 694))]),
    (7, 2.4, [at((840, 390), (790, 545)), at((836, 430), (792, 590)), at((826, 470), (794, 630)), at((815, 505), (788, 678))]),
    (7, 2.4, [at((387, 390), (790, 545)), at((391, 430), (792, 590)), at((401, 470), (794, 630)), at((412, 505), (788, 678))]),
    # middle of the fringe
    (12, 3.4, [at((722, 212), (770, 285)), at((738, 240), (680, 330)), at((736, 262), (612, 360)), at((722, 284), (560, 384))]),
    (12, 3.4, [at((700, 208), (720, 280)), at((708, 236), (620, 325)), at((694, 256), (545, 352)), at((668, 278), (497, 392))]),
]
for x, top, tip in ((62, (962, 715), (940, 842)), (53, (985, 735), (945, 868)), (44, (1010, 760), (962, 886)), (32, (1050, 770), (985, 908)), (18, (1075, 775), (1003, 926)), (2, (1082, 775), (1013, 934)),
                    (-12, (1080, 775), (1008, 928)), (-26, (1066, 772), (995, 916)), (-39, (1030, 765), (972, 896)), (-52, (985, 735), (945, 866)), (-62, (962, 715), (940, 842))):
    a, b = np.array(top), np.array(tip)
    HERO.append((13, 3.4, [at(None, a, x), at(None, a + (b - a) * .4 + [10, 0], x), at(None, a + (b - a) * .75 + [5, 0], x * .98), at(None, b, x * .94)]))


# ------------------------------------------------------------ layer 1: the cap
def scalp_mask(c, ear):
    seen = np.ones(len(c.v), bool)
    s = Skin(c.v, c.n, np.stack([ear * 0, ear], -1), seen)
    sx = s.px["side"][0]
    p = s.p
    m = np.maximum(Canvas("front").fill(HAIRLINE_F, 1).on(s) * smooth(640, 560, sx), Canvas("side").fill(HAIRLINE_S, 1).on(s) * smooth(560, 640, sx))
    m = np.maximum(m, p[:, 2] > front(0, 228)[1])
    m = np.maximum(m, (p[:, 1] > .062) & (p[:, 2] > side(0 * p[:, 0], 912 - 16000 * p[:, 0] ** 2)[1]))
    m = np.maximum(m, (p[:, 1] > .02) & (p[:, 2] > side(0, 640)[1]) | (p[:, 1] > .055) & (p[:, 2] > side(0, 700)[1]))
    return m * (1 - ear)


def thickness(p, d):
    """Millimetres of hair over the scalp. d = distance to the hairline in mm."""
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    t = 7 + 6.8 * smooth(.185, .222, z) - 2.5 * smooth(.07, .1, y) * smooth(.205, .17, z) + 2.5 * smooth(.05, .07, x) * smooth(.12, .15, z)
    t = t - 5 * smooth(.10, .03, z) * (y > .03)
    t = t + 2.5 * smooth(.0, -.05, p[:, 0]) * smooth(.17, .2, z) * smooth(.03, -.02, y)          # more volume where the fringe is swept
    return t * smooth(0, 16, d)


def cap(skin):
    c = Clay(skin)
    k = skin.vertex_groups["ear"].index
    ear = np.array([sum(g.weight for g in q.groups if g.group == k) for q in skin.data.vertices])
    m = scalp_mask(c, ear)
    faces = [list(f.vertices) for f in skin.data.polygons if m[list(f.vertices)].min() > .5]
    used = np.unique(np.concatenate(faces))
    count = {}
    for f in faces:
        for a, b in zip(f, f[1:] + f[:1]):
            count[min(a, b), max(a, b)] = count.get((min(a, b), max(a, b)), 0) + 1
    rim = np.unique([i for e, q in count.items() if q == 1 for i in e])
    d = cKDTree(c.v[rim]).query(c.v)[0] * 1e3
    n = c.smooth(c.n, 25)
    n /= np.linalg.norm(n, axis=1, keepdims=True)
    lift = thickness(c.v, d) * 1e-3 - .0004
    v = c.v + n * lift[:, None]
    new = np.full(len(v), -1); new[used] = np.arange(len(used))
    return v[used], [[new[i] for i in f] for f in faces], d[used]


# ------------------------------------------------------------ layers 2 and 3: locks
SECTION = np.array([(-1, -.10), (-.78, .34), (-.36, .78), (.06, 1.0), (.42, .72), (.80, .30), (1, -.10), (.45, -.40), (-.45, -.40)])      # a lens with a ridge


def lock(path, up, width, thick, column, segs=16, grow=.32, blunt=1.9):
    """Sweep a lens shape along a path. It starts narrow, swells and ends in a sharp tip. Higher blunt = chunkier spike."""
    p = spline(path, segs + 1)
    t = np.linspace(0, 1, segs + 1)
    tan = np.gradient(p, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    u = np.array([up(q) for q in p]) if callable(up) else np.asarray(up)
    u = u - tan * (u * tan).sum(1, keepdims=True)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-9)
    s = np.cross(tan, u)
    w = np.where(t < grow, .5 + .5 * np.sin(np.clip(t / grow, 0, 1) * np.pi / 2), np.clip(1 - ((t - grow) / (1 - grow)) ** blunt, 0, 1))
    w[-1] = .004
    k = len(SECTION)
    V = (p[:, None] + s[:, None] * (SECTION[None, :, :1] * (w * width * .5e-3)[:, None, None])
         + u[:, None] * (SECTION[None, :, 1:] * (w ** .8 * thick * .5e-3)[:, None, None]))
    F, UV = [], []
    U = np.concatenate([(SECTION[:7, 0] + 1) / 2, [1 - .2, .2]])
    for i in range(segs):
        for j in range(k):
            a, b = i * k + j, i * k + (j + 1) % k
            F.append([a, b, b + k, a + k])
            ua, ub = U[j], U[(j + 1) % k]
            UV += [((column + .06 + .88 * q) / 8, r) for q, r in ((ua, t[i]), (ub, t[i]), (ub, t[i + 1]), (ua, t[i + 1]))]
    F.append(list(range(k))[::-1])
    UV += [((column + .5) / 8, .01)] * k
    return V.reshape(-1, 3), F, UV


def join(name, parts, coll="COL_Head"):
    V, F, UV, n = [], [], [], 0
    for v, f, uv in parts:
        V.append(v); F += [[i + n for i in q] for q in f]; UV += uv; n += len(v)
    return mesh(name, np.vstack(V), F, coll, uvs=UV)


def fill_locks(V, F, d, skin):
    """Scatter roots evenly over the cap and walk each lock along the flow."""
    V = np.asarray(V)
    # past the hairline a lock lies on the skin
    c = Clay(skin)
    k = skin.vertex_groups["ear"].index
    ear = cKDTree(np.array([q.co[:] for q in skin.data.vertices if any(g.group == k and g.weight > .5 for g in q.groups)]))
    far = (cKDTree(V).query(c.v)[0] > .0035) & (ear.query(c.v)[0] > .002)
    rest = [t for t in c.tri.tolist() if far[t].all() and c.v[t][:, 1].max() < .06]
    bvh = BVHTree.FromPolygons(V.tolist() + c.v.tolist(), F + [[i + len(V) for i in t] for t in rest])

    def near(q, tell=False):
        hit, n, k, _ = bvh.find_nearest(q)
        return (np.array(hit), np.array(n), k >= len(F)) if tell else (np.array(hit), np.array(n))

    def flow(q, n):
        r = q - WHORL
        r = r - n * (r @ n)
        dist = np.linalg.norm(q - WHORL)
        r /= max(np.linalg.norm(r), 1e-9)
        curl = np.cross(n, r) * .55 * np.exp(-(dist / .05) ** 2)
        x, y, z = q
        top = smooth(.185, .215, z)
        sweep = np.array([-.75, -.65, 0]) * top * smooth(.06, .0, y)                    # the top is combed forward and to his right
        low = smooth(.195, .15, z)
        down = np.array([0, .30 * smooth(-.01, .03, y) * smooth(.09, .05, y) + .05, -1.0]) * low * 1.5
        w = r * (1 - .6 * low) + curl + sweep + down
        w = w - n * (w @ n)
        return w / max(np.linalg.norm(w), 1e-9)
    order = rng.permutation(len(V))
    roots, i_of = [], {}
    for i in order:                                                                      # keep a minimum distance between roots
        q = V[i]
        gap = .0150 if q[2] > .10 else .0130
        if np.linalg.norm(q - WHORL) < .035:
            gap = .0095
        if d[i] < 5 or any(np.linalg.norm(q - r) < gap for r in roots):
            continue
        roots.append(q); i_of[tuple(q)] = i
    roots = sorted(roots, key=lambda q: -np.linalg.norm(q - WHORL))
    parts = []
    for q in roots:
        dist = np.linalg.norm(q - WHORL)
        length = rng.uniform(.052, .076) * (1 if q[2] > .12 else .8)
        edge = d[i_of[tuple(q)]] < 16 and (q[1] < .03 or q[2] < .08)
        if edge and ear.query(q)[0] < .020 and q[1] < .05:
            continue
        if edge:
            length = rng.uniform(.018, .028)
        steps, pts, ups = 10, [], []
        lift = rng.uniform(.4, 2.6) * (1 if q[2] > .10 else .6) * (.4 if edge else 1)
        g, over = q.copy(), 0
        for k in range(steps):
            s = k / (steps - 1)
            g, n, bare = near(g, True)
            over += bare * length / steps
            if over > .007:                                                              # don't grow far past the hairline
                break
            h = -2.2 + 3.0 * np.sin(min(s * 1.5, 1) * np.pi / 2) + lift * max(0, s - .6) ** 1.5 * 2.6
            pts.append(g + n * h * 1e-3); ups.append(n)
            g = g + flow(g, n) * length / (steps - 1)
            back, n2 = near(g)
            if np.linalg.norm(back - g) > .006 and k > 3:
                break
        if len(pts) < 4:
            continue
        tree = cKDTree(np.array(pts))
        U = np.array(ups)
        parts.append(lock(pts, lambda a: U[tree.query(a)[1]], rng.uniform(17, 27) * (.55 if edge else 1 if q[2] > .1 else .74), rng.uniform(2.8, 4.0) * (.7 if edge else 1), rng.integers(0, 6), 14, .34, 2.4))
    print(f"[4] {len(parts)} fill-in locks, {len(HERO)} hero locks")
    return parts, near


# ------------------------------------------------------------ brows: small overlapping blades
BROW_LOW = [(651, 430), (672, 420), (700, 414), (738, 413), (760, 419), (784, 436)]
BROW_TOP = [(655, 409), (674, 400), (706, 397), (741, 392), (762, 406), (785, 435)]


def brows(skin):
    c = Clay(skin)
    parts = []
    low, top = spline(BROW_LOW, 60), spline(BROW_TOP, 60)
    for t, s in sorted((rng.uniform(0, .82) ** 1.1, rng.uniform(.06, .9)) for _ in range(84)):
        k = t * 59
        spot = lambda q, r: (lambda i: low[i] * (1 - r) + top[i] * r)(int(np.clip(q, 0, 59)))
        reach = rng.uniform(11, 15)                                                      # how far along the brow one blade goes
        fan = np.interp(t, [0, .3, .7, 1], [.55, .3, -.05, -.2])                          # inner hairs stand up, outer ones lie flat
        pts, n = [], []
        for u in (0, .33, .66, 1):
            q = spot(k + reach * u, np.clip(s + fan * u, -.05, 1.12))
            hit = c.shoot("front", [tuple(q)])
            if not len(hit):
                break
            j = np.linalg.norm(c.v - hit[0], axis=1).argmin()
            n.append(c.n[j]); pts.append(hit[0] + c.n[j] * (.05 + .55 * np.sin(u * 2.6)) * 1e-3)
        if len(pts) < 4:
            continue
        pts, n = np.array(pts), np.array(n)
        w, col = rng.uniform(1.7, 2.7) * np.interp(t, [0, .15, .7, 1], [.7, 1, .9, .6]), rng.integers(6, 8)
        for sgn in (1, -1):
            P, N = pts * [sgn, 1, 1], n * [sgn, 1, 1]
            tr = cKDTree(P)
            parts.append(lock(P, lambda a, N=N, tr=tr: N[tr.query(a)[1]], w, .75, col, 6, .4))
    for a, b in (((650, 428), (658, 403)), ((645, 426), (650, 406)), ((655, 424), (667, 399)), ((735, 400), (756, 389)), ((722, 400), (742, 388))):
        hit = [c.shoot("front", [tuple(np.array(a) + (np.array(b) - a) * u)])[0] for u in (0, .33, .66, 1)]
        n = [c.n[np.linalg.norm(c.v - h, axis=1).argmin()] for h in hit]
        pts, n = np.array(hit) + np.array(n) * 6e-4, np.array(n)
        for sgn in (1, -1):
            parts.append(lock(pts * [sgn, 1, 1], (n * [sgn, 1, 1])[1], 1.3, .6, 6, 6, .3))
    return join("SM_Head_Brows", parts)


# ------------------------------------------------------------ painted hair texture: 8 columns, root at the bottom, tip at the top
def hair_texture():
    W, H = 2048, 1024
    v, u = (np.mgrid[0:H, 0:W] + .5) / [[[H]], [[W]]]
    col = np.floor(u * 8).astype(int)
    q = u * 8 - col                                                                     # 0..1 across one lock
    streak = np.zeros_like(u)
    for f, a, sd in ((9, .5, 1), (23, .3, 2), (51, .2, 3)):
        ph = np.random.default_rng(sd).uniform(0, 6.28, 8)[col]
        streak += a * np.sin(q * f * 2 + ph + 1.6 * np.sin(v * 3 + ph) + (q - .5) * v * 6)
    base = hexs("#1C1615")[None, None] + (hexs("#352A28") - hexs("#1C1615")) * smooth(-.4, .9, streak)[..., None]
    base = base + (hexs("#0E0A0B") - base) * (smooth(.25, 0, v) * .7)[..., None]
    seed = np.array([.30, .42, .36, .50, .27, .45, .4, .4])[col]
    jag = .16 * np.abs(((q * 3.1 + seed * 9) % 1) * 2 - 1) + .05 * np.sin(q * 40 + seed * 50)
    shine = smooth(0, .03, v - seed - jag * .8) * smooth(0, .05, seed + .24 + jag * 1.2 - v) * smooth(.08, .22, q) * smooth(.95, .75, q)
    on = np.array([1, .75, .0, 1, .55, .3, 0, 0])[col]
    cool = np.where((col % 2 == 0)[..., None], hexs("#565260")[None, None], hexs("#5E5250")[None, None])
    base = base + (cool - base) * (shine * on * (.62 + .25 * streak))[..., None]
    base = base * (1 - .55 * smooth(.9, 1, np.abs(q * 2 - 1)))[..., None]
    brow = hexs("#241812")[None, None] + (hexs("#4A3226") - hexs("#241812")) * smooth(-.2, .8, streak)[..., None]
    out = np.where((col >= 6)[..., None], brow, base)
    write("T_Hair_BC", out)
    h = streak * .5
    gx = np.gradient(h, axis=1) * 5
    N = np.stack([-gx, gx * 0, np.ones_like(gx)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    write("T_Hair_N", N * .5 + .5)


def hair_material():
    m = material("MAT_Hair", (.02, .015, .014), .5)
    nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    b.inputs["Specular IOR Level"].default_value = .38
    for k, loc in (("BC", 300), ("N", -200)):
        t = nt.nodes.new("ShaderNodeTexImage"); t.location = (-700, loc)
        t.image = bpy.data.images.load(os.path.join(TEXTURES, f"T_Hair_{k}.jpg"), check_existing=True)
        t.image.colorspace_settings.name = "sRGB" if k == "BC" else "Non-Color"
        if k == "BC":
            nt.links.new(t.outputs[0], b.inputs["Base Color"])
        else:
            nm = nt.nodes.new("ShaderNodeNormalMap"); nm.location = (-350, loc)
            nt.links.new(t.outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    return m


def run():
    load("3_paint")
    skin = bpy.data.objects["SM_Head_Skin"]
    V, F, d = cap(skin)
    parts, near = fill_locks(V, F, d, skin)
    middle = np.array([0, .012, .135])
    for w, th, path in HERO:
        path = [np.array(q) for q in path]
        for i, q in enumerate(path[:3]):                                 # never start or run under the surface
            g, n = near(q)
            if np.linalg.norm(q - g) < .02 and (i == 0 or (q - g) @ n < .0012):
                path[i] = g + n * (.0012 if i else -.0028)                # roots start out of sight, under the surface
        out = lambda a: (lambda n: n / np.linalg.norm(n))(near(a)[1] + .3 * (a - middle) / np.linalg.norm(a - middle))
        parts.append(lock(path, out, w * 1.55, th * 1.15, rng.integers(0, 5), 22, .25, 1.6))
    hair_texture()
    m = hair_material()
    c = mesh("SM_Head_HairCap", V, F, uvs=[(5.5 / 8, .1)] * sum(len(f) for f in F))
    locks = join("SM_Head_HairLocks", parts)
    b = brows(skin)
    for o in (c, locks, b):
        o.data.materials.append(m)
    # skin that lies deep under the hair is never seen
    import bmesh
    deep = np.zeros(len(skin.data.vertices), bool)
    co = coords(skin)
    q, i = cKDTree(V).query(co)
    deep = (q < .02) & (d[i] > 7) & (co[:, 2] > .03)
    bm = bmesh.new(); bm.from_mesh(skin.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if all(deep[v.index] for v in f.verts)], context="FACES")
    bm.to_mesh(skin.data); bm.free()
    print(f"[4] hair: {tris(c) + tris(locks):,} triangles, brows: {tris(b):,}")
    save("4_hair")


if __name__ == "__main__":
    run()
