"""Stage 1, likeness: bend the base head until it lines up with both pictures.

Every landmark was measured in the pictures (in pixels). The front picture says where a point is
left-right and up-down, the side picture says front-back and up-down. Everything between the landmarks
moves along smoothly, like a rubber sheet held by pins."""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as sla
from scipy.spatial import cKDTree
from common import *
from base_mesh import BODY, base, human

RACE = {"asian": .35, "caucasian": .5, "african": .15}
TARGETS = {                                     # a head start from ready-made shapes
    "head/head-rectangular": .35, "head/head-fat-decr": .5, "nose/nose-hump-incr": .3, "nose/nose-point-down": .25,
    "cheek/l-cheek-bones-incr": .35, "cheek/r-cheek-bones-incr": .35, "cheek/l-cheek-volume-decr": .5, "cheek/r-cheek-volume-decr": .5,
    "chin/chin-bones-incr": .4, "mouth/mouth-angles-up": .4, "neck/neck-double-decr": .5}

# ---- side picture: outline of the face down the middle, forehead to neck (pixels)
PROFILE = [(1120, 640, 0), (1115, 560, 0), (1110, 480, 0), (1085, 405, 0), (1030, 335, 0), (960, 283, 0), (880, 254, 0), (800, 245, 0),
           (720, 248, 0), (640, 268, 0), (570, 306, 0), (520, 352, 0), (488, 398, 0), (463, 450, 0), (447, 498, 0), (435, 530, 0)]
MIDLINE = {                                     # base mesh point: pixel in the side picture
    234: (432, 542), 220: (435, 563), 169: (440, 583), 136: (446, 603), 132: (448, 615), 133: (448, 628), 134: (443, 645), 135: (434, 662),
    131: (424, 678), 5063: (407, 706), 164: (393, 729), 201: (380, 748), 291: (370, 764), 5134: (364, 778), 294: (364, 789), 5054: (368, 798),
    297: (375, 806), 302: (386, 813), 307: (398, 818), 312: (409, 821), 317: (419, 824), 343: (426, 830), 5072: (427, 838), 5342: (425, 850),
    362: (420, 861), 455: (418, 866), 466: (420, 874), 467: (424, 881), 509: (429, 888), 468: (435, 893), 474: (440, 897), 520: (447, 900),
    523: (447, 900), 493: (443, 902), 494: (439, 905), 513: (436, 911), 495: (434, 919), 496: (434, 927), 492: (438, 935), 5337: (445, 943),
    491: (451, 951), 724: (457, 964), 733: (457, 985), 5162: (452, 1005), 5211: (452, 1028), 5171: (459, 1044), 5225: (469, 1055),
    5296: (482, 1062), 732: (498, 1066), 747: (518, 1068), 780: (545, 1066), 991: (570, 1062), 783: (598, 1058), 787: (626, 1066),
    791: (638, 1092), 797: (644, 1118), 803: (654, 1146), 809: (666, 1176), 815: (677, 1205), 1522: (686, 1235),
    853: (1062, 745), 854: (1030, 808), 855: (1008, 870), 856: (1002, 925), 857: (1006, 985), 858: (1018, 1048), 1496: (1030, 1095)}
# ---- both pictures: (front pixel, side pixel, how firmly)
LANDMARKS = {
    11673: ((672, 597), (470, 783), 1), 7052: ((661, 577), (466, 757), 1), 7119: ((652, 616), (470, 806), 1), 7057: ((668, 606), (482, 797), 1),
    7086: ((645, 607), (433, 803), 1), 7110: ((628, 605), (415, 800), 1), 7114: ((636, 612), (425, 806), 1), 7073: ((622, 620), (412, 815), 1),
    7078: ((619, 622), (417, 820), .5),
    6977: ((637, 560), (425, 735), .5),
    # ear
    12012: ((845, 479), (915, 605), 1), 12021: ((857, 489), (948, 628), 1), 12022: ((863, 505), (965, 660), 1), 12040: ((864, 530), (970, 692), 1),
    12051: ((857, 574), (953, 750), 1), 12030: ((840, 612), (917, 803), 1), 12031: ((831, 625), (898, 821), .8), 12050: ((820, 638), (878, 836), .8),
    12027: ((808, 646), (858, 843), 1), 12329: ((798, 642), (840, 841), .8), 12014: ((834, 483), (880, 615), 1), 12025: ((820, 500), (850, 638), .7),
    12023: ((806, 530), (828, 675), .7), 12032: ((800, 556), (820, 712), .7), 12077: ((803, 560), (856, 722), 1), 12013: ((790, 626), (834, 832), .7)}
# ---- lip lines: rows of points from the middle to the corner, and the line they should follow in the front picture
UPPER_EDGE = [(613.5, 671), (625, 667), (637, 664.5), (655, 666), (680, 667), (700, 665), (708, 666)]
MOUTH_LINE = [(613.5, 684), (630, 681.5), (650, 680), (672, 679), (690, 674), (708, 666)]
LOWER_EDGE = [(613.5, 707), (635, 706), (655, 701), (675, 692), (692, 680), (708, 667)]
LIPS = [([455, 7214, 7210, 7215, 7169, 11956, 11943, 7135, 7123, 7128], UPPER_EDGE, 0),
        ([466, 7222, 7219, 7216, 7211, 11953, 7170, 7171, 7168, 7167], UPPER_EDGE, 3.5),
        ([474, 7229, 7228, 7227, 7226, 11964, 7209, 7177, 7176, 7190, 10401], MOUTH_LINE, 1.0),
        ([494, 7243, 7237, 7231, 7198, 7203, 10374], MOUTH_LINE, -.6),
        ([496, 7245, 7239, 7233, 7200, 7201, 10371], LOWER_EDGE, -7), ([492, 7241, 7235, 7166, 7165, 7164, 10370], LOWER_EDGE, 0)]
CORNER = [7249, 7188, 7189, 7191, 10403, 7250, 10402]
# ---- jaw: the edge you would feel with a finger, in the side picture
JAW = {7618: (590, 1048), 7593: (642, 1029), 10364: (700, 1002), 7462: (737, 981), 7461: (770, 955), 7460: (794, 926), 7692: (812, 892), 7691: (822, 862)}
# ---- temples: where the hair starts in the side picture, and how far out that is in the front picture (mm)
TEMPLE = [((702, 352), 54), ((704, 400), 60), ((694, 470), 64.5), ((690, 505), 65.5), ((722, 535), 67), ((752, 568), 69), ((650, 420), 56), ((650, 480), 61)]
# ---- outlines in the front picture, right half
FACE = [(805, 440), (805, 500), (803, 560), (795, 600), (787, 640), (773, 680), (765, 700), (755, 718), (734, 740), (712, 760), (690, 780),
        (669, 800), (655, 810), (645, 815), (613, 816)]
SKULL = [(805, 440), (811, 415), (818, 385), (820, 345), (812, 305), (795, 262), (768, 225), (730, 198), (680, 181), (613, 174)]
NECK = [(755, 700), (754, 760), (752, 810), (753, 860), (760, 900)]

EYE_BASE_GROUP, EYE_R = "helper-l-eye", .0132
EYE = np.array([*front(703, 0)[:1], side(556, 0)[0], front(0, 470)[1]])     # middle of the left eyeball


def laplacian(v, tri):
    """How much each point disagrees with its neighbours (cotangent weights)."""
    n = len(v)
    I, J, W = [], [], []
    for a, b, c in ((0, 1, 2), (1, 2, 0), (2, 0, 1)):
        u, w = v[tri[:, a]] - v[tri[:, c]], v[tri[:, b]] - v[tri[:, c]]
        cot = np.clip((u * w).sum(1) / np.maximum(np.linalg.norm(np.cross(u, w), axis=1), 1e-12), .05, 8) / 2
        I += [tri[:, a], tri[:, b]]; J += [tri[:, b], tri[:, a]]; W += [cot, cot]
    W = sp.coo_matrix((np.concatenate(W), (np.concatenate(I), np.concatenate(J))), (n, n)).tocsr()
    area = np.linalg.norm(np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]]), axis=1) / 6
    m = np.bincount(tri.ravel(), np.repeat(area, 3), n)
    return sp.diags(np.asarray(W.sum(1)).ravel()) - W, np.maximum(m, 1e-9)


def nearest_on(line, p):
    """Closest point on a polyline for each p."""
    line = np.asarray(line)
    a, b = line[:-1], line[1:]
    t = np.clip(((p[:, None] - a) * (b - a)).sum(-1) / ((b - a) ** 2).sum(-1), 0, 1)
    q = a + t[..., None] * (b - a)
    k = np.linalg.norm(q - p[:, None], axis=-1).argmin(1)
    return q[np.arange(len(p)), k]


def vertex_normals(v, tri):
    n = np.zeros_like(v)
    c = np.cross(v[tri[:, 1]] - v[tri[:, 0]], v[tri[:, 2]] - v[tri[:, 0]])
    for k in range(3):
        np.add.at(n, tri[:, k], c)
    return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)


def fit(rounds=9, log=True):
    V, faces, _, _, groups = base()
    raw = human(RACE, TARGETS)
    # same size and place as the pictures: line up the brow and the chin
    k = (side(432, 542)[1] - side(518, 1068)[1]) / (raw[234, 2] - raw[747, 2])
    raw = raw * k
    raw += np.array([0, side(432, 542)[0] - raw[234, 1], side(518, 1068)[1] - raw[747, 2]])
    v0 = raw[:BODY].copy()
    body = [f for f in faces if max(f) < BODY]
    tri = np.array([t for f in body for t in ([f[0], f[1], f[2]], [f[0], f[2], f[3]])[:len(f) - 2]])
    mirror = cKDTree(v0).query(v0 * [-1, 1, 1])[1]
    middle = np.abs(v0[:, 0]) < 1e-5
    L, m = laplacian(v0, tri)
    smoothness = (L @ sp.diags(1 / m) @ L).tocsr()
    unit = np.median(smoothness.diagonal())

    pins = []                                                       # (axis, point, position, weight)

    def pin(i, x=None, y=None, z=None, w=1.):
        for ax, t in ((0, x), (1, y), (2, z)):
            if t is None:
                continue
            pins.append((ax, i, t, w))
            if not middle[i]:
                pins.append((ax, mirror[i], -t if ax == 0 else t, w))

    for i, (sx, sy) in MIDLINE.items():
        y, z = side(sx, sy)
        pin(i, y=y, z=z, w=3)
    for i, (f, s, w) in LANDMARKS.items():
        (x, zf), (y, zs) = front(*f), side(*s)
        pin(i, x, y, zf * .6 + zs * .4, w)
    mid_y, corner_y = side(443, 0)[0], side(545, 0)[0]
    corner_x = front(706, 0)[0]
    b_corner = v0[CORNER].mean(0)
    for row, line, drop in LIPS:
        line = np.array(line, float)
        r = v0[row]
        for i, p in zip(row, r):
            t = np.clip(p[0] / b_corner[0], 0, 1.12)
            px = FX + t * corner_x / MM
            pz = np.interp(px, line[:, 0], line[:, 1]) + drop * (1 - min(t, 1) ** 2)
            pull = (p[1] - r[0, 1]) / (b_corner[1] - r[0, 1])       # how far back along the lip
            y0 = side(*MIDLINE[row[0]])[0]
            pin(i, front(px, 0)[0], y0 + (corner_y - y0) * pull, front(0, pz)[1], 2)
    for i in CORNER:
        d = v0[i] - b_corner
        pin(i, corner_x + d[0] * .7, corner_y + d[1] * .7, front(0, 666.5)[1] + d[2] * .25, 2)
    face_line = np.stack(front(*np.array(FACE, float).T), -1)
    for i, s in JAW.items():
        y, z = side(*s)
        xs = face_line[np.argsort(face_line[:, 1])]
        pin(i, np.interp(z, xs[:, 1], xs[:, 0]), y, z, 1.5)
    for s, x in TEMPLE:
        y, z = side(*s)
        d = np.hypot(v0[:, 1] - y, v0[:, 2] - z) + 9 * (v0[:, 0] < .03)
        pin(int(d.argmin()), x=x * 1e-3, w=1.5)
    # eyelids keep their round shape, so a ball still fits behind them
    eye_pts = np.unique(np.concatenate([f for f, g in zip(faces, groups) if g == EYE_BASE_GROUP]))
    e0 = raw[eye_pts]
    c0 = (e0.min(0) + e0.max(0)) / 2
    r0 = np.ptp(e0[:, 0]) / 2
    near = np.flatnonzero((np.linalg.norm(v0 - c0, axis=1) < r0 * 1.22) & (v0[:, 0] > 0))
    for i in near:
        pin(i, *(EYE + (v0[i] - c0) * EYE_R / r0), w=2)

    ear = (v0[:, 0] > .0655) & (np.linalg.norm((v0 - v0[12077])[:, 1:], axis=1) < .05)
    skull_front = np.stack(front(*np.array(SKULL, float).T), -1)
    neck_front = np.stack(front(*np.array(NECK, float).T), -1)
    skull_side = np.stack(side(*np.array(PROFILE, float)[:, :2].T), -1)
    v = v0.copy()
    for it in range(rounds):
        n = vertex_normals(v, tri)
        extra = []
        # midline of the skull: slide onto the side outline
        up = np.flatnonzero(middle & (v0[:, 2] > v0[234, 2]))
        for i, q in zip(up, nearest_on(skull_side, v[up][:, 1:])):
            extra += [(1, i, q[0], 1), (2, i, q[1], 1)]
        # points on the outline seen from the front: slide onto the drawn outline
        zbin = np.clip(((v[:, 2] + .3) / .004).astype(int), 0, 200)
        widest = np.zeros(201)
        np.maximum.at(widest, zbin[~ear], v[~ear, 0])
        chin = v[:, 1] < side(610, 0)[0]
        low = np.zeros(201)
        np.maximum.at(low, zbin[chin], v[chin, 0])
        rim = chin & (np.abs(n[:, 1]) < .45) & (v[:, 0] > low[zbin] - .005) & (v[:, 2] > -.006) & (v[:, 2] < front(0, 725)[1])
        edge = (np.abs(n[:, 1]) < .28) & (v[:, 0] > widest[zbin] - .006) & (v[:, 0] > .01) & ~ear
        jawz, eyez = front(0, 720)[1], front(0, 445)[1]
        parts = ((rim, face_line, .7), (edge & (v[:, 2] > eyez) & (n[:, 0] > .2), skull_front, .6),
                 (edge & (v[:, 2] <= eyez) & (v[:, 2] > jawz) & (v[:, 1] < side(815, 0)[0]) & (n[:, 0] > .5), face_line, .8),
                 (edge & (v[:, 2] <= jawz) & (v[:, 1] > side(800, 0)[0]) & (v[:, 2] > front(0, 880)[1]) & (n[:, 0] > .6), neck_front, .5))
        for mask, line, w in parts:
            ids = np.flatnonzero(mask)
            if not len(ids):
                continue
            for i, q in zip(ids, nearest_on(line, v[ids][:, [0, 2]])):
                extra += [(0, i, q[0], w), (0, mirror[i], -q[0], w)]
        new = v.copy()
        for ax in range(3):
            rows = [(i, t, w) for a, i, t, w in pins + extra if a == ax]
            i, t, w = (np.array(c) for c in zip(*rows))
            i = i.astype(int)
            W = np.bincount(i, w, BODY)
            rhs = np.bincount(i, w * (t - v0[i, ax]), BODY)
            hold = np.where(v0[:, 2] < -.22, 1e-3, 0)               # the chest stays put
            if ax == 0:
                W = W + middle * 5.
            A = smoothness / unit * STIFF + sp.diags(W + hold + 1e-7)
            new[:, ax] = v0[:, ax] + sla.spsolve(A.tocsc(), rhs)
        step = np.linalg.norm(new - v, axis=1)[v0[:, 2] > -.1].max()
        v = new
        if log:
            print(f"  round {it}: largest move {step * 1000:.2f} mm")
    err = [(abs(v[i, ax] - t), i) for ax, i, t, w in pins]
    print(f"[1] landmarks land within {np.mean([e for e, _ in err]) * 1000:.2f} mm on average, worst {max(err)[0] * 1000:.1f} mm (point {max(err)[1]})")
    return v, raw


STIFF = 3e-3

if __name__ == "__main__":
    v, raw = fit()
    np.savez(os.path.join(BUILD, "1_fit.npz"), v=v, raw=raw)
