"""Pieces both fighters share: hands, mirroring, folds, small hardware."""
from kit import *
from skeleton import FINGERS, joints


def both(v, f, *arrays):
    """Copy the left side to the right."""
    n = len(v)
    f = f if f.shape[1] == 4 else np.concatenate([f, f[:, 2:]], 1)
    g = np.stack([f[:, 1], f[:, 0], f[:, 3], f[:, 2]], 1)
    tri = f[:, 2] == f[:, 3]
    g[tri] = np.stack([f[tri, 1], f[tri, 0], f[tri, 2], f[tri, 2]], 1)
    return (np.concatenate([v, v * A(-1, 1, 1)]), np.concatenate([f, g + n]), *[np.concatenate([a, a]) for a in arrays])


def absx(p):
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    return q


def hand(p, J, fat=1.0):
    """Left hand, fingers extended. Returns (distance, palm distance, finger distances, thumb distance)."""
    h = J["hand_scale"]
    w, d, back = J["wrist"], J["arm_dir"], -J["palm"]
    R = np.stack([A(0, -1, 0), d, back], 1)
    palm = box(p, w + d * .054 * h, (.041 * h, .046 * h, .0150 * h), .0140 * h, R)
    palm = smin(palm, pill(p, w - d * .02, w + d * .035 * h, .0255 * h, .0240 * h), .02 * h)
    palm = smin(palm, egg_r(p, w + d * .040 * h + A(0, -1, 0) * .026 * h - back * .010 * h, (.017 * h, .030 * h, .015 * h), R), .012 * h)
    fs = []
    for i, n in enumerate(FINGERS):
        r = np.array([.0106, .0098, .0090, .0076]) * h * fat * (.86 if i == 3 else 1)
        P = [J[f"{n}{k}"] for k in range(4)]
        P[3] = P[3] - unit(P[3] - P[2]) * r[3]
        g = np.minimum(np.minimum(pill(p, P[0], P[1], r[0], r[1]), pill(p, P[1], P[2], r[1], r[2])), pill(p, P[2], P[3], r[2], r[3]))
        g = smin(g, ball(p, P[1] + back * .0015 * h, r[1] * 1.10), .004)
        fs.append(g)
    T = [J[f"thumb{k}"] for k in range(4)]
    th = np.minimum(np.minimum(pill(p, T[0], T[1], .0165 * h * fat, .0130 * h * fat), pill(p, T[1], T[2], .0130 * h * fat, .0118 * h * fat)),
                    pill(p, T[2], T[3], .0118 * h * fat, .0092 * h * fat))
    fs = np.stack(fs, 1)
    knuck = np.min([ball(p, J[f"{n}0"] + back * .006 * h, .0115 * h * fat) for n in FINGERS], 0)
    dist = smin(smin(smin(palm, knuck, .008 * h), fs.min(1), .007 * h), th, .012 * h)
    return dist, palm, fs, th


def egg_r(p, c, r, R):
    return egg(((p - A(*c)) @ np.asarray(R, np.float32)).astype(np.float32), (0, 0, 0), r)


def hand_groups(v, J, side, arm_bones):
    """Which bones may move each vertex: fingers must never drag their neighbours."""
    names = [arm_bones + [f"hand.{side}"]] + [[f"hand.{side}"] + [f"{f}{k}.{side}" for k in range(3)] for f in (*FINGERS, "thumb")]
    h = J["hand_scale"]
    _, palm, fs, th = hand(v, J)
    a = (v - J["wrist"]) @ J["arm_dir"]
    g = np.zeros(len(v), int)
    fi = fs.argmin(1)
    g[a > .080 * h] = fi[a > .080 * h] + 1
    T = [J[f"thumb{k}"] for k in range(4)]
    t = (v - T[0]) @ unit(T[1] - T[0])
    g[(th < fs.min(1) - .001) & (th < palm + .004) & (t > .006)] = 5
    return g, names


def folds(p, amount, scale=1.0, seed=0, stretch=(1, 1, 1)):
    """Soft cloth creases."""
    q = p * A(*stretch)
    n = noise(q, 16 * scale, seed) + .5 * noise(q, 34 * scale, seed + 1)
    return amount * (1 - np.abs(n) * 1.6)


def ring_mesh(R, r, n=12, m=6, sx=1.0):
    a, b = np.meshgrid(np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, 2 * np.pi, m, endpoint=False), indexing="ij")
    v = np.stack([(R + r * np.cos(b)) * np.cos(a) * sx, (R + r * np.cos(b)) * np.sin(a), r * np.sin(b)], -1).reshape(-1, 3)
    i = np.arange(n * m).reshape(n, m)
    q = np.stack([i, np.roll(i, -1, 0), np.roll(np.roll(i, -1, 0), -1, 1), np.roll(i, -1, 1)], -1).reshape(-1, 4)
    return v, q.astype(np.int32)


def disc(r, h, n=14):
    """A small domed button or stud, facing +Z."""
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    rings = [(r, 0), (r, h * .6), (r * .8, h), (r * .45, h * .9), (0.0001, h * .8)]
    v = np.concatenate([np.stack([R * np.cos(a), R * np.sin(a), np.full(n, z)], 1) for R, z in rings])
    i = np.arange(n * len(rings)).reshape(len(rings), n)
    j = np.roll(i, -1, 1)
    return v, np.stack([i[:-1], j[:-1], j[1:], i[1:]], -1).reshape(-1, 4).astype(np.int32)


def place(v, at, normal, up=(0, 0, 1)):
    n = unit(normal)
    x = unit(np.cross(up, n))
    return (v @ np.stack([x, np.cross(n, x), n], 0) + np.asarray(at)).astype(np.float32)


def shoot_to(f, start, direction, off=0.0, reach=.3):
    """Walk from outside toward the surface of f; returns the hit point and the surface normal there."""
    p, d = np.asarray(start, float), unit(direction)
    for _ in range(60):
        s = float(f(p[None].astype(np.float32))[0]) - off
        p = p + d * s * .7
    e = 2e-3
    n = unit([float(f((p + o)[None].astype(np.float32))[0] - f((p - o)[None].astype(np.float32))[0]) for o in np.eye(3) * e])
    return p, n
