"""The camera work: one entry per shot. Everything is worked out per film frame from where the fighters are."""
import json
import os
import numpy as np
from rig import BUILD, Rig, mat_quat, unit
from scipy.ndimage import gaussian_filter1d, maximum_filter1d
from scipy.interpolate import PchipInterpolator


def path(f, pts):
    """Smooth curve through (frame, value) points."""
    x = np.array([p[0] for p in pts], float)
    y = np.array([p[1] for p in pts], float)
    return PchipInterpolator(x, y, axis=0)(np.clip(f, x[0], x[-1]))


def ease(f, a, b):
    u = np.clip((f - a) / max(b - a, 1), 0, 1)
    return u * u * (3 - 2 * u)


def plan():
    z = np.load(os.path.join(BUILD, "fight.npz"))
    e = json.load(open(os.path.join(BUILD, "fight.json")))
    N = e["FRAMES"]
    f = np.arange(N, dtype=float)
    loc, aim, lens, roll = np.zeros((N, 3)), np.zeros((N, 3)), np.full(N, 35.0), np.zeros(N)
    V, C = z["VP"].astype(float), z["CP"].astype(float)

    def shot(a, b, keys):
        """keys: (frame, camera position, look-at point, lens in mm)"""
        s = slice(a, b)
        loc[s] = path(f[s], [(k[0], k[1]) for k in keys])
        aim[s] = path(f[s], [(k[0], k[2]) for k in keys])
        lens[s] = path(f[s], [(k[0], k[3]) for k in keys])

    # the classic fighting game camera: from the side, keeps both fighters in view
    def side(a, b, near=4.05, far=8.0, smooth=9):
        s = slice(a, b)
        mid = gaussian_filter1d((V[s, 0] + C[s, 0]) / 2, smooth, mode="nearest")
        gap = gaussian_filter1d(np.abs(V[s, 0] - C[s, 0]), smooth, mode="nearest")
        high = gaussian_filter1d(np.maximum(C[s, 2] - 1.12, 0), 5, mode="nearest")
        d = np.clip(2.45 + gap * .96, near, far)
        L = np.stack([mid, -d, 1.18 - high * .35], -1)
        A = np.stack([mid, 0 * mid, 1.13 + high * .45], -1)
        return L, A, np.full(b - a, 36.0)

    def mix(s, new, w):
        w = w[:, None]
        loc[s] = loc[s] * (1 - w) + new[0] * w
        aim[s] = aim[s] * (1 - w) + new[1] * w
        lens[s] = lens[s] * (1 - w[:, 0]) + new[2] * w[:, 0]

    a, b = 0, e["CUT_CINDER"]
    shot(a, b, [(0, (-1.5, -2.5, .45), (0, 0, .85), 34), (e["BURST1"], (-.55, -3.55, .62), (0, 0, .92), 34), (e["BURST1"] + 5, (-.45, -3.75, .66), (0, 0, .95), 34),
                (b, (.35, -3.35, .95), (.02, 0, .97), 35)])
    a, b = b, e["CUT_ROUND1"]
    shot(a, b, [(a, (1.3, -2.6, .40), (0, 0, 1.0), 33), (e["ROAR"], (.7, -3.3, .5), (0, 0, 1.10), 33), (e["ROAR"] + 5, (.6, -3.55, .55), (0, 0, 1.12), 33),
                (b, (-.25, -3.15, .72), (0, 0, 1.18), 34)])
    a, b = b, e["CUT_CHARGE"]
    s = slice(a, b)
    shot(a, b, [(a, (-4.2, -4.6, 2.5), (0, 0, 1.0), 32), (b, (-4.2, -4.6, 2.5), (0, 0, 1.0), 32)])
    mix(s, side(a, b), ease(f[s], a, a + 42))
    w = path(f[s], [(a, 0), (e["UPPER"] - 14, 0), (e["UPPER"], .75), (e["UPPER"] + 22, 1), (e["SPLASH"] - 14, .5), (e["SPLASH"], 0), (b, 0)])
    cx = gaussian_filter1d((V[s, 0] + 2 * C[s, 0]) / 3, 4, mode="nearest")
    cz = gaussian_filter1d(C[s, 2], 4, mode="nearest")
    mix(s, (np.stack([cx - .75, 0 * cx - 3.7, 0 * cx + .62], -1), np.stack([cx, 0 * cx, .55 + cz * .62], -1), np.full(b - a, 34.0)), w)
    roll[s] += np.radians(-4) * w
    a, b = b, e["CUT_RISE"]
    v = np.array([-1.6, 0, 0])
    shot(a, b, [(a, v + (1.55, -1.25, 1.42), v + (.02, 0, 1.32), 46), (e["BURST2"] - 2, v + (1.35, -1.15, 1.30), v + (.02, 0, 1.20), 46),
                (e["BURST2"] + 7, v + (2.5, -2.55, .55), v + (.10, 0, .98), 32), (b, v + (2.95, -2.05, .62), v + (.10, 0, 1.0), 33)])
    head = gaussian_filter1d(z["VT"][a:b, Rig("volt").i["head"], 2].astype(float), 4, mode="nearest")   # close-up: follow his face as he crouches and rises
    w = 1 - ease(f[a:b], e["BURST2"] - 3, e["BURST2"] + 4)
    aim[a:b, 2] = aim[a:b, 2] * (1 - w) + (head - .20) * w
    a, b = b, e["CUT_RUN"]
    shot(a, b, [(a, (-1.75, -2.2, .32), (0, 0, .72), 34), (e["RAGE"] - 2, (-1.95, -2.35, .42), (0, 0, 1.0), 34), (e["RAGE"] + 5, (-2.25, -2.65, .50), (0, 0, 1.08), 33),
                (b, (-2.05, -2.45, .55), (0, 0, 1.12), 34)])
    a, b = b, e["CUT_WIN"]
    s = slice(a, b)
    L, A, Z = side(a, b, 4.4, 7.6, 6)
    loc[s], aim[s], lens[s] = L, A, Z
    S = e["SUPER"]
    arc = path(f[s], [(a, (0, -6, 1.2)), (S - 34, (.05, -5.0, 1.15)), (S, (-1.15, -3.75, .62)), (S + 14, (-1.35, -3.7, .62)), (S + 44, (-.35, -4.6, .85)), (e["CRASH"], (1.40, -5.1, .95)), (b, (1.50, -5.0, .85))])
    see = path(f[s], [(a, (0, 0, 1.13)), (S - 34, (.0, 0, 1.13)), (S, (.0, 0, 1.22)), (S + 14, (.1, 0, 1.25)), (S + 44, (1.0, 0, 1.30)), (e["CRASH"], (1.50, 0, .92)), (b, (1.55, 0, .90))])
    mix(s, (arc, see, np.full(b - a, 34.0)), ease(f[s], S - 40, S - 14))
    roll[s] += np.radians(5) * path(f[s], [(a, 0), (S - 30, 0), (S, 1), (S + 20, 1), (S + 60, 0), (b, 0)])
    a = b
    shot(a, N, [(a, (1.25, -2.9, .55), (.05, 0, 1.0), 36), (a + 30, (.75, -2.75, .85), (.03, 0, 1.15), 37), (N, (.30, -2.25, 1.25), (.02, 0, 1.30), 38)])

    # the black cinema bars must never cut off a head: tilt up just enough, smoothly, shot by shot
    for who, tag, tall, a, b in (("volt", "V", .06, 0, e["CUT_CINDER"]), ("cinder", "C", .17, e["CUT_CINDER"], e["CUT_ROUND1"]), ("volt", "V", .06, e["CUT_CHARGE"], e["CUT_RISE"]),
                                 ("cinder", "C", .17, e["CUT_RISE"], e["CUT_RUN"]), ("volt", "V", .06, e["CUT_WIN"], N)):
        k = Rig(who).i["head"]
        top = z[tag + "T"][a:b, k] + [0, 0, tall]
        for _ in range(3):
            d = aim[a:b] - loc[a:b]
            flat = np.linalg.norm(d[:, :2], axis=1)
            tilt = np.arctan2(d[:, 2], flat)
            t = top - loc[a:b]
            far = np.linalg.norm(t[:, :2], axis=1)
            y = 360 - np.tan(np.arctan2(t[:, 2], far) - tilt) * lens[a:b] / 36 * 1280
            need = np.maximum(86 - y, 0) / (lens[a:b] / 36 * 1280) * flat
            aim[a:b, 2] += gaussian_filter1d(maximum_filter1d(need, 13, mode="nearest"), 4, mode="nearest")

    # camera shake on hits and power bursts: (moment, strength, how long)
    rng = np.random.default_rng(7)
    n = gaussian_filter1d(rng.normal(size=(N, 5)), .7, axis=0) * 1.6
    amt = np.zeros(N)
    for k, g, dur in (("BLOCK", .022, 7), ("FACE", .045, 10), ("P1", .022, 6), ("P2", .026, 6), ("P3", .034, 8), ("SIDE", .060, 13), ("UPPER", .075, 18),
                      ("SPLASH", .055, 12), ("SUPER", .11, 26), ("CRASH", .07, 14), ("BURST1", .07, 18), ("ROAR", .06, 20), ("BURST2", .08, 22), ("RAGE", .055, 16)):
        u = f - e[k]
        amt = np.maximum(amt, np.where(u >= 0, g * np.exp(-np.maximum(u, 0) / dur * 2.2), 0))
    cut = np.zeros(N, int)
    for k in ("CUT_CINDER", "CUT_ROUND1", "CUT_CHARGE", "CUT_RISE", "CUT_RUN", "CUT_WIN"):
        cut[e[k]:] += 1
    amt = np.where((f < e["CUT_CINDER"]) & (f >= e["BURST1"]), np.maximum(amt, .006), amt)
    loc += n[:, :3] * amt[:, None]
    aim[:, 0] += n[:, 3] * amt * .8
    aim[:, 2] += n[:, 4] * amt * .8
    fwd = unit(aim - loc)
    right = unit(np.cross(fwd, [0, 0, 1.0]))
    up = np.cross(right, fwd)
    r2 = right * np.cos(roll)[:, None] + up * np.sin(roll)[:, None]
    u2 = np.cross(r2, fwd)
    q = mat_quat(np.stack([r2, u2, -fwd], -1))
    for k in range(1, N):
        if q[k] @ q[k - 1] < 0:
            q[k] = -q[k]
    return dict(loc=loc, quat=q, lens=lens, aim=aim, cut=cut, focus=np.linalg.norm(aim - loc, axis=1))


def project(cam, pts, frames=None, w=1280, h=720, sensor=36.0):
    """Where 3D points [F,3] land on the picture (pixels), plus their distance."""
    from mocap import qinv, qrot
    k = np.arange(len(pts)) if frames is None else frames
    p = qrot(qinv(cam["quat"][k]), pts - cam["loc"][k])
    s = cam["lens"][k] / sensor * w / -p[:, 2]
    return np.stack([w / 2 + p[:, 0] * s, h / 2 - p[:, 1] * s], -1), -p[:, 2]
