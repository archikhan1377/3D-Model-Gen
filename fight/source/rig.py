"""Puts captured motion onto a fighter's skeleton, blends moves together and bends limbs to reach a target.

The trick that keeps this simple: every bone stores D, how far it has turned (in world space) since the rest pose.
D = no rotation means "standing as modelled", so poses from different sources can be mixed freely."""
import json
import os
import numpy as np
from mocap import Clip, qaxis, qbetween, qinv, qmul, qnorm, qrot, slerp

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
MOCAP = os.path.join(BUILD, "data", "mocap")
MAP = {"pelvis": "root", "spine_01": "lowerback", "spine_02": "upperback", "spine_03": "thorax", "neck_01": "upperneck", "head": "head"}
for s in "lr":
    MAP |= {f"clavicle_{s}": s + "clavicle", f"upperarm_{s}": s + "humerus", f"lowerarm_{s}": s + "radius", f"hand_{s}": s + "hand",
            f"thigh_{s}": s + "femur", f"calf_{s}": s + "tibia", f"foot_{s}": s + "foot", f"ball_{s}": s + "toes"}
HZ = 60                                                          # poses per second in story time
FINGERS = ("index", "middle", "ring", "pinky")


def unit(v):
    v = np.asarray(v, float)
    return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)


def frame_quat(a, b):
    """Rotation whose axes are: first = a, second = b made square to a, third = their cross product."""
    a = unit(a)
    b = unit(b - a * np.sum(a * b, -1, keepdims=True))
    m = np.stack([a, b, np.cross(a, b)], -1)
    return mat_quat(m)


def mat_quat(m):
    m = np.asarray(m)
    t = np.stack([1 + m[..., 0, 0] + m[..., 1, 1] + m[..., 2, 2], 1 + m[..., 0, 0] - m[..., 1, 1] - m[..., 2, 2],
                  1 - m[..., 0, 0] + m[..., 1, 1] - m[..., 2, 2], 1 - m[..., 0, 0] - m[..., 1, 1] + m[..., 2, 2]], -1)
    s = np.sqrt(np.maximum(t, 1e-12)) * 2
    c = [np.stack([s[..., 0] / 4, (m[..., 2, 1] - m[..., 1, 2]) / s[..., 0], (m[..., 0, 2] - m[..., 2, 0]) / s[..., 0], (m[..., 1, 0] - m[..., 0, 1]) / s[..., 0]], -1),
         np.stack([(m[..., 2, 1] - m[..., 1, 2]) / s[..., 1], s[..., 1] / 4, (m[..., 0, 1] + m[..., 1, 0]) / s[..., 1], (m[..., 0, 2] + m[..., 2, 0]) / s[..., 1]], -1),
         np.stack([(m[..., 0, 2] - m[..., 2, 0]) / s[..., 2], (m[..., 0, 1] + m[..., 1, 0]) / s[..., 2], s[..., 2] / 4, (m[..., 1, 2] + m[..., 2, 1]) / s[..., 2]], -1),
         np.stack([(m[..., 1, 0] - m[..., 0, 1]) / s[..., 3], (m[..., 0, 2] + m[..., 2, 0]) / s[..., 3], (m[..., 1, 2] + m[..., 2, 1]) / s[..., 3], s[..., 3] / 4], -1)]
    k = np.argmax(t, -1)
    return qnorm(np.take_along_axis(np.stack(c, -2), k[..., None, None].repeat(4, -1), -2)[..., 0, :])


class Rig:
    def __init__(self, name, scale=1.0):
        d = json.load(open(os.path.join(BUILD, f"{name}_rig.json")))
        self.name, b = name, d["bones"]
        order = []

        def visit(p):
            for k, v in b.items():
                if v[2] == p:
                    order.append(k)
                    visit(k)
        visit(None)
        self.names = order
        self.i = {n: k for k, n in enumerate(order)}
        self.parent = np.array([self.i[b[n][2]] if b[n][2] else -1 for n in order])
        self.scale = scale
        self.head = np.array([b[n][0] for n in order]) * scale
        self.tail = np.array([b[n][1] for n in order]) * scale
        self.orient = np.array([b[n][3] for n in order])
        self.back = {k: np.array(v) for k, v in d["back"].items()}
        self.leg = sum(np.linalg.norm(self.tail[self.i[x]] - self.head[self.i[x]]) for x in ("thigh_l", "calf_l"))
        self.kids = {n: [k for k in order if self.under(k, n)] for n in order}

    def under(self, k, top):
        k = self.i[k]
        while k >= 0:
            if self.names[k] == top:
                return True
            k = self.parent[k]
        return False

    def fk(self, D, P):
        """Joint positions [F, bones, 3] from bone turns D and pelvis position P. Also returns each bone's far end."""
        H = np.zeros(D.shape[:2] + (3,))
        for k, p in enumerate(self.parent):
            if self.names[k] == "pelvis":
                H[:, k] = P
            elif p >= 0:
                H[:, k] = H[:, p] + qrot(D[:, p], self.head[k] - self.head[p])
        return H, H + qrot(D, (self.tail - self.head)[None])

    # ------------------------------------------------ motion capture -> this body
    def retarget(self, clip, times):
        c = clip
        x = np.clip(np.asarray(times, float) * c.fps, 0, c.F - 1.001)
        f0 = x.astype(int)
        Ra, Pa = c.world(f0)
        Rb, Pb = c.world(f0 + 1)
        t = x - f0
        R = slerp(Ra, Rb, t[:, None, None])
        root = Pa[:, 0] * (1 - t[:, None]) + Pb[:, 0] * t[:, None]
        if not hasattr(c, "fitinfo"):
            c.fitinfo = self.measure(c)
        rest, hinge, floor = c.fitinfo
        si, ti = c.idx, self.i
        F = len(x)
        D = np.tile([1.0, 0, 0, 0], (F, len(self.names), 1))
        for b, s in MAP.items():
            D[:, ti[b]] = R[:, si[s]]
        for s, sg in (("l", 1), ("r", -1)):
            for limb, (up, low, end), axis in (("arm", ("upperarm", "lowerarm", "hand"), None), ("leg", ("thigh", "calf", "foot"), np.array([1.0, 0, 0]))):
                a, b, e = (self.head[ti[f"{q}_{s}"]] for q in (up, low, end))
                d1, d2 = unit(b - a), unit(e - b)
                h = np.cross(d1, d2) if axis is None else axis
                s1 = unit(rest[si[MAP[f"{low}_{s}"]]] - rest[si[MAP[f"{up}_{s}"]]])
                s2 = unit(rest[si[MAP[f"{end}_{s}"]]] - rest[si[MAP[f"{low}_{s}"]]])
                hs = hinge[limb + s]
                A1 = qmul(frame_quat(s1, hs), qinv(frame_quat(d1, h)))
                A2 = qmul(frame_quat(s2, hs), qinv(frame_quat(d2, h)))
                D[:, ti[f"{up}_{s}"]] = qmul(R[:, si[MAP[f"{up}_{s}"]]], A1)
                D[:, ti[f"{low}_{s}"]] = qmul(R[:, si[MAP[f"{low}_{s}"]]], A2)
            fd = unit(self.tail[ti[f"middle_01_{s}"]] - self.head[ti[f"middle_01_{s}"]])
            A = qmul(frame_quat(np.array([sg * 1.0, 0, 0]), np.array([0, 0, 1.0])), qinv(frame_quat(fd, self.back[s])))
            hand = qmul(R[:, si[s + "hand"]], A)
            # the forearm shares half of the wrist's twist, as real forearm bones do
            low = D[:, ti[f"lowerarm_{s}"]]
            ax = unit(self.head[ti[f"hand_{s}"]] - self.head[ti[f"lowerarm_{s}"]])
            rel = qmul(qinv(low), hand)
            ang = 2 * np.arctan2(rel[:, 1:] @ ax, rel[:, 0])
            ang = (ang + np.pi) % (2 * np.pi) - np.pi
            D[:, ti[f"lowerarm_{s}"]] = qmul(low, qaxis(ax, np.clip(ang, -1.6, 1.6) * .5))
            D[:, ti[f"hand_{s}"]] = hand
        self.follow(D)
        k = self.leg / sum(np.linalg.norm(rest[si[a]] - rest[si[b]]) for a, b in (("ltibia", "lfemur"), ("lfoot", "ltibia")))
        hip_s = (c.rest()[si["lfemur"]] + c.rest()[si["rfemur"]]) / 2 - c.rest()[0]
        hip_t = (self.head[ti["thigh_l"]] + self.head[ti["thigh_r"]]) / 2 - self.head[ti["pelvis"]]
        mid = root + qrot(R[:, 0], hip_s)
        P = mid * k - qrot(D[:, ti["pelvis"]], hip_t)
        P[:, 2] += self.head[ti["foot_l"]][2] - floor * k
        return D, P

    def follow(self, D):
        """Bones without captured motion (fingers, loose cloth) move with their parent."""
        used = {self.i[b] for b in MAP}
        for k, p in enumerate(self.parent):
            if k not in used and p >= 0 and self.names[p] != "Root":
                D[:, k] = D[:, p]
        return D

    def measure(self, c):
        """Learns from the clip itself which way its knees and elbows bend, and how high its ankles stand."""
        fr = np.arange(0, c.F, max(1, c.F // 400))
        R, P = c.world(fr)
        hinge = {}
        for s in "lr":
            for limb, a, b in (("arm", "humerus", "radius"), ("leg", "femur", "tibia")):
                q = qmul(qinv(R[:, c.idx[s + a]]), R[:, c.idx[s + b]])
                q = q * np.where(q[:, :1] < 0, -1, 1)
                big = np.argsort(-np.linalg.norm(q[:, 1:], axis=1))[: max(8, len(q) // 4)]
                hinge[limb + s] = unit(q[big, 1:].sum(0))
        ank = np.minimum(P[:, c.idx["lfoot"], 2], P[:, c.idx["rfoot"], 2])
        return c.rest(), hinge, np.percentile(ank, 12)

    # ------------------------------------------------ editing poses
    def turn(self, D, bone, q):
        """Rotates a bone and everything attached to it by q (world space)."""
        for n in self.kids[bone]:
            D[:, self.i[n]] = qmul(q, D[:, self.i[n]])

    def reach(self, D, P, chain, target, amount):
        """Two-bone reach: bends e.g. (upperarm_r, lowerarm_r, hand_r) so the last joint gets to `target`.
        amount 0..1 per frame fades it in and out."""
        on = np.flatnonzero(amount > 1e-3)
        if not len(on):
            return
        d, p = D[on], P[on]
        a, b, e = chain
        H, _ = self.fk(d, p)
        A, B, E = H[:, self.i[a]], H[:, self.i[b]], H[:, self.i[e]]
        T = E + (target[on] - E) * amount[on][:, None]
        l1, l2 = np.linalg.norm(B - A, axis=1), np.linalg.norm(E - B, axis=1)
        v = T - A
        dist = np.clip(np.linalg.norm(v, axis=1), abs(l1 - l2) + .01, (l1 + l2) * .995)
        dirn = unit(v)
        bend = B - A
        bend = unit(bend - dirn * np.sum(bend * dirn, 1, keepdims=True))
        c = np.clip((l1 ** 2 + dist ** 2 - l2 ** 2) / (2 * l1 * dist), -1, 1)
        B2 = A + (dirn * c[:, None] + bend * np.sqrt(1 - c ** 2)[:, None]) * l1[:, None]
        E2 = A + dirn * dist[:, None]
        q1 = qbetween(B - A, B2 - A)
        self.turn(d, a, q1)
        cur = qrot(q1, E - B)
        self.turn(d, b, qbetween(cur, E2 - B2))
        D[on] = d

    def aim(self, D, a, b, d1, d2, amount):
        """Points a limb: upper part along d1, lower part along d2 (world directions)."""
        e = {"lowerarm": "hand", "calf": "foot"}[b[:-2]] + b[-2:]
        r1 = self.head[self.i[b]] - self.head[self.i[a]]
        r2 = self.head[self.i[e]] - self.head[self.i[b]]
        h = np.cross(r1, r2) if b.startswith("lower") else np.array([1.0, 0, 0])
        d1, d2 = unit(d1), unit(d2)
        hw = np.cross(d1, d2) if np.linalg.norm(np.cross(d1, d2)) > .05 else h
        for n, r, w in ((a, r1, d1), (b, r2, d2)):
            q = qmul(frame_quat(w, hw), qinv(frame_quat(r, h)))
            old = D[:, self.i[n]].copy()
            new = slerp(old, np.tile(q, (len(D), 1)), amount)
            self.turn(D, n, qmul(new, qinv(old)))

    def fingers(self, D, side, curl, spread=0.0):
        """curl per frame: 0 = open hand, 1 = tight fist."""
        i = self.i
        across = unit(self.head[i[f"pinky_01_{side}"]] - self.head[i[f"index_01_{side}"]])
        for f in FINGERS:
            for k, deg in ((1, 78), (2, 98), (3, 62)):
                n = f"{f}_0{k}_{side}"
                r = unit(self.tail[i[n]] - self.head[i[n]])
                ax = unit(np.cross(self.back[side], r))                    # bends the finger towards the palm
                ax = -ax if qrot(qaxis(ax, np.array(.3)), r) @ self.back[side] > r @ self.back[side] else ax
                w = qrot(D[:, i[n]], ax)
                self.turn(D, n, qaxis(w, np.radians(deg) * curl - .10 * (1 - curl)))
        for k, deg in ((1, 22), (2, 48), (3, 55)):
            n = f"thumb_0{k}_{side}"
            r = unit(self.tail[i[n]] - self.head[i[n]])
            goal = unit(across * .8 - self.back[side] * .6 + unit(self.tail[i[f"middle_01_{side}"]] - self.head[i[f"middle_01_{side}"]]) * .1)
            w = qrot(D[:, i[n]], unit(np.cross(r, goal)))
            self.turn(D, n, qaxis(w, np.radians(deg) * curl))


# ------------------------------------------------------------ small animation helpers
def shake(t, hits, freq=3.0, damp=6.0):
    """A wobble that starts at each hit and dies away. hits = [(second, strength), ...]."""
    out = np.zeros(len(t))
    for h, a in hits:
        u = np.maximum(t - h, 0)
        out += a * np.exp(-damp * u) * np.sin(2 * np.pi * freq * u) * 1.5
    return out


def knock(t, hits, rise=.05, fall=.45):
    """A push that jumps up at each hit and eases back to nothing. hits = [(second, strength), ...]."""
    out = np.zeros(len(t))
    for h, a in hits:
        u = t - h
        out += a * np.where(u < 0, 0, np.where(u < rise, np.sin(np.clip(u / rise, 0, 1) * np.pi / 2), np.exp(-np.maximum(u - rise, 0) / fall * 2.2)))
    return out


_clips = {}


def load(name, mirror=False):
    k = (name, mirror)
    if k not in _clips:
        _clips[k] = Clip(os.path.join(MOCAP, name + ".glb"), mirror)
    return _clips[k]


def captured(rig, sg, m, f):
    """Motion capture resampled to story time f and turned to face the right way."""
    c = load(sg["clip"], sg.get("mirror", False))
    t = np.interp(f, m[:, 0], m[:, 1])
    slope = (m[-1, 1] - m[-2, 1]) / (m[-1, 0] - m[-2, 0])          # keep moving a little past the last key
    over = np.maximum(f - m[-1, 0], 0)
    t = t + slope * .25 * (1 - np.exp(-over / .25)) * sg.get("coast", 1)
    d, p = rig.retarget(c, t)
    ta, joint = sg["aim"]
    da, pa = rig.retarget(c, [ta])
    H, T = rig.fk(da, pa)
    if joint == "chest":
        v = qrot(da[0, rig.i["spine_03"]], np.array([0, -1.0, 0]))
    else:
        v = (T if joint.startswith(("ball", "middle")) else H)[0, rig.i[joint]] - pa[0]
    yaw = np.radians(sg["to"]) - np.arctan2(v[1], v[0])
    z = qaxis([0, 0, 1.0], np.array(yaw))
    d, p = qmul(z, d), qrot(z, p)
    d[:, 0] = [1, 0, 0, 0]
    return d, p


def track(rig, secs, segments):
    """Joins moves into one performance, sampled HZ times per second. Times are story seconds. Each segment is a dict:
       clip, mirror     which capture, and whether to swap left and right
       map              [(story second, clip second), ...] - this is where timing is decided
       aim              (clip second, joint): seen from the hips, that joint points at the opponent...
       to               ...in this direction (degrees; 0 = +X, 180 = -X, -90 = camera). joint "chest" = chest direction
       pin              (story second, x, y) or (story second, x, y, joint): where the hips (or that joint) are then;
                        leave it out to carry on from where the last segment was
       still            True = ignore walking about in the capture
       z                [(story second, hip height), ...] takes over the height while airborne
       blend            seconds used to mix from the previous segment (0 = hard cut)
       pose             function(rig, D, P, story seconds) that edits the result"""
    F = int(round(secs * HZ)) + 1
    st = np.arange(F) / HZ
    D = P = None
    for sg in segments:
        if "poses" in sg:
            sg["map"] = [(sg["poses"][0][0], 0), (sg["poses"][-1][0], 1)]
    for q, sg in enumerate(segments):
        m = np.array(sg["map"], float)
        nxt = segments[q + 1] if q + 1 < len(segments) else None
        a = 0 if D is None else int(round(m[0, 0] * HZ))
        b = F if nxt is None else min(F, int(np.ceil((nxt["map"][0][0] + nxt.get("blend", .15)) * HZ)) + 2)
        f = st[a:b]
        if "poses" in sg:
            d, p = posed(rig, sg, f)
        else:
            d, p = captured(rig, sg, m, f)
        if sg.get("still"):
            p[:, :2] = p[0, :2]
        pin = sg.get("pin")
        if pin is None:
            p[:, :2] += P[a, :2] - p[0, :2]
        else:
            k = int(np.clip(round(pin[0] * HZ) - a, 0, b - a - 1))
            at = p[k, :2]
            if len(pin) > 3:
                H, T = rig.fk(d[k:k + 1], p[k:k + 1])
                at = (T if pin[3].startswith(("ball", "middle")) else H)[0, rig.i[pin[3]], :2]
            p[:, :2] += np.array(pin[1:3]) - at
        if "glide" in sg:                                              # [(story second, dx, dy), ...]
            g = sg["glide"]
            p[:, 0] += smooth_path([(x, y) for x, y, _ in g], f)
            p[:, 1] += smooth_path([(x, y) for x, _, y in g], f)
        if "z" in sg:
            zs = sg["z"]
            on = np.interp(f, [zs[0][0] - .06, zs[0][0], zs[-1][0], zs[-1][0] + .06], [0, 1, 1, 0])
            p[:, 2] = p[:, 2] * (1 - on) + smooth_path(zs, f) * on
        if "pose" in sg:
            sg["pose"](rig, d, p, f)
        if D is None:
            D, P = np.empty((F,) + d.shape[1:]), np.empty((F, 3))
            D[:b], P[:b] = d, p
            D[b:], P[b:] = d[-1], p[-1]
        else:
            w = np.clip((f - m[0, 0]) / max(sg.get("blend", .15), 1e-3), 0, 1)
            w = w * w * (3 - 2 * w)
            D[a:b] = slerp(D[a:b], d, w[:, None, None])
            P[a:b] = P[a:b] * (1 - w[:, None]) + p * w[:, None]
            D[b:], P[b:] = D[b - 1], P[b - 1]
    D[:, 0] = [1, 0, 0, 0]
    return D, P


def make_pose(rig, s):
    """A hand-made pose. Directions are (character's left, front, up). Angles are (twist, forward, sideways) in degrees."""
    def w(v):
        return np.array([v[0], -v[1], v[2]], float)

    def ang(a):
        x, y, z = np.radians(np.array(a, float))
        return qmul(qaxis([0, 0, 1.0], np.array(x)), qmul(qaxis([1.0, 0, 0], np.array(y)), qaxis([0, 1.0, 0], np.array(z))))
    D = np.tile([1.0, 0, 0, 0], (1, len(rig.names), 1))
    rig.turn(D, "pelvis", ang(s.get("hips", (0, 0, 0))))
    for bones, key in ((("spine_01", "spine_02", "spine_03"), "chest"), (("neck_01", "head"), "head")):
        a = np.array(s.get(key, (0, 0, 0)), float) / len(bones)
        for b in bones:
            rig.turn(D, b, ang(a))
    one = np.ones(1)
    for sd in "lr":
        if "shrug" in s:
            rig.turn(D, f"clavicle_{sd}", qaxis([0, 1.0, 0], np.radians(np.array(-s["shrug"] if sd == "l" else s["shrug"], float))))
        for limb, a, b in (("arm", "upperarm", "lowerarm"), ("leg", "thigh", "calf")):
            if f"{limb}_{sd}" in s:
                d1, d2 = s[f"{limb}_{sd}"]
                rig.aim(D, f"{a}_{sd}", f"{b}_{sd}", w(d1), w(d2), one)
        if f"hand_{sd}" in s:
            f, k = s[f"hand_{sd}"]                                         # finger direction, back-of-hand direction
            fd = unit(rig.tail[rig.i[f"middle_01_{sd}"]] - rig.head[rig.i[f"middle_01_{sd}"]])
            q = qmul(frame_quat(w(f), w(k)), qinv(frame_quat(fd, rig.back[sd])))
            low = D[:, rig.i[f"lowerarm_{sd}"]].copy()
            ax = unit(rig.head[rig.i[f"hand_{sd}"]] - rig.head[rig.i[f"lowerarm_{sd}"]])
            rel = qmul(qinv(low), q[None])
            t = (2 * np.arctan2(rel[:, 1:] @ ax, rel[:, 0]) + np.pi) % (2 * np.pi) - np.pi
            rig.turn(D, f"lowerarm_{sd}", qmul(qmul(low, qaxis(ax, np.clip(t, -1.6, 1.6) * .5)), qinv(low)))
            rig.turn(D, f"hand_{sd}", qmul(q[None], qinv(D[:, rig.i[f"hand_{sd}"]])))
        yaw = np.radians(s.get(f"foot_{sd}", 0.0))
        rig.turn(D, f"foot_{sd}", qmul(qaxis([0, 0, 1.0], np.array([yaw])), qinv(D[:, rig.i[f"foot_{sd}"]])))
    P = rig.head[rig.i["pelvis"]][None].copy()
    H, _ = rig.fk(D, P)
    P[:, 2] += rig.head[rig.i["foot_l"]][2] - min(H[0, rig.i["foot_l"], 2], H[0, rig.i["foot_r"], 2]) + s.get("up", 0)
    P[:, :2] = 0
    z = qaxis([0, 0, 1.0], np.radians(np.array(s.get("face", -90) + 90.0)))
    return qmul(z, D), qrot(z, P)


def posed(rig, sg, f):
    """Pose-to-pose animation: sg["poses"] = [(second reached, seconds taken to get there, pose), ...]"""
    D = P = None
    for at, take, s in sg["poses"]:
        d, p = make_pose(rig, s)
        if D is None:
            D, P = np.repeat(d, len(f), 0), np.repeat(p, len(f), 0)
            continue
        u = np.clip((f - (at - take)) / take, 0, 1)
        w = 1 - (1 - u) ** 3
        w = w + s.get("snap", .06) * np.sin(np.pi * np.clip((f - (at - take * .45)) / .32, 0, 1)) * (f > at - take * .45)
        D = slerp(D, np.repeat(d, len(f), 0), w[:, None, None])
        P = P * (1 - w[:, None]) + p * w[:, None]
    return D, P


def smooth_path(pts, t):
    """Rounded curve through (second, value) points (monotone, so it never overshoots)."""
    from scipy.interpolate import PchipInterpolator
    x, y = zip(*pts)
    return PchipInterpolator(x, y, extrapolate=False)(np.clip(t, x[0], x[-1]))


def pulse(t, pts, ease=True):
    """Value at story seconds t through (second, value) points, held constant outside."""
    x, y = np.array([p[0] for p in pts], float), np.array([p[1] for p in pts], float)
    k = np.clip(np.searchsorted(x, t, "right") - 1, 0, len(x) - 2)
    u = np.clip((t - x[k]) / np.maximum(x[k + 1] - x[k], 1e-6), 0, 1)
    u = u * u * (3 - 2 * u) if ease else u
    u = u.reshape(-1, *[1] * (y.ndim - 1))
    return y[k] * (1 - u) + y[k + 1] * u


def plant(rig, D, P, skip=()):
    """Stops feet from sliding: while a foot is on the ground and nearly still, it is pinned to one spot.
    skip = [(from second, to second), ...] where sliding is wanted (knock-backs, falls)."""
    F = len(D)
    st = np.arange(F) / HZ
    ok = np.ones(F, bool)
    for a, b in skip:
        ok &= (st < a) | (st > b)
    H, T = rig.fk(D, P)
    for s in "lr":
        foot, toe = H[:, rig.i[f"foot_{s}"]], T[:, rig.i[f"ball_{s}"]]
        sp = np.linalg.norm(np.gradient((foot + toe)[:, :2] / 2, axis=0), axis=1) * HZ
        sp = np.convolve(np.pad(sp, 3, "edge"), np.ones(7) / 7, "valid")
        low = np.minimum(foot[:, 2] - rig.head[rig.i["foot_l"]][2], toe[:, 2]) < .07 * rig.scale
        on = ok & low & (sp < .55)
        goal, amt = foot.copy(), np.zeros(F)
        k = 0
        while k < F:
            if not on[k]:
                k += 1
                continue
            e = k
            while e < F and on[e]:
                e += 1
            if e - k >= 6:
                spot = np.median(foot[k:e, :2], 0)
                goal[k:e, :2] = spot
                g = min(7, (e - k) // 2)
                amt[k:e] = 1
                r = np.arange(1, g + 1) / (g + 1)
                r = r * r * (3 - 2 * r)
                if k > 0:
                    amt[k:k + g] = r
                if e < F:
                    amt[e - g:e] = r[::-1]
            k = e
        rot = D[:, rig.i[f"foot_{s}"]].copy()
        rig.reach(D, P, (f"thigh_{s}", f"calf_{s}", f"foot_{s}"), goal, amt)
        old = D[:, rig.i[f"foot_{s}"]].copy()
        rig.turn(D, f"foot_{s}", qmul(rot, qinv(old)))


def lean(rig, D, bones, axis, angle):
    """Extra bend shared by several bones, about a world axis. angle per sample in radians."""
    for b in bones:
        rig.turn(D, b, qaxis(np.asarray(axis, float), angle / len(bones)))


def sink(rig, D, P, drop):
    """Lowers the hips by `drop` metres per sample while the feet stay where they are (bends the knees)."""
    H, _ = rig.fk(D, P)
    keep = {s: (H[:, rig.i[f"foot_{s}"]].copy(), D[:, rig.i[f"foot_{s}"]].copy()) for s in "lr"}
    P[:, 2] -= drop
    for s, (x, q) in keep.items():
        rig.reach(D, P, (f"thigh_{s}", f"calf_{s}", f"foot_{s}"), x, np.ones(len(D)))
        rig.turn(D, f"foot_{s}", qmul(q, qinv(D[:, rig.i[f"foot_{s}"]])))


def ground(rig, D, P, sole=0.0):
    """Lifts the body wherever a foot, hand, knee or the back would sink into the floor."""
    H, T = rig.fk(D, P)
    i = rig.i
    low = [H[:, i[f"foot_{s}"], 2] - rig.head[i["foot_l"]][2] * .92 for s in "lr"]
    low += [T[:, i[f"ball_{s}"], 2] - .016 for s in "lr"] + [H[:, i[f"ball_{s}"], 2] - .020 for s in "lr"]
    low += [H[:, i[f"calf_{s}"], 2] - .055 for s in "lr"] + [H[:, i[f"hand_{s}"], 2] - .035 for s in "lr"]
    low += [H[:, i[f"lowerarm_{s}"], 2] - .045 for s in "lr"]
    low += [H[:, i["pelvis"], 2] - .125, H[:, i["spine_03"], 2] - .125, T[:, i["head"], 2] - .05, H[:, i["head"], 2] - .085]
    low = np.min(low, 0)
    push = np.maximum(-low, 0)
    k = np.exp(-(np.arange(-4, 5) / 1.8) ** 2)
    push = np.maximum(np.convolve(np.pad(push, 4, "edge"), k / k.sum(), "valid"), push)
    P[:, 2] += push
    return low


def dangle(rig, D, P, chains, stiff=26.0, drag=3.2, sub=2, legs=.105):
    """Loose cloth: each hanging bone is a weight on a string that lags, swings and bumps into the legs."""
    H, T = rig.fk(D, P)
    F, dt = len(D), 1 / HZ / sub
    i = rig.i
    for chain in chains:
        prev_tip = None
        for n in chain:
            k = i[n]
            p = rig.parent[k]
            L = np.linalg.norm(rig.tail[k] - rig.head[k])
            rel = rig.head[k] - rig.head[p]
            rest_dir = unit(rig.tail[k] - rig.head[k])
            anchor = H[:, p] + qrot(D[:, p], rel) if prev_tip is None else prev_tip
            home = qrot(D[:, p] if prev_tip is None else base, rest_dir)
            base = D[:, p] if prev_tip is None else base
            x = anchor[0] + home[0] * L
            vel = np.zeros(3)
            tips = np.zeros((F, 3))
            for f in range(F):
                g = max(f - 1, 0)
                for s in range(sub):
                    u = (s + 1) / sub
                    a = anchor[g] * (1 - u) + anchor[f] * u
                    want = unit(home[g] * (1 - u) + home[f] * u)
                    want = unit(want * .55 + np.array([0, 0, -.45]))
                    acc = (a + want * L - x) * stiff * 4 + np.array([0, 0, -9.8]) * .5 - vel * drag * 1.6
                    vel = vel + acc * dt
                    x = x + vel * dt
                    for sd in "lr":                                    # push out of the thighs
                        A = H[g, i[f"thigh_{sd}"]] * (1 - u) + H[f, i[f"thigh_{sd}"]] * u
                        B = H[g, i[f"calf_{sd}"]] * (1 - u) + H[f, i[f"calf_{sd}"]] * u
                        t = np.clip((x - A) @ (B - A) / ((B - A) @ (B - A)), 0, 1)
                        q = x - (A + (B - A) * t)
                        r = np.linalg.norm(q)
                        if r < legs:
                            x = x + q / max(r, 1e-6) * (legs - r)
                    x[2] = max(x[2], .02)
                    new = a + unit(x - a) * L
                    vel = vel + (new - x) / dt * .35
                    x = new
                    sp = np.linalg.norm(vel)
                    vel = vel * min(1, 7 / max(sp, 1e-6))
                tips[f] = x
            d = unit(tips - anchor)
            D[:, k] = qmul(qbetween(home, d), base)
            base = D[:, k]
            prev_tip = tips
