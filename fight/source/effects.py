"""Lightning, sparks, shockwaves, floating rocks, power lights and facial expressions.

Every film frame that needs effects gets one small object that is visible for that frame only. It is an old trick:
simple, exact, and the effects look the same every time the film is rendered."""
import json
import math
import os
import bpy
import numpy as np
import bl
from arena import Kit, glow, paint
from bl import rgb
from perform import BUILD, curve
from rig import unit

BOLT, HOT, EMBER, RING_T, RING_O, CHIP = range(6)


class Batch:
    """All effect shapes of one frame."""

    def __init__(self):
        self.v, self.f, self.m = [], [], []

    def tube(self, pts, r, mat, seg=4):
        pts = np.asarray(pts, float)
        r = np.broadcast_to(r, len(pts))
        d = unit(np.gradient(pts, axis=0))
        a = unit(np.cross(d, np.where(np.abs(d[:, 2:]) < .9, [[0, 0, 1.0]], [[1.0, 0, 0]])))
        b = np.cross(d, a)
        t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        ring = pts[:, None] + r[:, None, None] * (a[:, None] * np.cos(t)[None, :, None] + b[:, None] * np.sin(t)[None, :, None])
        n = sum(len(x) for x in self.v)
        self.v.append(ring.reshape(-1, 3))
        for i in range(len(pts) - 1):
            for j in range(seg):
                self.f.append((n + i * seg + j, n + i * seg + (j + 1) % seg, n + (i + 1) * seg + (j + 1) % seg, n + (i + 1) * seg + j))
                self.m.append(mat)


def jag(rng, a, b, wild=.22, bend=None, levels=5):
    """A lightning path: keep splitting the line in half and pushing the middle sideways."""
    p = [np.asarray(a, float), np.asarray(b, float)]
    if bend is not None:
        p.insert(1, (p[0] + p[1]) / 2 + bend)
    for lv in range(levels):
        q = []
        for x, y in zip(p[:-1], p[1:]):
            q += [x, (x + y) / 2 + rng.normal(size=3) * np.linalg.norm(y - x) * wild]
        p = q + [p[-1]]
        if len(p) > 40:
            break
    return np.array(p)


def bolt(B, rng, a, b, r=.007, wild=.17, bend=None, forks=2):
    p = jag(rng, a, b, wild, bend)
    t = np.linspace(0, 1, len(p))
    B.tube(p, r * (.35 + .65 * np.sin(np.pi * np.clip(t * .9 + .08, 0, 1))), BOLT)
    for _ in range(rng.poisson(forks)):
        k = rng.integers(len(p) // 5, len(p) - 3)
        d = unit(p[k + 2] - p[k] + rng.normal(size=3) * .12)
        L = np.linalg.norm(p[-1] - p[0]) * rng.uniform(.18, .45) + .05
        q = jag(rng, p[k], p[k] + d * L, .2, None, 3)
        B.tube(q, r * np.linspace(.6, .12, len(q)), BOLT)


def build(e, z, cam, arms, rigs):
    N = e["FRAMES"]
    rng = np.random.default_rng(99)
    coll = bl.collection("COL_FX")
    H = {t: z[t + "H"].astype(float) for t in "VC"}
    T = {t: z[t + "T"].astype(float) for t in "VC"}
    ix = {t: rigs[t].i for t in "VC"}
    J = lambda t, n, f: H[t][min(max(f, 0), N - 1), ix[t][n]]
    batches = [Batch() for _ in range(N)]
    f = np.arange(N)
    flash = {}                                                           # lights: name -> energy per frame

    # ------------------------------------------------ lightning on Volt
    body = [n for n in rigs["V"].names if n.startswith(("spine", "head", "upperarm", "lowerarm", "hand_", "thigh", "calf", "foot"))]
    rate = np.zeros(N)

    def add_rate(a, b, r0, r1=None):
        a, b = max(a, 0), min(b, N)
        rate[a:b] = np.maximum(rate[a:b], np.linspace(r0, r0 if r1 is None else r1, b - a))
    add_rate(6, e["BURST1"], .4, 2.5)
    add_rate(e["BURST1"], e["BURST1"] + 12, 7, 4)
    add_rate(e["BURST1"] + 12, e["CUT_CINDER"], 4)
    add_rate(e["CUT_ROUND1"], e["CUT_CHARGE"], .16)
    add_rate(e["UPPER"] - 5, e["UPPER"] + 12, 3, 1)
    add_rate(e["CUT_CHARGE"], e["BURST2"], .8, 5)
    add_rate(e["BURST2"], e["BURST2"] + 12, 8, 5)
    add_rate(e["BURST2"] + 12, e["CUT_RISE"], 4)
    add_rate(e["CUT_RUN"], e["SUPER"], 1.5, 4)
    add_rate(e["SUPER"], e["SUPER"] + 26, 5, 1)
    add_rate(e["CUT_WIN"], N, .7)
    live = []
    for k in range(N):
        cutk = cam["cut"][k]
        for _ in range(rng.poisson(rate[k])):
            kind = rng.random()
            live.append([k, int(rng.integers(2, 4)), int(rng.integers(1 << 30)), kind, cutk])
        keep = []
        for born, life, seed, kind, c in live:
            if k - born >= life or c != cutk:
                continue
            keep.append([born, life, seed, kind, c])
            r = np.random.default_rng(seed)
            age = (k - born) / life
            wide = .0055 * (1 - .55 * age)
            arm_focus = rate[k] < 1 and k >= e["CUT_WIN"]
            a = J("V", "hand_r" if arm_focus else body[r.integers(len(body))], k)
            hip = J("V", "pelvis", k)
            if kind < .62:                                                # arcs that leave the body and come back
                b = J("V", "lowerarm_r" if arm_focus else body[r.integers(len(body))], k)
                out = unit((a + b) / 2 - hip + r.normal(size=3) * .35 + [0, 0, .1]) * r.uniform(.12, .42) * (.5 if arm_focus else 1)
                bolt(batches[k], r, a + r.normal(size=3) * .05, b + r.normal(size=3) * .05, wide, .16, out, 1.2)
            elif kind < .85 and not arm_focus:                             # crackles outwards
                d = unit(a - hip + r.normal(size=3) * .5)
                bolt(batches[k], r, a, a + d * r.uniform(.25, .75), wide * .85, .18, None, 2)
            elif hip[2] < 1.25 and not arm_focus:                          # licks the wet floor
                an = r.uniform(0, 2 * np.pi)
                g = np.array([hip[0] + math.cos(an) * r.uniform(.6, 1.5), hip[1] + math.sin(an) * r.uniform(.4, 1.2), .01])
                bolt(batches[k], r, J("V", "foot_l" if r.random() < .5 else "foot_r", k), g, wide, .15, [0, 0, .12], 2)
        live = keep
    # lightning strikes from the sky when he powers up, and streams from the kicking leg
    for c, count in ((e["BURST1"], 2), (e["BURST2"], 5)):
        for q in range(count):
            for d in range(3):
                k = c + q * 2 + d
                r = np.random.default_rng(700 + c + q)
                x = J("V", "spine_03", k)
                bolt(batches[k], r, x + [r.uniform(-2.0, 2.0), r.uniform(.5, 2.5), 6.5], x + r.normal(size=3) * .1, .017 * (1 - .3 * d), .11, None, 4)
    for k in range(e["SUPER"] - 26, e["SUPER"] + 16):
        for q in range(4):
            r = np.random.default_rng(1000 + (k // 2) * 7 + q)
            a, b = J("V", "thigh_r", k), J("V", "foot_r", k)
            u = r.uniform(.1, 1)
            bolt(batches[k], r, a + (b - a) * u * .5, b + r.normal(size=3) * .08, .008, .15, r.normal(size=3) * .22, 1)

    # ------------------------------------------------ hits: star flash, sparks, light
    events = []
    right = np.stack([_axis(cam["quat"], 0), _axis(cam["quat"], 1)], 1)
    hits = [("BLOCK", "C", "hand_l", .55, "guard"), ("FACE", "C", "hand_l", .9, "hit"), ("P1", "V", "hand_r", .7, "hit"), ("P2", "V", "hand_l", .75, "hit"),
            ("P3", "V", "hand_r", .95, "hit"), ("SIDE", "V", "foot_r", 1.25, "kick"), ("UPPER", "V", "hand_l", 1.6, "kick"), ("SUPER", "V", "foot_r", 2.6, "super")]
    for nme, who, joint, size, kind in hits:
        k0 = e[nme]
        vic = "C" if who == "V" else "V"
        if joint.startswith("hand"):                                      # between the knuckles and the face they land on
            hd = ix[vic]["head"]
            end = J(who, joint, k0) * .5 + (H[vic][k0, hd] + T[vic][k0, hd]) / 2 * .5
            if nme == "BLOCK":
                end = J(who, joint, k0) * .6 + J(vic, "lowerarm_l", k0) * .4
        else:
            end = T[who][k0, ix[who]["ball_" + joint[-1]]] * .3 + J(who, joint, k0) * .7
        way = np.array([1.0 if who == "V" else -1.0, 0, 0]) if nme != "UPPER" else np.array([.35, 0, .95])
        pos = end + way * .03 + [0, -.14, 0]
        events.append(dict(name=nme, frame=k0, who=who, pos=pos.tolist(), size=size, kind=kind))
        r = np.random.default_rng(k0)
        hot = BOLT if who == "V" else EMBER
        for d in range(5):                                                # star
            k = k0 + d
            grow = (.55, 1.0, .85, .5, .22)[d]
            for q in range(14):
                an = 2 * np.pi * (q + r.uniform(-.3, .3)) / 14
                L = size * .33 * grow * (1.0 if q % 2 else .5) * r.uniform(.7, 1.2)
                v = right[k, 0] * math.cos(an) + right[k, 1] * math.sin(an)
                batches[k].tube([pos + v * .02, pos + v * L * .45, pos + v * L], np.array([.020, .012, .001]) * size ** .5 * grow, HOT if q % 2 else hot, 5)
        n = int(26 * size + 8)
        v0 = unit(r.normal(size=(n, 3)) * [1, .7, 1] + way * 1.1) * r.uniform(1.5, 7.5, (n, 1)) * (.7 + .3 * size)
        life = r.integers(6, 18, n)
        for d in range(18):
            t = (d + .6) / 30
            for q in np.flatnonzero(life > d):
                at = lambda s: pos + v0[q] * (1 - math.exp(-3.2 * s)) / 3.2 + np.array([0, 0, -4.9]) * s * s
                x0, x1 = at(max(t - .035, 0)), at(t)
                if x1[2] > .01 and k0 + d < N:
                    s = 1 - d / life[q]
                    batches[k0 + d].tube([x0, x1], [.0015, .0055 * (.4 + .6 * s)], (hot if q % 3 else HOT), 4)

    # ------------------------------------------------ rings racing over the floor, chips of concrete
    for nme, who, joint, reach, mat in (("BURST1", "V", "pelvis", 4.2, RING_T), ("ROAR", "C", "pelvis", 3.6, RING_O), ("BURST2", "V", "pelvis", 5.0, RING_T), ("RAGE", "C", "pelvis", 3.4, RING_O),
                                        ("SPLASH", "C", "pelvis", 2.6, RING_O), ("CRASH", "C", "pelvis", 3.4, RING_O)):
        k0 = e[nme]
        c = J(who, joint, k0) * [1, 1, 0]
        events.append(dict(name=nme, frame=k0, who=who, pos=c.tolist(), size=reach / 3, kind="floor"))
        for d in range(13):
            u = (d + 1) / 13
            R = .25 + reach * (1 - (1 - u) ** 2.4)
            t = np.linspace(0, 2 * np.pi, 73)
            if mat == RING_T or nme in ("ROAR", "RAGE"):
                batches[k0 + d].tube(np.stack([c[0] + R * np.cos(t), c[1] + R * np.sin(t), 0 * t + .02], -1), .030 * (1 - u) ** 1.4 + .001, mat, 5)
        r = np.random.default_rng(k0 + 5)
        n = 34
        an = r.uniform(0, 2 * np.pi, n)
        v0 = np.stack([np.cos(an) * r.uniform(.6, 2.8, n), np.sin(an) * r.uniform(.4, 2.0, n), r.uniform(1.4, 4.2, n)], -1)
        p0 = c + np.stack([np.cos(an) * .4, np.sin(an) * .35, 0 * an + .03], -1)
        sz = r.uniform(.008, .030, n)
        for d in range(24):
            t = d / 30
            for q in range(n):
                x = p0[q] + v0[q] * t + np.array([0, 0, -4.9]) * t * t
                if x[2] > .01 and k0 + d < N:
                    s = unit(r.normal(size=3)) * sz[q]
                    batches[k0 + d].tube([x - s, x - s * .4, x + s * .5, x + s], np.array([.2, .8, .7, .15]) * sz[q], CHIP, 5)

    mats = [glow("MAT_FX_Bolt", rgb("#35ffe4"), 11), glow("MAT_FX_Hot", rgb("#ffe9bd"), 16), glow("MAT_FX_Ember", rgb("#ff6a12"), 13),
            glow("MAT_FX_RingTeal", rgb("#25ffdc"), 6), glow("MAT_FX_RingOrange", rgb("#ff6010"), 6), paint("MAT_FX_Chip", rgb("#5c6070"), .8)]
    made = 0
    for k, B in enumerate(batches):
        if not B.f:
            continue
        me = bpy.data.meshes.new(f"FX_{k:04d}")
        me.from_pydata(np.concatenate(B.v).tolist(), [], B.f)
        for m in mats:
            me.materials.append(m)
        me.polygons.foreach_set("material_index", np.array(B.m, np.int32))
        o = bpy.data.objects.new(me.name, me)
        coll.objects.link(o)
        only(o, k)
        o.visible_shadow = o.visible_diffuse = False
        made += 1

    # ------------------------------------------------ rocks that lift off the floor around Volt
    stone = paint("MAT_Rock", rgb("#4d5160"), .8, 0, .6, 6.0)
    for q in range(26):
        r = np.random.default_rng(40 + q)
        v, fc = _ball()
        s = r.uniform(.015, .045) if q > 4 else r.uniform(.045, .075)
        v = v * (1 + .28 * np.sin(v @ r.normal(size=(3, 3)) * 2.2).sum(1, keepdims=True) * .5) * s * r.uniform(.65, 1.2, 3)
        o = bl.mesh(f"SM_Rock_{q:02d}", v, fc, mat=stone, coll=coll, smooth=False)
        loc = np.zeros((N, 3)) + [0, 0, -9]
        for k0, k1 in ((e["BURST1"], e["CUT_CINDER"]), (e["BURST2"], e["CUT_RISE"])):
            c = J("V", "pelvis", k0) * [1, 1, 0]
            side = 1 if q % 2 else -1                                     # beside and behind him, never in front of his face
            an = (0 if side > 0 else np.pi) + side * r.uniform(-.55, 1.0)
            R, top = r.uniform(.95, 1.9), r.uniform(.12, 1.25)
            t = np.arange(k1 - k0) / 30
            up = top * (1 - np.exp(-t * r.uniform(2.5, 6))) + .05 * np.sin(t * 2.4 + q) - .05 * math.sin(q)
            loc[k0:k1] = np.stack([c[0] + R * math.cos(an) + 0 * t, c[1] + R * math.sin(an) * .8 + .1 + 0 * t, up], -1)
        for i in range(3):
            curve(o, "location", loc[:, i], i, how="CONSTANT" if False else "LINEAR")
            curve(o, "rotation_euler", f / 30 * r.uniform(-1.6, 1.6) + r.uniform(0, 6), i)
        fc_hide = np.where(loc[:, 2] < -5, 1.0, 0.0)
        curve(o, "hide_render", fc_hide, how="CONSTANT")
        curve(o, "hide_viewport", fc_hide, how="CONSTANT")

    # ------------------------------------------------ power levels, lights
    flick = np.random.default_rng(5).uniform(.7, 1.3, N)

    def level(*pts):
        x, y = zip(*pts)
        return np.interp(f, x, y)
    B1, B2, SU = e["BURST1"], e["BURST2"], e["SUPER"]
    pv = level((0, .2), (B1 - 1, .8), (B1, 5), (B1 + 14, 2.4), (e["CUT_CINDER"] - 1, 2.2), (e["CUT_CINDER"], .5), (e["UPPER"] - 8, .5), (e["UPPER"], 3), (e["UPPER"] + 25, .7),
               (e["CUT_CHARGE"], .8), (B2 - 1, 2.6), (B2, 7), (B2 + 12, 3.4), (e["CUT_RUN"], 3.0), (SU - 1, 4.5), (SU, 9), (SU + 30, 1.6), (e["CUT_WIN"], .9), (N, .8))
    pc = level((0, .5), (e["CUT_CINDER"], .6), (e["ROAR"] - 1, 1.2), (e["ROAR"], 5), (e["ROAR"] + 16, 2.2), (e["CUT_ROUND1"] - 1, 2), (e["CUT_ROUND1"], .8), (e["CUT_RISE"], 1.0),
               (e["RAGE"] - 1, 1.6), (e["RAGE"], 4.5), (e["RAGE"] + 10, 3.2), (SU, 3.0), (SU + 40, .6), (e["CRASH"], .3), (N, .1))
    for tag, p, col in (("V", pv, rgb("#2dffe0")), ("C", pc, rgb("#ff6a1c"))):
        m = bpy.data.materials[f"MAT_{'volt' if tag == 'V' else 'cinder'}_body"]
        curve(m.node_tree, 'nodes["POWER"].outputs[0].default_value', p * flick * .8)
        for nme, off, gain in (("Back", (0, .55, .45), 26), ("Floor", (0, -.45, -.55), 9)):
            L = bpy.data.lights.new(f"LGT_{tag}_{nme}", "POINT")
            L.color, L.shadow_soft_size = col[:3], .18
            o = bpy.data.objects.new(L.name, L)
            coll.objects.link(o)
            o.visible_camera = o.visible_glossy = False
            x = H[tag][:, ix[tag]["pelvis"]] + np.array(off)
            x[:, 2] = np.where(x[:, 2] > -20, np.maximum(x[:, 2], .16), x[:, 2])
            for i in range(3):
                curve(o, "location", x[:, i], i)
            curve(L, "energy", np.maximum(p - .45, 0) * gain * flick * (x[:, 2] > -20))
    L = bpy.data.lights.new("LGT_Hit", "POINT")
    L.shadow_soft_size = .12
    o = bpy.data.objects.new("LGT_Hit", L)
    coll.objects.link(o)
    o.visible_camera = o.visible_glossy = False
    en, where, tint = np.zeros(N), np.zeros((N, 3)), np.ones((N, 3))
    for ev in events:
        k0 = ev["frame"]
        for d in range(9):
            if k0 + d < N and ev["kind"] != "floor":
                en[k0 + d] = 160 * ev["size"] * math.exp(-d / 2.4)
        where[k0:] = np.array(ev["pos"]) + [0, -.25, .05]
        tint[k0:] = rgb("#a8fff4")[:3] if ev["who"] == "V" else rgb("#ffb066")[:3]
    curve(L, "energy", en)
    for i in range(3):
        curve(o, "location", where[:, i], i, how="CONSTANT")
        curve(L, "color", tint[:, i], i, how="CONSTANT")
    sky = bpy.data.lights.new("LGT_Strike", "AREA")
    sky.size, sky.color = 6, rgb("#b9fff6")[:3]
    o = bpy.data.objects.new("LGT_Strike", sky)
    coll.objects.link(o)
    o.location = (0, 1.5, 7)
    o.visible_camera = o.visible_glossy = False
    en = np.zeros(N)
    for k0, g in ((B1, 1500), (B2, 3200), (SU, 4200)):
        for d, a in enumerate((1, .35, .8, .3, .5, .2, .1, .05)):
            en[k0 + d] = g * a
    curve(sky, "energy", en)

    # ------------------------------------------------ faces
    def bump(*spans):
        """(start, full by, hold until, gone by, amount)"""
        y = np.zeros(N)
        for a, b, c, d, g in spans:
            y = np.maximum(y, np.interp(f, [a, b, c, d], [0, g, g, 0]))
        return y
    F_, S_, U_ = e["FACE"], e["SIDE"], e["UPPER"]
    faces = dict(
        V=dict(angry=np.maximum(.55, bump((0, B1, e["CUT_CINDER"], e["CUT_CINDER"] + 1, .95), (e["CUT_CHARGE"], B2, e["CUT_WIN"] - 1, e["CUT_WIN"] + 20, 1))) - .35 * (f >= e["CUT_WIN"]),
               shout=bump((B1 - 4, B1, B1 + 14, B1 + 26, .75), (e["P1"] - 4, e["P1"], e["P3"] + 4, e["P3"] + 10, .45), (S_ - 5, S_, S_ + 8, S_ + 14, .8), (U_ - 5, U_, U_ + 16, U_ + 28, .95),
                          (B2 - 8, B2, B2 + 20, B2 + 34, 1), (SU - 34, SU - 10, SU + 26, SU + 44, 1)),
               pain=bump((F_ - 1, F_ + 1, F_ + 12, F_ + 24, 1), (e["BLOCK"] - 2, e["BLOCK"], e["BLOCK"] + 5, e["BLOCK"] + 10, .4)),
               blink=bump(*[(k, k + 2, k + 2, k + 5, 1) for k in (60, 176, 214, 366, 492, 765, 800)])),
        C=dict(angry=np.where(f < SU, .85, 0),
               shout=bump((e["ROAR"] - 5, e["ROAR"], e["CUT_ROUND1"] - 14, e["CUT_ROUND1"], 1), (e["BLOCK"] - 5, e["BLOCK"], e["BLOCK"] + 6, e["BLOCK"] + 11, .7), (F_ - 5, F_, F_ + 8, F_ + 16, .8),
                          (e["ROUND"] - 9, e["ROUND"], e["ROUND"] + 5, e["ROUND"] + 12, .9), (e["RAGE"] - 5, e["RAGE"], SU - 1, SU, 1)),
               pain=bump((e["P1"] - 1, e["P1"] + 1, S_ + 14, S_ + 30, .85), (U_ - 1, U_ + 1, e["CUT_CHARGE"] - 1, e["CUT_CHARGE"], 1), (SU - 1, SU + 1, e["CRASH"] + 8, e["CRASH"] + 22, 1)),
               blink=bump(*[(k, k + 2, k + 2, k + 5, 1) for k in (160, 204, 286, 372)], (e["CRASH"], e["CRASH"] + 6, N, N + 1, .95), (e["SPLASH"], e["SPLASH"] + 3, e["CUT_CHARGE"] - 1, e["CUT_CHARGE"], .9))))
    for tag in "VC":
        for ob in arms[tag].children_recursive:
            sk = ob.data.shape_keys if ob.type == "MESH" else None
            if sk:
                for nme, y in faces[tag].items():
                    if nme in sk.key_blocks:
                        curve(sk, f'key_blocks["{nme}"].value', np.clip(y, 0, 1))
    json.dump(dict(events=events, power_v=pv.tolist(), power_c=pc.tolist(), rate=rate.tolist()), open(os.path.join(BUILD, "effects.json"), "w"))
    print("effects:", made, "frames with effects,", len(events), "events")


def only(o, k):
    """Shows an object on film frame k only."""
    ad = o.animation_data_create()
    ad.action = bpy.data.actions.new("AN_" + o.name)
    for path in ("hide_render", "hide_viewport"):
        fc = ad.action.fcurve_ensure_for_datablock(o, path)
        fc.keyframe_points.add(3)
        for p, (x, y) in zip(fc.keyframe_points, ((k, 1), (k + 1, 0), (k + 2, 1))):
            p.co, p.interpolation = (x, y), "CONSTANT"


def _axis(q, i):
    from mocap import qrot
    v = np.zeros(3)
    v[i] = 1
    return qrot(q, v)


def _ball():
    """A rough 42-point ball."""
    import bmesh
    b = bmesh.new()
    bmesh.ops.create_icosphere(b, subdivisions=2, radius=1)
    v = np.array([x.co[:] for x in b.verts])
    fc = [[x.index for x in p.verts] for p in b.faces]
    b.free()
    return v, fc
