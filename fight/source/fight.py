"""The choreography: who does what, when, and where the camera is. This is the file to edit to change the fight!

All times are "story seconds". Slow motion and hit-freezes are added at the end (see SPEED), so moves can be planned
at normal speed. Run `python3 fight.py` to work out the whole performance (a few seconds) -> build/fight.npz + fight.json"""
import json
import os
import numpy as np
from mocap import qaxis, qmul, qrot, slerp
from rig import BUILD, HZ, Rig, dangle, ground, knock, lean, plant, pulse, shake, sink, smooth_path, track, unit

FPS = 30
END = 23.3

# ---------------------------------------------------------------- the important moments
BLOCK, FACE = 8.00, 8.62                          # Cinder's hook is blocked, his next punch lands
P1, P2, P3, SIDE = 9.62, 9.90, 10.05, 10.74       # Volt answers: right, left, right, side kick
ROUND, UPPER, SPLASH = 12.15, 12.66, 13.72        # Cinder's roundhouse misses, Volt's uppercut launches him, he lands
CUT_ROUND1, CUT_CINDER, CUT_CHARGE, CUT_RISE, CUT_RUN, SUPER, CRASH, CUT_WIN = 5.1, 2.9, 14.5, 16.4, 17.62, 18.65, 19.72, 20.7
BURST1, ROAR, BURST2, RAGE = .95, 3.75, 15.35, 17.12  # power flares

# freeze = output frames to hold on a hit; slow = (from, to, speed)
FREEZE = [(BLOCK, 3), (FACE, 5), (P1, 2), (P2, 2), (P3, 3), (SIDE, 6), (UPPER, 8), (SUPER, 12), (CRASH, 2)]
SLOW = [(UPPER, UPPER + .36, .38), (SUPER - .36, SUPER, .34), (SUPER, SUPER + .62, .36), (SUPER + .62, SUPER + .8, .7)]

# ---------------------------------------------------------------- hand-made poses (left, front, up)
READY = dict(hips=(0, 4, 0), chest=(0, 4, 0), arm_l=((.35, .1, -.95), (.15, .45, -.85)), arm_r=((-.35, .1, -.95), (-.15, .45, -.85)),
             leg_l=((.16, .05, -1), (.05, -.08, -1)), leg_r=((-.16, .05, -1), (-.05, -.08, -1)), foot_l=15, foot_r=-15)
# the pose from the reference picture
STANCE = dict(hips=(-6, 6, 0), chest=(8, 8, -3), head=(8, -6, 0), snap=.07, shrug=4,
              arm_l=((.80, .52, -.30), (.30, .55, .78)), hand_l=((.05, .22, 1), (-.10, -1, .22)),
              arm_r=((-.72, -.30, -.70), (-.50, .82, .10)), hand_r=((-.50, .85, .12), (-.35, .1, -.9)),
              leg_l=((.66, .50, -.62), (.42, .10, -.90)), leg_r=((-.70, .42, -.52), (-.02, -.12, -1)), foot_l=28, foot_r=-42)
COIL = dict(hips=(0, 24, 0), chest=(0, 24, 0), head=(0, -6, 0), shrug=8,
            arm_l=((.55, .10, -.85), (-.35, .75, .10)), arm_r=((-.55, .10, -.85), (.35, .75, .10)),
            leg_l=((.50, .62, -.60), (.10, -.35, -.93)), leg_r=((-.50, .62, -.60), (-.10, -.35, -.93)), foot_l=25, foot_r=-25)
ROARING = dict(hips=(0, 2, 0), chest=(0, -10, 0), head=(0, -4, 0), shrug=14, snap=.10,
               arm_l=((.80, -.10, -.62), (.42, .55, -.28)), arm_r=((-.80, -.10, -.62), (-.42, .55, -.28)),
               leg_l=((.55, .34, -.78), (.08, -.16, -1)), leg_r=((-.55, .34, -.78), (-.08, -.16, -1)), foot_l=32, foot_r=-32)
CHARGE = dict(STANCE, chest=(4, 10, 0), arm_l=((.60, .10, -.80), (.35, .80, .05)), arm_r=((-.60, .10, -.80), (-.35, .80, .05)), hand_l=((.35, .8, .1), (.2, .1, -.9)))
PROUD = dict(hips=(10, -2, 0), chest=(12, -5, 0), head=(-6, 3, 0), arm_l=((.30, -.05, -.95), (.12, .30, -.95)),
             arm_r=((-.55, .42, -.70), (.12, .62, .78)), hand_r=((.05, .35, .94), (-.35, .85, -.35)),
             leg_l=((.20, .10, -1), (.05, -.05, -1)), leg_r=((-.22, .02, -1), (-.08, -.08, -1)), foot_l=20, foot_r=-28)

GUARD_V = dict(clip="14_02", aim=(13.95, "chest"), to=-42)            # boxing guard with the chest towards the camera
GUARD_C = dict(clip="144_20", mirror=True, aim=(2.45, "chest"), to=-138)


def bounce(a, b, c0, c1, beat=.62):
    """Plays a short piece of guard forwards and backwards so the fighter keeps bouncing."""
    k = max(1, int(round((b - a) / beat)))
    return [(a + (b - a) * j / k, c0 if j % 2 == 0 else c1) for j in range(k + 1)]


# sliding along the floor: (when, how far in x, how long)
SLIDE_V = [(BLOCK, -.14, .30), (FACE, -.52, .45)]
SLIDE_C = [(P1, .07, .20), (P2, .07, .2), (P3, .12, .25), (SIDE, .95, .60)]


def slid(slides, t):
    out = np.zeros_like(np.asarray(t, float))
    for a, d, n in slides:
        u = np.clip((t - a) / n, 0, 1)
        out = out + d * (1 - (1 - u) ** 2.6)
    return out


def volt_moves():
    return [
        dict(poses=[(0, 0, dict(READY, face=-96)), (.55, .40, dict(COIL, face=-92)), (BURST1, .28, dict(STANCE, face=-90))], pin=(0, 0, 0)),
        GUARD_V | dict(map=bounce(CUT_ROUND1 - .03, 7.55, 13.72, 14.42), pin=(5.3, -1.08, 0), blend=0, still=False),
        dict(clip="144_07", map=[(7.62, 1.0), (BLOCK, 1.36), (8.22, 1.55)], aim=(1.36, "chest"), to=-40, blend=.2),
        GUARD_V | dict(map=[(8.28, 13.72), (8.9, 14.42), (9.18, 14.3)], blend=.2),
        dict(clip="14_02", map=[(9.2, 12.62), (P1, 13.04), (P2, 13.30), (P3, 13.45), (10.22, 13.60)], aim=(13.30, "hand_l"), to=-4,
             pin=(P2, .44, -.08, "hand_l"), blend=.22),
        dict(clip="135_11", map=[(10.2, 2.42), (SIDE, 2.89), (11.15, 3.25)], aim=(2.89, "foot_r"), to=0, pin=(SIDE, .58, .0, "foot_r"), blend=.2),
        GUARD_V | dict(map=[(11.12, 13.72), (11.75, 14.42)], blend=.28),
        dict(clip="144_20", map=[(11.72, 8.32), (ROUND - .04, 8.95), (12.36, 9.05)], aim=(8.9, "chest"), to=-45, pin=(ROUND, .05, .08), blend=.3),
        dict(clip="13_17", mirror=True, map=[(12.30, 10.78), (UPPER, 11.03), (12.95, 11.14), (13.5, 11.35)], aim=(11.05, "hand_l"), to=0,
             pin=(UPPER, .84, .02, "hand_l"), blend=.26),
        GUARD_V | dict(map=[(13.5, 13.8), (14.4, 14.4)], blend=.35),
        dict(poses=[(CUT_CHARGE - .03, 0, dict(CHARGE, face=-28)), (15.1, .5, dict(COIL, face=-28)), (BURST2, .22, dict(STANCE, face=-25))],
             pin=(CUT_CHARGE, -1.6, 0), blend=0),
        dict(clip="09_01", map=[(CUT_RUN - .05, .32), (18.05, .98)], aim=(.8, "chest"), to=0, pin=(18.05, -2.45, 0), blend=0),
        dict(clip="75_16", map=[(18.0, 3.34), (SUPER, 4.06), (19.45, 4.62)], aim=(4.05, "foot_r"), to=0, pin=(SUPER, .26, -.03, "foot_r"), blend=.16),
        GUARD_V | dict(map=[(19.4, 13.8), (20.6, 14.3)], blend=.35),
        dict(poses=[(CUT_WIN - .03, 0, dict(READY, face=-62)), (21.7, .55, dict(PROUD, face=-74))], pin=(CUT_WIN, 0, 0), blend=0),
    ]


def cinder_moves():
    return [
        dict(poses=[(0, 0, dict(COIL, face=-90)), (ROAR - .25, .5, dict(COIL, face=-90)), (ROAR, .24, dict(ROARING, face=-88))], pin=(0, 0, 0)),
        GUARD_C | dict(map=bounce(CUT_ROUND1 - .03, 7.35, 2.35, 3.1, .7), pin=(5.3, 1.10, 0), blend=0),
        dict(clip="14_02", mirror=True, map=[(7.35, 14.40), (7.78, 14.78), (BLOCK, 14.95), (8.15, 15.02)], aim=(14.95, "hand_l"), to=180,
             pin=(BLOCK, -.40, -.18, "hand_l"), blend=.25),
        dict(clip="14_02", mirror=True, map=[(8.16, 8.12), (8.42, 8.30), (FACE, 8.45), (8.95, 8.75)], aim=(8.45, "hand_l"), to=180,
             pin=(FACE, -.74, -.18, "hand_l"), blend=.18),
        GUARD_C | dict(map=[(8.95, 2.35), (9.6, 2.9), (10.3, 2.4), (11.3, 3.0)], blend=.3, pin=(9.5, .60, 0)),
        dict(clip="135_07", mirror=True, map=[(11.35, .36), (11.93, .78), (ROUND, .98), (12.62, 1.36), (12.8, 1.45)], aim=(.98, "foot_l"), to=180,
             pin=(ROUND, 1.12, 0), blend=.3),
        dict(clip="90_18", map=[(UPPER, .62), (13.0, .74), (13.4, .92), (SPLASH, 1.06), (14.1, 1.3)], aim=(.45, "chest"), to=180, blend=.12,
             glide=[(UPPER, 0, 0), (13.0, .42, 0), (SPLASH, 1.35, 0), (14.2, 1.75, 0)],
             z=[(UPPER, 1.02), (12.85, 1.45), (13.10, 1.68), (13.35, 1.42), (SPLASH, .17), (13.84, .27), (13.98, .16)]),
        dict(clip="140_08", map=[(CUT_RISE - .03, 4.42), (16.9, 5.0), (17.1, 5.2)], aim=(5.2, "chest"), to=-150, pin=(16.9, 0, 0), blend=0),
        dict(poses=[(16.86, 0, dict(COIL, face=-140)), (RAGE, .20, dict(ROARING, face=-138))], pin=(RAGE, 0, 0), blend=.2),
        dict(clip="09_01", mirror=True, map=[(CUT_RUN - .05, .30), (18.16, 1.10)], aim=(.8, "chest"), to=180, pin=(18.16, .95, 0), blend=0),
        dict(clip="14_02", mirror=True, map=[(18.12, 14.55), (SUPER - .05, 14.84), (SUPER + .1, 14.90)], aim=(14.95, "hand_l"), to=180,
             pin=(SUPER, .50, 0), glide=[(18.12, .55, 0), (SUPER, 0, 0)], blend=.18),
        dict(clip="90_13", map=[(SUPER, 4.24), (18.95, 4.44), (19.4, 4.78), (CRASH, 5.06), (20.2, 5.5)], aim=(4.2, "chest"), to=180, blend=.10,
             glide=[(SUPER, 0, 0), (19.2, 1.0, 0), (CRASH, 1.75, 0), (20.3, 2.15, 0)],
             lift=[(SUPER, 0), (19.0, .22), (19.35, .15), (CRASH, 0)]),
    ]


# contacts: (second, attacker, arm or leg + side, victim, joint, offset from that joint in metres)
CONTACTS = [(BLOCK, "C", "arm_l", "V", "lowerarm_l", (.10, -.02, .10)), (FACE, "C", "arm_l", "V", "head", (.17, -.04, .05)),
            (P1, "V", "arm_r", "C", "head", (-.20, -.03, .07)), (P2, "V", "arm_l", "C", "head", (-.19, -.03, .06)),
            (P3, "V", "arm_r", "C", "head", (-.20, -.02, .04)), (SIDE, "V", "leg_r", "C", "spine_02", (-.24, 0, .02)),
            (UPPER, "V", "arm_l", "C", "head", (-.12, -.02, -.07)), (SUPER, "V", "leg_r", "C", "spine_03", (-.24, -.02, .10))]
CHAIN = {"arm": ("upperarm", "lowerarm", "hand"), "leg": ("thigh", "calf", "foot")}


def pinned(moves, slides):
    """Pins are given as final positions; the slides are added afterwards, so take them out here."""
    for m in moves:
        if m.get("pin"):
            t, x, *r = m["pin"]
            m["pin"] = (t, x - float(slid(slides, np.array(t))), *r)
    return moves


def perform():
    V, C = Rig("volt"), Rig("cinder", .93)
    st = np.arange(int(round(END * HZ)) + 1) / HZ
    out = {}
    for tag, rig, moves, slides, loose in (("V", V, volt_moves(), SLIDE_V, [(8.6, 9.0), (18.0, 19.3)]),
                                           ("C", C, cinder_moves(), SLIDE_C, [(UPPER - .02, 16.95), (SUPER - .1, END)])):
        D, P = track(rig, END, pinned(moves, slides))
        for m in moves:
            if "lift" in m:
                a, b = m["lift"][0][0], m["lift"][-1][0]
                P[:, 2] += np.where((st >= a) & (st <= b), smooth_path(m["lift"], st), 0)
        plant(rig, D, P, loose)
        P[:, 0] += slid(slides, st)
        out[tag] = (rig, D, P)

    # ---- alive while posing: breathing and trembling with power
    y = [0, 1.0, 0]
    D, P = out["V"][1:]
    br = np.sin(st * 2 * np.pi * .55) * pulse(st, [(1.2, 0), (1.5, 1), (2.9, 1), (2.91, 0), (20.9, 0), (21.6, 1)])
    tense = pulse(st, [(.2, 0), (.6, 1), (.95, 1), (1.25, .15), (2.9, .15), (2.91, 0), (14.4, 0), (14.5, .6), (15.3, 1), (15.7, .4), (16.5, .3), (16.51, 0)])
    rng = np.random.default_rng(4)
    noise = lambda k: np.convolve(rng.normal(size=len(st) + 4), np.ones(5) / 5, "valid") * k
    lean(V, D, ("spine_02", "spine_03"), [1.0, 0, 0], br * -.03 + noise(.022) * tense)
    lean(V, D, ("spine_01", "neck_01"), y, noise(.018) * tense)
    # ---- V gets hit
    push = knock(st, [(BLOCK, -.16), (FACE, -.75)], .05, .42)
    lean(V, D, ("spine_01", "spine_02", "spine_03", "neck_01"), y, push * .8 + shake(st, [(FACE, .06)]))
    lean(V, D, ("neck_01", "head"), [0, 0, 1.0], knock(st, [(FACE, .75)], .05, .35))
    # extra depth in the duck so the kick clearly misses
    sink(V, D, P, pulse(st, [(11.75, 0), (12.02, .10), (12.28, .12), (12.55, 0)]))
    D, P = out["C"][1:]
    tense = pulse(st, [(2.9, .5), (3.6, 1), (4.0, 1), (4.6, .5), (5.1, .4), (5.11, 0), (16.4, .5), (17.0, 1), (17.6, 1), (17.63, 0)])
    lean(C, D, ("spine_02", "spine_03"), [1.0, 0, 0], noise(.03) * tense)
    push = knock(st, [(P1, .30), (P2, .30), (P3, .42)], .04, .36)
    lean(C, D, ("spine_02", "spine_03", "neck_01"), y, push * .9 + shake(st, [(P3, .05)]))
    lean(C, D, ("neck_01", "head"), [0, 0, 1.0], knock(st, [(P1, -.45), (P2, .55), (P3, -.60)], .035, .28))
    fold = knock(st, [(SIDE, 1)], .07, .55)                              # folds over the foot in his belly
    lean(C, D, ("spine_01", "spine_02", "spine_03", "neck_01"), y, -.95 * fold)
    sink(C, D, P, .13 * fold)
    snap = knock(st, [(UPPER, 1)], .05, .5)
    lean(C, D, ("neck_01", "head"), y, .75 * snap)
    lean(C, D, ("neck_01", "head"), y, .5 * knock(st, [(SUPER, 1)], .05, .5))
    # flying backwards from the uppercut: chest up, back arched, arms trailing behind
    fly = pulse(st, [(UPPER, 0), (UPPER + .22, 1), (13.3, 1), (SPLASH - .02, .0)])
    C.turn(D, "pelvis", qaxis(np.array([0, 1.0, 0]), .52 * fly))
    lean(C, D, ("spine_01", "spine_02", "spine_03"), y, .55 * fly)
    lean(C, D, ("neck_01", "head"), y, .35 * fly)
    C.aim(D, "upperarm_l", "lowerarm_l", [-.62, -.42, .66], [-.80, -.10, .55], fly * .9)
    C.aim(D, "upperarm_r", "lowerarm_r", [-.35, .55, .75], [-.75, .15, .62], fly * .9)

    # ---- fists and feet really touch
    for t, a, limb, v, joint, off in CONTACTS:
        rig, D, P = out[a]
        vr, vD, vP = out[v]
        k = int(round(t * HZ))
        H, _ = vr.fk(vD[k:k + 1], vP[k:k + 1])
        goal = H[0, vr.i[joint]] + np.array(off) * [1 if a == "V" else 1, 1, 1]
        n, sd = limb.split("_")
        chain = tuple(f"{x}_{sd}" for x in CHAIN[n])
        h, _ = rig.fk(D[k:k + 1], P[k:k + 1])
        gap = np.linalg.norm(goal - h[0, rig.i[chain[2]]])
        amt = pulse(st, [(t - .11, 0), (t, 1), (t + .05, 1), (t + .20, 0)])
        rig.reach(D, P, chain, np.repeat(goal[None], len(st), 0), amt)
        h, _ = rig.fk(D[k:k + 1], P[k:k + 1])
        left = np.linalg.norm(goal - h[0, rig.i[chain[2]]])
        print(f"  {t:5.2f}s {a} {limb}: pulled {gap * 100:4.0f} cm, still {left * 100:3.0f} cm off. target {goal.round(2)}")

    # ---- fingers
    rig, D, P = out["V"]
    open_l = pulse(st, [(0, .5), (.5, .95), (.8, .95), (1.0, .16), (2.9, .2), (2.92, .9), (15.15, 1), (15.35, .14), (17.55, .2), (17.6, .95), (20.6, .9), (20.68, .45)])
    rig.fingers(D, "l", open_l)
    rig.fingers(D, "r", pulse(st, [(0, .6), (.5, 1), (20.6, 1), (20.68, .5), (21.3, 1)]))
    rig, D, P = out["C"]
    claw = pulse(st, [(3.4, .95), (3.75, .45), (5.0, .5), (5.1, .9), (12.6, .9), (12.8, .3), (16.95, .6), (17.12, .45), (17.55, .5), (17.63, .95), (18.6, 1), (18.8, .25)])
    rig.fingers(D, "l", claw)
    rig.fingers(D, "r", claw)

    for tag, chains in (("V", [["tail_fl"], ["tail_sl"], ["tail_bl"], ["tail_br"], ["tail_sr"], ["tail_fr"]]),
                        ("C", [["sash_a_1", "sash_a_2"], ["sash_b_1", "sash_b_2"]])):
        rig, D, P = out[tag]
        low = ground(rig, D, P)
        print(f"  {tag}: lowest point before floor fix {low.min():.3f} m at {st[low.argmin()]:.2f}s")
        dangle(rig, D, P, chains, legs=.105 if tag == "V" else .15)
    # off stage
    for tag, spans in (("V", [(CUT_CINDER, CUT_ROUND1), (CUT_RISE, CUT_RUN)]), ("C", [(0, CUT_CINDER), (CUT_CHARGE, CUT_RISE)])):
        for a, b in spans:
            on = (st >= a - 1e-6) & (st < b - 1e-6)
            out[tag][2][on, 2] -= 60
    return st, out


# ---------------------------------------------------------------- story time -> film frames
def film_clock():
    t, clock = 0.0, []
    cuts = [CUT_CINDER, CUT_ROUND1, CUT_CHARGE, CUT_RISE, CUT_RUN, CUT_WIN]
    held = set()
    while t < END - 1e-6:
        clock.append(t)
        sp = 1.0
        for a, b, s in SLOW:
            if a - 1e-6 <= t < b - 1e-6:
                sp = s
        step = sp / FPS
        nxt = t + step
        for c, n in FREEZE:
            if c not in held and t < c <= nxt + 1e-9:                    # land exactly on the hit, then hold it
                held.add(c)
                clock += [c + .010 * (j / n) for j in range(n)]
                nxt = c + .012
                break
        else:
            for c in cuts:
                if t < c - 1e-6 and nxt > c:                             # cuts fall exactly on a frame
                    nxt = c
        t = nxt
    return np.array(clock)


def at_film(clock, D, P):
    x = clock * HZ
    a = np.minimum(np.floor(x + 1e-6).astype(int), len(D) - 2)
    u = np.clip(x - a, 0, 1)
    return slerp(D[a], D[a + 1], u[:, None, None]), P[a] * (1 - u[:, None]) + P[a + 1] * u[:, None]


def main():
    st, out = perform()
    clock = film_clock()
    data = dict(clock=clock)
    for tag in "VC":
        rig, D, P = out[tag]
        d, p = at_film(clock, D, P)
        # never blend across a cut or an entrance
        for c in (CUT_CINDER, CUT_ROUND1, CUT_CHARGE, CUT_RISE, CUT_RUN, CUT_WIN):
            k = np.flatnonzero((clock < c - 1e-6) & (clock > c - 1 / HZ - 1e-6))
            j = int(round(c * HZ)) - 1
            for q in k:
                d[q], p[q] = D[j], P[j]
        data[tag + "D"], data[tag + "P"] = d.astype(np.float32), p.astype(np.float32)
        H, T = rig.fk(d, p)
        data[tag + "H"], data[tag + "T"] = H.astype(np.float32), T.astype(np.float32)
    np.savez_compressed(os.path.join(BUILD, "fight.npz"), **data)
    fr = lambda s: int(np.searchsorted(clock, s - 1e-6))
    names = "BLOCK FACE P1 P2 P3 SIDE ROUND UPPER SPLASH SUPER CRASH BURST1 ROAR BURST2 RAGE CUT_CINDER CUT_ROUND1 CUT_CHARGE CUT_RISE CUT_RUN CUT_WIN".split()
    ev = {n: fr(globals()[n]) for n in names}
    ev["FRAMES"] = len(clock)
    json.dump(ev, open(os.path.join(BUILD, "fight.json"), "w"), indent=1)
    print("film:", len(clock), "frames =", round(len(clock) / FPS, 1), "s", ev)


if __name__ == "__main__":
    main()
