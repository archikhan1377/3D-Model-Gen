"""The skeleton, and the solver that turns a simple pose description into bone positions.

Characters face -Y, stand on Z = 0, and their left side is +X. Poses use friendlier directions:
(forward, left, up). The solver works out elbows and knees by itself (this is called inverse kinematics)."""
import numpy as np
from kit import *
from scipy.ndimage import gaussian_filter1d

FINGERS = ("index", "middle", "ring", "pinky")


def joints(kind):
    """Joint positions of the left half at rest (arms 45 degrees down)."""
    if kind == "hero":
        J = dict(hips=(0, .005, .97), spine1=(0, .005, 1.07), spine2=(0, .008, 1.19), chest=(0, .010, 1.31),
                 neck=(0, .022, 1.495), head=(0, .012, 1.570), top=(0, .0, 1.825),
                 clav=(.025, -.01, 1.465), shoulder=(.185, .012, 1.455), hip=(.095, .005, .925),
                 knee=(.112, -.008, .505), ankle=(.122, .028, .105), ball=(.130, -.105, .022), toe=(.134, -.185, .022))
        up, fore, hand = .285, .255, 1.0
    else:                                                # the rival: taller, much wider, longer arms
        J = dict(hips=(0, .005, 1.02), spine1=(0, .008, 1.13), spine2=(0, .012, 1.27), chest=(0, .014, 1.41),
                 neck=(0, .010, 1.62), head=(0, -.02, 1.705), top=(0, -.03, 1.97),
                 clav=(.03, -.01, 1.575), shoulder=(.255, .012, 1.565), hip=(.115, .005, .975),
                 knee=(.140, -.008, .535), ankle=(.155, .028, .115), ball=(.165, -.115, .026), toe=(.170, -.200, .026))
        up, fore, hand = .325, .295, 1.38
    J = {k: np.array(v, float) for k, v in J.items()}
    d = np.array([np.cos(np.pi / 4), 0, -np.sin(np.pi / 4)])       # direction of the resting arm
    J["elbow"] = J["shoulder"] + d * up
    J["wrist"] = J["elbow"] + d * fore
    palm = np.array([d[2], 0, -d[0]])                              # the way the palm faces
    fwd = np.array([0, -1., 0])
    J["arm_dir"], J["palm"], J["hand_scale"] = d, palm, hand
    h = lambda along_, side, out: J["wrist"] + hand * (d * along_ + fwd * side - palm * out)
    J["knuckles"] = h(.092, 0, 0)
    for i, (n, side, L) in enumerate(zip(FINGERS, (.031, .0105, -.010, -.0295), (.078, .086, .080, .063))):
        base = np.array([.092 - .004 * abs(i - 1), side])
        fan = np.radians((5, 1, -3, -8)[i])
        for k, s in enumerate((0, .46, .76, 1.0)):
            J[f"{n}{k}"] = h(base[0] + L * s * np.cos(fan), base[1] + L * s * np.sin(fan), .002)
    for k, (a, s, o) in enumerate(((.022, .030, -.008), (.052, .058, -.018), (.081, .076, -.022), (.104, .086, -.024))):
        J[f"thumb{k}"] = h(a, s, o)
    return J


def mirror(v):
    return np.array([-v[0], v[1], v[2]])


def bone_table(J, tails=()):
    """name -> (head, tail, parent)"""
    B = {"root": ((0, 0, 0), (0, -.2, 0), None),
         "hips": (J["hips"], J["spine1"], "root"), "spine1": (J["spine1"], J["spine2"], "hips"),
         "spine2": (J["spine2"], J["chest"], "spine1"), "chest": (J["chest"], J["neck"], "spine2"),
         "neck": (J["neck"], J["head"], "chest"), "head": (J["head"], J["top"], "neck")}
    for s, m in (("L", np.array), ("R", mirror)):
        P = {k: m(v) for k, v in J.items() if np.ndim(v) == 1}
        mid = lambda a, b: (P[a] + P[b]) / 2
        B.update({
            f"clav.{s}": (P["clav"], P["shoulder"], "chest"),
            f"uparm.{s}": (P["shoulder"], mid("shoulder", "elbow"), f"clav.{s}"),
            f"uparm2.{s}": (mid("shoulder", "elbow"), P["elbow"], f"uparm.{s}"),
            f"fore.{s}": (P["elbow"], mid("elbow", "wrist"), f"uparm2.{s}"),
            f"fore2.{s}": (mid("elbow", "wrist"), P["wrist"], f"fore.{s}"),
            f"hand.{s}": (P["wrist"], P["knuckles"], f"fore2.{s}"),
            f"thigh.{s}": (P["hip"], mid("hip", "knee"), "hips"),
            f"thigh2.{s}": (mid("hip", "knee"), P["knee"], f"thigh.{s}"),
            f"shin.{s}": (P["knee"], P["ankle"], f"thigh2.{s}"),
            f"foot.{s}": (P["ankle"], P["ball"], f"shin.{s}"),
            f"toe.{s}": (P["ball"], P["toe"], f"foot.{s}")})
        for f in (*FINGERS, "thumb"):
            for k in range(3):
                B[f"{f}{k}.{s}"] = (P[f"{f}{k}"], P[f"{f}{k + 1}"], f"{f}{k - 1}.{s}" if k else f"hand.{s}")
    for name, parent, a, b, c in tails:                  # loose cloth, moved by a small spring simulation
        B[name + "1"] = (a, b, parent)
        B[name + "2"] = (b, c, name + "1")
    return {k: (np.array(a, float), np.array(b, float), p) for k, (a, b, p) in B.items()}


# ------------------------------------------------------------ pose description
def pose(**kw):
    """Neutral standing pose; pass only what differs. Angles in degrees, positions (forward, left, up)."""
    P = dict(x=0., y=0., air=0., yaw=0.,                          # place on the stage, and turn away from facing the opponent
             up=0., fwd=0., side=0.,                      # hip offset from standing
             hip=(0, 0, 0), chest=(0, 0, 0), head=(0, 0, 0),   # (bend forward, turn left, lean left)
             tumble=0.,                                   # whole body rotation: + falls onto the back
             lh=(.10, .30, -.52), rh=(.10, -.30, -.52),   # hands, measured from the base of the neck
             le=(-.5, .5, -1), re=(-.5, -.5, -1),         # which way the elbows point
             lr=0., rr=0., lb=0., rb=0.,                  # hand roll (90 = palm down), wrist bend back
             lc=.35, rc=.35,                              # finger curl: 0 open, 1 fist
             lf=(0, .12, 0), rf=(0, -.12, 0),             # ball of each foot
             lfy=8., rfy=-8., lfp=0., rfp=0.,             # foot turn, heel lift
             lk=(1, .2, 0), rk=(1, -.2, 0))               # which way the knees point
    bad = set(kw) - set(P)
    assert not bad, f"unknown pose keys {bad}"
    P.update(kw)
    return P


SWAP = dict(lh="rh", le="re", lr="rr", lb="rb", lc="rc", lf="rf", lfy="rfy", lfp="rfp", lk="rk")


def flip(P):
    """Mirror a pose left-right."""
    Q = dict(P)
    neg = lambda v: (v[0], -v[1], v[2])
    for a, b in SWAP.items():
        if np.ndim(P[a]):
            Q[a], Q[b] = neg(P[b]), neg(P[a])
        else:
            k = -1 if a == "lfy" else 1
            Q[a], Q[b] = k * P[b], k * P[a]
    for k in ("hip", "chest", "head"):
        a, b, c = P[k]
        Q[k] = (a, -b, -c)
    Q["side"], Q["yaw"] = -P["side"], -P["yaw"]
    return Q


def turn(a):
    """(bend, turn, lean) in degrees to a rotation."""
    a = np.radians(a)
    return Rz(a[1]) @ Rx(a[0]) @ Ry(a[2])


def ik(S, T, a, b, pole):
    """Two-bone inverse kinematics: where does the elbow go? Returns (elbow, reachable target)."""
    v = T - S
    d = np.linalg.norm(v)
    u = v / (d + 1e-9)
    d = np.clip(d, abs(a - b) + .02, (a + b) * .9985)
    q = pole - np.dot(pole, u) * u
    if np.linalg.norm(q) < 1e-4:
        q = np.array([0, 0, -1.]) - (-u[2]) * u
    q = unit(q)
    x = (a * a - b * b + d * d) / (2 * d)
    return S + u * x + q * np.sqrt(max(a * a - x * x, 0)), S + u * d, u, q


def twist(R0, R1, axis):
    """How far R1 is turned around `axis` compared with R0, in radians."""
    x = unit(np.cross(axis, (.36, .48, .8)))
    a = R0 @ (R1.T @ x)
    a = a - np.dot(a, axis) * axis
    return float(np.arctan2(np.dot(np.cross(a, x), axis), np.dot(a, x)))


class Solver:
    def __init__(self, kind, tails=()):
        self.kind, self.J = kind, joints(kind)
        self.bones = bone_table(self.J, tails)
        self.tails = [t[0] for t in tails]

    def solve(self, P, facing, fix=None, rec=None):
        """Pose -> {bone: 4x4 matrix moving that bone from its resting place to the posed place}.

        `rec` collects the swivel of every limb and `fix` replaces it; see `smooth_solve`."""
        J, B, D = self.J, self.bones, {}
        fix = fix or {}
        rec = {} if rec is None else rec
        g = lambda v: np.array([v[1], -v[0], v[2]], float)         # (forward, left, up) -> character axes

        def put(name, R, at, rest=None):
            M = np.eye(4)
            M[:3, :3] = R
            M[:3, 3] = at - R @ (B[name][0] if rest is None else rest)
            D[name] = M

        ap = lambda M, v: M[:3, :3] @ v + M[:3, 3]
        put("root", np.eye(3), np.zeros(3))
        # spine
        hp = J["hips"] + g((P["fwd"], P["side"], P["up"]))
        T = Rx(np.radians(-P["tumble"]))
        Rh = T @ turn(P["hip"])
        put("hips", Rh, hp)
        Rc = Rh @ turn(P["chest"])
        for n, t, parent in (("spine1", .33, "hips"), ("spine2", .67, "spine1"), ("chest", 1., "spine2")):
            put(n, Rmix(Rh, Rc, t), ap(D[parent], B[n][0]))
        Rhead = T @ turn(P["head"])
        put("neck", Rmix(Rc, Rhead, .5), ap(D["chest"], J["neck"]))
        put("head", Rhead, ap(D["neck"], J["head"]))
        base = ap(D["chest"], J["neck"])

        for s, k in (("L", 1), ("R", -1)):
            m = (lambda v: v) if k > 0 else mirror
            lo = "l" if k > 0 else "r"
            j = lambda n: m(J[n])
            # arm
            a, b = np.linalg.norm(J["elbow"] - J["shoulder"]), np.linalg.norm(J["wrist"] - J["elbow"])
            target = base + T @ g(P[lo + "h"])
            c0 = ap(D["chest"], j("clav"))
            sh0 = ap(D["chest"], j("shoulder"))
            reach = unit(target - sh0)
            want = unit(unit(sh0 - c0) + .42 * np.clip(np.linalg.norm(target - sh0) / (a + b), .2, 1.05) * reach + [0, 0, .10])
            put(f"clav.{s}", Rbetween(sh0 - c0, want) @ Rc, c0)
            S = ap(D[f"clav.{s}"], j("shoulder"))
            E, W, u, q = ik(S, target, a, b, fix.get("arm" + s, T @ g(P[lo + "e"])))
            rec["arm" + s] = u, q
            du, df = unit(E - S), unit(W - E)
            rd = m(J["arm_dir"])
            rh = unit(np.cross(rd, [0, -1., 0]))                    # resting hinge axis of the elbow
            h = np.cross(u, -q)
            F0 = np.stack([rh, rd, np.cross(rh, rd)], 1)
            frame = lambda d, x: np.stack([(x_ := unit(x - np.dot(x, d) * d)), d, np.cross(x_, d)], 1)
            Ru, Rf = frame(du, h) @ F0.T, frame(df, h) @ F0.T
            Rs = Rbetween(D[f"clav.{s}"][:3, :3] @ rd, du) @ D[f"clav.{s}"][:3, :3]     # swing without twisting
            rec["upper" + s] = twist(Rs, Ru, du)
            put(f"uparm.{s}", Raxis(du, -.65 * fix.get("upper" + s, rec["upper" + s])) @ Ru, S)
            put(f"uparm2.{s}", Ru, (S + E) / 2)
            # hand: the palm faces inward and down, then rolls
            inward = T @ turn((0, P["hip"][1] * .5, 0)) @ g((0, -k * .85, -.5))
            n0 = unit(inward - np.dot(inward, df) * df)
            n0 = Raxis(df, k * np.radians(P[lo + "r"])) @ n0
            if "palm" + s in fix:
                n0 = fix["palm" + s]
                n0 = unit(n0 - np.dot(n0, df) * df)
            rec["palm" + s] = df, n0
            side = np.cross(df, n0)
            bend = Raxis(side, np.radians(-P[lo + "b"]))
            hd, hn = bend @ df, bend @ n0
            H0 = np.stack([rd, m(J["palm"]), np.cross(rd, m(J["palm"]))], 1)
            RH = np.stack([hd, hn, np.cross(hd, hn)], 1) @ H0.T
            RHs = np.stack([df, n0, np.cross(df, n0)], 1) @ H0.T
            rec["lower" + s] = twist(Rf, RHs, df)
            tw = fix.get("lower" + s, rec["lower" + s])
            put(f"fore.{s}", Raxis(df, .22 * tw) @ Rf, E)
            put(f"fore2.{s}", Raxis(df, .78 * tw) @ Rf, (E + W) / 2)
            put(f"hand.{s}", RH, W)
            # fingers curl around the hand's sideways axis
            curl = P[lo + "c"]
            ax = np.cross(m(J["arm_dir"]), m(J["palm"]))
            for f in FINGERS:
                R = RH
                for i, amount in enumerate((82, 98, 62)):
                    R = R @ Raxis(ax, np.radians(amount * curl + (-9 if curl < .2 else 0) * (1 - curl * 5)))
                    par_ = f"{f}{i - 1}.{s}" if i else f"hand.{s}"
                    put(f"{f}{i}.{s}", R, ap(D[par_], B[f"{f}{i}.{s}"][0]))
            R = RH
            for i, amount in enumerate((30, 38, 50)):
                tax = unit(m(J["arm_dir"]) * -.75 + np.array([0, -1., 0]) * .35 + m(J["palm"]) * .15) * (k if False else 1)
                tip = B[f"thumb{i}.{s}"][1] - B[f"thumb{i}.{s}"][0]
                inwards = m(J["palm"]) * .9 + np.array([0, 1., 0]) * 1.0
                tax = unit(np.cross(tip, inwards))
                R = R @ Raxis(tax, np.radians(amount * curl))
                par_ = f"thumb{i - 1}.{s}" if i else f"hand.{s}"
                put(f"thumb{i}.{s}", R, ap(D[par_], B[f"thumb{i}.{s}"][0]))
            # leg
            fy, fp = np.radians(P[lo + "fy"]), np.radians(P[lo + "fp"])
            Rft = Rz(fy) @ Rx(fp)
            if P["tumble"] % 360:
                Rft = T @ Rft
            bp = g(P[lo + "f"]) + [0, 0, J["ball"][2]]
            bp = hp + T @ (bp - hp)                                 # a tumbling body takes its feet along
            ank = bp + Rft @ (j("ankle") - j("ball"))
            H = ap(D["hips"], j("hip"))
            a, b = np.linalg.norm(J["knee"] - J["hip"]), np.linalg.norm(J["ankle"] - J["knee"])
            K, N, u, q = ik(H, ank, a, b, fix.get("leg" + s, T @ g(P[lo + "k"])))
            rec["leg" + s] = u, q
            du, df = unit(K - H), unit(N - K)
            r1, r2 = unit(j("knee") - j("hip")), unit(j("ankle") - j("knee"))
            rx = np.array([1., 0, 0])
            h = np.cross(u, -q)
            fr = lambda d, x: np.stack([(x_ := unit(x - np.dot(x, d) * d)), d, np.cross(x_, d)], 1)
            Rt, Rk = fr(du, h) @ fr(r1, rx).T, fr(df, h) @ fr(r2, rx).T
            Rs = Rbetween(Rh @ r1, du) @ Rh
            rec["thigh" + s] = twist(Rs, Rt, du)
            put(f"thigh.{s}", Raxis(du, -.5 * fix.get("thigh" + s, rec["thigh" + s])) @ Rt, H)
            put(f"thigh2.{s}", Rt, (H + K) / 2)
            put(f"shin.{s}", Rk, K)
            put(f"foot.{s}", Rft, N)
            flat = smooth(.06, .0, P[lo + "f"][2]) if not P["tumble"] % 360 else 0
            put(f"toe.{s}", Rft @ Rx(-fp * flat), ap(D[f"foot.{s}"], j("ball")))
        for t in self.tails:
            for i in "12":
                D[t + i] = D[B[t + i][2]] if i == "2" else D[B[t + "1"][2]]
        # place on the stage
        G = np.eye(4)
        G[:3, :3] = Rz(np.radians(facing + P["yaw"]))
        G[:3, 3] = (P["x"], P["y"], P["air"])
        return {n: G @ M for n, M in D.items()}

    def smooth_solve(self, poses, facing, sigma=1.6):
        """Solve a whole performance so that elbows, knees and wrists swivel smoothly instead of flipping over.

        Hands and feet still land exactly where the poses ask; only the turning around each limb is evened out."""
        blur = lambda a: gaussian_filter1d(np.asarray(a), sigma, mode="nearest")
        fixes = [{} for _ in poses]

        def run():
            recs = [{} for _ in poses]
            return [self.solve(P, facing, f, r) for P, f, r in zip(poses, fixes, recs)], recs

        for stage in (("armL", "armR", "legL", "legR"), ("palmL", "palmR")):
            _, recs = run()
            for key in stage:
                e, last, frames, ang = None, None, [], []
                for r in recs:                                      # measure the swivel against a frame that never twists
                    u, q = r[key]
                    e = q if e is None else Rbetween(last, u) @ e
                    e = unit(e - np.dot(e, u) * u)
                    last = u
                    frames.append((u, e))
                    ang.append(np.arctan2(np.dot(np.cross(e, q), u), np.dot(e, q)))
                for f, (u, e), a in zip(fixes, frames, blur(np.unwrap(ang))):
                    f[key] = Raxis(u, a) @ e
        _, recs = run()
        for key in ("upperL", "upperR", "lowerL", "lowerR", "thighL", "thighR"):
            out = [recs[0][key]]
            for r in recs[1:]:
                a = r[key] + 2 * np.pi * np.round((out[-1] - r[key]) / (2 * np.pi))
                out.append(a if abs(a) < 4.2 else r[key])            # unwind instead of wringing the limb
            for f, a in zip(fixes, blur(out)):
                f[key] = a
        return run()[0]

    def at(self, D, bone, end=0):
        """World position of a bone's head (0) or tail (1)."""
        return D[bone][:3, :3] @ self.bones[bone][end] + D[bone][:3, 3]
