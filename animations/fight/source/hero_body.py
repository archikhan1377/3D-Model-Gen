"""Everything the hero wears below the chin: plaid shirt, vest, gloves, belt gear, trousers, boots."""
from kit import *
from body import *
from hero_head import SKIN, SKIN_DARK

J = joints("hero")
J["hand_scale"] = 1.12
for _k, _v in joints("hero").items():                    # slightly larger hands read better in a fight
    if _k[:-1] in (*FINGERS, "thumb") or _k == "knuckles":
        J[_k] = J["wrist"] + (_v - J["wrist"]) * 1.12
SH, EL, WR = J["shoulder"], J["elbow"], J["wrist"]
TAILS = [("tailFL", "hips", (.125, -.100, 1.02), (.150, -.130, .930), (.165, -.150, .830)),
         ("tailFR", "hips", (-.125, -.100, 1.02), (-.150, -.130, .930), (-.165, -.150, .830)),
         ("tailB", "hips", (0, .115, 1.02), (0, .140, .930), (0, .155, .830))]
TRUNK = ["hips", "spine1", "spine2", "chest", "clav.L", "clav.R"]
LEATHER, LEATHER_L, STEEL, CREAM = rgb("#3B2C24"), rgb("#6A5140"), rgb("#8A8C8E"), rgb("#CFC3A6")
BLACK = rgb("#17171A")

_z = [.80, .90, .97, 1.03, 1.12, 1.24, 1.36, 1.44, 1.50, 1.56]
_w = [.150, .168, .165, .152, .146, .166, .186, .172, .090, .060]
_h = [.100, .118, .115, .106, .102, .112, .122, .108, .070, .056]
_c = [.012, .012, .006, .002, .004, .006, .008, .014, .024, .026]


def trunk(p):
    z = p[:, 2]
    w, h, c = np.interp(z, _z, _w), np.interp(z, _z, _h), np.interp(z, _z, _c)
    x, y = p[:, 0] / w, (p[:, 1] - c) / h
    r = (np.abs(x) ** 2.35 + np.abs(y) ** 2.35) ** (1 / 2.35)
    d = (r - 1) * np.minimum(w, h) * 1.05
    q = absx(p)
    d = smin(d, egg(q, (.078, -.072, 1.365), (.082, .050, .060)), .030)          # chest muscles
    return d


def arm_line(p):
    return along(absx(p), SH, EL)


# ------------------------------------------------------------------ vest
def tank_part():
    def f(p):
        q = absx(p)
        d = trunk(p) - .005 - folds(p, .0030, 1.0, 4, (1, 1, 1.7)) * smooth(1.42, 1.25, p[:, 2])
        neck = 1.400 + 9.0 * np.maximum(q[:, 0] - .02, 0) ** 1.75 + .05 * smooth(-.02, .08, p[:, 1])
        d = smax(d, p[:, 2] - neck, .004)
        d = smin(d, np.maximum(np.abs(trunk(p) - .005) - .0035, np.abs(p[:, 2] - neck + .006) - .0055), .002)       # hem
        return np.maximum(d, .97 - p[:, 2])
    v, t = sculpt(f, (-.24, -.19, .96), (.24, .17, 1.60), .0048)
    c = np.tile(rgb("#D9D6D0"), (len(v), 1)) * (1 + .05 * noise(v, 30)[:, None])
    streak = noise(v @ np.array([[.8, 0, .6], [0, 1, 0], [-.6, 0, .8]], np.float32) * A(.35, 1, 1.4), 55, 8) + .5 * noise(v, 22, 3)
    c = mix(c, rgb("#7A5A44"), .65 * smooth(.55, .95, streak))
    c = mix(c, rgb("#8D7B6A"), .35 * smooth(1.12, .99, v[:, 2]))
    return dict(v=v, f=t, col=c, rough=.85, bump=.25, bones=TRUNK, blend=.07)


# ------------------------------------------------------------------ shirt
def opening(z):
    return np.interp(z, [.80, .90, 1.02, 1.20, 1.38, 1.46, 1.53], [.185, .150, .112, .090, .082, .074, .060])


def shirt_outer(p):
    q = absx(p)
    z = p[:, 2]
    flare = .10 * np.clip(1.06 - z, 0, .3) ** 1.15 + .008 * smooth(1.05, .95, z)
    lip = .012 * bump(q[:, 0], opening(z) + .012, .035) * (p[:, 1] < 0) * smooth(1.40, 1.15, z)
    b = trunk(p) - .0135 - flare - lip - folds(p, .0050, .8, 1, (1.2, 1.2, .55)) * (.5 + smooth(1.2, .9, z))
    s, r, a = arm_line(p)
    sleeve_r = np.interp(s, [-.1, .15, .6, 1.0], [.070, .072, .066, .064])
    sl = r - sleeve_r - .0030 * np.sin(s * 34 + 1.7 * np.cos(a) + 2 * noise(p, 14)) * smooth(.25, .75, s) - folds(p, .004, 1.3, 6)
    sl = smax(sl, (s - .98) * .285, .01)
    sl = smax(sl, (-.12 - s) * .285, .02)
    cuff = np.maximum(np.abs(r - .0655) - .0085, np.abs(s - .915) * .285 - .030) - .003 * np.sin(a * 5 + 2)    # rolled cuff
    cuff = smin(cuff, np.maximum(np.abs(r - .070) - .0055, np.abs(s - .935) * .285 - .018), .004)
    top = pill(q, (.050, .024, 1.500), (.165, .012, 1.470), .046, .058) - .012
    b = smin(b, top, .035)
    return smin(b, sl, .034), cuff


def shirt(p):
    q = absx(p)
    x, y, z = p.T
    d, cuff = shirt_outer(p)
    s, r, a = arm_line(p)
    shell = smax(d, -(d + .0065), .0015)
    shell = smax(shell, .0545 - r - 10 * np.maximum(.35 - s, 0), .002)
    op = opening(z) + .004 * np.sin(z * 30)
    shell = np.where(y < .03, smax(shell, op - q[:, 0], .003), shell)                       # open front
    hem = .855 + .030 * bump(q[:, 0], .17, .05) - .018 * (y > 0) * bump(x, 0, .12) - .035 * bump(q[:, 0], .125, .04) * (y < 0)
    shell = smax(shell, hem - z, .003)
    rn = np.hypot(x, y - .024)
    shell = smax(shell, .076 - rn, .003)
    shell = smax(shell, z - np.interp(rn, [.095, .125], [1.535, 1.590]), .004)
    return np.minimum(shell, cuff)


def shirt_uv(v):
    s, r, a = arm_line(v)
    q = absx(v)
    u = np.arctan2(v[:, 0], -(v[:, 1] - .01)) * .158
    uv = np.stack([u + .012, v[:, 2] + .03 * smooth(1.45, 1.52, v[:, 2])], 1)
    sl = np.stack([a * .068 + .02, s * .285 + .015], 1)
    is_sl = (s > .10) & (r < .085) & (q[:, 0] > .175)
    return np.where(is_sl[:, None], sl, uv), is_sl, s


def shirt_part():
    v, t = sculpt(shirt, (-.48, -.26, .80), (.48, .27, 1.61), .0050)
    uv, sl, s = shirt_uv(v)
    q = absx(v)
    c = np.full((len(v), 3), 1.0) * (1 + .10 * noise(v, 40)[:, None] + .10 * noise(v, 11, 4)[:, None])
    seam = np.exp(-((s - .10) / .010) ** 2) * (q[:, 0] > .16)
    front = np.exp(-((q[:, 0] - opening(v[:, 2]) - .024) / .0028) ** 2) * (v[:, 1] < 0) * (v[:, 2] < 1.47)
    c *= (1 - .45 * seam - .35 * front)[:, None]
    c = mix(c, A(1.25, 1.22, 1.15), .5 * smooth(.80, .84, s) * sl)
    parts = [(v, t, c, uv)]
    # collar: a folded strip around the neck, longer at the front points
    for k in (1, -1):
        def strip(U, V):
            th = np.pi / 2 - U * 2.62 * k
            r = .078 + .062 * V ** .85
            drop = .030 + .050 * smooth(.55, 1.0, U)
            z = 1.572 - .034 * smooth(.35, 1.0, U) - drop * V ** 1.4
            return np.cos(th) * r * 1.02, .020 + np.sin(th) * r * (.98 + .12 * V * smooth(.5, 1, U)), z
        cv, cf, cuv = sheet(strip, 34, 10, .005)
        for _ in range(4):                                                               # rest on the shirt, never inside it
            d = shirt_outer(cv)[0] - .0075
            grad = unit(np.stack([shirt_outer(cv + o)[0] - shirt_outer(cv - o)[0] for o in np.eye(3, dtype=np.float32) * .003], 1))
            cv = (cv - grad * np.minimum(d, 0)[:, None] * (cuv[:, 1:] > .3)).astype(np.float32)
        parts.append((cv, cf, np.full((len(cv), 3), 1.08), np.stack([cuv[:, 0] * .2, cuv[:, 1] * .07 + .03], 1)))

        def stand_(U, V):
            th = np.pi / 2 - U * 2.55 * k
            r = .084
            return np.cos(th) * r, .020 + np.sin(th) * r, 1.500 + .070 * V - .034 * smooth(.35, 1, U)
        cv, cf, cuv = sheet(stand_, 26, 5, .004)
        parts.append((cv, cf, np.full((len(cv), 3), .8), cuv * .06))
    # chest pocket on the left
    f = lambda p: shirt_outer(p)[0]
    g = []
    for z in np.linspace(1.335, 1.215, 12):
        g.append([shoot_to(f, (x, -.35, z), (0, 1, 0), .0035)[0] for x in np.linspace(.098, .172, 10)])
    g = np.array(g)

    def pocket(U, V):
        i, j = V * 11, U * 9
        i0, j0 = np.minimum(i.astype(int), 10), np.minimum(j.astype(int), 8)
        a, b = (i - i0)[:, None], (j - j0)[:, None]
        P = g[i0, j0] * (1 - a) * (1 - b) + g[i0 + 1, j0] * a * (1 - b) + g[i0, j0 + 1] * (1 - a) * b + g[i0 + 1, j0 + 1] * a * b
        P[:, 2] -= .016 * V ** 6 * (1 - np.abs(2 * U - 1))
        return P[:, 0], P[:, 1], P[:, 2]
    cv, cf, cuv = sheet(pocket, 16, 20, .005)
    edge = np.minimum(np.minimum(cuv[:, 0], 1 - cuv[:, 0]), np.minimum(cuv[:, 1], 1 - cuv[:, 1]))
    parts.append((cv, cf, np.full((len(cv), 3), 1.1) * (1 - .55 * np.exp(-((edge - .09) / .025) ** 2))[:, None], shirt_uv(cv)[0] + .02))
    v, f, c, uv = join(parts)
    return dict(v=v, f=f, col=c, rough=.86, bump=.22, uv=uv, mat="plaid", blend=.055,
                bones=TRUNK + ["uparm.L", "uparm2.L", "uparm.R", "uparm2.R", "tailFL1", "tailFL2", "tailFR1", "tailFR2", "tailB1", "tailB2"])


# ------------------------------------------------------------------ arms and gloves
def arms_part():
    h = J["hand_scale"]
    d, back = J["arm_dir"], -J["palm"]

    def f(p, detail=False):
        s, r, a = along(p, EL, WR)
        fr = np.interp(s, [-.3, .0, .22, .6, 1.0, 1.2], [.044, .046, .0485, .038, .0285, .0285])
        fore = smax(r - fr - .0016 * np.sin(a * 2 + 1) * bump(s, .3, .25), (s - 1.06) * .255, .006)
        fore = smax(fore, (-.35 - s) * .255, .01)
        hd, palm, fs, th = hand(p, J)
        skin = smin(fore, hd, .012)
        al = (p - WR) @ d
        cut = al - (.092 + .040) * h
        T1, T2 = J["thumb1"], J["thumb2"]
        tcut = (p - (T1 + (T2 - T1) * .45)) @ unit(T2 - T1)
        near_th = th < fs.min(1)
        glove = smax(hd - .0030 - .0010 * (np.sin(al * 260) > .7) * (al < .085 * h), np.where(near_th, tcut, cut), .002)
        glove = smax(glove, -al - .006, .002)
        # padded plate on the back of the hand
        plate = box(p, WR + d * .060 * h + back * .0165 * h, (.030 * h, .026 * h, .0045 * h), .004, np.stack([A(0, -1, 0), d, back], 1))
        glove = smin(glove, plate, .003)
        wrap = np.maximum(r - fr - .0042 - .0014 * np.sin(s * 95 + a * 1.0 + .6 * noise(p, 30)), np.abs(s - .72) * .255 - .050)
        band = smax(r - .0385, np.abs(s - .975) * .255 - .0145, .002)
        if detail:
            return skin, glove, wrap, band
        return np.minimum(np.minimum(skin, glove), np.minimum(wrap, band))
    v, t = sculpt(f, (.30, -.13, .84), (.72, .09, 1.35), .0027)
    skin, glove, wrap, band = f(v, True)
    k = np.stack([skin, glove, wrap, band], 1).argmin(1)
    c = np.tile(SKIN, (len(v), 1)) * (1 + .08 * noise(v, 60)[:, None])
    al = (v - WR) @ d
    c = mix(c, rgb("#C08A78"), .5 * smooth(.155, .17, al / h) * (v @ back > np.median(v @ back)))
    c[k == 1] = (BLACK * (1.25 + .5 * noise(v, 45)[:, None]))[k == 1]
    c[k == 2] = (rgb("#A89478") * (1 + .22 * noise(v * A(1, 1, 1), 50)[:, None]))[k == 2]
    c[k == 3] = (rgb("#22282A") * (1 + .2 * noise(v, 70)[:, None]))[k == 3]
    rough = np.array([.50, .42, .92, .45])[k] + .06 * noise(v, 80)
    bmp = np.array([.10, .22, .35, .15])[k]
    g, names = hand_groups(v, J, "L", ["fore.L", "fore2.L"])
    n = len(v)
    v2, f2, c, rough, bmp = both(v, t, c, rough, bmp)
    return dict(v=v2, f=f2, col=c, rough=rough, bump=bmp, bones=("fore.L",), blend=.022,
                groups=np.concatenate([g, g + len(names)]), group_names=names + [[b[:-1] + "R" for b in x] for x in names])


# ------------------------------------------------------------------ trousers
def leg_axis(p):
    q = absx(p)
    H, K, N = J["hip"], J["knee"], J["ankle"]
    return q, along(q, H, K), along(q, K, N)


def trousers(p):
    q, (s1, r1, a1), (s2, r2, a2) = leg_axis(p)
    z = p[:, 2]
    legs = []
    for m in (1, -1):
        qq = p * A(m, 1, 1)
        th = pill(qq, J["hip"] + A(0, 0, .01), J["knee"], .0920, .0690)
        sh = pill(qq, J["knee"], J["ankle"] + A(0, .004, .10), .0685, .0640)
        legs.append(smin(smin(th, sh, .03), egg(qq, J["knee"] + A(0, -.022, .0), (.058, .056, .070)), .02))
    d = smin(legs[0], legs[1], .022)
    pel = smax(trunk(p) - .006, .885 - z, .05)
    d = smin(d, pel, .045)
    d = smin(d, egg(q, (.080, .062, .925), (.085, .070, .085)), .03)                       # seat
    kf = bump(z, .515, .07)
    stack = smooth(.36, .24, z)
    d = d - folds(p, .0052, .9, 12, (1, 1, 1.5)) * (1 - .5 * kf) - stack * .0065 * np.sin(z * 150 + 2.2 * np.cos(a2) + 2 * noise(p, 10))
    d = d + .0025 * np.sin(z * 90 + 3 * np.cos(a1)) * bump(z, .88, .05) * (p[:, 1] < 0)
    # cargo pocket, outside of the left thigh
    c = J["hip"] + (J["knee"] - J["hip"]) * .56
    R = Rz(np.radians(-8))
    d = smin(d, box(p, c + A(.088, -.005, 0), (.014, .060, .072), .010, R), .006)
    d = np.minimum(d, box(p, c + A(.100, -.005, .058), (.007, .064, .022), .005, R))
    d = smax(d, z - 1.018, .004)
    return smax(d, .195 - z, .010)


def trousers_part():
    v, t = sculpt(trousers, (-.26, -.17, .18), (.26, .20, 1.03), .0055)
    q, (s1, r1, a1), (s2, r2, a2) = leg_axis(v)
    z = v[:, 2]
    n = noise(v, 13) + .5 * noise(v, 31, 2)
    c = np.tile(rgb("#2A292B"), (len(v), 1)) * (1 + .22 * n[:, None])
    knee = bump(z, .515, .075) * smooth(.02, -.03, v[:, 1])
    c = mix(c, rgb("#6B5F4C"), .55 * knee * smooth(-.4, .5, n + .3) + .30 * smooth(.25, .9, n) * smooth(-.0, -.05, v[:, 1]))
    for zz in (.60, .425):                                                               # knee panel stitching
        c = mix(c, BLACK, .7 * np.exp(-((z - zz) / .0035) ** 2) * (v[:, 1] < .02))
    c = mix(c, BLACK, .7 * np.exp(-((v[:, 0]) / .004) ** 2) * (v[:, 1] < 0) * (z > .87))
    scr = noise(v @ np.array([[.7, 0, .7], [0, 1, 0], [-.7, 0, .7]], np.float32) * A(.25, 1, 2.2), 60, 21)
    c = mix(c, rgb("#8A5A45"), .6 * smooth(.72, .95, scr) * (z > .62))
    return dict(v=v, f=t, col=c, rough=.72 - .10 * knee, bump=.20, blend=.055,
                bones=["hips", "spine1"] + [f"{b}.{s}" for b in ("thigh", "thigh2", "shin") for s in "LR"])


# ------------------------------------------------------------------ leather gear and metal
def gear_part():
    hip = lambda p: smax(trunk(p) - .006, .90 - p[:, 2], .05)
    HI, KN = mirror_(J["hip"]), mirror_(J["knee"])
    up = lambda p: shirt_outer(p)[0]

    def f(p):
        z = p[:, 2]
        belt = smax(np.abs(hip(p) - .0045) - .0042, np.abs(z - 1.004) - .0205, .002)
        loops = np.min([box(p, c, (.0065, .0065, .026), .003, Rz(a)) for c, a in LOOPS], 0)
        pou = np.min([smin(box(p, c, (.030, .017, .040), .008, Rz(a)), box(p, c + Rz(a) @ A(0, -.004, .022), (.033, .019, .021), .006, Rz(a)), .001)
                      for c, a in POUCH], 0)
        th = trousers(p)
        s, r, a = along(p, HI, KN)
        strap = np.min([smax(np.abs(th - .0035) - .0035, np.abs(s + .06 * np.cos(a) * 0 - c) * .42 - .0165, .002) for c in (.30, .50)], 0)
        strap = np.where((p[:, 0] < -.004) & (r < .14), strap, 1.)
        R = axes(KN - HI, (-1, 0, 0))
        hc = HI + (KN - HI) * .36 + A(-.104, .004, 0)
        hol = smin(box(p, hc, (.030, .086, .014), .008, R), box(p, hc + A(-.010, 0, .056), (.036, .024, .013), .006, R), .003)
        q = absx(p)
        s2, r2, a2 = along(q, SH, EL)
        arm = smax(np.abs(r2 - .0755) - .0038, np.abs(s2 - .52) * .285 - .0145, .002)
        return np.min([belt, loops, pou, strap, hol, arm], 0)
    global LOOPS, POUCH
    LOOPS, POUCH = [], []
    for ang in (-62, -28, 28, 62, 118, 180, -118):
        a = np.radians(ang)
        c, n = shoot_to(hip, (.4 * np.sin(a), -.4 * np.cos(a), 1.004), (-np.sin(a), np.cos(a), 0), .0085)
        LOOPS.append((c, np.arctan2(n[0], -n[1])))
    for ang in (44, 78):
        a = np.radians(ang)
        c, n = shoot_to(hip, (.4 * np.sin(a), -.4 * np.cos(a), .985), (-np.sin(a), np.cos(a), 0), .024)
        POUCH.append((c + A(0, 0, -.012), np.arctan2(n[0], -n[1])))
    v, t = sculpt(f, (-.36, -.20, .60), (.36, .20, 1.40), .0037)
    n = noise(v, 26) + .5 * noise(v, 70, 5)
    c = np.tile(LEATHER, (len(v), 1)) * (1.1 + .25 * n[:, None])
    c = mix(c, LEATHER_L, .55 * smooth(.2, 1.0, n))
    parts = [(v, t, c, np.full(len(v), .48), np.zeros(len(v)))]

    def add(mesh, color, rough=.30, metal=1.0):
        parts.append((mesh[0].astype(np.float32), mesh[1], np.tile(color, (len(mesh[0]), 1)), np.full(len(mesh[0]), rough), np.full(len(mesh[0]), metal)))

    def frame(at, normal, w, h, thick=.0032, up_=(0, 0, 1)):                             # rectangular buckle
        s = lambda a, e: np.sign(a) * np.abs(a) ** e
        th = np.linspace(0, 2 * np.pi, 33)
        path = np.stack([w * s(np.cos(th), .35), h * s(np.sin(th), .35), 0 * th], 1)
        m = tube(path, thick, 6, up=(0, 0, 1))
        add((place(m[0], at, normal, up_), m[1]), STEEL)
        bar = tube(np.array([[-w, 0, .002], [0, 0, .004], [w * .9, 0, .002]]), thick * .75, 6, up=(0, 0, 1))
        add((place(bar[0], at, normal, up_), bar[1]), STEEL)
    c, nn = shoot_to(hip, (0, -.4, 1.004), (0, 1, 0), .012)
    frame(c, nn, .029, .0245, .0038)
    for x in np.r_[np.linspace(-.11, -.045, 3), np.linspace(.045, .075, 2)]:
        c, nn = shoot_to(hip, (x, -.4, 1.004), (0, 1, 0), .0085)
        m = ring_mesh(.0045, .0013, 10, 5)
        add((place(m[0], c, nn), m[1]), STEEL)
    for c, a in POUCH:
        m = disc(.006, .004)
        add((place(m[0], c + Rz(a) @ A(0, -.024, .012), Rz(a) @ A(0, -1, 0)), m[1]), STEEL)
    for s_ in (.30, .50):
        c0 = HI + (KN - HI) * s_
        c, nn = shoot_to(trousers, c0 + A(-.07, -.25, 0), (.12, 1, 0), .0095)
        frame(c, nn, .024, .0185, .0045)
    for k in (1, -1):                                                                     # arm strap buckles, outer front
        o = unit(A(.35, -.80, .30))
        c = SH + (EL - SH) * .52
        o = unit(o - (o @ J["arm_dir"]) * J["arm_dir"])
        frame((c + o * .083) * A(k, 1, 1), o * A(k, 1, 1), .017, .0135, .0036, J["arm_dir"] * A(k, 1, 1))
        # shirt buttons, down the edges of the open front
        if k > 0:
            for z in np.linspace(.93, 1.43, 7):
                c, nn = shoot_to(up, (-(opening(z) + .013), -.4, z), (0, 1, 0), .001)
                m = disc(.0062, .0032)
                add((place(m[0], c, nn), m[1]), CREAM, .4, 0.)
        # wristband studs and glove knuckles
        d, back = J["arm_dir"], -J["palm"]
        for a in np.linspace(0, 2 * np.pi, 9)[:-1]:
            o = back * np.cos(a) + A(0, -1, 0) * np.sin(a)
            m = disc(.0045, .0035, 10)
            add((place(m[0], (EL + (WR - EL) * .975 + o * .0378) * A(k, 1, 1), o * A(k, 1, 1), d), m[1]), STEEL)
        for n_ in FINGERS:
            m = disc(.0095, .0075, 14)
            add((place(m[0], (J[f"{n_}0"] + back * .0175 - d * .002) * A(k, 1, 1), (back + d * .15) * A(k, 1, 1), d), m[1]), STEEL, .25)
    # chain on the right hip
    a, b = shoot_to(hip, (-.085, -.4, .985), (0, 1, 0), .012)[0], shoot_to(hip, (-.40, -.02, .985), (1, 0, 0), .014)[0]
    s = np.linspace(0, 1, 60)
    curve = a + (b - a) * s[:, None] + np.outer(4 * s * (1 - s), (-.045, -.050, -.075))
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(curve, axis=0), axis=1))]
    N = int(L[-1] / .0135)
    for i in range(N + 1):
        p = np.array([np.interp(i / N * L[-1], L, curve[:, k]) for k in range(3)])
        q = np.array([np.interp(min(i / N * L[-1] + .004, L[-1]), L, curve[:, k]) for k in range(3)]) - np.array([np.interp(max(i / N * L[-1] - .004, 0), L, curve[:, k]) for k in range(3)])
        m = ring_mesh(.0060, .0017, 10, 5, 1.55)
        x = unit(q)
        y = unit(np.cross((0, 0, 1) if i % 2 else (.6, 1, .2), x))
        add(((m[0] @ np.stack([x, y, np.cross(x, y)]) + p).astype(np.float32), m[1]), STEEL)
    v, f_, c, r, m = join(parts)
    # rigid pieces follow the closest bone; the glove metal follows the hand
    bones = ["hips", "thigh.R", "thigh2.R", "uparm.L", "uparm2.L", "uparm.R", "uparm2.R", "fore2.L", "hand.L", "fore2.R", "hand.R"]
    q = absx(v)
    al = (q - WR) @ J["arm_dir"]
    gmap = np.zeros(len(v), int)                                                          # 0 hips/thigh, 1.. others
    names = [["hips", "thigh.R", "thigh2.R"], ["uparm.L", "uparm2.L"], ["uparm.R", "uparm2.R"], ["fore2.L"], ["fore2.R"], ["hand.L"], ["hand.R"],
             ["chest", "spine1", "spine2", "hips", "tailFR1", "tailFR2"], ["thigh.R", "thigh2.R"], ["hips"]]
    L = v[:, 0] > 0
    gmap[(q[:, 0] > .24)] = np.where(L, 1, 2)[q[:, 0] > .24]
    gmap[(al > -.05) & (q[:, 0] > .4)] = np.where(L, 3, 4)[(al > -.05) & (q[:, 0] > .4)]
    gmap[(al > .03) & (q[:, 0] > .4)] = np.where(L, 5, 6)[(al > .03) & (q[:, 0] > .4)]
    gmap[(gmap == 0) & (v[:, 2] > 1.12)] = np.where(L, 1, 2)[(gmap == 0) & (v[:, 2] > 1.12)]   # inner side of the arm straps
    gmap[(gmap == 0) & (piece_height(v, f_) < .85) & (v[:, 0] < -.0)] = 8                 # whole pieces only: a pouch must not rip in two
    gmap[(gmap == 0)] = 9
    btn = np.abs(c - CREAM).sum(1) < 1e-4
    gmap[btn] = 7
    return dict(v=v, f=f_, col=c, rough=r, metal=m, bump=np.where(m > .5, .03, .22), bones=bones, blend=.03, groups=gmap, group_names=names)


def piece_height(v, f):
    """For every vertex: the average height of the loose piece it belongs to."""
    import scipy.sparse as sp, scipy.sparse.csgraph
    e = np.concatenate([f[:, [i, (i + 1) % f.shape[1]]] for i in range(f.shape[1])])
    _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(v),) * 2), directed=False)
    print("gear pieces:", [(int(n), round(float(z), 2)) for n, z in zip(np.bincount(lab), np.bincount(lab, v[:, 2]) / np.bincount(lab)) if n > 400])
    return (np.bincount(lab, v[:, 2]) / np.bincount(lab))[lab]


def mirror_(v):
    return np.asarray(v) * np.array([-1, 1, 1.])


# ------------------------------------------------------------------ boots
def boots_part():
    N, B, T = J["ankle"], J["ball"], J["toe"]
    heel, toe = A(N[0] - .001, .050, 0), A(T[0] + .001, T[1] + .012, 0)

    def f(p, detail=False):
        x, y, z = p.T
        shaft = pill(p, N + A(0, .006, .01), (N[0], .034, .235), .0520, .0575)
        shaft = smax(shaft, z - .232, .008)
        foot = smin(pill(p, (N[0], .032, .060), (B[0], B[1] + .02, .050), .0470, .0440), pill(p, (B[0], B[1] + .02, .047), (T[0], toe[1] - .004, .044), .0465, .0400), .02)
        foot = smin(foot, pill(p, (N[0], .012, .125), (B[0], B[1] + .035, .072), .040, .030), .03)                 # instep
        up = smin(shaft, foot, .025)
        up = smax(up, .022 - z, .004)
        up = up - .0016 * (np.sin(z * 140 + 1.2 * noise(p, 14)) * smooth(.08, .13, z)) - folds(p, .002, 1.6, 31)
        cap = smooth(-.120, -.123, y)
        up = up - .0022 * cap - .0030 * smax(np.abs(z - .222), 0 * z, .001) * 0 - .003 * (np.abs(z - .219) < .010)
        flat = p.copy()
        flat[:, 2] = 0
        s = pill(flat, heel, toe, .0470, .0500)
        side = np.arctan2(x - N[0], -(y + .06))
        tread = .004 * (np.sin(np.where(np.abs(x - .128) > .02, y, x) * 230) > .0) * smooth(.016, .012, z)
        sole = smax(s - .0035 + tread, np.abs(z - .0175) - .0175, .003)
        sole = np.maximum(sole, -np.maximum(np.abs(y - .000) - .012, z - .009))
        tongue = box(p, (N[0] + .001, -.034, .205), (.026, .009, .048), .008, Rx(.20))
        if detail:
            return np.minimum(up, tongue), sole
        return np.minimum(np.minimum(up, tongue), sole)
    v, t = sculpt(f, (.04, -.26, -.01), (.22, .13, .27), .0040)
    v[:, 2] = np.maximum(v[:, 2], 0)
    up, sole = f(v, True)
    n = noise(v, 30) + .5 * noise(v, 75, 3)
    c = np.tile(rgb("#2B2D2F"), (len(v), 1)) * (1.1 + .25 * n[:, None])
    c = mix(c, rgb("#5C5A52"), .45 * smooth(.2, 1, n) * smooth(-.05, -.15, v[:, 1]))
    c = np.where((sole < up)[:, None], rgb("#4A473E") * (1 + .25 * n[:, None]), c)
    parts = [(v, t, c, np.where(sole < up, .85, .50))]
    # laces
    top = [shoot_to(f, (N[0] + .001, -.4, z), (0, 1, -.0), .002)[0] if z > .11 else shoot_to(f, (B[0] - .003, y_, .3), (0, 0, -1), .002)[0]
           for z, y_ in ((.205, 0), (.182, 0), (.158, 0), (.135, 0), (.09, -.062), (.08, -.082), (.07, -.102))]
    for i in range(len(top) - 1):
        for k in (1, -1):
            a, b = top[i] + A(.019 * k, .006, 0), top[i + 1] + A(-.019 * k, .006, 0)
            m = (a + b) / 2 + A(0, -.006, .006)
            parts.append((*(q := tube(np.array([a, (a + m) / 2 + A(0, -.002, .001), m, (b + m) / 2 + A(0, -.002, .001), b]), .0026, 5)), np.tile(rgb("#6B6A66"), (len(q[0]), 1)), np.full(len(q[0]), .8)))
    for k in (1, -1):                                                                      # bow
        a = top[0] + A(0, -.006, 0)
        w = np.linspace(0, 2 * np.pi, 14)
        loop = a + np.stack([k * .016 * (1 - np.cos(w)), -.006 * np.sin(w / 2), -.010 * np.sin(w) - .010 * (1 - np.cos(w))], 1)
        parts.append((*(q := tube(loop, .0023, 5)), np.tile(rgb("#6B6A66"), (len(q[0]), 1)), np.full(len(q[0]), .8)))
        end = a + np.stack([k * .022 * np.linspace(0, 1, 5), np.linspace(0, -.008, 5), -.038 * np.linspace(0, 1, 5) ** 1.3], 1)
        parts.append((*(q := tube(end, .0021, 5)), np.tile(rgb("#6B6A66"), (len(q[0]), 1)), np.full(len(q[0]), .8)))
    v, t, c, r = join(parts)
    n = len(v)
    v, t, c, r = both(v, t, c, r)
    g = np.r_[np.zeros(n, int), np.ones(n, int)]
    return dict(v=v, f=t, col=c, rough=r, bump=.20, bones=("foot.L",), blend=.045, groups=g,
                group_names=[["shin.L", "foot.L", "toe.L"], ["shin.R", "foot.R", "toe.R"]])


PARTS = dict(tank=tank_part, shirt=shirt_part, arms=arms_part, trousers=trousers_part, gear=gear_part, boots=boots_part)
