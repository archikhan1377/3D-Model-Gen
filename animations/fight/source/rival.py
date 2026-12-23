"""The rival, "Cinder": a hooded brawler with an iron mask, magma-cracked skin and furnace gauntlets."""
from kit import *
from body import *

J = joints("rival")
SH, EL, WR = J["shoulder"], J["elbow"], J["wrist"]
TAILS = [("tabF", "hips", (0, -.155, 1.02), (0, -.180, .80), (0, -.185, .54)),
         ("tabB", "hips", (0, .150, 1.02), (0, .175, .80), (0, .185, .52))]
TRUNK = ["hips", "spine1", "spine2", "chest", "clav.L", "clav.R"]
IRON, BRONZE, CLOTH, LEATHER = rgb("#4A4543"), rgb("#8A5F36"), rgb("#6B1712"), rgb("#2E211C")
ASH = rgb("#3B322F")
HC = A(0, -.030, 1.822)

_z = [.84, .95, 1.02, 1.09, 1.18, 1.30, 1.44, 1.53, 1.60, 1.66, 1.75]
_w = [.170, .195, .190, .178, .176, .210, .250, .236, .150, .090, .075]
_h = [.115, .138, .136, .128, .126, .142, .160, .146, .105, .080, .072]
_c = [.012, .012, .006, .002, .004, .006, .010, .014, .016, .010, .0]


def trunk(p):
    z = p[:, 2]
    w, h, c = np.interp(z, _z, _w), np.interp(z, _z, _h), np.interp(z, _z, _c)
    x, y = p[:, 0] / w, (p[:, 1] - c) / h
    r = (np.abs(x) ** 2.3 + np.abs(y) ** 2.3) ** (1 / 2.3)
    d = (r - 1) * np.minimum(w, h) * 1.05
    q = absx(p)
    return smin(d, egg(q, (.105, -.092, 1.455), (.112, .070, .080)), .030)


def body_part():
    def f(p):
        q = absx(p)
        z = p[:, 2]
        d = trunk(p)
        d = smin(d, pill(q, (.050, .040, 1.690), (.215, .020, 1.590), .055, .078), .05)              # neck and shoulder muscle
        s, r, a = along(q, SH, EL)
        ar = np.interp(s, [-.3, .05, .45, .8, 1.1], [.090, .104, .092, .074, .072])
        arm = smax(r - ar - .012 * bump(s, .52, .22) * np.cos(a), (s - 1.0) * .325 - .02, .02)
        arm = smax(arm, (-.10 - s) * .325, .05)
        d = smin(d, arm, .040)
        s, r, a = along(q, EL, WR)
        fo = smax(r - np.interp(s, [-.1, .25, 1], [.076, .080, .05]), (s - .9) * .295, .01)
        d = smin(d, smax(fo, (-.1 - s) * .295, .02), .03)
        d = d + .010 * bump(q[:, 0], 0, .010) * smooth(-.02, -.08, p[:, 1]) * smooth(1.10, 1.2, z)      # centre line
        for zz in (1.335, 1.262, 1.190):
            d = d + .006 * bump(z, zz, .008) * smooth(.12, .08, q[:, 0]) * (p[:, 1] < 0)                # stomach muscles
        d = d + .008 * bump(z, 1.392 + .35 * (q[:, 0] - .1) ** 2, .010) * (p[:, 1] < -.03) * smooth(.24, .19, q[:, 0])
        return smax(d, 1.00 - z, .004)
    v, t = sculpt(f, (-.66, -.26, .98), (.66, .24, 1.78), .0055)
    q = absx(v)
    c = np.tile(ASH, (len(v), 1)) * (1.05 + .28 * noise(v, 22)[:, None] + .15 * noise(v, 60, 3)[:, None])
    s, _, _ = along(q, SH, EL)
    m = np.clip(.25 + .9 * smooth(-.1, 1.0, s) * (q[:, 0] > .24) + .75 * np.exp(-((q[:, 0] / .16) ** 2 + ((v[:, 2] - 1.40) / .16) ** 2)) + .35 * noise(v, 7, 4), 0, 1)
    return dict(v=v, f=t, col=c, rough=.62, bump=.55, glow=m, mat="magma", blend=.065,
                bones=TRUNK + ["neck"] + [f"{b}.{s}" for b in ("uparm", "uparm2", "fore", "fore2") for s in "LR"])


def gauntlet_part():
    h = J["hand_scale"]
    d, back = J["arm_dir"], -J["palm"]
    R = np.stack([A(0, -1, 0), d, back], 1)

    def f(p, detail=False):
        s, r, a = along(p, EL, WR)
        L = .295
        cuff = np.interp(s, [.05, .16, .45, .85, 1.0], [.112, .104, .092, .072, .068])
        arm = smax(r - cuff - .003 * np.cos(a * 6), np.abs(s - .53) * L - .47 * L, .004)
        for c in (.10, .97):
            arm = smin(arm, np.maximum(np.abs(r - np.interp(c, [0, 1], [.112, .070])) - .008, np.abs(s - c) * L - .013), .004)
        groove = np.min([np.abs(s - c) * L - .0065 for c in (.36, .52, .68)], 0)
        vent = np.maximum(groove, r - 9) * 1.
        arm_cut = smax(arm, -np.maximum(vent, cuff - .012 - r), .002)
        core = r - (cuff - .011)
        core = np.maximum(core, np.abs(s - .53) * L - .24 * L)
        hd, palm, fs, th = hand(p, J, 1.12)
        gl = hd - .0050
        al = (p - WR) @ d
        for n in FINGERS:                                                                            # segmented finger plates
            for k in (0, 1):
                m = (J[f"{n}{k}"] + J[f"{n}{k + 1}"]) / 2 + back * .010 * h
                gl = smin(gl, box(p, m, (.0095 * h, (.017, .010)[k] * h, .0055 * h), .004, R), .002)
            gl = smin(gl, ball(p, J[f"{n}0"] + back * .013 * h, .0155 * h), .003)
        gl = smin(gl, box(p, WR + d * .052 * h + back * .020 * h, (.036 * h, .034 * h, .008 * h), .007, R), .004)
        gem = ball(p, WR + d * .050 * h + back * .024 * h, .0165 * h)
        ring = smax(ball(p, WR + d * .050 * h + back * .021 * h, .0215 * h), -(gem - .001), .002)
        gl = np.minimum(smax(gl, -(gem - .001), .002), ring)
        if detail:
            return np.minimum(arm_cut, gl), np.minimum(core, gem), al, s, r - cuff
        return np.min([arm_cut, core, gl, gem], 0)
    v, t = sculpt(f, (.42, -.19, .80), (.98, .16, 1.42), .0040)
    metal, hot, al, s, rr = f(v, True)
    is_hot = hot < metal
    n = noise(v, 30) + .5 * noise(v, 85, 2)
    c = np.tile(IRON, (len(v), 1)) * (1 + .30 * n[:, None])
    c = mix(c, BRONZE, .85 * np.maximum(bump(s, .10, .05), bump(s, .97, .05)) * (rr > -.006))
    c = mix(c, rgb("#8F857C"), .5 * smooth(.5, 1.1, n))
    c[is_hot] = (.25, .04, .01)
    g, names = hand_groups(v, J, "L", ["fore.L", "fore2.L"])
    N = len(v)
    v, t, c, hotv, n = both(v, t, c, is_hot.astype(float), n)
    return dict(v=v, f=t, col=c, rough=.40 + .10 * n, metal=.85 * (1 - hotv), bump=.10, glow=hotv * 1.4, bones=("fore.L",), blend=.022,
                groups=np.concatenate([g, g + len(names)]), group_names=names + [[b[:-1] + "R" for b in x] for x in names])


def mask_part():
    def f(p, detail=False):
        q = absx(p) - HC
        x, y, z = q.T
        d = egg(q, (0, 0, .005), (.084, .098, .122))
        d = smin(d, pill(q, (0, -.082, .060), (0, -.098, -.070), .012, .016), .035)                    # centre ridge
        d = smin(d, pill(q, (.018, -.092, .026), (.070, -.062, .052), .0095, .0085), .008)              # angry brow plate
        d = smin(d, pill(q, (.050, -.070, -.030), (.022, -.088, -.095), .012, .010), .014)              # cheek plates
        u = (x - .040) * .92 + (z - .012) * .36
        w = -(x - .040) * .36 + (z - .012) * .92
        slit = np.maximum(np.maximum(np.abs(u) - .027, np.abs(w) - .0085 + .10 * np.abs(u)), y + .03)
        eye = np.maximum(slit - .001, d + .010)
        vents = np.maximum(np.min([np.abs(x - c) - .0028 for c in (.012, .024, .036)], 0), np.abs(z + .062) - .020 + .25 * x)
        vents = np.maximum(vents, y + .04)
        plate = smax(smax(d, -np.maximum(slit, -d - .020), .0015), -np.maximum(vents, -d - .009), .0015)
        plate = smax(plate, y - .030, .004)
        plate = smax(plate, -z - .118, .004)
        if detail:
            return plate, eye, vents
        return np.minimum(plate, eye)
    v, t = sculpt(f, (-.11, -.17, 1.68), (.11, .02, 1.97), .0024)
    plate, eye, vents = f(v, True)
    q = absx(v) - HC
    n = noise(v, 40) + .5 * noise(v, 110, 4)
    c = np.tile(rgb("#5B5552"), (len(v), 1)) * (1 + .32 * n[:, None])
    c = mix(c, BRONZE, .8 * np.exp(-((q[:, 0]) / .010) ** 2) * (q[:, 2] > -.05))
    hot = np.where(eye < plate, 1.7, 0) + np.where((vents < .0008) & (plate < eye), .55, 0)
    c[eye < plate] = (.4, .08, .02)
    return dict(v=v, f=t, col=c, rough=.36 + .1 * n, metal=np.where(eye < plate, 0, .9), bump=.08, glow=hot, bones=("head",))


def hood_part():
    def f(p):
        q = absx(p)
        x, y, z = q.T
        k = p - HC
        d = egg(p, (0, .012, 1.838), (.128, .150, .163))
        d = smin(d, pill(p, (0, .05, 1.96), (0, .150, 1.930), .050, .028), .06)                          # peak
        d = smin(d, egg(q, (0, .030, 1.650), (.215, .170, .080)), .055)                                   # shoulder cape
        d = d - folds(p, .0085, .75, 41, (1.4, 1.4, .5)) * .8
        shell = smax(d, -(d + .010), .003)
        face = np.sqrt((x / .088) ** 2 + ((z - 1.832) / .132) ** 2) - 1
        shell = np.where(y < .02, smax(shell, -face * .09, .004), shell)
        rim = np.maximum(np.abs(face * .09 - .006) - .006, np.abs(d) - .0085)
        shell = np.where(y < -.02, smin(shell, rim, .004), shell)
        vee = 1.600 - .55 * np.maximum(-y - .10, 0) + .016 * np.sin(np.arctan2(p[:, 0], y) * 7)
        return smax(shell, vee - z, .004)
    v, t = sculpt(f, (-.27, -.22, 1.54), (.27, .24, 2.05), .0050)
    q = absx(v)
    n = noise(v, 18) + .5 * noise(v, 50, 6)
    c = np.tile(CLOTH, (len(v), 1)) * (1 + .22 * n[:, None])
    inside = np.sqrt((q[:, 0] / .12) ** 2 + ((v[:, 1] - .012) / .142) ** 2 + ((v[:, 2] - 1.838) / .155) ** 2) < 1
    c = np.where(inside[:, None], c * .35, c)
    c = mix(c, rgb("#1A0E0C"), .75 * smooth(1.625, 1.592, v[:, 2] + .012 * n))
    return dict(v=v, f=t, col=c, rough=.88, bump=.30, bones=["head", "neck", "chest", "clav.L", "clav.R"], blend=.06,
                rigid=("head", smooth(1.66, 1.77, v[:, 2])))


def legs_field(p):
    q = absx(p)
    H, K, N = J["hip"], J["knee"], J["ankle"]
    L = []
    for m in (1, -1):
        qq = p * A(m, 1, 1)
        th = pill(qq, H + A(0, 0, .02), K, .118, .088)
        sh = pill(qq, K, N + A(0, .004, .12), .086, .074)
        L.append(smin(th, sh, .04))
    d = smin(L[0], L[1], .025)
    d = smin(d, smax(trunk(p) - .006, .93 - p[:, 2], .05), .05)
    d = smin(d, egg(q, (.090, .070, .965), (.100, .080, .095)), .03)
    d = d - folds(p, .0080, .75, 52, (1, 1, 1.3))
    return smax(smax(d, p[:, 2] - 1.07, .004), .22 - p[:, 2], .01)


def legs_part():
    v, t = sculpt(legs_field, (-.32, -.20, .20), (.32, .24, 1.09), .0068)
    n = noise(v, 11) + .5 * noise(v, 28, 2)
    c = np.tile(rgb("#241B1C"), (len(v), 1)) * (1 + .3 * n[:, None])
    c = mix(c, rgb("#5A3A2A"), .35 * smooth(.3, 1, n))
    return dict(v=v, f=t, col=c, rough=.85, bump=.25, blend=.07, bones=["hips", "spine1"] + [f"{b}.{s}" for b in ("thigh", "thigh2", "shin") for s in "LR"])


def greaves_part():
    N, B, T = J["ankle"], J["ball"], J["toe"]
    K = J["knee"]

    def f(p):
        x, y, z = p.T
        s, r, a = along(p, K, N)
        fr = np.interp(z, [.12, .22, .40, .56], [.078, .080, .098, .100])
        shin = smax(np.abs(r - fr) - .006, np.maximum(.150 - z, z - .500 - .05 * np.cos(a)), .004)
        shin = np.where(np.cos(a) > -.25, shin, np.maximum(shin, .02))
        shin = smin(shin, pill(p, (K[0], K[1] - .098, .500), (N[0], N[1] - .105, .190), .012, .012), .014)
        knee = smax(egg(p, K + A(0, -.052, .012), (.068, .060, .080)), y - K[1] + .035, .006)
        knee = smin(knee, pill(p, K + A(0, -.100, .012), K + A(0, -.140, .040), .022, .004), .012)          # knee spike
        shaft = smax(pill(p, N, (N[0], .036, .26), .068, .074), z - .235, .01)
        foot = smin(pill(p, (N[0], .036, .072), (B[0], B[1], .060), .062, .058), pill(p, (B[0], B[1], .056), (T[0], T[1] - .010, .050), .060, .050), .02)
        foot = smin(smax(foot, .024 - z, .004), shaft, .03)
        plates = foot - .006 * (np.sin(np.clip(y, -.24, -.02) * 95) > .2) * (z > .045) * (y < -.02)
        flat = p.copy()
        flat[:, 2] = 0
        sole = smax(pill(flat, (N[0], .052, 0), (T[0], T[1] - .012, 0), .062, .064) - .004, np.abs(z - .017) - .017, .004)
        return np.min([shin, knee, plates, sole], 0)
    v, t = sculpt(f, (.02, -.30, -.01), (.30, .16, .68), .0052)
    v[:, 2] = np.maximum(v[:, 2], 0)
    n = noise(v, 24) + .5 * noise(v, 70, 3)
    c = np.tile(IRON, (len(v), 1)) * (.95 + .30 * n[:, None])
    low = v[:, 2] < .034
    c = np.where(low[:, None], LEATHER, c)
    c = mix(c, BRONZE, .8 * bump(v[:, 2], .165, .012) * (v[:, 1] < .06))
    N_ = len(v)
    v, t, c, n, low = both(v, t, c, n, low.astype(float))
    return dict(v=v, f=t, col=c, rough=.45 + .1 * n, metal=.8 * (1 - low), bump=.12, bones=("foot.L",), blend=.04,
                groups=np.r_[np.zeros(N_, int), np.ones(N_, int)],
                group_names=[["thigh2.L", "shin.L", "foot.L", "toe.L"], ["thigh2.R", "shin.R", "foot.R", "toe.R"]])


def armour_part():
    """Belt, chest strap and shoulder plates."""
    hip = lambda p: smax(trunk(p) - .008, .95 - p[:, 2], .05)

    def f(p, detail=False):
        q = absx(p)
        x, y, z = p.T
        t = trunk(p)
        belt = smax(np.abs(hip(p) - .008) - .009, np.abs(z - 1.045) - .036, .004)
        plaque = smax(egg(p, (0, -.150, 1.045), (.062, .030, .058)), -egg(p, (0, -.176, 1.045), (.030, .014, .028)), .003)
        gem = egg(p, (0, -.165, 1.045), (.026, .016, .024))
        lineA = (x * .62 + (z - 1.36) * .785)
        strap = smax(np.abs(t - .006) - .006, np.abs(lineA) - .030, .003)
        strap = np.maximum(strap, np.abs(z - 1.31) - .25)
        s, r, a = along(q, SH - J["arm_dir"] * .02, EL)
        dome = egg(q, SH + A(.020, .0, .018), (.150, .142, .118))
        k = np.interp(np.clip((SH[2] + .05 - (q[:, 2] - .55 * (q[:, 0] - SH[0]))) / .17, 0, 1), [0, .33, .34, .66, .67, 1], [0, .008, 0, .008, 0, .008])
        pa = smax(np.abs(dome - k) - .006, -(q[:, 0] - .155) * .9 - (q[:, 2] - 1.62) * .2, .004)
        pa = smax(pa, (s - .46) * .3, .004)
        pa = smax(pa, 1.50 - q[:, 2] - .3 * (q[:, 0] - .2), .004)
        sp = np.min([pill(q, SH + A(*o) * .12, SH + A(*o) * w, .020, .002) for o, w in (((.55, -.25, .75), .235), ((.80, .10, .50), .225), ((.25, .15, .90), .205))], 0)
        pa = smin(pa, sp, .012)
        if detail:
            return belt, plaque, gem, strap, pa
        return np.min([belt, plaque, gem, strap, pa], 0)
    v, t = sculpt(f, (-.50, -.25, .98), (.50, .24, 1.85), .0052)
    k = np.stack(f(v, True), 1).argmin(1)
    n = noise(v, 24) + .5 * noise(v, 70, 3)
    c = np.stack([LEATHER, BRONZE, A(.3, .05, .01), LEATHER, IRON])[k] * (1 + .30 * n[:, None])
    c = np.where(((k == 0) & (np.abs(np.abs(v[:, 2] - 1.045) - .028) < .006))[:, None], BRONZE, c)
    q = absx(v)
    tip = smooth(.16, .23, np.linalg.norm(q - SH, axis=1)) * (k == 4) * (q[:, 2] > SH[2])
    c = mix(c, rgb("#A0968C"), .6 * tip)
    g = np.where(k == 4, np.where(v[:, 0] > 0, 1, 2), np.where(k == 3, 3, 0))
    return dict(v=v, f=t, col=c, rough=np.array([.55, .35, .3, .55, .42])[k] + .08 * n, metal=np.array([0, .9, 0, 0, .85])[k], bump=.12,
                glow=(k == 2) * 1.6, bones=("hips",), blend=.05, groups=g,
                group_names=[["hips"], ["clav.L", "uparm.L"], ["clav.R", "uparm.R"], ["spine1", "spine2", "chest", "clav.L", "clav.R"]])


def cloth_part():
    parts = []
    for k, y0 in ((-1, -.150), (1, .150)):
        def tab(U, V):
            x = (U - .5) * np.interp(V, [0, .7, 1], [.215, .260, .235])
            z = 1.040 - V * .50 - .020 * np.abs(np.sin(U * 9 + k)) * V ** 6
            y = y0 + k * (.018 + .030 * V ** .8 + .014 * np.sin(U * np.pi * 3 + 1) * V) - k * .55 * x ** 2 * 1.6
            return x, y, z
        v, f, uv = sheet(tab, 40, 70, .006)
        n = noise(v, 16) + .5 * noise(v, 50, 6)
        c = np.tile(CLOTH, (len(v), 1)) * (1 + .25 * n[:, None])
        e = np.minimum(uv[:, 0], 1 - uv[:, 0])
        c = mix(c, BRONZE * .8, .9 * np.exp(-((e - .09) / .022) ** 2))
        burnt = smooth(.80, 1.0, uv[:, 1] + .10 * n)
        c = mix(c, rgb("#0D0807"), .92 * burnt)
        ember = np.exp(-((uv[:, 1] + .10 * n - .86) / .012) ** 2) * .5
        parts.append((v, f, c, ember))
    v, f, c, g = join(parts)
    return dict(v=v, f=f, col=c, rough=.88, bump=.30, glow=g, blend=.09, bones=("hips",), groups=(v[:, 1] > 0).astype(int),
                group_names=[["hips", "tabF1", "tabF2"], ["hips", "tabB1", "tabB2"]])


PARTS = dict(body=body_part, gauntlet=gauntlet_part, mask=mask_part, hood=hood_part, legs=legs_part, greaves=greaves_part,
             armour=armour_part, cloth=cloth_part)
