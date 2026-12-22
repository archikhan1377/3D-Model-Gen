"""Everything Pip wears or carries, plus the eyes, lids and brows.

Each part is a grid: u runs around it, v runs along it. The same function makes the
light game mesh (few grid lines) and the detailed sculpt (many lines plus detail)."""
import numpy as np
from mathutils import Matrix, Vector
from pip_common import PALETTE as C, smooth, bump, mix, noise, curve
from pip_shape import J

TAU = 2 * np.pi


def frame(loc, rx=0, ry=0, rz=0):
    m = Matrix.Rotation(np.radians(rz), 3, "Z") @ Matrix.Rotation(np.radians(ry), 3, "Y") @ Matrix.Rotation(np.radians(rx), 3, "X")
    m, loc = np.array(m, np.float32), np.asarray(loc, np.float32)
    return lambda p: p @ m.T + loc


def flat(c, n):
    return np.broadcast_to(c, (n, 3)).copy()


def lathe(prof, place, warp=None, detail=None, squash=1.0):
    v_, r_, z_ = zip(*prof)
    R, Z = curve(v_, r_), curve(v_, z_)

    def fn(u, v, d):
        a, r, z = u * TAU, R(v), Z(v)
        if d and detail is not None:
            e = 2e-3
            tr, tz = R(np.minimum(v + e, 1)) - R(np.maximum(v - e, 0)), Z(np.minimum(v + e, 1)) - Z(np.maximum(v - e, 0))
            l = np.maximum(np.hypot(tr, tz), 1e-9)
            h = detail(u, v, r, z)
            r, z = r - h * tz / l, z + h * tr / l
        p = np.stack([r * np.sin(a), -r * np.cos(a) * squash, z], -1)
        return place(warp(p, a) if warp else p)
    return fn


# ------------------------------------------------------------------ hat
HAT_AT = frame((0, .010, .712), rx=-10, ry=-4)
hat_prof = [(0, .010, .268), (.10, .034, .238), (.20, .066, .196), (.31, .108, .146), (.42, .160, .098), (.53, .222, .052),
            (.61, .272, .020), (.66, .296, .003), (.70, .302, -.009), (.74, .292, -.017), (.82, .245, -.008), (.91, .180, .008), (1, .112, .020)]
SPOTS = [(-.06, .47, .034), (.075, .36, .026), (.17, .50, .038), (.30, .40, .030), (.42, .52, .034), (.55, .36, .030),
         (.66, .50, .036), (.80, .41, .027), (.02, .575, .018), (.24, .24, .022), (.87, .555, .024), (.94, .26, .020), (.49, .20, .018)]


def hat_warp(p, a):
    r = np.hypot(p[:, 0], p[:, 1])
    s = np.clip((p[:, 2] - .10) / .17, 0, 1)
    p[:, 0] += -.050 * s**2 + .012 * np.sin(s * 3)
    p[:, 1] += .060 * s**2
    p[:, 2] += (.011 * np.sin(3 * a + .6) + .006 * np.sin(5 * a + 2)) * (r / .3) ** 2 - .020 * s**3
    return p


def hat_spot(u, r, z):
    a = u * TAU
    q = np.stack([r * np.sin(a), -r * np.cos(a), z], -1)
    v_, R_, Z_ = zip(*hat_prof)
    RR, ZZ = curve(v_, R_), curve(v_, Z_)
    best = np.full(len(u), 9.0)
    for su, sv, size in SPOTS:
        sr, sz, sa = RR(sv), ZZ(sv), su * TAU
        c = np.array([sr * np.sin(sa), -sr * np.cos(sa), sz])
        best = np.minimum(best, np.linalg.norm(q - c, axis=1) / size + .10 * noise(q, 40, 31))
    return best


def hat_detail(u, v, r, z):
    top = v < .68
    h = np.where(top, .0045 * smooth(1.0, .78, hat_spot(u, r, z)), 0)
    q = np.stack([r * np.sin(u * TAU), r * np.cos(u * TAU), z], -1)
    h += np.where(top, .0011 * noise(q, 26, 32) + .0004 * noise(q, 90, 33), 0)
    h += np.where(top, -.0016 * bump(v, .645, .006), 0)
    gills = np.abs(np.sin(u * TAU * 34)) ** .7
    h += np.where(v > .755, -.0055 * (1 - gills) * smooth(.755, .79, v), 0)
    return h


def hat_paint(u, v, p):
    n = len(u)
    v_, R_, Z_ = zip(*hat_prof)
    r, z = curve(v_, R_)(v), curve(v_, Z_)(v)
    k = noise(p, 16, 34) * .5 + .5
    top = mix(flat(C["hat"], n), C["hat_light"], np.clip(.75 * smooth(.30, .66, v) + .30 * (k - .5), 0, 1))
    top = mix(top, C["spot"], smooth(1.02, .92, hat_spot(u, r, z)))
    top = mix(top, C["spot"], .6 * bump(v, .69, .018))
    g = np.abs(np.sin(u * TAU * 34)) ** .7
    under = mix(flat(C["gill_dark"], n), C["gill"], np.clip(.25 + .75 * g, 0, 1))
    under = mix(under, C["gill_dark"], .45 * smooth(.86, 1.0, v))
    return mix(top, under, smooth(.725, .745, v)), np.where(v < .73, .55, .8), 0


# ------------------------------------------------------------------ scarf
def scarf_ring(u, v, d):
    a, b = u * TAU, v * TAU
    h = 0
    if d:
        h = .0042 * np.sin(3 * b + 2 * a + .6 * np.sin(3 * a)) + .0016 * np.sin(7 * b - 3 * a)
        h = h + .0008 * np.sin(a * 150) * (np.sin(b * 60) > 0)
    rr, rz = .0265 + h, .0255 + h
    cr = 1 + .05 * np.sin(2 * a + 1)
    x, y = (.079 * cr + rr * np.cos(b)) * np.sin(a), -(.074 * cr + rr * np.cos(b)) * np.cos(a)
    return np.stack([x, y + .002, .497 - .010 * np.cos(a) + rz * np.sin(b)], -1)


def scarf_col(p, stripes=None):
    n = len(p)
    c = mix(flat(C["scarf"], n), C["scarf_dark"], np.clip(.35 * (noise(p, 24, 41) * .5 + .5), 0, 1))
    if stripes is not None:
        c = mix(c, C["hat"], stripes)
    return c, .92, 0


def tail(path, widths, thick, turn):
    t = np.linspace(0, 1, len(path))
    P = [curve(t, [q[i] for q in path]) for i in range(3)]
    W = curve(t, widths)
    ca, sa = np.cos(np.radians(turn)), np.sin(np.radians(turn))

    def fn(u, v, d):
        a = u * TAU
        c, s = np.cos(a), np.sin(a)
        c, s = np.sign(c) * np.abs(c) ** .75, np.sign(s) * np.abs(s) ** .75
        w, k = W(v) * c, thick * s
        if d:
            k = k + np.sign(s) * np.abs(s) * (.0016 * np.sin(w * 420 + 3 * v) + .0007 * np.sin(v * 170))
            fringe = smooth(.86, .90, v)
            k = k - np.sign(s) * np.abs(s) * fringe * .0030 * (np.abs(np.sin(w * 520)) < .45)
        return np.stack([P[0](v) + w * ca, P[1](v) + k + w * sa, P[2](v)], -1)
    return fn


TAIL_A = [(.040, -.108, .482), (.052, -.117, .452), (.058, -.117, .418), (.060, -.118, .380), (.063, -.121, .345)]
TAIL_B = [(.036, -.110, .480), (.028, -.120, .455), (.024, -.121, .428), (.022, -.124, .400)]
stripes = lambda u, v, p: scarf_col(p, np.maximum(bump(v, .70, .035) > .5, bump(v, .82, .035) > .5) * 1.0)

# ------------------------------------------------------------------ basket
BASKET_AT = frame((0, .183, .372), rx=-7)
basket_prof = [(0, .050, -.082), (.08, .063, -.080), (.30, .070, -.040), (.55, .077, .010), (.76, .083, .052), (.82, .090, .060),
               (.88, .090, .071), (.93, .080, .072), (1, .070, .040)]


def basket_detail(u, v, r, z):
    wall = smooth(.10, .13, v) * smooth(.77, .75, v)
    row = v / .064
    over = np.cos(u * TAU * 12 + np.pi * np.floor(row))
    h = wall * (.0020 * np.abs(np.sin(np.pi * row)) + .0024 * over * np.abs(np.sin(np.pi * row)) - .0018)
    rim = smooth(.78, .80, v) * smooth(.95, .92, v)
    return h + rim * .0022 * np.sin(u * TAU * 26 + v * 40)


def basket_paint(u, v, p):
    row = v / .064
    over = np.cos(u * TAU * 12 + np.pi * np.floor(row)) * np.abs(np.sin(np.pi * row))
    k = np.clip(.5 - .5 * over + .25 * noise(p, 30, 51), 0, 1)
    c = mix(flat(C["basket"], len(u)), C["basket_dark"], k * .8)
    c = mix(c, C["basket_dark"], .55 * (v > .78) + .5 * (v > .93))
    return c, .75, 0


moss = lathe([(0, .004, .064), (.4, .034, .061), (.75, .062, .053), (1, .078, .040)], BASKET_AT, squash=.98,
             detail=lambda u, v, r, z: .004 * noise(np.stack([r * np.sin(u * TAU), r * np.cos(u * TAU), z], -1), 90, 52)
             + .003 * noise(np.stack([r * np.sin(u * TAU), r * np.cos(u * TAU), z], -1), 200, 53))


def shroom(loc, size, tilt, colour):
    at = frame(loc, *tilt)
    place = lambda p: BASKET_AT(at(p * size))
    prof = [(0, .010, 0), (.12, .012, .012), (.32, .010, .030), (.40, .013, .036), (.50, .030, .034), (.58, .034, .038), (.72, .029, .052), (.88, .015, .062), (1, .003, .064)]

    def paint(u, v, p):
        c = mix(flat(C["gill"], len(u)), C["gill_dark"], .8 * bump(v, .44, .05))
        c = mix(c, C[colour], smooth(.55, .58, v))
        return c, .5, 0
    det = lambda u, v, r, z: np.where((v > .41) & (v < .54), -.0025 * (np.sin(u * TAU * 14) < 0), .0006 * np.sin(u * 50))
    return lathe(prof, place, detail=det), paint


# ------------------------------------------------------------------ face pieces
EYE_R = .0345


def eye_frame(side):
    e = J["eye"] * np.array([side, 1, 1], np.float32)
    return e, frame(e, rz=11 * side)


def dome(side, radius, rot=0.0, span=100):
    """Part of a sphere whose pole points out of the face (or up, once rotated)."""
    _, place = eye_frame(side)
    m = np.array(Matrix.Rotation(np.radians(rot), 3, "X"), np.float32)

    def fn(u, v, d):
        a, b = u * TAU, np.radians(2 + (span - 2) * v)
        p = np.stack([radius * np.sin(b) * np.sin(a), -radius * np.cos(b), radius * np.sin(b) * np.cos(a)], -1)
        return place(p @ m.T)
    return fn


def eye_paint(side):
    e, _ = eye_frame(side)

    def paint(u, v, p):
        q = (p - e) / EYE_R
        x, z = q[:, 0] - .19 * side, q[:, 2]
        r = np.hypot(x, z)
        c = mix(flat(C["eye"], len(u)), C["iris"], .9 * smooth(.95, .55, r) * smooth(.25, -.65, z))
        c = mix(c, C["eye"], smooth(.42, .36, r))
        c = mix(c, C["white"], smooth(.27, .23, np.hypot(x + .30, z - .36)))
        c = mix(c, C["white"], .75 * smooth(.13, .10, np.hypot(x - .30, z + .34)))
        return c, .12, 0
    return paint


def lid_paint(u, v, p):
    c = mix(flat(C["skin"], len(u)), C["blush"], .12)
    return mix(c, C["eye"], smooth(.84, .90, v)), .62, 0          # bold lash line, so shut eyes read from far away


def brow(side):
    path = [(.036, -.1435, .692), (.054, -.1400, .7000), (.074, -.1285, .6985), (.090, -.1155, .690)]
    t = np.linspace(0, 1, 4)
    P = [curve(t, [q[i] * (side if i == 0 else 1) for q in path]) for i in range(3)]
    T = curve(t, [.0050, .0068, .0062, .0034])

    def fn(u, v, d):
        a = u * TAU
        k = T(v) * (1 + (.045 * np.sin(v * 46 + 2 * np.cos(a)) if d else 0))
        return np.stack([P[0](v), P[1](v) - k * .8 * np.cos(a), P[2](v) + k * np.sin(a) * side], -1)
    return fn


plain = lambda name, r: (lambda u, v, p: (mix(flat(C[name], len(u)), C["boot_dark"], .3 * (noise(p, 50, 61) * .5 + .5)), r, 0))

LID_OPEN = -142.0     # degrees; the lid tucks up into the head when the eye is open

# object, part, function, paint, light grid (around, along), sculpt grid, closed ends, bone
PARTS = []


def add(ob, part, fn, paint, low, high, caps=(True, True), bone=None, torus=False, rings=(), lines=(), density=1.0):
    """rings and lines are the UV seams: row numbers and column numbers of the light grid."""
    PARTS.append(dict(ob=ob, part=part, fn=fn, paint=paint, low=low, high=high, caps=caps, bone=bone, torus=torus,
                      rings=rings, lines=lines, density=density))


add("Hat", "Hat", lathe(hat_prof, HAT_AT, hat_warp, hat_detail), hat_paint,
    (40, [.05, .10, .16, .22, .29, .36, .43, .50, .565, .62, .665, .70, .74, .80, .87, .94, 1]), (960, 380), (True, False), "head",
    rings=(11,), lines=(20,), density=.85)
add("Scarf", "Wrap", scarf_ring, lambda u, v, p: scarf_col(p), (28, 10), (700, 160), (False, False), "neck", torus=True, rings=(5,), lines=(14,), density=.9)
add("Scarf", "Knot", (lambda u, v, d: np.stack([
    .040 + (.0215 + (.0022 * np.sin(u * TAU * 5 + 5 * v) if d else 0)) * np.sin(np.pi * (.03 + .94 * v)) * np.cos(u * TAU),
    -.103 - (.0165 + (.0022 * np.sin(u * TAU * 5 + 5 * v) if d else 0)) * np.sin(np.pi * (.03 + .94 * v)) * np.sin(u * TAU),
    .484 + .0215 * np.cos(np.pi * (.03 + .94 * v))], -1)),
    lambda u, v, p: scarf_col(p), (10, [.12, .30, .50, .70, .88]), (200, 120), (True, True), "neck", lines=(2,))
add("Scarf", "TailA", tail(TAIL_A, [.013, .019, .021, .022, .023], .0062, 14), stripes, (8, [0, .14, .28, .42, .56, .70, .85, 1]), (180, 280), (True, True), "tail_a", rings=(0, 7), lines=(0, 4))
add("Scarf", "TailB", tail(TAIL_B, [.012, .017, .019, .020], .0058, -6), stripes, (8, [0, .2, .4, .6, .8, 1]), (180, 220), (True, True), "tail_b", rings=(0, 5), lines=(0, 4))
add("Basket", "Basket", lathe(basket_prof, BASKET_AT, detail=basket_detail, squash=.92), basket_paint, (24, [.05, .10, .25, .42, .59, .765, .80, .85, .90, .94, 1]), (640, 360), (True, False), "basket", rings=(1, 8), lines=(0,))
add("Basket", "Moss", moss, lambda u, v, p: (mix(flat(C["moss"], len(u)), C["tunic_dark"], np.clip(.5 + .6 * noise(p, 120, 54), 0, 1)), .95, 0),
    (16, [.35, .70, 1]), (320, 110), (True, False), "basket", density=.7)
for i, (loc, size, tilt, col) in enumerate([((-.030, .012, .050), 1.12, (4, -16, 0), "scarf_dark"),
                                            ((.030, .018, .050), .92, (-8, 18, 0), "spot"),
                                            ((.004, -.022, .052), .74, (14, 4, 0), "blush")]):
    f, pt = shroom(loc, size, tilt, col)
    add("Basket", f"Shroom{'ABC'[i]}", f, pt, (12, [0, .22, .38, .48, .56, .66, .80, .92]), (180, 160), (False, True), "basket", rings=(4,), lines=(6,), density=.8)
for side, s in ((1, "L"), (-1, "R")):
    add("Face", f"{s}_Eye", dome(side, EYE_R, span=92), eye_paint(side), (16, [.25, .5, .75, 1]), (200, 90), (True, False), "head", density=1.8)
    add("Face", f"{s}_Lid", dome(side, EYE_R + .0022, rot=LID_OPEN, span=90), lid_paint, (16, [.25, .5, .75, 1]), (160, 80), (True, False), f"{s}_eyelid", density=.8)
    add("Face", f"{s}_Brow", brow(side), plain("brow", .8), (8, [0, .2, .4, .6, .8, 1]), (80, 80), (True, True), f"{s}_brow", lines=(4,))


def grid(part, res, detail):
    """Build one part. Returns verts, quads, end-cap triangles, u, v."""
    nu, vs = res
    fn = part["fn"]
    u = np.arange(nu) / nu
    if isinstance(vs, int):
        vs = np.arange(vs) / vs if part["torus"] else np.linspace(0, 1, vs)
    vs, nv = np.asarray(vs, float), len(vs)
    V, U = [a.ravel() for a in np.meshgrid(vs, u, indexing="ij")]
    P = fn(U, V, detail)
    i, j = [a.ravel() for a in np.meshgrid(np.arange(nv if part["torus"] else nv - 1), np.arange(nu), indexing="ij")]
    j2, i2 = (j + 1) % nu, (i + 1) % nv
    F = np.stack([i * nu + j, i2 * nu + j, i2 * nu + j2, i * nu + j2], 1)
    extra = []
    for end, on in enumerate(part["caps"]):
        if on:
            tip = fn(u, np.full(nu, float(end)), False).mean(0)
            P = np.vstack([P, tip]); U, V = np.append(U, 0), np.append(V, float(end))
            b = (nv - 1) * nu * end
            for k in range(nu):
                e = (b + k, b + (k + 1) % nu)
                extra.append((len(P) - 1, *(e if end == 0 else e[::-1])))
    return P, F, extra, U, V
