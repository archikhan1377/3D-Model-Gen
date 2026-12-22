"""Pip's shape, described with maths.

body(p) returns the distance from points p to Pip's skin: negative inside, zero on the
surface. Simple shapes (ellipsoids, tapered capsules) are melted together, which is how
the blockout is made. body(p, detail=True) adds the sculpted details: folds, belt,
straps, stitching, smile. Change numbers here to change the character."""
import numpy as np
from pip_common import PALETTE as C, smooth, bump, mix, smin, smax, noise, curve

# Joint positions, reused later as the skeleton (left side; right is mirrored).
J = dict(
    shoulder=(.098, .000, .430), elbow=(.195, .004, .365), wrist=(.268, -.012, .298), hand=(.318, -.020, .253),
    thumb_a=(.286, -.034, .276), thumb_b=(.304, -.072, .262),
    hip=(.066, .000, .235), knee=(.069, -.006, .160), ankle=(.072, .008, .075), toe=(.078, -.072, .030),
    neck=(0, .004, .490), head=(0, .000, .525), eye=(.062, -.1235, .637),
)
J = {k: np.array(v, np.float32) for k, v in J.items()}

HEM = .207
torso_r = curve([.150, .207, .235, .280, .330, .385, .430, .462, .485, .505, .540],
                [.152, .151, .148, .134, .122, .119, .107, .086, .062, .050, .048])
SKIN, TUNIC, SLEEVE, TROUSER, BOOT, GLOVE = range(6)


def capsule(p, a, b, ra, rb):
    ab = b - a
    t = np.clip(((p - a) @ ab) / (ab @ ab), 0, 1)
    return np.linalg.norm(p - a - t[:, None] * ab, axis=1) - (ra + (rb - ra) * t), t


def ellipsoid(p, c, r):
    q = p - np.asarray(c, np.float32)
    r = np.asarray(r, np.float32)
    k0 = np.linalg.norm(q / r, axis=1)
    k1 = np.linalg.norm(q / (r * r), axis=1)
    return k0 * (k0 - 1) / np.maximum(k1, 1e-6)


def axis(a, b):
    d = b - a
    return d / np.linalg.norm(d)


HAND_X = axis(J["wrist"], J["hand"])                            # along the hand
HAND_Y = np.array([0, -1, 0], np.float32) + HAND_X * HAND_X[1]  # toward the thumb
HAND_Y /= np.linalg.norm(HAND_Y)
HAND_Z = np.cross(HAND_X, HAND_Y)


def body(p, detail=False, parts=False):
    p = np.asarray(p, np.float32)
    s = p.copy()
    s[:, 0] = np.abs(s[:, 0])                  # model one side, mirror it for free
    x, y, z = s.T
    th = np.arctan2(p[:, 0], -p[:, 1])         # angle around the body, 0 = front

    # head and neck
    head = ellipsoid(s, (0, 0, .640), (.158, .146, .140))
    soft = s.copy(); soft[:, 0] = np.sqrt(x * x + .022 ** 2)          # keeps the chin free of a centre crease
    head = smin(head, ellipsoid(soft, (.072, -.062, .598), (.078, .076, .066)), .05)
    head = smin(head, ellipsoid(s, (0, -.151, .611), (.024, .020, .019)), .014)
    neck, _ = capsule(s, np.array([0, .004, .46], np.float32), np.array([0, .002, .56], np.float32), .048, .050)
    head = smin(head, neck, .02)

    # tunic: a lathe shape, a little flatter front to back, hollow at the hem
    q = np.sqrt(x * x + (y / .87) ** 2)
    r = torso_r(z)
    torso = (q - r) * .93
    if detail:
        fold = smooth(.315, .215, z) * (.0042 * np.sin(9 * th + 1.3 * noise(p, 9, 1)) + .002 * np.sin(17 * th + 2))
        fold += bump(z, .358, .016) * .0022 * np.sin(13 * th + 2.2 * noise(p, 14, 2))
        fold += .0010 * noise(p, 26, 3)
        torso -= fold
        belt = smooth(.0145, .0115, np.abs(z - .331))
        torso -= .0055 * belt
        torso += .0014 * bump(np.abs(np.abs(z - .331) - .0085), 0, .0013) * smooth(-.35, .1, np.sin(th * 46))
        strap = smooth(.0135, .0110, np.abs(x - .060)) * smooth(.340, .346, z)
        torso -= .0042 * strap
        torso += .0012 * bump(np.abs(np.abs(x - .060) - .0082), 0, .0012) * smooth(-.35, .1, np.sin(z * 620)) * strap
        torso -= .0034 * smooth(.2290, .2262, z)
        torso += .0013 * bump(z, .2325, .0012) * smooth(-.35, .1, np.sin(th * 52))
        bx, bz = np.abs(x), np.abs(z - .331)
        buckle = smooth(.0215, .0195, bx) * smooth(.0195, .0175, bz) * (y < 0)
        hole = smooth(.0135, .0120, bx) * smooth(.0115, .0100, bz) * (y < 0)
        torso -= .0052 * buckle * (1 - hole)
        for bz0 in (.375, .412):
            rr = np.sqrt(x * x + (z - bz0) ** 2)
            torso -= (.0055 * smooth(.0085, .0060, rr) - .003 * smooth(.0030, .0016, np.abs(rr - .0032) + .0008)) * (y < 0)
        torso += .0016 * bump(x, 0, .0011) * (y < 0) * (z > .346) * (z < .47)
    torso = smax(smax(torso, HEM - z, .008), z - .525, .008)
    torso = smax(torso, -smax((q - (r - .018)) * .93, z - .232, .01), .006)

    # sleeves
    up, t1 = capsule(s, J["shoulder"], J["elbow"], .047, .042)
    lo, t2 = capsule(s, J["elbow"], J["wrist"], .042, .046)
    sleeve = smin(up, lo, .012)
    along = (s - J["wrist"]) @ axis(J["elbow"], J["wrist"])
    if detail:
        down = (s - J["elbow"]) @ axis(J["shoulder"], J["wrist"])
        sleeve -= .0030 * bump(down, 0, .030) * np.sin(down * 330 + 1.5 * noise(p, 18, 5))
        sleeve -= .0016 * noise(p, 24, 6)
        sleeve -= .0036 * smooth(-.024, -.0215, along)
        sleeve += .0013 * bump(along, -.0275, .0012)
    sleeve = smax(sleeve, along + .002, .005)
    core, _ = capsule(s, J["wrist"] - HAND_X * .02, J["wrist"] + HAND_X * .1, .034, .034)
    sleeve = smax(sleeve, -smax(core, -(along + .012), .004), .004)   # open cuff

    # gloves
    h = s - (J["wrist"] + HAND_X * .046)
    hl = np.stack([h @ HAND_X, h @ HAND_Y, h @ HAND_Z], 1)
    palm = ellipsoid(hl, (.002, 0, 0), (.051, .041, .030))
    wr, _ = capsule(s, J["wrist"] - HAND_X * .02, J["wrist"] + HAND_X * .03, .026, .024)
    glove = smin(palm, wr, .018)
    if detail:
        for off in (-.012, .010):
            glove += .0034 * bump(hl[:, 1], off, .0022) * smooth(.004, .020, hl[:, 0])
        glove -= .0007 * noise(p, 60, 7)
    th_, _ = capsule(s, J["thumb_a"], J["thumb_b"], .0155, .0145)
    glove = smin(glove, th_, .012)

    # trousers
    u, _ = capsule(s, J["hip"], J["knee"], .054, .049)
    l, _ = capsule(s, J["knee"], np.array([.071, .004, .115], np.float32), .049, .043)
    leg = smin(u, l, .012)
    if detail:
        leg -= .0032 * bump(z, .152, .022) * np.sin(z * 520 + 2 * noise(p, 22, 8)) + .001 * noise(p, 30, 9)

    # boots
    sh, _ = capsule(s, np.array([.071, .006, .122], np.float32), J["ankle"], .0455, .043)
    foot = ellipsoid(s, (.077, -.028, .036), (.052, .086, .050))
    boot = smin(sh, foot, .030)
    boot = smax(boot, z - .131, .008)
    ring = np.sqrt((np.sqrt((x - .071) ** 2 + (y - .006) ** 2) - .043) ** 2 + (z - .124) ** 2) - .0105
    boot = smin(boot, ring, .006)
    if detail:
        boot -= .0030 * smooth(.0175, .0150, z)
        boot += .0018 * bump(z, .0195, .0016)
        toe = np.sqrt(((x - .077) / .9) ** 2 + (y + .070) ** 2)
        boot += .0016 * bump(toe, .046, .0016) * (z > .02)
        boot -= .0022 * bump(z, .082, .016) * np.sin(z * 560 + 3 * noise(p, 20, 10))
        boot -= .0006 * noise(p, 55, 11)
        lace = (y < -.02) * (np.abs(x - .073) < .017)
        for lz in (.070, .086, .102):
            boot -= .0032 * bump(z + .22 * np.abs(x - .073), lz, .0030) * lace
    boot = smax(boot, -z, .006)

    if detail:                                  # face
        smile = .5805 + 9.5 * x * x
        head += .0036 * bump(z, smile, .0021) * smooth(.033, .029, x) * (y < -.05)
        head += .0022 * bump(np.sqrt((x - .034) ** 2 + (z - .5915) ** 2), 0, .0045) * (y < -.05)
        eye = np.sqrt((x - .062) ** 2 + (z - .637) ** 2)
        head -= .0009 * bump(eye, .040, .006) * (y < -.05)
        head -= .0007 * noise(p * np.array([1, 1, .15], np.float32), 70, 12) + .0008 * noise(p, 18, 13)

    d = [head, torso, sleeve, leg, boot, glove]
    if parts:
        return np.argmin(np.stack(d), 0).astype(np.int8)
    cloth = smin(torso, sleeve, .030)
    return np.minimum(np.minimum(smin(cloth, head, .006), np.minimum(leg, boot)), glove)


def gradient(f, p, e=4e-4):
    g = np.stack([f(p + np.eye(3, dtype=np.float32)[i] * e) - f(p - np.eye(3, dtype=np.float32)[i] * e) for i in range(3)], 1)
    n = np.linalg.norm(g, axis=1, keepdims=True)
    return g / np.maximum(n, 1e-9), n[:, 0] / (2 * e)


def snap(f, p, steps=6):
    """Move points onto the surface f = 0."""
    p = np.asarray(p, np.float32).copy()
    for _ in range(steps):
        n, slope = gradient(f, p)
        p -= n * np.clip(f(p) / np.maximum(slope, .5), -.02, .02)[:, None]
    return p


def body_paint(p):
    """Colour, roughness and metallic for every sculpt vertex."""
    part = body(p, True, parts=True)
    x, y, z = np.abs(p[:, 0]), p[:, 1], p[:, 2]
    th = np.arctan2(p[:, 0], -p[:, 1])
    n1, n2 = noise(p, 14, 20) * .5 + .5, noise(p, 45, 21) * .5 + .5
    out, rough, metal = np.zeros((len(p), 3), np.float32), np.full(len(p), .8, np.float32), np.zeros(len(p), np.float32)

    def fill(mask, col, r, m=0.0):
        out[mask], rough[mask], metal[mask] = col[mask], r, m
    one = np.ones(len(p), np.float32)
    flat = lambda c: np.broadcast_to(c, (len(p), 3))

    skin = mix(flat(C["skin"]), C["blush"], .75 * bump(np.sqrt((x - .096) ** 2 + ((z - .598) * 1.25) ** 2), 0, .026) * (y < 0))
    skin = mix(skin, C["blush"], .45 * bump(np.sqrt(x**2 + (z - .612) ** 2 + (y + .16) ** 2), 0, .017))
    skin = mix(skin, C["mouth"], .85 * bump(z, .5805 + 9.5 * x * x, .0026) * smooth(.034, .029, x) * (y < -.05))
    skin = mix(skin, C["gill_dark"], .22 * smooth(.56, .50, z) + .10 * n2)
    fill(part == SKIN, skin, .62)

    tunic = mix(flat(C["tunic"]), C["tunic_dark"], np.clip(.55 * smooth(.40, .20, z) + .35 * n1 - .1, 0, 1))
    fill((part == TUNIC) | (part == SLEEVE), tunic, .88)
    trim = mix(flat(C["trim"]), C["scarf_dark"], .25 * n1)
    fill((part == TUNIC) & (z < .2278), trim, .8)
    along = (np.stack([x, y, z], 1) - J["wrist"]) @ axis(J["elbow"], J["wrist"])
    fill((part == SLEEVE) & (along > -.0228), trim, .8)
    fill((part == TUNIC) & (z < .235) & (np.sqrt(x**2 + (y / .87) ** 2) < torso_r(z) - .010), mix(flat(C["tunic_dark"]), C["boot_dark"], .5 * one), .9)
    leather = mix(flat(C["belt"]), C["boot"], .5 * n2)
    fill((part == TUNIC) & (np.abs(x - .060) < .0125) & (z > .343), leather, .55)
    fill((part == TUNIC) & (np.abs(z - .331) < .0132), leather, .55)
    bk = (part == TUNIC) & (y < 0) & (x < .0207) & (np.abs(z - .331) < .0187) & ~((x < .0128) & (np.abs(z - .331) < .0108))
    fill(bk, flat(C["metal"]), .32, 1.0)
    for bz in (.375, .412):
        fill((part == TUNIC) & (y < 0) & (np.sqrt(x**2 + (z - bz) ** 2) < .0078), flat(C["trim"]), .5)

    fill(part == TROUSER, mix(flat(C["trousers"]), C["boot_dark"], .45 * n1), .9)
    boot = mix(flat(C["boot"]), C["boot_dark"], np.clip(.55 * smooth(.055, .0, z) + .35 * n2 - .1, 0, 1))
    fill(part == BOOT, boot, .58)
    fill((part == BOOT) & (z < .0165), mix(flat(C["boot_dark"]), C["boot"], .2 * n2), .85)
    fill((part == BOOT) & (z > .1125), mix(flat(C["trim"]), C["basket_dark"], .35 * n2), .85)
    lace = np.zeros(len(p))
    for lz in (.070, .086, .102):
        lace = np.maximum(lace, np.abs(z + .22 * np.abs(x - .073) - lz) < .0032)
    fill((part == BOOT) & (lace > 0) & (y < -.02) & (np.abs(x - .073) < .017), flat(C["spot"]), .8)
    fill(part == GLOVE, mix(flat(C["glove"]), C["belt"], .40 * n1), .62)
    return out, rough, metal
