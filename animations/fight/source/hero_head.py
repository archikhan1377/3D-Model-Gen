"""The hero's head: skull, face, eyes, brows, ears and swept-back hair."""
from kit import *

HC, HS = np.array([0, -.008, 1.690]), 1.07            # head centre and size on the body
SKIN, SKIN_DARK, SKIN_RED = rgb("#B67C55"), rgb("#70442E"), rgb("#B0614A")
LIP, HAIR, STUBBLE = rgb("#A06153"), rgb("#0B0A0C"), rgb("#40332F")
EYE = A(.0318, -.0690, .0030)
ER = .0162


def to_world(v):
    return (np.asarray(v) * HS + HC).astype(np.float32)


def lids(q):
    """How open the eye is at this point: negative inside the almond-shaped opening. q uses |x|."""
    x = (q[:, 0] - EYE[0]) / .0178
    z = q[:, 2] - EYE[2]
    top = .0072 * np.clip(1 - np.abs(x + .12) ** 2.2, 0, 1) - .0009 + .0011 * x     # lower near the nose: a glare
    low = -.0060 * np.clip(1 - np.abs(x) ** 2.0, 0, 1) + .0006 + .0010 * x
    return np.maximum(np.maximum(z - top, low - z), (np.abs(x) - 1.0) * .0178)


def face(p):
    """Distance to the head surface, in head units (face looks along -Y)."""
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    x, y, z = q.T
    d = egg(q, (0, .020, .040), (.0755, .096, .083))                       # skull
    d = smin(d, egg(q, (0, -.028, .012), (.0660, .062, .080)), .025)       # face mass
    d = smin(d, egg(q, (0, -.030, -.048), (.0535, .052, .056)), .022)      # lower face
    jaw = np.minimum(pill(q, (.0575, .012, -.046), (.0390, -.044, -.088), .0125, .0125),
                     pill(q, (.0390, -.044, -.088), (.0140, -.066, -.1000), .0125, .0140))
    d = smin(d, jaw, .020)
    d = smin(d, egg(q, (0, -.0710, -.0960), (.0215, .0125, .0140)), .014)  # chin
    d = smin(d, egg(q, (.0480, -.048, -.0130), (.0200, .0230, .0125)), .018)   # cheekbones
    d = smax(d, -egg(q, (.0600, -.071, -.053), (.0165, .0170, .0290)), .022)   # hollow cheeks
    d = smin(d, pill(q, (.0480, -.0645, .0245), (.0130, -.0835, .0165), .0085, .0082), .012)   # brow ridge, angled down
    d = smax(d, -egg(q, (.0325, -.0930, .0035), (.0225, .0150, .0128)), .010)  # eye sockets
    # nose
    d = smin(d, pill(q, (0, -.0845, .0130), (0, -.1085, -.0270), .0068, .0092), .011)
    d = smin(d, egg(q, (0, -.1110, -.0310), (.0108, .0098, .0088)), .007)
    d = smin(d, egg(q, (.0125, -.0985, -.0345), (.0072, .0100, .0072)), .006)
    d = smax(d, -egg(q, (.0066, -.1040, -.0420), (.0040, .0062, .0040)), .003)
    # mouth
    d = smin(d, egg(q, (0, -.0760, -.0640), (.0290, .0195, .0240)), .014)
    line = -.0645 - .0016 * np.clip(x / .02, 0, 1.4) ** 2 + .0010 * bump(x, 0, .005)
    d = smin(d, pill(q, (0, -.0920, -.0602), (.0215, -.0795, -.0645), .0050, .0020), .004)
    d = smin(d, pill(q, (0, -.0910, -.0705), (.0190, -.0800, -.0672), .0062, .0026), .004)
    d = d + .0026 * np.exp(-((z - line) / .0013) ** 2) * smooth(.030, .021, x) * smooth(-.06, -.075, y)
    d = d + .0016 * bump(z, -.0815, .006) * smooth(.03, .0, x) * smooth(-.06, -.07, y)      # dip under the lip
    d = d + .0011 * bump(x, 0, .0028) * bump(z, -.052, .006) * smooth(-.07, -.085, y)       # groove under the nose
    # frown: two vertical creases, plus the folds beside the nose
    d = d + .0016 * bump(x, .0062, .0017) * bump(z, .030, .010) * smooth(-.05, -.07, y)
    fold = np.abs(x - (.0185 + (-.034 - z) * .42))
    d = d + .0015 * np.exp(-(fold / .0025) ** 2) * bump(z, -.048, .013) * smooth(-.05, -.07, y)
    d = d + .0005 * (np.sin(z * 620 + 14 * x) > .75) * bump(z, .056, .012) * smooth(.045, .02, x) * smooth(-.05, -.07, y)
    # eyelids: a thin cap over the eyeball with an almond-shaped opening
    e = np.linalg.norm(q - EYE, axis=1)
    d = smin(d, e - (ER + .0021), .004)
    o = lids(q)
    cut = np.maximum(o, y + .066)
    d = smax(d, -cut, .0009)
    crease = np.abs(z - (EYE[2] + .0098 - 25 * (x - .031) ** 2))
    d = d + .0010 * np.exp(-(crease / .0012) ** 2) * smooth(.021, .010, np.abs(x - .031)) * smooth(-.05, -.065, y)
    # ears
    ear = egg(q @ Rz(-.42).astype(np.float32), tuple(A(.0795, .016, -.004) @ Rz(-.42)), (.0060, .0195, .0310))
    ear = smax(ear, -egg(q @ Rz(-.42).astype(np.float32), tuple(A(.0870, .013, .000) @ Rz(-.42)), (.0062, .0115, .0200)), .004)
    d = smin(d, ear, .006)
    # neck
    d = smin(d, pill(q, (0, .028, -.060), (0, .036, -.200), .0520, .0560), .020)
    d = smin(d, pill(q, (.0540, .030, -.040), (.0120, -.022, -.212), .0125, .0110), .014)
    d = smin(d, egg(q, (0, -.0230, -.1330), (.0075, .0070, .0120)), .012)
    return d


def chest_skin(p):
    """Bare upper chest and shoulders that show above the vest, in world units."""
    q = p.copy()
    q[:, 0] = np.abs(q[:, 0])
    d = egg(q, (0, .012, 1.385), (.180, .110, .135))
    d = smin(d, pill(q, (.045, .030, 1.520), (.175, .014, 1.470), .040, .050), .045)
    d = smin(d, pill(q, (.012, -.052, 1.462), (.150, -.010, 1.490), .010, .011), .020)     # collarbones
    return d


def head_part():
    f = lambda p: smin(face((p - HC.astype(np.float32)) / HS) * HS, chest_skin(p), .030)
    v, t = sculpt(f, (-.23, -.14, 1.28), (.23, .15, 1.88), .0023)
    keep = lambda c: c[:, 2] > 1.30
    q = (v - HC) / HS
    ax = np.abs(q[:, 0])
    y, z = q[:, 1], q[:, 2]
    front = smooth(-.03, -.06, y)
    col = np.tile(SKIN, (len(v), 1)) * (1 + .10 * noise(v, 60)[:, None] + .06 * noise(v, 230, 2)[:, None])
    col = mix(col, SKIN_RED, .35 * bump(ax, .045, .018) * bump(z, -.022, .018) * front + .45 * bump(ax, 0, .014) * bump(z, -.033, .012) * front)
    col = mix(col, SKIN_DARK, .62 * np.exp(-((ax - .031) / .019) ** 2 - ((z - .001) / .013) ** 2) * front)      # shaded eyes
    col = mix(col, SKIN_DARK, .40 * bump(ax, .057, .016) * bump(z, -.050, .026) * front)
    col = mix(col, SKIN_DARK, .5 * smooth(-.098, -.125, z) * smooth(.06, -.02, y))
    # stubble
    beard = np.maximum(smooth(-.050, -.078, z) * smooth(-.128, -.105, z) * smooth(.045, -.01, y),
                       bump(z, -.050, .009) * smooth(.032, .022, ax) * smooth(-.07, -.085, y))
    beard = np.maximum(beard, bump(ax, .064, .02) * smooth(.01, -.04, z) * smooth(-.11, -.07, z) * bump(y, -.01, .035) * .8)
    beard *= .62 + .38 * noise(v, 700, 5)
    lipm = np.clip(np.exp(-((z + .0650) / .0068) ** 2 * 1.2) * smooth(.0240, .0170, ax) * smooth(-.078, -.083, y) * 1.4, 0, 1)
    col = mix(col, STUBBLE, np.clip(.80 * beard * (1 - lipm), 0, 1))
    col = mix(col, LIP, .85 * lipm)
    line = -.0645 - .0016 * np.clip(ax / .02, 0, 1.4) ** 2
    col = mix(col, rgb("#2A1410"), .85 * np.exp(-((z - line) / .0012) ** 2) * smooth(.027, .02, ax) * smooth(-.07, -.08, y))
    o = lids(np.stack([ax, y, z], 1).astype(np.float32))
    lash = np.exp(-(np.clip(o, 0, 1) / .0017) ** 2) * (y < -.066) * np.where(z > EYE[2] - .001, 1, .55)
    col = mix(col, rgb("#100A09"), np.clip(lash, 0, 1))
    # painted hairline under the hair mesh
    col = mix(col, HAIR, hairline(q))
    rough = np.clip(.47 + .12 * beard + .05 * noise(v, 90) - .10 * lipm - .07 * bump(ax, 0, .02) * front, .2, 1)
    keepf = v[t][:, :, 2].min(1) > 1.33
    v, t, col, rough = compact(v, t[keepf], col, rough)
    # the skull and the whole jaw move as one; the bend is spread over the throat and the nape
    low = np.interp(v[:, 1], [-.055, -.030, .02, .08], [1.530, 1.560, 1.565, 1.580])
    return dict(v=v, f=t, col=col, rough=rough, bump=np.full(len(v), .10), bones=("chest", "neck", "head", "clav.L", "clav.R"), blend=.05,
                rigid=("head", smooth(0, 1, (v[:, 2] - low) / np.interp(v[:, 1], [-.055, -.02], [.012, .055]))))


def compact(v, t, *arrays):
    used = np.zeros(len(v), bool)
    used[t.ravel()] = True
    m = np.cumsum(used) - 1
    return (v[used], m[t].astype(np.int32), *[a[used] for a in arrays])


def hairline(q):
    """1 where hair grows. The hair is parted on the character's left (+X)."""
    x, y, z = q.T
    ax = np.abs(x)
    ang = smooth(.030, .066, ax)
    front = .0755 - .018 * bump(ax, .045, .012) * 0 - .010 * ang                    # height of the hairline on the forehead
    line = np.where(y < -.022, front, -9)
    side = smooth(-.022, -.012, y + .0 * z)                                        # sideburn edge
    burn = np.where(y < .004, -.022, np.where(y < .036, .032, -.058))              # around the ear
    top = smooth(-.0015, .0015, z - line) * (y < -.022)
    back = side * smooth(np.where(y > .036, -.022, -.004), np.where(y > .036, .012, .003), z - burn)
    return np.clip(np.maximum(top * smooth(.0, .003, z - .045), back), 0, 1)


def eyes_part():
    parts = []
    for k in (1, -1):
        n, m = 56, 40
        th, ph = np.meshgrid(np.linspace(0, np.pi, m), np.linspace(0, 2 * np.pi, n, endpoint=False), indexing="ij")
        d = np.stack([np.sin(th) * np.cos(ph), -np.cos(th), np.sin(th) * np.sin(ph)], -1).reshape(-1, 3)
        a = th.ravel()
        r = ER * (1 + .035 * bump(a, 0, .36))
        c = np.tile(rgb("#D8CEC4"), (len(d), 1))
        c = mix(c, rgb("#B08070"), .35 * smooth(.5, 1.1, a))
        iris = mix(np.tile(rgb("#6B3F22"), (len(d), 1)), rgb("#2A160D"), .6 * smooth(.30, .46, a) + .25 * np.sin(ph.ravel() * 14))
        c = mix(c, iris, smooth(.475, .44, a))
        c = mix(c, A(.004, .003, .003), smooth(.205, .175, a))
        gl = smooth(.475, .40, a) * smooth(.15, .22, a)
        v = to_world(d * r[:, None] + EYE * A(k, 1, 1))
        i = np.arange(n * m).reshape(m, n)
        j = np.roll(i, -1, 1)
        f = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
        parts.append((v, f, c, gl))
    v, f, c, gl = join(parts)
    return dict(v=v, f=f, col=c, rough=np.full(len(v), .08), bump=np.zeros(len(v)), glow=gl, bones=("head",))


def surface(p, off=0.0):
    """Push points along the field gradient until they sit `off` above the head."""
    p = np.asarray(p, np.float32).copy()
    for _ in range(6):
        e = 1e-3
        g = np.stack([face(p + o) - face(p - o) for o in np.eye(3, dtype=np.float32) * e], 1)
        g = unit(g)
        p = (p - g * (face(p) - off)[:, None]).astype(np.float32)
    return p


def brows_part():
    rng = np.random.default_rng(3)
    c = lambda u: np.stack([np.interp(u, [0, .5, 1], [.0120, .032, .0515]), -.085 + .02 * u,
                            np.interp(u, [0, .55, .8, 1], [.0175, .0245, .0250, .0215])], -1)
    u = rng.random(420)
    w = rng.normal(0, .5, 420) * np.interp(u, [0, .15, .6, 1], [.0030, .0046, .0036, .0010])
    a, b = c(u), c(np.minimum(u + .20, 1.0))
    a[:, 2] += w
    b[:, 2] += w * .4 + .0012 * (1 - u)
    s = np.linspace(0, 1, 5)[None, :, None]
    paths = surface((a[:, None] * (1 - s) + b[:, None] * s).reshape(-1, 3), .0008).reshape(-1, 5, 3)      # all hairs at once
    parts = [tube(to_world(q * A(1 if i % 2 else -1, 1, 1)), np.array([.0004, .0008, .0008, .0006, .0002]), 4, up=(0, -1, 0))
             for i, q in enumerate(paths)]
    v, f = join(parts)
    return dict(v=v, f=f, col=np.tile(HAIR * 1.2, (len(v), 1)), rough=np.full(len(v), .55), bump=np.zeros(len(v)), bones=("head",))


def hair_part():
    rng = np.random.default_rng(11)
    part_x = .036

    def cap(p):
        x, y, z = p.T
        q = p.copy()
        q[:, 0] = np.abs(x)
        h = hairline(p)
        d = egg(q, (0, .020, .040), (.0755, .096, .083))
        d = smin(d, egg(q, (0, -.028, .012), (.0660, .062, .080)), .025)
        top = smooth(.045, .085, z)
        lift = .0022 + .0018 * smooth(-.02, .05, z) + .013 * top * smooth(part_x + .006, part_x - .02, x) + .008 * top * smooth(.02, -.055, y) * smooth(part_x, part_x - .025, x)
        flow = np.stack([x * .12, (y + .33 * x) * 1.0, z * .3], 1) * top[:, None] + np.stack([x * .3, y * .16, z + .38 * y], 1) * (1 - top[:, None])
        sweep = 1.1 * noise(flow, 330) + .8 * noise(flow, 700, 3)
        d = d - lift - .0012 * sweep
        d = d + .006 * np.exp(-((x - part_x - .004) / .0025) ** 2) * top                        # the parting
        grow = np.where(y < -.022, z - (.0745 - .010 * smooth(.03, .066, np.abs(x))),
                        np.where(y < .004, np.minimum(z + .016 - .5 * (y + .008), y + .020 + .25 * (z - .03)), np.where(y < .036, z - .030, z + .064 - .1 * (y - .036))))
        return smax(d, -grow, .009)

    w = lambda p: cap(((p - HC) / HS).astype(np.float32)) * HS
    v, t = sculpt(w, (-.10, -.12, 1.64), (.10, .13, 1.90), .0021)
    parts = [(v, t)]

    def crown(x, y, off):
        """Point on the hair's outer shell above (x, y)."""
        p = np.stack([x, y, np.full(len(x), .10)], 1).astype(np.float32)
        for _ in range(8):
            p[:, 2] -= np.clip(cap(p) - off, -.02, .02) * 1.0
        return p

    # swept locks: start at the parting, lift over the forehead and lie back across the head
    for i in range(150):
        y0 = np.interp(i / 149, [0, 1], [-.074, .070]) + rng.normal(0, .003)
        s = np.linspace(0, 1, 11)
        reach = rng.uniform(.070, .104)
        x = part_x - .004 - reach * s + rng.normal(0, .003)
        y = y0 + s ** 1.6 * rng.uniform(.018, .042) - .006 * np.sin(np.pi * s)
        lift = rng.uniform(.0005, .0035) + .0055 * np.sin(np.pi * np.clip(s * 1.25, 0, 1)) * smooth(.0, -.07, y0)
        p = crown(x, np.clip(y, -.085, .11), 0.0)
        p[:, 2] += lift - .0015
        if np.abs(cap(p)).max() > .010 or p[:, 2].min() < .055:
            continue
        r = rng.uniform(.0030, .0052) * np.sin(np.pi * np.clip(s * .92 + .06, 0, 1)) ** .55
        parts.append(tube(to_world(p), r * HS, 6, flat=.55))
    # short locks combed back above the ears
    for k in (1, -1):
        for i in range(120):
            z0 = rng.uniform(.000, .072)
            s = np.linspace(0, 1, 8)
            y = rng.uniform(-.030, .045) + s * rng.uniform(.035, .055)
            z = z0 - s * rng.uniform(.004, .020)
            z = np.maximum(z, np.where((y > .0) & (y < .036), .034, -.05))
            p = np.stack([np.full(8, .078), y, z], 1).astype(np.float32)
            for _ in range(8):
                p[:, 0] -= np.clip(cap(p) - .0002, -.02, .02)
            if np.abs(cap(p)).max() > .0025:
                continue
            r = rng.uniform(.0020, .0032) * np.sin(np.pi * np.clip(s * .9 + .06, 0, 1)) ** .6
            parts.append(tube(to_world(p * A(k, 1, 1)), r * HS, 5, flat=.5, up=(k, 0, 0)))
    v, f = join(parts)
    tone = .8 + .5 * noise(v, 120, 9)
    return dict(v=v, f=f, col=HAIR[None] * tone[:, None], rough=.40 + .06 * noise(v, 200), bump=np.full(len(v), .0), bones=("head",))


PARTS = dict(head=head_part, eyes=eyes_part, brows=brows_part, hair=hair_part)
