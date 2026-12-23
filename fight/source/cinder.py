"""CINDER, the rival: a bigger, bare-chested brawler with a red mohawk, a spiked shoulder guard, loose fighting trousers
with a sash, and embers glowing through cracks in his skin."""
import numpy as np
import volt
from bl import Nodes, rgb
from body_kit import islands, sstep, subset, unit


def glow(F, p):
    """Cracks over the arms, shoulders and one side of the chest."""
    w = F.w[:len(p)]
    m = np.zeros(len(p))
    for s, amount in (("l", .75), ("r", 1.0)):
        arm = F.weight_of(w, f"lowerarm_{s}", f"upperarm_{s}", f"clavicle_{s}", f"hand_{s}")
        m = np.maximum(m, arm * amount)
    side = sstep(.03, -.10, p[:, 0]) * sstep(1.15, 1.45, p[:, 2])
    chest = F.weight_of(w, "spine_03", "spine_02", "neck_01") * side
    return np.clip(np.maximum(m, chest), 0, 1) * (F.weight_of(w, "head") < .3)


def mohawk(F):
    """Hundreds of tapered locks along the middle of the skull, swept back."""
    rng = np.random.default_rng(3)
    a, b, _ = F.sk["head"]
    c = np.array([0, F.co[2][1] * 0 + (a[1] + .012), a[2] + .085])
    F.surface((F.body_co, F.body_faces))
    for t in np.linspace(-68, 118, 58):                       # degrees from the crown: forehead to nape
        for k in range(9):
            q = np.radians(t + rng.uniform(-3, 3))
            lat = rng.uniform(-.24, .24)
            d = unit(np.array([lat, np.sin(q), np.cos(q)]))
            r = F.reach(c, d, .2)
            if not r:
                continue
            root = c + d * (r - .004)
            tall = (.085 if t < 60 else .085 - .045 * (t - 60) / 58) * rng.uniform(.75, 1.15)
            tall *= .75 + .25 * sstep(-68, -40, t)
            back = np.array([0, .75, .15]) if t < 60 else np.array([0, .45, -.75])
            u = np.linspace(0, 1, 6)[:, None]
            path = root + d * tall * u + back * tall * .55 * u ** 2 + np.array([lat * -.05, 0, 0]) * u + rng.normal(0, .0022, (6, 3)) * u
            F.tube("hair", path, .0066 * (1 - np.linspace(0, 1, 6) ** 1.7) + .0004, 5, rigid=True, caps=False)


def beard(F):
    rng = np.random.default_rng(4)
    p = F.body_co
    on = np.flatnonzero(F.beard > .5)
    face_y = p[on][:, 1].min()
    from body_kit import normals
    nm = normals(p, F.body_faces)
    for i in on:
        for _ in range(4):
            root = p[i] + rng.normal(0, .0035, 3) - nm[i] * .002
            front = sstep(face_y + .07, face_y, p[i][1])
            ln = (.012 + .030 * front) * rng.uniform(.7, 1.2)
            u = np.linspace(0, 1, 5)[:, None]
            down = np.array([-p[i][0] * 2.2, -.15, -1.0])
            path = root + nm[i] * ln * .55 * u + down * ln * .75 * u ** 1.4 + rng.normal(0, .001, (5, 3)) * u
            F.tube("hair", path, .0024 * (1 - np.linspace(0, 1, 5) ** 2) + .0003, 4, rigid=True, caps=False)


def shoulder_guard(F):
    a, b, _ = F.sk["upperarm_l"]
    out = unit((b - a) + [0, 0, .28])
    up = unit(np.array([-.3, 0, 1.0]) - out * (np.array([-.3, 0, 1.0]) @ out))
    side = np.cross(up, out)
    w = np.zeros((1, len(F.names)))
    w[0, F.names.index("upperarm_l")], w[0, F.names.index("clavicle_l")] = .55, .45
    centre = a + (b - a) * .10 - up * .012
    for k in range(3):                                        # three overlapping plates, big to small
        R = .128 - .007 * k
        base = centre + (b - a) * .17 * k
        lat, lon = np.linspace(-1.25, 1.25, 15), np.linspace(np.radians(18 - k * 4), np.radians(100 - 8 * k), 9)
        shell = []
        for r in (R, R + .006):
            g = np.array([[base + r * (np.cos(v) * (np.cos(u) * up + np.sin(u) * side * 1.02) * 1.0 + np.sin(v) * out * .62) for u in lat] for v in lon])
            shell.append(g.reshape(-1, 3))
        co = np.concatenate(shell)
        n, m = len(lon), len(lat)
        f = []
        for i in range(n - 1):
            for j in range(m - 1):
                q = [i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j]
                f += [[x + n * m for x in q], q[::-1]]
        rim = [i * m for i in range(n)] + [(n - 1) * m + j for j in range(1, m)] + [i * m + m - 1 for i in range(n - 2, -1, -1)] + [j for j in range(m - 2, 0, -1)]
        f += [[rim[i], rim[(i + 1) % len(rim)], rim[(i + 1) % len(rim)] + n * m, rim[i] + n * m] for i in range(len(rim))]
        F.part("plate", co, f, np.repeat(w, len(co), 0))
        edge = co[n * m:][:m]
        t = F.parts.setdefault("metal", [])
        F.tube("metal", edge, .0042, 6)
        t[-1] = (t[-1][0], t[-1][1], np.repeat(w, len(t[-1][0]), 0))
        if k < 2:
            for u in (-.7, 0, .7):
                v = np.radians(52)
                d = np.cos(v) * (np.cos(u) * up + np.sin(u) * side) + np.sin(v) * out * .62
                p = base + d * R
                F.tube("metal", [p, p + unit(d) * .012, p + unit(d) * .046], [.012, .0095, .0006], 10)
                t[-1] = (t[-1][0], t[-1][1], np.repeat(w, len(t[-1][0]), 0))


def sash_end(F, name, x, length):
    """A hanging strip of cloth that follows two loose bones."""
    a, b, _ = F.sk[name + "_1"]
    n, m = 14, 5
    t, s = np.linspace(0, 1, n), np.linspace(-.5, .5, m)
    down = np.array([.03 * np.sign(x), -.02, -1.0])
    co = np.array([[a + down * length * u + np.array([1, 0, 0]) * v * (.055 + .035 * u) + np.array([0, -.012 * np.cos(v * 7), 0]) for v in s] for u in t]).reshape(-1, 3)
    f = [[i * m + j, i * m + j + 1, (i + 1) * m + j + 1, (i + 1) * m + j] for i in range(n - 1) for j in range(m - 1)]
    w = np.zeros((len(co), len(F.names)))
    u = np.repeat(t, m)
    k = sstep(.35, .65, u)
    w[:, F.names.index(name + "_1")], w[:, F.names.index(name + "_2")] = 1 - k, k
    F.object("Sash_" + name, co, f, mat=F.mats["sash"], w=w, subdiv=1, solid=.004)


def build(F):
    waist, thigh = F.sk["pelvis"][0], F.sk["thigh_l"][0]
    front = -.165
    extra = {}
    for nm, x, L in (("sash_a", .085, .46), ("sash_b", .125, .36)):
        p = np.array([x, front, waist[2] + .055])
        q = p + np.array([.015, -.01, -L / 2])
        extra[nm + "_1"] = (p, q, "pelvis")
        extra[nm + "_2"] = (q, q + np.array([.015, -.01, -L / 2]), nm + "_1")
    F.armature(extra)
    x, y, z = F.co[:len(F.beard) if hasattr(F, "beard") else 13380].T
    w = F.w[:13380]
    legs = F.weight_of(w, "thigh_l", "thigh_r", "calf_l", "calf_r") > .5
    hide = (legs & (z > .20)) | ((z < waist[2] + .02) & (z > .5) & (np.abs(x) < .32) & (F.weight_of(w, "hand_l", "hand_r", "lowerarm_l", "lowerarm_r") < .1))
    volt.body(F, (.92, .72, .62, 1), tank=False, stubble=.35, glow=("#FF3806", glow, 6.0, (.055, .018, .012, 1)), hide=hide, glove=("#5B1713", "#2A0C0A"),
              wrap_col="#6E2A22", wrap=(.42, .97), glove_end=.62, texture="middleage_lightskinned_male_diffuse2.png")
    F.head_parts("eyebrow009", (.16, .035, .02, 1), eye="brownlight")
    suit = F.fit(volt.SUIT)
    lab = islands(suit)
    jeans = int(np.argmin([suit["co"][lab == i][:, 2].min() for i in range(lab.max() + 1)]))
    F.mats.update(sash=F.fabric("MAT_cinder_sash", "#7C2014", "#2E0C08", 6, .8),
                  strap=F.leather("MAT_cinder_strap", "#2A1B14", "#5C4636", .5, 10, .4), plate=F.leather("MAT_cinder_plate", "#2B1512", "#6E4A34", .4, 7, .5),
                  metal=F.metal("MAT_cinder_metal", "#9A8468", .35), band=F.fabric("MAT_cinder_band", "#7C2014", "#2E0C08", 10, .4))
    n = Nodes("MAT_cinder_hair")
    tip = n.add("ShaderNodeSeparateXYZ", Vector=F.rest_uv(n, 1))
    col = n.ramp(n.math("SUBTRACT", tip.outputs[2], F.sk["head"][1][2] - .02), (0, rgb("#3E0D08")), (.09, rgb("#C23A12")))
    n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.5))
    F.mats["hair"] = n.mat
    t = volt.trousers(F, subset(suit, lab == jeans), hem=.13, puff=.028, cloth=("#2A2224", "#141011"))
    mohawk(F)
    beard(F)
    F.surface((F.body_co, F.body_faces), t)
    up = np.array([0, 0, 1.0])
    for k, (dz, wd) in enumerate(((.045, .060), (.090, .060), (.066, .045))):
        F.band("sash", np.array([0, waist[1], waist[2] + dz]), [.05 * (k - 1), .03, 1], wd, .010 + .004 * k, .32, n=72, puff=.5)
    p, o, a = F.on_band(28)
    F.box("sash", p + o * .010, o, a, (.075, .070, .050), .7)
    for nm, x, L in (("sash_a", .085, .46), ("sash_b", .125, .36)):
        sash_end(F, nm, x, L)
    F.band("strap", np.array([0, F.sk["spine_03"][0][1] - .02, F.sk["spine_03"][1][2] - .085]), [-.80, 0, .62], .044, .005, .36, n=96)
    p, o, a = F.on_band(8)
    F.buckle(p, o, a, .060, .054)
    shoulder_guard(F)
    for s in "lr":
        a, b, _ = F.sk[f"lowerarm_{s}"]
        F.band("strap", a + (b - a) * .60, b - a, .115, .005, .09, n=44, rows=5)
        for g in range(0, 360, 60):
            q, o, u = F.on_band(g)
            F.box("metal", q, o, u, (.024, .098, .008), .5)
        a, b, _ = F.sk[f"upperarm_{s}"]
        if s == "r":
            F.band("band", a + (b - a) * .62, b - a, .030, .005, .12, n=40)
        a, b, _ = F.sk[f"calf_{s}"]
        for k, tt in enumerate((.80, .86, .92)):
            F.band("band", a + (b - a) * tt, unit(a - b) + [0, .06 * (-1) ** k, 0], .036, .005, .13, n=40, puff=.3)
        volt.knuckles(F, s)
    F.flush_parts()
