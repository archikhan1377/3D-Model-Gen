"""The stage: a rain-wet rooftop at night with neon signs and a city behind it. Everything here is made by code."""
import math
import os
import bpy
import numpy as np
from PIL import Image
import bl
from bl import Nodes, rgb
from body_kit import TEX

FOG = rgb("#1a2350")
TEAL, PINK, AMBER = rgb("#19f0d0"), rgb("#ff2f86"), rgb("#ff8a2a")


class Kit:
    """Collects simple shapes and turns them into one object (one object renders much faster than hundreds)."""

    def __init__(self):
        self.v, self.f, self.uv, self.n = [], [], [], 0

    def add(self, v, f, uv=None):
        self.v += [tuple(p) for p in v]
        self.f += [tuple(i + self.n for i in q) for q in f]
        self.uv += uv if uv is not None else [[(0, 0)] * len(q) for q in f]
        self.n += len(v)

    def box(self, c, s, rot=0.0, uv=None):
        x, y, z = np.array(s) / 2
        p = np.array([(-x, -y, -z), (x, -y, -z), (x, y, -z), (-x, y, -z), (-x, -y, z), (x, -y, z), (x, y, z), (-x, y, z)])
        k = np.array([[math.cos(rot), -math.sin(rot), 0], [math.sin(rot), math.cos(rot), 0], [0, 0, 1]])
        self.add(p @ k.T + np.array(c), [(0, 1, 5, 4), (1, 2, 6, 5), (2, 3, 7, 6), (3, 0, 4, 7), (4, 5, 6, 7), (3, 2, 1, 0)], uv)

    def tube(self, pts, r, seg=8):
        pts = np.array(pts, float)
        vs, fs = [], []
        for i, p in enumerate(pts):
            d = pts[min(i + 1, len(pts) - 1)] - pts[max(i - 1, 0)]
            d /= np.linalg.norm(d)
            a = np.cross(d, [0, 0, 1.0] if abs(d[2]) < .9 else [1.0, 0, 0])
            a /= np.linalg.norm(a)
            b = np.cross(d, a)
            vs += [p + r * (a * math.cos(t) + b * math.sin(t)) for t in np.linspace(0, 2 * np.pi, seg, endpoint=False)]
        for i in range(len(pts) - 1):
            fs += [(i * seg + j, i * seg + (j + 1) % seg, (i + 1) * seg + (j + 1) % seg, (i + 1) * seg + j) for j in range(seg)]
        fs += [tuple(range(seg)), tuple(range((len(pts) - 1) * seg, len(pts) * seg))]
        self.add(vs, fs)

    def cyl(self, c, r, h, seg=20, r2=None):
        r2 = r if r2 is None else r2
        t = np.linspace(0, 2 * np.pi, seg, endpoint=False)
        v = [(c[0] + r * math.cos(a), c[1] + r * math.sin(a), c[2]) for a in t] + [(c[0] + r2 * math.cos(a), c[1] + r2 * math.sin(a), c[2] + h) for a in t]
        self.add(v, [(j, (j + 1) % seg, seg + (j + 1) % seg, seg + j) for j in range(seg)] + [tuple(range(seg, 2 * seg)), tuple(range(seg))[::-1]])

    def done(self, name, mat, coll, bevel=0.0, smooth=False):
        flat = [p for q in self.uv for p in q]
        idx, k = [], 0
        for q in self.f:
            idx.append(list(range(k, k + len(q))))
            k += len(q)
        ob = bl.mesh(name, self.v, self.f, np.array(flat), idx, mat, coll, smooth)
        if bevel:
            m = ob.modifiers.new("Bevel", "BEVEL")
            m.width, m.segments, m.limit_method = bevel, 2, "ANGLE"
        return ob


def fogged(n, shader, per_metre=.020, start=6.0, most=.93):
    """Things further away fade into the night haze. Much cheaper than real fog."""
    d = n.add("ShaderNodeCameraData").outputs["View Distance"]
    f = n.math("SUBTRACT", 1.0, n.math("EXPONENT", n.math("MULTIPLY", n.math("MAXIMUM", n.math("SUBTRACT", d, start), 0.0), -per_metre)))
    e = n.add("ShaderNodeEmission", Color=FOG, Strength=.55)
    m = n.add("ShaderNodeMixShader", Fac=n.math("MULTIPLY", f, most))
    n.set(m, "i1", shader)
    n.set(m, "i2", e)
    return m


def glow(name, color, power, sample=False):
    n = Nodes(name)
    m = n.surface(n.add("ShaderNodeEmission", Color=color, Strength=power))
    m.cycles.emission_sampling = "AUTO" if sample else "NONE"
    return m


def paint(name, color, rough=.6, metal=0.0, dirt=.5, scale=1.0, wet=0.0):
    """Painted metal or concrete with stains, streaks and damp patches."""
    n = Nodes(name)
    p = n.add("ShaderNodeNewGeometry").outputs["Position"]
    a = n.add("ShaderNodeTexNoise", Vector=p, Scale=1.7 * scale, Detail=5.0, Roughness=.65).outputs[0]
    b = n.add("ShaderNodeTexNoise", Vector=n.add("ShaderNodeMapping", Vector=p, Scale=(6, 6, .5)), Scale=1.5 * scale, Detail=3.0).outputs[0]
    k = n.ramp(n.math("MULTIPLY", a, n.math("ADD", b, .5)), (.30, 1 - dirt), (.62, 1.0))
    c = n.mix(n.mix(color, (0, 0, 0, 1), .75), color, k)
    r = n.math("SUBTRACT", rough, n.math("MULTIPLY", n.ramp(a, (.5, 0), (.62, 1)), wet), clamp=True)
    bump = n.add("ShaderNodeBump", Strength=.25, Distance=.01, Height=a)
    return n.surface(fogged(n, n.add("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=r, Metallic=metal, Normal=bump)))


def floor_images():
    """Paints the rooftop floor: slabs, a worn fighting circle, cracks and puddles."""
    rng = np.random.default_rng(3)
    S, W = 1536, 14.0
    y, x = np.mgrid[0:S, 0:S] / S * W - W / 2

    def noise(cells, octaves=4, seed=0):
        r, out, amp = np.random.default_rng(seed), np.zeros((S, S)), 1.0
        for o in range(octaves):
            k = cells * 2 ** o
            g = Image.fromarray(r.random((k, k)).astype(np.float32)).resize((S, S), Image.BICUBIC)
            out += np.array(g) * amp
            amp *= .5
        out -= out.min()
        return out / out.max()
    n1, n2, n3 = noise(6, 6, 1), noise(40, 3, 2), noise(4, 4, 5)
    gx, gy = np.abs((x / 1.4) % 1 - .5), np.abs(((y + .35) / 1.4) % 1 - .5)
    seam = np.clip((np.maximum(gx, gy) - .488) / .006, 0, 1)
    slab = rng.random((24, 24))[((y + .35) // 1.4 + 11).astype(int), (x // 1.4 + 11).astype(int)]
    base = .10 + .05 * slab + .10 * n1 + .05 * n2
    col = np.stack([base * .92, base * .97, base * 1.06], -1)
    r = np.hypot(x, y)
    worn = np.clip((n2 * .6 + n1 * .6 - .42) * 6, 0, 1)
    ring = ((np.abs(r - 2.9) < .07) | (np.abs(r - 3.15) < .022)) * worn
    ticks = ((np.abs(r - 2.62) < .10) & (np.abs((np.degrees(np.arctan2(y, x)) % 15) - 7.5) > 6.9)) * worn
    # lightning bolt in the middle of the ring
    from PIL import ImageDraw
    im = Image.new("L", (S, S))
    bolt = np.array([(.35, 1.5), (-.75, -.12), (-.08, -.12), (-.42, -1.5), (.75, .22), (.06, .22)]) * .95
    ImageDraw.Draw(im).polygon([((a + W / 2) / W * S, (W / 2 - b) / W * S) for a, b in bolt], fill=255)
    bolt = np.array(im)[::-1] / 255 * worn
    mark = np.clip(ring + ticks, 0, 1)[..., None]
    col = col * (1 - mark * .85) + np.array([.62, .60, .52]) * mark * .85
    col = col * (1 - bolt[..., None] * .8) + np.array([.05, .42, .38]) * bolt[..., None] * .8
    col *= (1 - seam * .75)[..., None]
    pud = np.clip((n3 * .75 + n1 * .25 - .53) * 14, 0, 1)
    damp = np.clip((n3 * .6 + n1 * .4 - .36) * 4, 0, 1)
    col *= (1 - .45 * damp)[..., None]
    rough = np.clip(.58 - .36 * damp + .1 * n2, .05, 1) * (1 - pud) + .03 * pud
    high = (n2 * .35 + n1 * .5) * (1 - seam) * (1 - pud) + .30 * pud * 1.0
    srgb = np.where(col <= .0031308, col * 12.92, 1.055 * np.maximum(col, 1e-6) ** (1 / 2.4) - .055)
    Image.fromarray((np.clip(srgb, 0, 1)[::-1] * 255).astype(np.uint8)).save(os.path.join(TEX, "floor_color.png"))
    Image.fromarray((np.clip(rough, 0, 1)[::-1] * 255).astype(np.uint8)).save(os.path.join(TEX, "floor_rough.png"))
    Image.fromarray((np.clip(high, 0, 1)[::-1] * 65535).astype(np.uint16)).save(os.path.join(TEX, "floor_height.png"))


def window_image():
    """City windows at night: a grid where some rooms have the light on."""
    rng = np.random.default_rng(12)
    a = np.zeros((512, 512, 3), np.float32)
    warm, cool, teal = np.array([1, .62, .28]), np.array([.62, .80, 1.0]), np.array([.25, .95, .85])
    for r in range(32):
        floor_on = rng.random() < .08
        for c in range(32):
            if rng.random() < .27 or floor_on:
                col = (warm if rng.random() < .62 else cool if rng.random() < .8 else teal) * rng.uniform(.25, 1)
                a[r * 16 + 4:r * 16 + 12, c * 16 + 3:c * 16 + 13] = col
    Image.fromarray((a * 255).astype(np.uint8)).save(os.path.join(TEX, "windows.png"))


def sky():
    w = bpy.data.worlds.new("Night")
    bpy.context.scene.world = w
    w.use_nodes = True
    t = w.node_tree
    n = Nodes.__new__(Nodes)
    n.t, n.mat = t, w
    t.nodes.clear()
    n.out = t.nodes.new("ShaderNodeOutputWorld")
    d = n.add("ShaderNodeTexCoord").outputs["Generated"]
    s = n.add("ShaderNodeSeparateXYZ", Vector=d)
    z = s.outputs[2]
    grad = n.ramp(z, (0.0, rgb("#3b2a63")), (.10, rgb("#2a2a66")), (.32, rgb("#0d1638")), (.8, rgb("#050818")))
    cl = n.add("ShaderNodeTexNoise", Vector=n.add("ShaderNodeMapping", Vector=d, Scale=(1.0, 1.0, 3.2)), Scale=2.6, Detail=6.0, Roughness=.62).outputs[0]
    cloud = n.ramp(cl, (.46, 0), (.75, 1))
    lit = n.ramp(z, (0.0, rgb("#a0446f")), (.18, rgb("#3f3a86")), (.6, rgb("#121b40")))
    c = n.mix(grad, lit, n.math("MULTIPLY", cloud, .75))
    n.set(n.out, "Surface", n.add("ShaderNodeBackground", Color=c, Strength=.55))


def neon(name, text, loc, size, mat, coll, tilt=0.0, tube=.028):
    """Text drawn as a glass tube, like a real neon sign."""
    cu = bpy.data.curves.new(name, "FONT")
    cu.body, cu.size, cu.align_x, cu.align_y = text, size, "CENTER", "CENTER"
    cu.fill_mode, cu.bevel_depth, cu.bevel_resolution, cu.resolution_u = "NONE", tube, 2, 5
    cu.space_character = 1.12
    cu.materials.append(mat)
    o = bpy.data.objects.new(name, cu)
    coll.objects.link(o)
    o.location, o.rotation_euler = loc, (math.pi / 2, tilt, 0)
    return o


def build(ev=None):
    os.makedirs(TEX, exist_ok=True)
    if not os.path.exists(os.path.join(TEX, "floor_height.png")):
        floor_images()
        window_image()
    coll = bl.collection("COL_ARENA")
    rng = np.random.default_rng(21)
    sky()

    # ---- floor
    n = Nodes("MAT_Floor")
    uv = n.add("ShaderNodeTexCoord").outputs["UV"]
    col = n.image(os.path.join(TEX, "floor_color.png"), uv=uv)
    rough = n.image(os.path.join(TEX, "floor_rough.png"), False, uv)
    high = n.image(os.path.join(TEX, "floor_height.png"), False, uv)
    bump = n.add("ShaderNodeBump", Strength=.55, Distance=.02, Height=high.outputs[0])
    m = n.surface(fogged(n, n.add("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=rough.outputs[0], Normal=bump, IOR=1.4), start=9))
    q = 21
    bl.mesh("SM_Floor", [(-q, -q, 0), (q, -q, 0), (q, q * .29, 0), (-q, q * .29, 0)], [(0, 1, 2, 3)],
            np.array([(-1, -1), (2, -1), (2, .5 + .29 * 1.5), (-1, .5 + .29 * 1.5)]), [[0, 1, 2, 3]], m, coll, False)

    concrete = paint("MAT_Concrete", rgb("#4a4d58"), .75, 0, .6, wet=.35)
    steel = paint("MAT_Steel", rgb("#59606e"), .42, .85, .7, 2.0, .15)
    dark = paint("MAT_DarkMetal", rgb("#23262e"), .5, .6, .5, 2.0, .2)
    rust = paint("MAT_Rust", rgb("#7a3f24"), .7, .3, .75, 2.2)
    green = paint("MAT_GreenPaint", rgb("#1f5a55"), .45, .1, .65, 1.6, .2)

    # ---- low wall round the roof, with a metal cap and railing
    k, cap, rail = Kit(), Kit(), Kit()
    k.box((0, 6.0, .42), (26, .3, .84))
    k.box((-10.5, 0, .42), (.3, 13, .84))
    k.box((10.5, 0, .42), (.3, 13, .84))
    for x in np.arange(-10, 10.1, 2.5):
        k.box((x, 5.92, .5), (.34, .42, 1.0))
    cap.box((0, 6.0, .88), (26.2, .44, .08))
    cap.box((-10.5, 0, .88), (.44, 13, .08))
    cap.box((10.5, 0, .88), (.44, 13, .08))
    for x in np.arange(-10, 10.1, 1.25):
        rail.tube([(x, 6.0, .9), (x, 6.0, 1.55)], .022)
    for z in (1.22, 1.55):
        rail.tube([(-10.4, 6.0, z), (10.4, 6.0, z)], .024)
        for sx in (-10.5, 10.5):
            rail.tube([(sx, -6, z), (sx, 6, z)], .024)
    # ---- stair hut on the left, tank tower on the right
    k.box((-7.6, 4.4, 1.45), (3.0, 2.4, 2.9))
    cap.box((-7.6, 4.4, 2.96), (3.3, 2.7, .12))
    door = Kit()
    door.box((-7.1, 3.17, 1.05), (1.0, .06, 2.1))
    door.done("SM_Door", green, coll, .012)
    cap.box((-7.1, 3.0, 2.30), (1.4, .5, .05))
    tank, legs = Kit(), Kit()
    tank.cyl((7.4, 4.5, 2.3), 1.25, 2.1, 28)
    tank.cyl((7.4, 4.5, 4.4), 1.35, .8, 28, .12)
    for a in range(4):
        x, y = 7.4 + .95 * (1 if a % 2 else -1), 4.5 + .95 * (1 if a > 1 else -1)
        legs.tube([(x, y, 0), (x, y, 2.35)], .06)
    for z in (.9, 1.7):
        for s1 in (-.95, .95):
            legs.tube([(6.45, 4.5 + s1, z), (8.35, 4.5 + s1, z + .6)], .025)
            legs.tube([(7.4 + s1, 3.55, z), (7.4 + s1, 5.45, z + .6)], .025)
    for z in (2.6, 3.2, 3.8):
        t = np.linspace(0, 2 * np.pi, 33)
        legs.tube([(7.4 + 1.27 * math.cos(a), 4.5 + 1.27 * math.sin(a), z) for a in t], .022, 6)
    tank.done("SM_Tank", rust, coll, 0, True)
    # ---- air conditioners, crates, pipes, ducts
    ac, fan = Kit(), Kit()
    for x, y, s in ((-3.9, 5.1, 1.0), (-2.7, 5.15, .85), (3.4, 5.1, 1.0), (4.9, 4.9, 1.15), (-9.3, 1.8, 1.0), (9.3, .9, 1.1)):
        ac.box((x, y, .12 + .42 * s), (1.0 * s, .62 * s, .84 * s))
        for i in range(9):
            fan.box((x, y - .315 * s, .20 + (.08 + .075 * i) * s), (.86 * s, .02, .018 * s))
        cap.box((x, y, .06), (.9 * s, .5 * s, .12))
    ac.done("SM_AirCon", steel, coll, .015)
    pipes = Kit()
    pipes.tube([(-6.0, 5.6, .25), (-1.4, 5.6, .25), (-1.4, 5.6, .7), (1.8, 5.6, .7), (1.8, 5.6, .25), (6.2, 5.6, .25)], .075, 12)
    pipes.tube([(-6.0, 5.45, .12), (6.2, 5.45, .12)], .045, 10)
    pipes.tube([(9.9, -5, .3), (9.9, 5.5, .3)], .09, 12)
    pipes.tube([(-9.9, -5, .3), (-9.9, 5.5, .3)], .09, 12)
    pipes.done("SM_Pipes", steel, coll, 0, True)
    vent = Kit()
    for x, y in ((.5, 5.0), (-5.4, 4.9), (9.2, 3.0)):
        vent.cyl((x, y, 0), .16, .8, 16)
        vent.cyl((x, y, .8), .27, .10, 16)
        vent.cyl((x, y, .9), .27, .16, 16, .05)
    vent.done("SM_Vents", steel, coll, 0, True)
    crates = Kit()
    for x, y, s, r in ((5.95, 3.35, .62, .2), (6.6, 3.05, .55, -.15), (6.15, 3.3, .45, .5), (-5.35, 3.6, .6, .1)):
        crates.box((x, y, s / 2 if (x, y) != (6.15, 3.3) else .62 + s / 2), (s, s, s), r)
    crates.done("SM_Crates", green, coll, .012)
    fan.done("SM_Grilles", dark, coll)
    # ---- sign frames
    for x0, x1, z0, z1 in ((-7.4, -3.4, 2.7, 4.3), (3.2, 7.2, 2.7, 4.3)):
        for x in np.linspace(x0, x1, 4):
            legs.tube([(x, 9.1, -3), (x, 9.1, z1 + .2)], .045)
        for z in (z0, z1):
            legs.tube([(x0 - .2, 9.1, z), (x1 + .2, 9.1, z)], .04)
        dark_panel = Kit()
        dark_panel.box(((x0 + x1) / 2, 9.18, (z0 + z1) / 2), (x1 - x0 + .1, .06, z1 - z0 - .1))
        dark_panel.done("SM_SignBack", dark, coll)
    k.done("SM_Walls", concrete, coll, .02)
    cap.done("SM_Caps", dark, coll, .01)
    rail.done("SM_Rails", steel, coll, 0, True)
    legs.done("SM_Frames", dark, coll, 0, True)

    # ---- neon signs
    t, p, a = glow("MAT_NeonTeal", TEAL, 6), glow("MAT_NeonPink", PINK, 6), glow("MAT_NeonAmber", AMBER, 5)
    neon("SIGN_Dojo", "NEON DOJO", (-5.4, 9.0, 3.68), .64, t, coll, tube=.022)
    neon("SIGN_Open", "OPEN ALL NIGHT", (-5.4, 9.0, 3.08), .28, p, coll, tube=.012)
    neon("SIGN_Rumble", "RUMBLE", (5.2, 9.0, 3.68), .78, p, coll, tube=.024)
    neon("SIGN_24", "ROOFTOP  24H", (5.2, 9.0, 3.06), .30, a, coll, tube=.013)
    edge = Kit()
    for x0, x1 in ((-7.3, -3.5), (3.3, 7.1)):
        edge.tube([(x0, 9.0, 2.78), (x1, 9.0, 2.78), (x1, 9.0, 4.2), (x0, 9.0, 4.2), (x0, 9.0, 2.78)], .012, 6)
    edge.done("SIGN_Edges", a, coll, 0, True)
    # ---- string of bulbs
    wire, bulbs = Kit(), Kit()
    for x0, x1, z in ((-6.2, 0.2, 3.25), (.2, 6.4, 3.25)):
        s = np.linspace(0, 1, 15)
        pts = [(x0 + (x1 - x0) * u, 4.7, z - 1.9 * u * (1 - u)) for u in s]
        wire.tube(pts, .010, 5)
        for q_ in pts[1:-1]:
            bulbs.cyl((q_[0], q_[1], q_[2] - .13), .035, .09, 10, .025)
    legs2 = Kit()
    legs2.tube([(.2, 4.7, 0), (.2, 4.7, 3.3)], .035)
    legs2.done("SM_Pole", dark, coll, 0, True)
    wire.done("SM_Wire", dark, coll)
    bulbs.done("SM_Bulbs", glow("MAT_Bulb", rgb("#ffc27a"), 22), coll, 0, True)
    lamp = Kit()
    lamp.box((-7.1, 3.0, 2.24), (.5, .12, .05))
    lamp.done("SM_DoorLamp", glow("MAT_DoorLamp", rgb("#ffd9a0"), 18), coll)

    # ---- the city
    city, roofs = Kit(), Kit()
    for ring_, (lo, hi, count, tall) in enumerate(((24, 34, 22, 7), (38, 58, 40, 17), (66, 110, 46, 34))):
        for i in range(count):
            ang = math.radians(rng.uniform(-28, 208))
            d = rng.uniform(lo, hi)
            x, y = d * math.cos(ang) * 1.15, d * math.sin(ang)
            if y < -4 or (abs(x) < 12 and y < 9):
                continue
            w, l = rng.uniform(5, 9) * (1 + ring_ * .4), rng.uniform(5, 9) * (1 + ring_ * .4)
            top = rng.uniform(-2.5, tall * (.35 + .65 * rng.random()))
            h = top + 18
            u0, v0 = rng.integers(0, 32, 2) / 32
            cu, cv = lambda s_: s_ / 1.1 / 32, h / 2.2 / 32
            uv = [[(u0, v0), (u0 + cu(s_), v0), (u0 + cu(s_), v0 + cv), (u0, v0 + cv)] for s_ in (w, l, w, l)] + [[(0, 0)] * 4] * 2
            city.box((x, y, top - h / 2), (w, l, h), rng.uniform(-.3, .3), uv)
            if rng.random() < .5:
                roofs.tube([(x, y, top), (x, y, top + rng.uniform(1, 3))], .06, 5)
                roofs.box((x + w * .2, y, top + .5), (1.5, 1.5, 1.0))
    n = Nodes("MAT_City")
    im = n.image(os.path.join(TEX, "windows.png"), uv=n.add("ShaderNodeTexCoord").outputs["UV"], interp="Closest")
    s = n.add("ShaderNodeBsdfPrincipled", Base_Color=rgb("#1b2036"), Roughness=.6, Emission_Color=im, Emission_Strength=1.3)
    m = n.surface(fogged(n, s, .0135, 12, .90))
    m.cycles.emission_sampling = "NONE"
    city.done("SM_City", m, coll)
    roofs.done("SM_CityRoofs", dark, coll)
    big = glow("MAT_CitySign1", PINK, 1.6), glow("MAT_CitySign2", TEAL, 2.0), glow("MAT_CitySign3", AMBER, 1.6)
    for i in range(16):
        ang, d = math.radians(rng.uniform(25, 155)), rng.uniform(36, 60)
        b = Kit()
        b.box((d * math.cos(ang), d * math.sin(ang), rng.uniform(-1, 8)), (rng.uniform(.18, .45), .1, rng.uniform(2, 6)), ang - math.pi / 2)
        b.done("SM_CitySign", big[i % 3], coll)

    # ---- lights. Volt's side is teal, Cinder's side is orange, plus a soft key from the front
    bl.area("LGT_Key", (-2.6, -6.0, 4.4), (0, 0, 1.2), 2.2, 1500, rgb("#e6edff"), coll)
    bl.area("LGT_Fill", (4.2, -5.6, 2.4), (0, 0, 1.1), 3.0, 330, rgb("#ffbd8c"), coll)
    bl.area("LGT_RimTeal", (-4.6, 4.2, 3.6), (0, 0, 1.0), 1.4, 620, TEAL, coll)
    bl.area("LGT_RimPink", (4.8, 4.0, 3.4), (0, 0, 1.0), 1.4, 620, rgb("#ff4a5a"), coll)
    bl.area("LGT_SignTeal", (-5.0, 8.6, 3.6), (-3.2, 0, 0), 3.6, 330, TEAL, coll, 1.2)
    bl.area("LGT_SignPink", (5.0, 8.6, 3.6), (3.6, 0, 0), 3.6, 330, PINK, coll, 1.2)
    bl.area("LGT_Door", (-7.1, 2.7, 2.2), (-7.1, 2.2, 0), .5, 35, rgb("#ffd9a0"), coll)
    for o in coll.objects:                                                # invisible light panels
        if o.type == "LIGHT":
            o.visible_camera = o.visible_glossy = False
    for nme in ("LGT_SignTeal", "LGT_SignPink"):
        bpy.data.objects[nme].visible_glossy = False


if __name__ == "__main__":
    floor_images()
    window_image()
