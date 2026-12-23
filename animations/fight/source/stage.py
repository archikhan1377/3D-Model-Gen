"""The arena: a neon rooftop at dusk. The fight runs along X; the main camera looks toward +Y."""
from scene_kit import *

TEAL, ORANGE, PINK = (.05, 1., .78), (1., .33, .06), (1., .08, .38)
rng = np.random.default_rng(7)


class Pile:
    """Collects boxes and tubes that share a material into a single mesh."""
    def __init__(self):
        self.parts = []

    def box(self, c, half, tag=0., rot=0.):
        x = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float) * half
        f = np.array([[0, 1, 3, 2], [4, 6, 7, 5], [0, 4, 5, 1], [2, 3, 7, 6], [0, 2, 6, 4], [1, 5, 7, 3]])
        self.parts.append(((x @ Rz(rot).T + c).astype(np.float32), f.astype(np.int32), np.full(8, tag)))

    def pipe(self, path, r, sides=8, tag=0.):
        v, f = tube(np.asarray(path, float), r, sides, up=(.31, .2, 1))
        self.parts.append((v, f, np.full(len(v), tag)))

    def build(self, name, mat, smooth_shade=False):
        v, f, t = join(self.parts)
        ob = add_mesh(name, v, f, "COL_Stage", smooth_shade)
        attr(ob, "tag", t, "FLOAT")
        ob.data.materials.append(mat)
        return ob


def plain(name, color, rough=.6, metal=0., grime=.5, scale=2.5):
    N = Nodes(name)
    pos = N.node("NewGeometry", out="Position")
    n = N.node("TexNoise", {"Vector": pos, "Scale": scale, "Detail": 3.})
    col = N.mix(color, N.mix((.35, .33, .33), (1.5, 1.5, 1.5), n), grime, "MULTIPLY")
    return N.finish(N.node("BsdfPrincipled", {"Base Color": col, "Roughness": rough, "Metallic": metal}))


def neon(name, color, strength, sample=False):
    N = Nodes(name)
    m = N.finish(N.node("Emission", {"Color": (*color, 1), "Strength": strength}))
    m.cycles.emission_sampling = "FRONT_BACK" if sample else "NONE"
    return m


def floor_material():
    N = Nodes("MAT_Floor")
    pos = N.node("NewGeometry", out="Position")
    xyz = N.node("SeparateXYZ", {"Vector": pos}).node
    x, y = xyz.outputs[0], xyz.outputs[1]
    big = N.node("TexNoise", {"Vector": pos, "Scale": .55, "Detail": 2.})
    fine = N.node("TexNoise", {"Vector": pos, "Scale": 14., "Detail": 3.})

    def seam(v):
        f = N.math("ABSOLUTE", N.math("SUBTRACT", N.math("FRACT", N.math("DIVIDE", v, 1.5)), .5))
        return N.math("GREATER_THAN", f, .4925)
    s = N.math("MAXIMUM", seam(x), seam(y))
    wet = N.node("MapRange", {"Value": big, "From Min": .50, "From Max": .60})
    col = N.mix((.060, .063, .072), (.135, .135, .145), fine)
    col = N.mix(col, (.012, .013, .016), N.math("MULTIPLY", s, .85))
    col = N.mix(col, (.018, .021, .027), N.math("MULTIPLY", wet, .75))
    # painted ring that marks the fighting area
    r = N.math("SQRT", N.math("ADD", N.math("MULTIPLY", x, x), N.math("MULTIPLY", y, y)))
    ring = N.math("MAXIMUM", N.math("LESS_THAN", N.math("ABSOLUTE", N.math("SUBTRACT", r, 3.6)), .055),
                  N.math("LESS_THAN", N.math("ABSOLUTE", N.math("SUBTRACT", r, 3.42)), .018))
    worn = N.math("GREATER_THAN", fine, .46)
    col = N.mix(col, (.42, .36, .16), N.math("MULTIPLY", N.math("MULTIPLY", ring, worn), .8))
    rough = N.node("MapRange", {"Value": wet, "To Min": .50, "To Max": .07})
    dry = N.math("SUBTRACT", 1., wet)
    normal = N.node("Bump", {"Height": fine, "Strength": N.math("MULTIPLY", dry, .25), "Distance": .02})
    return N.finish(N.node("BsdfPrincipled", {"Base Color": col, "Roughness": rough, "Normal": normal}))


def city_material():
    """Dark buildings that fade into haze with distance."""
    N = Nodes("MAT_City")
    geo = N.node("NewGeometry").node
    p = N.node("SeparateXYZ", {"Vector": geo.outputs["Position"]}).node
    tag = N.attr("tag", "Fac")
    body = N.mix((.012, .014, .030), (.030, .022, .045), tag)
    dist = N.node("VectorMath", {0: geo.outputs["Position"]}, operation="LENGTH", out="Value")
    haze = N.node("MapRange", {"Value": dist, "From Min": 20., "From Max": 170., "To Min": .10, "To Max": .93})
    height = N.node("MapRange", {"Value": p.outputs[2], "From Min": -25., "From Max": 60.})
    fog = N.mix((.30, .115, .19), (.105, .070, .185), height)
    col = N.mix(body, fog, haze)
    m = N.finish(N.node("Emission", {"Color": col, "Strength": 1.05}))
    m.cycles.emission_sampling = "NONE"
    return m


def windows(blocks):
    """Lit windows as small glowing panes on the sides that face the roof."""
    g = np.random.default_rng(12)
    V, C = [], []
    for c, half, top, z0 in blocks:
        far = np.hypot(*c)
        haze = np.clip(.10 + .83 * (far - 20) / 150, .1, .93)
        pitch, floor = g.choice([1.5, 1.9, 2.4]), g.choice([2.3, 2.8, 3.3])
        w, h = pitch * g.uniform(.24, .36), floor * g.uniform(.22, .32)
        lit, strips = g.uniform(.18, .55), g.random() < .3
        for ax in (0, 1):
            sg = -np.sign(c[ax]) if abs(c[ax]) > half[ax] else 0
            if not sg:
                continue
            o = 1 - ax
            n, m = int(2 * half[o] / pitch), int((top - z0) / floor)
            if n < 1 or m < 1:
                continue
            i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
            on = g.random((n, m)) < lit * np.where(strips, g.choice([.15, 1.7], (1, m)), g.uniform(.5, 1.4, (1, m)))
            i, j = i[on], j[on]
            u, z = c[o] + (i - (n - 1) / 2) * pitch, top - 1.0 - j * floor
            col = np.where(g.random((len(u), 1)) < .24, [(.40, .85, 1.)], [(1., .60, .27)]) * g.uniform(.45, 1.15, (len(u), 1))
            fog = np.array([.22, .10, .19])
            for du, dz in ((-w, -h), (w, -h), (w, h), (-w, h)):
                p = np.zeros((len(u), 3))
                p[:, ax], p[:, o], p[:, 2] = c[ax] + sg * (half[ax] + .03), u + du, z + dz
                V.append(p)
            C.append(np.repeat(col * (1 - haze) + fog * haze, 4, 0))
            V[-4:] = [np.stack(V[-4:], 1).reshape(-1, 3)]
    v, col = np.concatenate(V), np.concatenate(C)
    ob = add_mesh("SM_Windows", v, np.arange(len(v)).reshape(-1, 4), "COL_Stage", False)
    attr(ob, "Col", np.concatenate([col, np.ones((len(v), 1))], 1), "FLOAT_COLOR")
    N = Nodes("MAT_Windows")
    m = N.finish(N.node("Emission", {"Color": N.attr("Col"), "Strength": 1.15}))
    m.cycles.emission_sampling = "NONE"
    ob.data.materials.append(m)


def sky():
    w = bpy.data.worlds.new("WLD_Dusk")
    bpy.context.scene.world = w
    t = w.node_tree
    if t is None:
        w.use_nodes = True
        t = w.node_tree
    N = Nodes.__new__(Nodes)
    N.t = t
    t.nodes.clear()
    d = N.node("SeparateXYZ", {"Vector": N.node("TexCoord", out="Generated")}).node
    e = d.outputs[2]
    ramp = t.nodes.new("ShaderNodeValToRGB")
    t.links.new(e, ramp.inputs[0])
    stops = [(.0, (.36, .13, .17)), (.06, (.42, .15, .20)), (.16, (.20, .085, .21)), (.36, (.050, .045, .145)), (1., (.012, .022, .060))]
    el = ramp.color_ramp.elements
    while len(el) < len(stops):
        el.new(.5)
    for q, (pos, c) in zip(el, stops):
        q.position, q.color = pos, (*c, 1)
    cloud = N.node("TexNoise", {"Vector": N.node("VectorMath", {0: N.node("TexCoord", out="Generated"), 1: (2.2, 2.2, 13.)}, operation="MULTIPLY"),
                                "Scale": 1.6, "Detail": 4.})
    c = N.node("MapRange", {"Value": cloud, "From Min": .48, "From Max": .75, "To Max": .55})
    col = N.mix(ramp.outputs[0], (.50, .19, .22), N.math("MULTIPLY", c, N.node("MapRange", {"Value": e, "From Min": .45, "From Max": .05})))
    bg = N.node("Background", {"Color": col, "Strength": 1.0})
    out = t.nodes.new("ShaderNodeOutputWorld")
    t.links.new(bg, out.inputs[0])


def bolt_sign(cx, y, cz, s):
    """The lightning emblem on the big sign."""
    pts = np.array([(.18, 1.), (-.42, -.10), (-.02, -.10), (-.22, -1.), (.44, .22), (.05, .22), (.18, 1.)]) * s
    return np.stack([cx + pts[:, 0], np.full(len(pts), y), cz + pts[:, 1]], 1)


def build():
    sky()
    fl = add_mesh("SM_Floor", np.array([(-9, -8, 0), (9, -8, 0), (9, 5.6, 0), (-9, 5.6, 0)], np.float32), np.array([[0, 1, 2, 3]]), "COL_Stage", False)
    fl.data.materials.append(floor_material())

    wall, metal, dark = Pile(), Pile(), Pile()
    teal, orange, pink, warm = Pile(), Pile(), Pile(), Pile()
    # low wall around the roof
    for c, h in (((0, 5.5, .42), (9.2, .16, .42)), ((-9.05, -1.2, .42), (.16, 6.8, .42)), ((9.05, -1.2, .42), (.16, 6.8, .42)), ((0, -8, .42), (9.2, .16, .42))):
        wall.box(np.array(c), np.array(h))
        wall.box(np.array(c) + [0, 0, .46], np.array(h) * [1, 1, 0] + [.05, .05, .05])
    teal.box(np.array([-4.6, 5.32, .80]), np.array([4.3, .012, .018]))
    orange.box(np.array([4.6, 5.32, .80]), np.array([4.3, .012, .018]))
    # rail on top of the wall
    for x in np.arange(-9, 9.1, 1.5):
        metal.pipe([(x, 5.5, .9), (x, 5.5, 1.35)], .022)
    for z in (1.12, 1.35):
        metal.pipe([(-9, 5.5, z), (9, 5.5, z)], .020)
    # stair hut on the left
    wall.box(np.array([-6.9, 4.2, 1.35]), np.array([1.25, .95, 1.35]))
    wall.box(np.array([-6.9, 4.1, 2.76]), np.array([1.42, 1.15, .07]))
    dark.box(np.array([-6.6, 3.24, 1.02]), np.array([.46, .03, 1.02]))
    warm.box(np.array([-6.6, 3.12, 2.24]), np.array([.24, .07, .05]))
    pink.box(np.array([-7.65, 3.23, 1.7]), np.array([.05, .02, .55]))
    # air-conditioning units with fan grilles
    for x, y, s in ((-3.7, 4.55, 1.), (-2.55, 4.6, .8), (5.6, 4.4, 1.15)):
        metal.box(np.array([x, y, .48 * s]), np.array([.50, .40, .44]) * s)
        dark.box(np.array([x, y - .405 * s, .50 * s]), np.array([.36, .01, .34]) * s)
        for a in np.linspace(0, np.pi, 7)[:-1]:
            d_ = np.array([np.cos(a), 0, np.sin(a)]) * .31 * s
            metal.pipe([np.array([x, y - .425 * s, .50 * s]) - d_, np.array([x, y - .425 * s, .50 * s]) + d_], .008, 5)
    for y, z in ((4.95, .22), (5.10, .40)):
        metal.pipe([(-9, y, z), (-1.6, y, z), (-1.6, y, .02)], .065, 10)
    # water tower at the back right
    c = np.array([7.2, 4.0])
    for a in np.radians((45, 135, 225, 315)):
        metal.pipe([(*(c + 1.0 * np.array([np.cos(a), np.sin(a)])), 0), (*(c + .8 * np.array([np.cos(a), np.sin(a)])), 2.6)], .055)
    for z in (1.0, 2.0):
        for i in range(4):
            a, b = np.radians(45 + 90 * i), np.radians(135 + 90 * i)
            metal.pipe([(*(c + .92 * np.array([np.cos(a), np.sin(a)])), z), (*(c + .92 * np.array([np.cos(b), np.sin(b)])), z + .45)], .025, 6)
    v, f = tube(np.array([(*c, 2.6), (*c, 2.61), (*c, 3.4), (*c, 4.45), (*c, 4.46), (*c, 5.2)]), np.array([.9, 1.08, 1.12, 1.08, 1.16, .05]), 28, up=(1, 0, 0))
    wood = Pile()
    wood.parts.append((v, f, np.zeros(len(v))))
    # the big neon sign, back centre
    for x in (-1.9, 1.9):
        metal.pipe([(x, 5.75, 0), (x, 5.75, 5.3)], .06)
    dark.box(np.array([0, 5.8, 3.62]), np.array([2.35, .06, 1.52]))
    metal.box(np.array([0, 5.86, 3.62]), np.array([2.45, .05, 1.62]))
    teal.pipe(bolt_sign(0, 5.68, 3.62, 1.02), .042, 8)
    th = np.linspace(0, 2 * np.pi, 49)
    teal.pipe(np.stack([1.27 * np.cos(th), np.full(49, 5.70), 3.62 + 1.27 * np.sin(th)], 1), .028, 8)
    for k in (1, -1):
        orange.pipe([(k * 1.5, 5.70, 4.75), (k * 2.18, 5.70, 4.75), (k * 2.18, 5.70, 2.5), (k * 1.5, 5.70, 2.5)], .024, 6)
        for z in (3.1, 3.62, 4.14):
            pink.pipe([(k * 1.52, 5.70, z), (k * 1.98, 5.70, z)], .020, 6)
    # string lights
    for (a, b, sag) in (((-8.8, 5.3, 3.1), (-1.9, 5.6, 4.1), .7), ((1.9, 5.6, 4.1), (6.3, 3.6, 4.2), .55)):
        s = np.linspace(0, 1, 30)
        q = np.array(a) + (np.array(b) - a) * s[:, None]
        q[:, 2] -= sag * 4 * s * (1 - s)
        metal.pipe(q, .008, 4)
        for i in range(1, 29, 2):
            warm.parts.append((lambda m: ((m[0] * .8 + q[i] - [0, 0, .06]).astype(np.float32), m[1], np.zeros(len(m[0]))))(tube(np.array([(0, 0, -.05), (0, 0, 0), (0, 0, .05)]), np.array([.02, .045, .015]), 8, up=(1, 0, 0))))
    # crates and barrels, kept clear of the fighting line
    for x, y, s, r in ((-8.2, 1.6, .42, .3), (-8.1, .5, .34, -.2), (8.2, .8, .45, .15), (8.25, .8, .28, .5), (3.9, 4.9, .34, .1)):
        wood.box(np.array([x, y, s if s != .28 else .90 + .28]), np.array([s, s, s]), rot=r)
    wall.build("SM_Walls", plain("MAT_Wall", (.105, .098, .110), .85, scale=1.8))
    metal.build("SM_Metal", plain("MAT_Metal", (.16, .165, .18), .42, .8, .7, 5.), True)
    dark.build("SM_Dark", plain("MAT_Dark", (.012, .012, .016), .5))
    wood.build("SM_Wood", plain("MAT_Wood", (.10, .055, .038), .8, 0., .7, 6.), True)
    teal.build("SM_NeonTeal", neon("MAT_NeonTeal", TEAL, 9.))
    orange.build("SM_NeonOrange", neon("MAT_NeonOrange", ORANGE, 9.))
    pink.build("SM_NeonPink", neon("MAT_NeonPink", PINK, 8.))
    warm.build("SM_WarmLights", neon("MAT_WarmLights", (1., .62, .28), 14.))

    city, blocks = Pile(), []
    for i in range(330):
        a, r = rng.uniform(0, 2 * np.pi), rng.uniform(26, 165)
        w, d, h = rng.uniform(3, 8), rng.uniform(3, 8), rng.uniform(4, 16) + 30 * rng.random() ** 3 * (r / 90)
        c = np.array([r * np.cos(a), r * np.sin(a) + 5, 0])
        if abs(c[0]) < 15 and -20 < c[1] < 18:
            continue
        top = -7 + h + .10 * (r - 26)
        city.box(np.array([c[0], c[1], (top - 45) / 2]), np.array([w, d, (top + 45) / 2]), rng.random())
        blocks.append((c[:2], (w, d), top, max(top - 34, -22)))
        if rng.random() < .4:
            city.box(np.array([c[0], c[1], top + 1.2]), np.array([w * .5, d * .5, 1.4]), rng.random())
    city.build("SM_City", city_material())
    windows(blocks)
    N = Nodes("MAT_Moon")
    tex = N.node("TexNoise", {"Vector": N.node("NewGeometry", out="Position"), "Scale": .07, "Detail": 4.})
    moon = N.finish(N.node("Emission", {"Color": N.mix((.70, .56, .52), (1., .90, .80), tex), "Strength": 1.9}))
    moon.cycles.emission_sampling = "NONE"
    v = np.array([(-108 + 21 * np.cos(t), 236, 82 + 21 * np.sin(t)) for t in np.linspace(0, 2 * np.pi, 64, endpoint=False)], np.float32)
    v = np.concatenate([v, [[-108, 236, 82]]]).astype(np.float32)
    k = np.arange(64)
    m = add_mesh("SM_Moon", v, np.stack([k, (k + 1) % 64, np.full(64, 64)], 1), "COL_Stage", False)
    m.data.materials.append(moon)
    m.visible_shadow = m.visible_diffuse = False

    light("LGT_Key", (-1.5, -5.2, 5.0), (0, 0, 1.0), 680, 3.2, (1., .90, .84))
    light("LGT_RimTeal", (-5.0, 4.2, 3.6), (0, 0, 1.1), 620, 1.6, (.10, 1., .80))
    light("LGT_RimOrange", (5.0, 4.2, 3.6), (0, 0, 1.1), 620, 1.6, (1., .36, .10))
    light("LGT_Fill", (4.5, -5.5, 1.8), (0, 0, 1.0), 110, 3.0, (.50, .60, 1.))
