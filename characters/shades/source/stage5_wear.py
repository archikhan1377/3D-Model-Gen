"""Stage 5, things he wears: octagon sunglasses, peach shirt with a collar, white T-shirt."""
import cv2
import numpy as np
from common import *
from stage2_sculpt import Clay
from stage3_paint import TEXTURES, hexs, write
from base_mesh import BODY, base
from mathutils.bvhtree import BVHTree

rng = np.random.default_rng(5)


def tree(ob):
    ob.data.calc_loop_triangles()
    return BVHTree.FromPolygons(coords(ob).tolist(), [list(t.vertices) for t in ob.data.loop_triangles])


def tube(path, section, up=(0, 0, 1), closed=False, caps=True):
    """Sweep a flat outline (metres) along a path."""
    p, sec = np.asarray(path, float), np.asarray(section, float)
    n, k = len(p), len(sec)
    tan = (np.roll(p, -1, 0) - np.roll(p, 1, 0)) if closed else np.gradient(p, axis=0)
    tan /= np.linalg.norm(tan, axis=1, keepdims=True)
    up = np.broadcast_to(np.asarray(up, float), p.shape)
    s = np.cross(tan, up); s /= np.linalg.norm(s, axis=1, keepdims=True)
    u = np.cross(s, tan)
    V = (p[:, None] + s[:, None] * sec[None, :, :1] + u[:, None] * sec[None, :, 1:]).reshape(-1, 3)
    F = [[i * k + j, i * k + (j + 1) % k, (i + 1) % n * k + (j + 1) % k, (i + 1) % n * k + j] for i in range(n if closed else n - 1) for j in range(k)]
    if not closed and caps:
        F += [list(range(k))[::-1], [(n - 1) * k + j for j in range(k)]]
    return V, F


def rounded(w, h, r, n=3):
    """Outline of a rectangle with round corners."""
    out = []
    for cx, cy, a0 in ((w / 2 - r, h / 2 - r, 0), (-w / 2 + r, h / 2 - r, 90), (-w / 2 + r, -h / 2 + r, 180), (w / 2 - r, -h / 2 + r, 270)):
        for a in np.radians(np.linspace(a0, a0 + 90, n)):
            out.append((cx + r * np.cos(a), cy + r * np.sin(a)))
    return np.array(out)


def circle(r, n=12):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([r * np.cos(a), r * np.sin(a)], -1)


def merge(parts):
    V, F, n = [], [], 0
    for v, f in parts:
        V.append(v); F += [[i + n for i in q] for q in f]; n += len(v)
    return np.vstack(V), F


def outward(ob):
    """Make every face look outside."""
    select(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.mesh.normals_make_consistent(inside=False)
    bpy.ops.object.mode_set(mode="OBJECT")
    return ob


# ============================================================ sunglasses
OCTAGON = [(672, 424), (757, 422), (787, 452), (784, 512), (756, 547), (684, 549), (649, 508), (645, 453)]
WRAP, TILT = np.radians(13), np.radians(5)


def glasses(skin, hair):
    corners = np.stack(front(*np.array(OCTAGON, float).T), -1)
    mid = (corners.max(0) + corners.min(0)) / 2
    loop = []
    for i in range(8):                                                 # straight sides, slightly rounded corners
        a, b, c = corners[i - 1], corners[i], corners[(i + 1) % 8]
        r = .0042
        p, q = b + (a - b) / np.linalg.norm(a - b) * r, b + (c - b) / np.linalg.norm(c - b) * r
        for t in np.linspace(0, 1, 6):
            loop.append((1 - t) ** 2 * p + 2 * t * (1 - t) * b + t * t * q)
    loop = np.array(loop) - mid

    def place(uv, depth=0.):
        """Flat lens coordinates -> 3D: gently curved, turned around the face, tilted toward the cheeks."""
        uv = np.atleast_2d(uv)
        x, z = uv[:, 0], uv[:, 1]
        y = (x ** 2 + z ** 2) * 2.6 - depth
        y, z = y + z * -np.sin(TILT), z * np.cos(TILT)
        x, y = x * np.cos(WRAP) - y * np.sin(WRAP), x * np.sin(WRAP) + y * np.cos(WRAP)
        return np.stack([x + mid[0], y + Y0, z + mid[1]], -1)
    # slide the frame forward until it clears brows and cheeks
    face, brow = tree(skin), tree(bpy.data.objects["SM_Head_Brows"])
    Y0 = -.064
    for _ in range(60):
        gap = []
        for q in place(loop * 1.02, -.0022):
            for b in (face, brow):
                hit = b.ray_cast((q[0], -1, q[2]), (0, 1, 0))
                if hit[0]:
                    gap.append(hit[0][1] - q[1])
        if min(gap) > .0012:
            break
        Y0 -= .0005
    print(f"[5] glasses sit {-Y0 * 1000:.0f} mm in front of the ear line")
    ring = place(loop)
    axis = np.cross(place([[.01, 0]])[0] - place([[0, 0]])[0], place([[0, .01]])[0] - place([[0, 0]])[0])
    axis /= np.linalg.norm(axis)
    gold = [tube(ring, rounded(.0030, .0032, .0009), axis, closed=True)]
    # bridge: an arch from rim to rim
    a = place([[loop[:, 0].min() - .0002, corners[7, 1] - mid[1] - .0015]])[0]
    arch = spline([a, [a[0] * .62, a[1] - .0035, a[2] + .0036], [0, a[1] - .0048, a[2] + .0046], [-a[0] * .62, a[1] - .0035, a[2] + .0036], a * [-1, 1, 1]], 28)
    bridge = tube(arch, rounded(.0026, .0034, .0011), (0, -.4, 1))
    # end piece and hinge
    e = place([[loop[:, 0].max(), front(0, 459)[1] - mid[1]]])[0]
    h = np.array([front(804, 0)[0], e[1] + .0030, e[2]])
    gold.append(tube([e - [.001, 0, 0], (e + h) / 2 + [0, -.0006, 0], h], rounded(.0040, .0052, .0010), (0, 0, 1)))
    gold.append(tube([h + [-.0008, -.0024, 0], h + [-.0002, .0070, .0001]], rounded(.0038, .0054, .0009), (0, 0, 1)))
    # temple arm: hugs head and hair, then hooks behind the ear
    solids = [face, tree(hair[0]), tree(hair[1])]

    def outside(p, room):
        x = p[0]
        for b in solids:
            hit = b.ray_cast((.4, p[1], p[2]), (-1, 0, 0))
            if hit[0] and hit[0][0] < .095:
                x = max(x, hit[0][0] + room)
        return np.array([x, p[1], p[2]])
    zt = h[2] + .0006
    arm = [h + [0, .0068, .0001]]
    for y in np.linspace(h[1] + .018, .030, 7):
        arm.append(outside([h[0] + .0005, y, zt + .0006], .0018))
    for i in range(1, len(arm)):                                         # a stiff arm cannot dent inward again
        arm[i][0] = max(arm[i][0], arm[i - 1][0] * .7 + arm[i][0] * .3)
    last = arm[-1]
    line = spline(arm, 60)
    split = 46
    gold.append(tube(line[:split + 1], rounded(.0016, .0040, .0007), (0, 0, 1)))
    hook = spline(list(line[split::7]) + [last + [.0002, .012, .0004], last + [-.001, .024, -.0035], last + [-.002, .036, -.0125], last + [-.0018, .046, -.0235], last + [-.0012, .0515, -.0305]], 40)
    tips = [tube(hook, rounded(.0026, .0046, .0012), (0, .25, 1))]
    # nose pads: little cushions on thin wires
    pads = []
    c = front(642, 499)
    hit = face.ray_cast((.05, -.066, c[1]), (-1, 0, 0))
    spot = np.array(hit[0][:]) if hit[0] and hit[0][0] < .03 else np.array([.011, -.066, c[1]])
    nrm = np.array(hit[1][:]) if hit[0] else np.array([.8, -.6, 0])
    nrm /= np.linalg.norm(nrm)
    t = np.linspace(0, np.pi, 9)[:, None]; u = np.linspace(0, 2 * np.pi, 16, endpoint=False)[None]
    side_ = np.cross(nrm, [0, 0, 1]); side_ /= np.linalg.norm(side_)
    S = np.stack([np.sin(t) * np.cos(u) * .0034, np.sin(t) * np.sin(u) * .0013, np.cos(t) * np.ones_like(u) * .0066], -1).reshape(-1, 3)
    pad = spot + nrm * .0012 + S[:, :1] * side_ + S[:, 1:2] * nrm + S[:, 2:] * np.cross(side_, nrm)
    pads.append((pad, [[i * 16 + j, i * 16 + (j + 1) % 16, (i + 1) * 16 + (j + 1) % 16, (i + 1) * 16 + j] for i in range(8) for j in range(16)]))
    r = place([[loop[:, 0].min() + .0004, c[1] - mid[1] + .0050]])[0]
    wire = tube(spline([r, r + [-.0008, .0040, .0008], spot + nrm * .0034 + [.0006, .0010, .0024], spot + nrm * .0020], 16), circle(.0006, 8), (1, 0, 0))
    gold.append(wire)

    def both(parts):
        V, F = merge(parts)
        n = len(V)
        return np.vstack([V, V * [-1, 1, 1]]), F + [[i + n for i in f][::-1] for f in F]
    V, F = merge([both(gold), bridge])
    frame = outward(mesh("SM_Glasses_Frame", V, F, "COL_Glasses"))
    tip = outward(mesh("SM_Glasses_Tips", *both(tips), "COL_Glasses"))
    pad = outward(mesh("SM_Glasses_Pads", *both(pads), "COL_Glasses"))
    # lenses: rings of points from the middle to the rim
    n, rings = len(loop), 9
    L, F, UV = [np.zeros((1, 2))], [], []
    for i in range(1, rings + 1):
        L.append(loop * i / rings)
    L = np.vstack(L)
    size = np.abs(loop).max(0)
    for j in range(n):
        F.append([0, 1 + (j + 1) % n, 1 + j])
        for i in range(rings - 1):
            F.append([1 + i * n + j, 1 + i * n + (j + 1) % n, 1 + (i + 1) * n + (j + 1) % n, 1 + (i + 1) * n + j])
    P = place(L)
    uv = lambda m: np.stack([(L[:, 0] * m / size[0] * .5 + .5) * .5 + (0 if m < 0 else .5), L[:, 1] / size[1] * .5 + .5], -1)
    a, b = uv(1), uv(-1)
    N = len(P)
    faces = F + [[i + N for i in f][::-1] for f in F]
    UV = [a[i] for f in F for i in f] + [b[i] for f in F for i in f[::-1]]
    lens = mesh("SM_Glasses_Lenses", np.vstack([P, P * [-1, 1, 1]]), faces, "COL_Glasses", uvs=UV)
    if lens.data.polygons[60].normal.y > 0:
        lens.data.flip_normals()
    for o in (frame, tip, pad):
        m = o.modifiers.new("Bevel", "WEIGHTED_NORMAL")
        m.keep_sharp = True
    frame.data.materials.append(material("MAT_Gold", "#D9AE62", .24, 1.0))
    tip.data.materials.append(material("MAT_ArmTip", "#4A2E24", .38))
    pad.data.materials.append(material("MAT_NosePad", "#D8A67C", .3, Alpha=.75))
    lens.data.materials.append(lens_material())
    return [frame, tip, pad, lens]


def lens_material():
    """Smoked glass: dark at the top, warm brown at the bottom, with two painted glare stripes."""
    H, W = 512, 1024
    v, u = (np.mgrid[0:H, 0:W] + .5) / [[[H]], [[W]]]
    q = u * 2 % 1
    col = hexs("#120D0A") + (hexs("#6B3A22") - hexs("#120D0A")) * smooth(.55, .02, v)[..., None]
    s = (q - .5) - (v - .5) * .72
    glare = smooth(.015, .03, s) * smooth(.155, .14, s) * .30 + smooth(-.11, -.098, s) * smooth(-.045, -.057, s) * .18
    glare = glare * smooth(.05, .35, v)
    col = col + (hexs("#8D8A88") - col) * glare[..., None]
    glow = np.exp(-(((q - .16) / .26) ** 2 + ((v - .88) / .30) ** 2)) * (u < .5) * .6               # warm light on his right lens
    col = col + (hexs("#D9A050") - col) * glow[..., None]
    alpha = .955 - .10 * smooth(.5, .0, v)
    img = (np.concatenate([col, alpha[..., None]], -1) * 255).clip(0, 255).astype(np.uint8)[::-1][:, :, [2, 1, 0, 3]]
    cv2.imwrite(os.path.join(TEXTURES, "T_Lens_BC.png"), img)
    m = material("MAT_Lens", (.02, .015, .01), .14)
    nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage"); t.location = (-500, 200)
    t.image = bpy.data.images.load(os.path.join(TEXTURES, "T_Lens_BC.png"), check_existing=True)
    nt.links.new(t.outputs[0], b.inputs["Base Color"]); nt.links.new(t.outputs[1], b.inputs["Alpha"])
    b.inputs["Coat Weight"].default_value = .15
    b.inputs["Coat Roughness"].default_value = .03
    return m


# ============================================================ shirt
def clip(V, T, keep):
    """Cut a triangle mesh along the line where keep() is zero, leaving a clean edge."""
    V, f = list(map(np.asarray, V)), list(keep(np.asarray(V)))
    cut, F = {}, []

    def edge(a, b):
        k = (min(a, b), max(a, b))
        if k not in cut:
            t = f[a] / (f[a] - f[b])
            cut[k] = len(V); V.append(V[a] + (V[b] - V[a]) * t)
        return cut[k]
    for t in T:
        inside = [f[i] > 0 for i in t]
        if all(inside):
            F.append(list(t))
        elif any(inside):
            out = []
            for i in range(3):
                a, b = t[i], t[(i + 1) % 3]
                if f[a] > 0:
                    out.append(a)
                if (f[a] > 0) != (f[b] > 0):
                    out.append(edge(a, b))
            F.append(out)
    used = sorted({i for q in F for i in q})
    new = {o: n for n, o in enumerate(used)}
    return np.array([V[i] for i in used]), [[new[i] for i in q] for q in F]


def torso():
    """The body under the clothes, smoothed so no bones show through the fabric."""
    v = np.load(os.path.join(BUILD, "1_fit.npz"))["v"]
    faces = [f for f in base()[1] if max(f) < BODY and v[f][:, 2].min() > -.34 and v[f][:, 2].max() < .045 and np.abs(v[f][:, 0]).max() < .30]
    used = np.unique(np.concatenate(faces))
    new = np.full(len(v), -1); new[used] = np.arange(len(used))
    ob = mesh("tmp_torso", v[used], [[new[i] for i in f] for f in faces], "COL_Shirt")
    m = ob.modifiers.new("s", "SUBSURF"); m.levels = 2
    select(ob); bpy.ops.object.modifier_apply(modifier=m.name)
    c = Clay(ob)
    c.v = c.smooth(c.v, 45); c.refresh()
    return ob, c


V_LINE = [(0, -.146), (.010, -.124), (.024, -.100), (.037, -.078), (.047, -.055), (.053, -.028), (.053, .01), (.05, .06)]     # x, z of the open front


def opening(p):
    """> 0 where there is shirt, < 0 inside the open neck (front view)."""
    L = np.array(V_LINE)
    x = np.abs(p[:, 0])
    return x - np.interp(p[:, 2], L[:, 1], L[:, 0], left=-1)


def rim(p):
    """> 0 inside the bust's rounded lower edge."""
    x, y, z = p.T
    return 1 - ((np.abs(x) / .186) ** 3.2 + (np.maximum(-z, 0) / .222) ** 3.2) ** (1 / 3.2)


def shirt(skin):
    ob, c = torso()
    neck = np.array([0, .045])
    # looser around the neck and on the shoulders than on the skin
    puff = 4.5 + 5 * smooth(-.03, -.13, c.v[:, 2])
    body = c.v + c.n * (puff * 1e-3)[:, None]
    # soft folds
    fold = np.sin(body[:, 0] * 62 + 5 * np.sin(body[:, 2] * 21)) * smooth(-.06, -.16, body[:, 2]) * .9 + np.sin((np.abs(body[:, 0]) * .8 + body[:, 2]) * 95) * smooth(.06, .12, np.abs(body[:, 0])) * .8
    body = body + c.n * (fold * 1e-3)[:, None]
    T = c.tri.tolist()
    up = lambda p: np.interp(p[:, 1], [-.016, .006, .031, .054, .078, .10, .13], [-.084, -.068, -.051, -.030, -.010, -.002, .0]) - .004 - p[:, 2] + .8 * np.clip(np.abs(p[:, 0]) - .070, 0, None)
    field = lambda p: np.minimum.reduce([np.where(p[:, 1] < .03, opening(p) * 1., .02), np.minimum(up(p), np.where(p[:, 1] < 0, -.03 - p[:, 2], .02)), rim(p) * .15])
    V, F = clip(body, T, field)
    main = mesh("SM_Shirt_Body", V, F, "COL_Shirt")
    base_ = underside(V, F)
    # T-shirt underneath
    tee_v = c.v + c.n * .0030
    turn = lambda x, y: np.abs(np.arctan2(x, -(y - .032)))                              # angle around the neck, 0 = front
    height = lambda a: -.0795 + .036 * smooth(0, 1.9, a)
    line = lambda p: height(turn(p[:, 0], p[:, 1])) - p[:, 2]
    V2, F2 = clip(tee_v, T, lambda p: np.minimum.reduce([line(p), .055 - np.abs(p[:, 0]), .06 - p[:, 1], p[:, 2] + .19]))
    tee = mesh("SM_Shirt_Tee", V2, F2, "COL_Shirt")
    surf = BVHTree.FromPolygons(tee_v.tolist(), T)
    band = []
    for q in np.linspace(-1.75, 1.75, 81):
        z, d = float(height(abs(q))), np.array([np.sin(q), -np.cos(q), 0])
        g = surf.ray_cast(np.array([0, .032, z]) + d * .2, -d)
        if g[0] and abs(g[0][0]) < .0555:
            band.append(np.array(g[0][:]) + np.array(g[1][:]) * .0006)
    band = np.array(band)
    tb = tube(spline(band, 90), rounded(.0022, .0150, .0010), (0, 0, 1))
    tee_band = outward(mesh("SM_Shirt_TeeBand", *tb, "COL_Shirt"))

    # ---- collar: a strip that stands up along the neck and folds over at the top
    shell = BVHTree.FromPolygons(body.tolist(), T)
    fold_line = np.array([(0, 100, 13), (30, 95, 10.5), (53, 78, 2), (58, 54, -20), (56, 31, -45), (43, 6, -71), (25, -16, -98)]) * 1e-3
    edge_line = np.array([(0, 113, -25), (42, 106, -26), (78, 82, -24), (92, 58, -38), (98, 38, -62), (102, 20, -88), (105, 4, -113)]) * 1e-3
    seam_line = fold_line * [.9, .97, 1] + np.array([0, 0, -.026]) + np.array([0, .002, 0])
    k = 46
    A, B, S = spline(fold_line, k), spline(edge_line, k), spline(seam_line, k)
    S = A + (S - A) * smooth(k - 2, k - 16, np.arange(k))[:, None]                        # the inner band fades out toward the opening

    def lay(p, room):
        """Keep a point at least `room` above the shirt."""
        hit, n, _, _ = shell.find_nearest(p)
        hit, n = np.array(hit), np.array(n)
        h = (p - hit) @ n
        return p + n * max(0, room - h)
    rows = 13
    leaf = []
    for i in range(k):
        out = (B[i] - neck3(neck, B[i])) ; out /= np.linalg.norm(out)
        r = []
        for j in range(rows):
            t = j / (rows - 1)
            q = A[i] * (1 - t) + B[i] * t + (out * .5 + [0, 0, .85]) * np.sin(t * np.pi) ** .8 * .0075
            r.append(lay(q, .0016 + .0036 * np.sin(min(t * 1.6, 1) * np.pi / 2)))
        inner = [S[i] * (1 - t) + A[i] * t + (np.array([0, 0, 1.]) * .0012 * np.sin(t * np.pi)) for t in np.linspace(0, .97, 6)]
        leaf.append(inner + r)
    leaf = np.array(leaf)
    full = np.concatenate([leaf[:0:-1] * [-1, 1, 1], leaf])
    m, w = full.shape[:2]
    G = [[i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j] for i in range(m - 1) for j in range(w - 1)]
    # its print follows the strip: u along the collar, v across it
    su = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(full[:, 6 + rows // 2], axis=0), axis=1))])
    sv = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(full[m // 2], axis=0), axis=1))])
    uv = [((su[i // w]) / .27 + .33, -sv[i % w] / .27 + .62) for f in G for i in f]
    collar = mesh("SM_Shirt_Collar", full.reshape(-1, 3), G, "COL_Shirt", uvs=uv)

    # ---- front edge: placket with stitches, and buttons
    def on(x, z, lift):
        h = shell.ray_cast((x, -.5, z), (0, 1, 0))
        return np.array(h[0][:]) + np.array(h[1][:]) * lift
    P = []
    zs = np.linspace(-.147, -.2235, 26)
    xs = np.array([-.0085, -.0080, -.0035, .0045, .0125, .0170, .0175])
    li = np.array([.0004, .0024, .0030, .0032, .0030, .0024, .0004])
    for z in zs:
        P += [on(x, z, l) for x, l in zip(xs, li)]
    w2 = len(xs)
    placket = mesh("SM_Shirt_Placket", P, [[i * w2 + j, (i + 1) * w2 + j, (i + 1) * w2 + j + 1, i * w2 + j + 1] for i in range(len(zs) - 1) for j in range(w2 - 1)], "COL_Shirt")
    parts = []
    for z in (front(0, 1241)[1], -.2):
        o = on(.0040, z, .0032)
        n = np.array(shell.ray_cast((.004, -.5, z), (0, 1, 0))[1][:])
        a = np.cross(n, [0, 0, 1]); a /= np.linalg.norm(a); b = np.cross(a, n)
        prof = [(0, .0004), (.0030, .0004), (.0034, .0014), (.0050, .0017), (.0056, .0009), (.0056, -.0006)]
        th = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        V3 = np.array([o + n * h + (a * np.cos(q) + b * np.sin(q)) * r for r, h in prof for q in th])
        parts.append((V3, [[i * 24 + j, (i + 1) * 24 + j, (i + 1) * 24 + (j + 1) % 24, i * 24 + (j + 1) % 24] for i in range(len(prof) - 1) for j in range(24)]))
        for s in (1, -1):                                                  # crossed thread
            d = (a + b * s) * .0019
            parts.append(tube([o + n * .0004 - d, o + n * .0012, o + n * .0004 + d], circle(.00035, 6), n))
    buttons = outward(mesh("SM_Shirt_Buttons", *merge(parts), "COL_Shirt"))
    bpy.data.objects.remove(ob)
    for o, t, off in ((main, .0022, -1), (tee, .0012, -1), (collar, .0020, 0), (placket, .0004, 0)):
        outward_open(o, neck)
        q = o.modifiers.new("Thickness", "SOLIDIFY")
        q.thickness, q.offset = t, off
        select(o); bpy.ops.object.modifier_apply(modifier=q.name)
    # ---- fabric coordinates: flatten each piece, keep it upright and at true size
    flatten(main); flatten(placket); flatten(tee)
    cloth, plain = shirt_material(), material("MAT_Tee", "#E6DFD2", .85)
    for o in (main, placket, collar):
        o.data.materials.append(cloth)
    for o in (tee, tee_band):
        o.data.materials.append(plain)
    buttons.data.materials.append(material("MAT_Button", "#26252E", .35))
    return [main, tee, tee_band, collar, placket, buttons, base_]


def neck3(neck, p):
    return np.array([neck[0], neck[1], p[2]])


def underside(V, F):
    """Close the bust below with a dark, slightly hollow surface."""
    count = {}
    for f in F:
        for a, b in zip(f, f[1:] + f[:1]):
            count.setdefault((min(a, b), max(a, b)), []).append((a, b))
    nxt = {q[0][0]: q[0][1] for q in count.values() if len(q) == 1}
    loops = []
    while nxt:
        a = next(iter(nxt)); loop = []
        while a in nxt:
            loop.append(a); a = nxt.pop(a)
        loops.append(loop)
    loop = min(loops, key=lambda l: V[l][:, 2].mean() if len(l) > 40 else 9)
    ring = V[loop]
    # front and back edge have the same outline, so straight planks between them close the gap
    ang = np.arctan2(ring[:, 0], -ring[:, 2])
    lo, hi = int(ang.argmin()), int(ang.argmax())
    order = np.roll(np.arange(len(ring)), -lo)
    cutp = int(np.flatnonzero(order == hi)[0])
    halves = [ring[order[:cutp + 1]], ring[np.append(order[cutp:], order[0])][::-1]]
    if halves[0][:, 1].mean() > halves[1][:, 1].mean():
        halves = halves[::-1]
    n, k = 140, 10
    even = lambda h: np.stack([np.interp(np.linspace(0, 1, n), np.linspace(0, 1, len(h)), h[:, i]) for i in range(3)], -1)
    by = [np.arctan2(h[:, 0], -h[:, 2]) for h in halves]
    A = np.linspace(max(b.min() for b in by), min(b.max() for b in by), n)
    f_, b_ = (np.stack([np.interp(A, np.maximum.accumulate(q), h[:, i]) for i in range(3)], -1) for q, h in zip(by, halves))
    P = [f_ * (1 - t) + b_ * t for t in np.linspace(.015, .985, k)]
    Q = [[i * n + j, i * n + j + 1, (i + 1) * n + j + 1, (i + 1) * n + j] for i in range(k - 1) for j in range(n - 1)]
    ob = mesh("SM_Shirt_Underside", np.vstack(P), Q, "COL_Shirt")
    if sum(f.normal.z * f.area for f in ob.data.polygons) > 0:
        ob.data.flip_normals()
    ob.data.materials.append(material("MAT_Underside", "#2B2A35", .85))
    return ob


def outward_open(ob, neck):
    """Open sheets have no inside, so compare with the direction away from the neck."""
    n = sum(((np.array(f.center) - [neck[0], neck[1], f.center[2] - .05]) @ np.array(f.normal)) * f.area for f in ob.data.polygons)
    if n < 0:
        ob.data.flip_normals()


def flatten(ob, shift=0., tile=.27):
    me = ob.data
    nrm = np.array([f.normal[:] for f in me.polygons])
    co = coords(ob)
    front_ = nrm[:, 1] < 0
    tilt = Clay(ob)
    tilt = .35 + .65 * smooth(-.1, .6, tilt.smooth(np.abs(tilt.n[:, 2]), 12))            # changes gradually, so the print never tears
    lay = me.uv_layers.new(name="UVMap") if not me.uv_layers else me.uv_layers.active
    uv = np.empty((len(me.loops), 2), np.float32)
    for f in me.polygons:
        p = co[list(f.vertices)]
        # unroll: walk outward from the middle, adding depth so shoulders don't stretch
        sgn = 1 if front_[f.index] else -1
        deep = np.abs(p[:, 1] - (-.05 if sgn > 0 else .12)) * .55
        up = p[:, 2] + deep * tilt[list(f.vertices)]
        uv[list(f.loop_indices)] = np.stack([p[:, 0] * sgn / tile + .5 + (0 if sgn > 0 else .37) + shift, up / tile + shift], -1)
    lay.data.foreach_set("uv", uv.ravel())


def peach(size, turn, seed):
    """One painted peach with two leaves, on a transparent square."""
    r = np.random.default_rng(seed)
    n = size
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * 2 - 1
    y = -y
    a = np.zeros((n, n)); col = np.zeros((n, n, 3))
    X, Y = x / .72, (y + .12) / .66
    rad = np.hypot(X, Y)
    th = np.arctan2(Y, X)
    lim = 1 + .05 * np.cos(2 * th) - .12 * np.exp(-((th - np.pi / 2) / .28) ** 2) + .07 * np.exp(-((th + np.pi / 2) / .35) ** 2)
    e = 5 / n
    body = smooth(1 + e, 1 - e, rad / lim)
    red, pink, coral, cream = hexs("#D8453C"), hexs("#E58079"), hexs("#E2645A"), hexs("#E9A98C")
    c = red + (coral - red) * smooth(1.0, .72, rad + .10 * np.sin(5 * th + seed))[..., None]
    c = c + (pink - c) * smooth(.86, .45, np.hypot(X * .9 - .12, Y - .05) + .06 * np.sin(4 * th + 2))[..., None]
    c = c + (cream - c) * (smooth(.42, .1, np.hypot(X + .18, (Y + .28) * 1.3)) * .55)[..., None]
    groove = np.abs(X - (.10 + .20 * (1 - Y ** 2)))                                       # the cleft
    c = c + (red - c) * (smooth(.055, .015, groove) * smooth(-.75, -.4, Y) * .8)[..., None]
    c = c + (cream - c) * (smooth(.05, .02, np.abs(groove - .07)) * smooth(-.4, .2, Y) * smooth(.95, .7, Y) * .35)[..., None]
    hand = np.zeros((n, n))                                                               # a painted hand print, as on his shirt
    px, py, tilt = -.34, -.36, r.uniform(-.25, .25)
    blob = lambda cx, cy, q, l, w: smooth(1.15, .75, np.hypot(((X - cx) * np.cos(q) + (Y - cy) * np.sin(q)) / l, (-(X - cx) * np.sin(q) + (Y - cy) * np.cos(q)) / w))
    hand = np.maximum(hand, blob(px, py, 1.2, .25, .19))
    for q, l in ((2.45, .40), (2.0, .52), (1.66, .56), (1.32, .50), (.45, .38)):
        q += tilt
        hand = np.maximum(hand, blob(px + np.cos(q) * (.24 + l * .5), py + np.sin(q) * (.20 + l * .5), q, l * .5, .066))
    c = c + (red - c) * (hand * (.42 + .14 * np.sin(X * 60 + Y * 35)))[..., None]
    col, a = c, body
    for s_, ang, L in ((1, 28, .62), (-1, 158, .58)):                                     # leaves
        q = np.radians(ang + r.uniform(-6, 6))
        u_, v_ = (x - .02) * np.cos(q) + (y - .50) * np.sin(q), -(x - .02) * np.sin(q) + (y - .50) * np.cos(q)
        t = u_ / L
        w = .17 * np.sin(np.clip(t, 0, 1) ** .8 * np.pi) + 1e-6
        bend = v_ - .10 * s_ * np.sin(np.clip(t, 0, 1) * np.pi)
        leaf = smooth(1.08, .92, np.abs(bend) / w) * (t > 0) * (t < 1)
        lc = hexs("#4F9A62") + (hexs("#2F6B47") - hexs("#4F9A62")) * smooth(-.02, .02, bend * s_)[..., None]
        lc = lc + (hexs("#9CC79A") - lc) * (smooth(.014, .005, np.abs(bend)) * .8)[..., None]
        col = col * (1 - leaf[..., None]) + lc * leaf[..., None]
        a = np.maximum(a, leaf)
    M = cv2.getRotationMatrix2D((n / 2, n / 2), turn, 1)
    out = cv2.warpAffine(np.concatenate([col * a[..., None], a[..., None]], -1).astype(np.float32), M, (n, n), flags=cv2.INTER_AREA)
    return out[::-1]


def shirt_material():
    n = 2048
    y, x = np.mgrid[0:n, 0:n] / n
    weave = np.sin(x * n * np.pi / 2.0) * .5 + np.sin(y * n * np.pi / 2.0) * .5
    blot = np.zeros((n, n))
    for f, a in ((2, .5), (3, .35), (5, .25)):
        blot += a * np.sin(2 * np.pi * f * x + 1.3 * f) * np.sin(2 * np.pi * f * y + .7 * f)
    blot += .5 * np.sin(2 * np.pi * (x + 2 * y) + 2) + .4 * np.sin(2 * np.pi * (3 * x - y))
    im = hexs("#393944") + (hexs("#434350") - hexs("#393944")) * smooth(-.5, .6, blot)[..., None]
    im = (im * (1 + .03 * weave)[..., None]).astype(np.float32)
    spots = []
    while len(spots) < 11:                                                                # spread them out, also across the tile's edges
        p = max((rng.uniform(0, 1, 2) for _ in range(60)), key=lambda q: min([np.linalg.norm((np.abs(q - s) + .5) % 1 - .5) for s in spots] or [1]))
        spots.append(p)
    for i, p in enumerate(spots):
        size = int(n * rng.uniform(.235, .265))
        s = peach(size, rng.uniform(-75, 75) + (180 if rng.random() < .2 else 0), i)
        X, Y = (np.arange(size) + int(p[0] * n)) % n, (np.arange(size) + int(p[1] * n)) % n
        part = im[np.ix_(Y, X)]
        im[np.ix_(Y, X)] = part * (1 - s[..., 3:]) + s[..., :3] * (1 + .02 * weave[np.ix_(Y, X)][..., None])
    write("T_Shirt_BC", im)
    m = material("MAT_Shirt", (.05, .05, .07), .82)
    nt, b = m.node_tree, m.node_tree.nodes["Principled BSDF"]
    t = nt.nodes.new("ShaderNodeTexImage"); t.location = (-500, 200)
    t.image = bpy.data.images.load(os.path.join(TEXTURES, "T_Shirt_BC.jpg"), check_existing=True)
    nt.links.new(t.outputs[0], b.inputs["Base Color"])
    return m


def trim_skin(skin):
    """Skin nobody can see under the shirt goes away, so it can't poke through."""
    import bmesh
    bm = bmesh.new(); bm.from_mesh(skin.data)
    gone = [f for f in bm.faces if (lambda c: c.z < -.096 or (c.z < -.03 and abs(c.x) > .062) or (c.z < -.02 and c.y > .055))(f.calc_center_median())]
    bmesh.ops.delete(bm, geom=gone, context="FACES")
    bm.to_mesh(skin.data); bm.free()


def run():
    load("4_hair")
    skin = bpy.data.objects["SM_Head_Skin"]
    hair = [bpy.data.objects[n] for n in ("SM_Head_HairCap", "SM_Head_HairLocks")]
    glasses(skin, hair)
    s = shirt(skin)
    trim_skin(skin)
    print(f"[5] shirt: {sum(tris(o) for o in s):,} triangles")
    save("5_wear")


if __name__ == "__main__":
    run()
