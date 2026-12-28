"""Stage 3, painting the skin. Three images come out:
T_Head_BC   colour
T_Head_N    normal map: tiny bumps the light reacts to (OpenGL style)
T_Head_ORM  red = soft shadow in the creases, green = roughness, blue = metal (none)

Shapes are drawn on the pictures' pixel grid and projected onto the skin. Nothing is copied from the pictures."""
import cv2
import numpy as np
from common import *
from stage2_sculpt import Clay
from mathutils.bvhtree import BVHTree

TEX = int(os.environ.get("SHADES_TEX", 4096))
TEXTURES = os.path.join(OUT, "textures")
rng = np.random.default_rng(7)


def hexs(h):
    return np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)], np.float32)


C = {k: hexs(v) for k, v in dict(
    base="#CC926A", light="#DDAE86", glow="#E7BE98", red="#B9684A", shade="#A56448", deep="#7C412E", neck="#C1855F", ink="#3E1B12",
    lip_up="#8D4C3B", lip_low="#C47F6B", lip_hi="#D99C88", stubble="#8A6248", hair="#38261C", scalp="#1B1514", brow="#2A1C16",
    inside="#4A1D18", lid="#B4724F", wet="#A5524A").items()}


# ------------------------------------------------------------ drawing on the pictures' pixel grid
class Canvas:
    """A sheet the size of a reference picture. Only the head's left half is drawn; the right half mirrors it."""
    def __init__(self, view, scale=3):
        self.view, self.k = view, scale
        w, h = FRONT_SIZE if view == "front" else SIDE_SIZE
        self.a = np.zeros((h * scale, w * scale), np.float32)

    def _add(self, m, blur, strength):
        if blur:
            m = cv2.GaussianBlur(m, (0, 0), blur * self.k)
        self.a = np.maximum(self.a, m * strength)
        return self

    def fill(self, pts, blur=4, strength=1.):
        m = np.zeros_like(self.a)
        cv2.fillPoly(m, [np.round(np.array(pts, float) * self.k).astype(np.int32)], 1.)
        return self._add(m, blur, strength)

    def line(self, pts, width, blur=.5, strength=1., taper=(.3, .3)):
        """Brush line: width in pixels, thinner toward the ends."""
        m = np.zeros_like(self.a)
        p = spline(pts, 260)
        t = np.linspace(0, 1, len(p))
        r = width / 2 * np.clip(np.minimum(t / max(taper[0], 1e-3), (1 - t) / max(taper[1], 1e-3)), .12, 1) ** .7
        for (x, y), q in zip(p, r):
            cv2.circle(m, (int(x * self.k * 16), int(y * self.k * 16)), max(1, int(q * self.k * 16)), 1., -1, cv2.LINE_AA, 4)
        return self._add(m, blur, strength)

    def on(self, s, ear=False):
        """Read the drawing back at every skin texel (or at every ear texel)."""
        u, v = s.px[self.view]
        h, w = self.a.shape
        u, v = np.clip(u * self.k, 0, w - 1.01), np.clip(v * self.k, 0, h - 1.01)
        i, j = u.astype(np.int32), v.astype(np.int32)
        fu, fv = (u - i).astype(np.float32), (v - j).astype(np.float32)
        a = self.a
        m = (a[j, i] * (1 - fu) + a[j, i + 1] * fu) * (1 - fv) + (a[j + 1, i] * (1 - fu) + a[j + 1, i + 1] * fu) * fv
        return m * (s.ear * smooth(-.1, .3, np.sign(s.p[:, 0]) * s.n[:, 0]) if ear else s.see[self.view])


class Skin:
    """Every texture pixel that lies on the skin, with its place in 3D."""
    def __init__(self, pos, nrm, extra, seen):
        self.seen = seen
        self.p, self.n = pos[seen], nrm[seen]
        self.cavity, self.ear = extra[seen][:, 0], extra[seen][:, 1]
        p = self.p
        self.px = {"front": (FX + np.abs(p[:, 0]) / MM, FZ - p[:, 2] / MM), "side": (SY + p[:, 1] / MM / SIDE, SZ - p[:, 2] / MM / SIDE)}
        self.see = {"front": smooth(.02, .3, -self.n[:, 1]) * (1 - self.ear), "side": smooth(.02, .3, np.abs(self.n[:, 0])) * (1 - self.ear)}


def noise(p, scale, seed=0):
    q = p * scale + 57.3 + seed * 13.7
    i = np.floor(q).astype(np.int64)
    f = (q - i).astype(np.float32)
    f = f * f * (3 - 2 * f)
    out = np.zeros(len(p), np.float32)
    for a in (0, 1):
        for b in (0, 1):
            for c in (0, 1):
                h = ((i[:, 0] + a) * 374761393 + (i[:, 1] + b) * 668265263 + (i[:, 2] + c) * 1440662683 + seed * 1274126177) & 0xFFFFFFFF
                h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
                out += (((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1) * (f[:, 0] if a else 1 - f[:, 0]) * (f[:, 1] if b else 1 - f[:, 1]) * (f[:, 2] if c else 1 - f[:, 2])
    return out


# ------------------------------------------------------------ reading the sculpt into texture space
def bake_maps(ob):
    """Let Blender write position, direction and crease depth of the sculpt into images."""
    c = Clay(ob)
    v = c.v
    cavity = ((c.smooth(v, 10) - v) * c.n).sum(1) * 1e3                       # millimetres; > 0 inside a crease
    k = ob.vertex_groups["ear"].index
    ear = np.array([sum(g.weight for g in q.groups if g.group == k) for q in ob.data.vertices])
    me = ob.data
    s = bpy.context.scene
    s.render.engine, s.cycles.device = "CYCLES", "CPU"
    b = s.render.bake
    b.margin, b.use_clear, b.use_selected_to_active = 0, True, False
    old = list(me.materials)
    m = bpy.data.materials.new("MAT_Bake")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, em, at, tx = (nt.nodes.new(k) for k in ("ShaderNodeOutputMaterial", "ShaderNodeEmission", "ShaderNodeAttribute", "ShaderNodeTexImage"))
    nt.links.new(at.outputs["Color"], em.inputs[0]); nt.links.new(em.outputs[0], out.inputs[0])
    nt.nodes.active = tx
    me.materials.clear(); me.materials.append(m)
    select(ob)
    others = [o for o in bpy.data.objects if o.type == "MESH" and o != ob]
    res = {}

    def bake(kind, size, samples):
        im = bpy.data.images.new("bake", size, size, alpha=True, float_buffer=True)
        im.colorspace_settings.name = "Non-Color"
        im.generated_color = (0, 0, 0, 0)
        tx.image = im
        s.cycles.samples = samples
        bpy.ops.object.bake(type=kind)
        a = np.empty(size * size * 4, np.float32); im.pixels.foreach_get(a)
        bpy.data.images.remove(im)
        return a.reshape(size, size, 4)
    for name, data in (("pos", v + 1), ("nrm", c.n * .5 + .5), ("ext", np.stack([cavity * .1 + .5, ear, ear * 0], -1))):
        a = me.attributes.new("bk_" + name, "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.concatenate([data, np.ones((len(v), 1))], 1).astype(np.float32).ravel())
        at.attribute_name = "bk_" + name
        res[name] = bake("EMIT", TEX, 1)
    if not s.world:
        s.world = bpy.data.worlds.new("w")
    s.world.light_settings.distance = .03
    for o in others:
        o.hide_render = False
    ao = bake("AO", TEX // 2, 40)
    ao = cv2.resize(cv2.bilateralFilter(ao[..., 0], 7, .2, 3), (TEX, TEX), interpolation=cv2.INTER_LINEAR)
    me.materials.clear()
    for o in old:
        me.materials.append(o)
    for name in ("pos", "nrm", "ext"):
        me.attributes.remove(me.attributes["bk_" + name])
    bpy.data.materials.remove(m)
    seen = res["pos"][..., 3] > .5
    ext = res["ext"][..., :3].copy()
    ext[..., 0] = (ext[..., 0] - .5) * 10
    return c, res["pos"][..., :3].astype(np.float64) - 1, res["nrm"][..., :3] * 2 - 1, ext, seen, ao


# ------------------------------------------------------------ where the beard grows (left half)
MOUSTACHE = [(608, 632), (637, 633), (667, 637), (705, 639), (725, 648), (731, 666), (725, 686), (713, 682), (709, 667), (703, 660), (667, 660), (640, 657), (613, 663), (605, 660)]
CHIN_F = [(727, 676), (732, 700), (745, 722), (770, 735), (740, 800), (690, 850), (600, 860), (600, 778), (640, 776), (662, 768), (684, 750), (700, 724), (709, 700), (712, 680)]
SOUL = [(600, 704), (640, 704), (655, 709), (645, 717), (613, 722), (600, 722)]
JAW_S = [(440, 1000), (520, 1000), (550, 975), (566, 1000), (610, 1000), (660, 980), (705, 950), (735, 910), (752, 850), (762, 770), (764, 690), (806, 690),
         (802, 780), (806, 860), (806, 915), (780, 958), (715, 1004), (640, 1040), (560, 1085), (430, 1085)]
CHEEK_S = [(615, 865), (690, 885), (735, 850), (735, 920), (650, 960), (605, 930)]
BROW_F = [(646, 424), (660, 407), (678, 399), (712, 396), (742, 392), (764, 408), (786, 436), (760, 419), (738, 413), (700, 414), (668, 421), (650, 432)]
HAIRLINE_F = [(500, 120), (900, 120), (900, 268), (770, 268), (745, 262), (722, 256), (690, 244), (640, 252), (613, 256), (500, 256)]
HAIRLINE_S = [(470, 150), (1300, 150), (1300, 940), (1003, 935), (952, 880), (945, 760), (930, 700), (900, 670), (850, 670), (800, 700), (762, 690), (758, 580), (752, 565),
              (690, 500), (694, 470), (704, 400), (700, 352), (600, 345), (530, 360), (480, 400)]


def mix(a, b, t):
    return a + (b - a) * np.clip(t, 0, 1)[:, None]


def paint(s, ao):
    F = lambda: Canvas("front")
    S = lambda: Canvas("side")
    p = s.p
    col = np.repeat(C["base"][None], len(p), 0)
    z = p[:, 2]
    fx, fy = s.px["front"]
    sx, sy = s.px["side"]
    # ---- big soft zones
    col = mix(col, C["neck"], smooth(-.002, -.02, z) * .8)
    light = F().fill([(600, 290), (690, 300), (700, 370), (640, 385), (600, 385)], 22, .9)
    light.fill([(600, 440), (626, 440), (629, 560), (640, 590), (600, 600)], 5, .9)
    light.fill([(680, 555), (740, 560), (752, 600), (715, 620), (690, 590)], 12, .75).fill([(600, 735), (650, 735), (655, 765), (600, 770)], 10, .7)
    col = mix(col, C["light"], light.on(s) * .75)
    col = mix(col, C["light"], S().fill([(560, 690), (640, 660), (690, 680), (650, 730), (570, 760)], 14, .8).on(s) * .6)
    shade = F().fill([(785, 560), (802, 560), (790, 650), (765, 715), (735, 735), (728, 680), (745, 640), (768, 600)], 9, .5)
    shade.fill([(641, 470), (652, 480), (655, 560), (643, 585), (636, 560), (632, 480)], 4, .55).fill([(640, 432), (780, 440), (770, 470), (650, 465)], 7, .6)
    shade.fill([(600, 712), (655, 710), (668, 716), (640, 733), (600, 735)], 5, .5).fill([(600, 612), (640, 613), (668, 610), (640, 626), (600, 634)], 3, .55)
    shade.fill([(770, 300), (800, 330), (806, 420), (790, 430), (768, 390)], 7, .6)
    col = mix(col, C["shade"], shade.on(s) * .7)
    side_shade = S().fill([(735, 745), (770, 790), (765, 880), (700, 950), (620, 960), (640, 870), (690, 790)], 10, .75)
    side_shade.fill([(625, 390), (690, 370), (700, 470), (730, 555), (640, 540), (610, 480)], 9, .5)
    col = mix(col, C["shade"], side_shade.on(s) * .42)
    # under the jaw
    under = smooth(.0, -.75, s.n[:, 2]) * smooth(.045, .02, z) * smooth(-.09, -.03, z) * (1 - s.ear)
    col = mix(col, C["deep"], under * .55)
    # blood close to the surface: nose, cheeks, ears
    red = F().fill([(600, 575), (640, 575), (668, 590), (664, 612), (600, 622)], 8, .8).fill([(690, 590), (745, 590), (755, 640), (720, 650)], 16, .5)
    col = mix(col, C["red"], red.on(s) * .42)
    col = mix(col, C["red"], s.ear * (.22 + .35 * smooth(.2, 1.4, s.cavity)))
    folds = S().line([(868, 702), (861, 664), (874, 637), (905, 624), (934, 634), (950, 664), (952, 706), (936, 750)], 7, 1.5, .8)
    folds.fill([(868, 700), (890, 700), (914, 722), (906, 758), (878, 770), (858, 780), (853, 764), (868, 742)], 3, .9)
    col = mix(col, C["deep"], folds.on(s, ear=True) * .62)
    # painterly patches, like visible brush work
    n1 = noise(p, 95, 1) + .5 * noise(p, 210, 2)
    col = mix(col, C["light"], smooth(.35, .55, n1) * .13)
    col = mix(col, C["shade"], smooth(-.35, -.6, n1) * .13)
    col *= (1 + .018 * noise(p, 1400, 3) + .02 * noise(p, 520, 4))[:, None]
    # creases darker and redder, edges lighter
    col = mix(col, C["deep"], smooth(.12, 1.1, s.cavity) * .62 * (1 - .15 * s.ear))
    col = mix(col, C["light"], smooth(-.12, -.7, s.cavity) * .35)
    col = mix(col, C["deep"], smooth(.75, .15, ao) * .6)

    # ---- eyes: lids and lash line (they show from the side, behind the glasses)
    lids = F().fill([(660, 470), (680, 458), (715, 455), (748, 466), (752, 480), (715, 492), (675, 488)], 4, .8)
    col = mix(col, C["lid"], lids.on(s) * .6)

    # ---- lips
    up = F().fill([(600, 673), (613.5, 670), (636, 664), (655, 666), (680, 667), (706, 665.5), (690, 676), (650, 683), (613.5, 687), (600, 687)], 1.0)
    lo = F().fill([(600, 683), (613.5, 684), (650, 680), (690, 673), (704, 668), (690, 683), (675, 693), (655, 702), (635, 706), (613.5, 707), (600, 707)], 1.2)
    lipmask = np.maximum(up.on(s), lo.on(s))
    col = mix(col, C["lip_low"], lo.on(s) * .92)
    col = mix(col, C["lip_hi"], F().fill([(600, 690), (640, 688), (652, 692), (640, 698), (600, 699)], 3, .9).on(s) * .55)
    col = mix(col, C["lip_up"], up.on(s) * .92)
    col = mix(col, C["light"], F().line([(613, 667), (637, 661), (670, 663), (700, 662)], 3, 1).on(s) * .4)
    inside = (p[:, 1] > side(456, 0)[0]) & (np.abs(p[:, 0]) < .031) & (z > .012) & (z < .062) & (np.abs(p[:, 0]) < .036) & (p[:, 1] < .03)
    deep_in = inside & (ao < .22)
    col = mix(col, C["inside"], deep_in * .95)

    # ---- beard shadow
    f_part = smooth(620, 560, sx)
    beard = np.maximum(Canvas("front").fill(MOUSTACHE, 2.2).on(s), F().fill(CHIN_F, 4).on(s) * f_part)
    beard = np.maximum(beard, F().fill(SOUL, 2.5, .9).on(s))
    jaw = S().fill(JAW_S, 5, .8).on(s) * smooth(500, 590, sx)
    beard = np.maximum(beard, jaw)
    sparse = S().fill(CHEEK_S, 14, .35).on(s) * smooth(560, 620, sx)
    beard = np.maximum(beard, sparse) * (1 - lipmask) * (z > -.035)
    beard *= smooth(-.022, -.006, z + .25 * p[:, 1] * 0)
    patchy = np.clip(.8 + .35 * noise(p, 260, 9), 0, 1)
    col = mix(col, C["stubble"], beard * .62 * patchy)

    # ---- hair roots and brows (real hair pieces sit on top)
    scalp = np.maximum(F().fill(HAIRLINE_F, 2.5).on(s) * smooth(640, 560, sx), S().fill(HAIRLINE_S, 2.5).on(s) * smooth(560, 640, sx))
    scalp = np.maximum(scalp, smooth(front(0, 235)[1], front(0, 225)[1], z) * 1.)
    scalp = np.maximum(scalp, smooth(.05, .07, p[:, 1]) * smooth(side(0, 925)[1], side(0, 870)[1], z)) * (1 - s.ear)
    col = mix(col, C["scalp"], scalp)
    brow = F().fill(BROW_F, 1.6, 1).on(s)
    col = mix(col, C["brow"], brow * .8)

    # ---- ink lines, as in the drawing
    ink = F().line([(667, 578), (676, 591), (673, 606), (661, 615)], 2.6, 1.2, .34, (.6, .5))
    ink.line([(622, 612), (634, 605), (646, 604), (656, 609)], 3.6, .5, 1, (.35, .35))
    ink.line([(613.5, 625), (622, 623), (632, 616)], 1.8, .6, .55, (.05, .7))
    ink.line([(613.5, 685.5), (630, 682.5), (650, 681), (672, 679.5), (692, 673.5), (709, 665)], 3.0, .5, 1, (.02, .2))
    ink.line([(702, 669), (711, 664.5)], 5.5, .7, .9, (.3, .4))
    ink.line([(680, 612), (694, 624), (706, 640)], 1.4, .8, .4, (.5, .6))
    lash = F().line([(664, 477), (678, 467), (703, 462), (730, 465), (748, 475), (756, 478)], 3.4, .6, 1, (.35, .25))
    ink_a = np.maximum(ink.on(s), lash.on(s))
    ink_a = np.maximum(ink_a, S().line([(700, 742), (680, 760), (664, 778)], 1.5, .7, .35).line([(688, 738), (668, 758)], 1.2, .7, .28).on(s))
    col = mix(col, C["ink"], ink_a * .88)

    # the wet inner side of the lips: hidden while the mouth is shut, seen when he talks
    near = (np.abs(p[:, 0]) < .036) & (z > .034) & (z < .062) & (p[:, 1] < -.040) & (p[:, 1] > -.080)
    wet = near * smooth(.42, .22, ao)
    col = mix(col, C["wet"], wet)

    # ---- roughness
    rough = .56 + .05 * noise(p, 420, 5)
    rough -= .10 * F().fill([(600, 440), (640, 440), (650, 600), (600, 610)], 8).on(s) + .07 * light.on(s)
    rough = rough * (1 - lipmask) + .38 * lipmask + .12 * beard
    rough = rough * (1 - scalp) + .6 * scalp
    # ---- tiny bumps, millimetres
    h = .035 * noise(p, 900, 6) + .03 * noise(p, 1900, 7) - .05 * smooth(.55, .8, noise(p, 1500, 8))
    lipn = noise(p * [1, .15, .15], 1500, 11)
    h = h * (1 - .6 * lipmask) + lipmask * .10 * lipn
    return np.clip(col, 0, 1), np.clip(rough, .2, .95), h.astype(np.float32), dict(beard=beard, brow=brow, scalp=scalp, ink=ink_a, lips=lipmask)


# ------------------------------------------------------------ single hairs, drawn one by one
class Tracer:
    """Walks along the skin and reports where that is on the texture."""
    def __init__(self, ob, clay):
        me = ob.data
        lt = np.empty(len(me.loop_triangles) * 3, np.int32); me.loop_triangles.foreach_get("loops", lt)
        uv = np.empty(len(me.loops) * 2, np.float32); me.uv_layers.active.data.foreach_get("uv", uv)
        self.uv = uv.reshape(-1, 2)[lt.reshape(-1, 3)]
        self.tri, self.v, self.bvh, self.n = clay.tri, clay.v, clay.bvh, clay.n

    def locate(self, q):
        hit, nor, k, _ = self.bvh.find_nearest(q)
        a, b, c = self.v[self.tri[k]]
        q = np.array(hit)
        m = np.linalg.lstsq(np.stack([a - c, b - c], -1), q - c, rcond=None)[0]
        w = np.array([m[0], m[1], 1 - m.sum()])
        return q, np.array(nor), w @ self.uv[k]

    def hair(self, root, way, length, bend, steps=5):
        pts, q = [], np.asarray(root, float)
        q, n, uv = self.locate(q)
        d = np.asarray(way, float)
        for i in range(steps + 1):
            pts.append(uv)
            d = d - n * (d @ n)
            d /= max(np.linalg.norm(d), 1e-9)
            side_ = np.cross(n, d)
            q2, n, uv2 = self.locate(q + (d + side_ * bend * i / steps) * length / steps)
            if np.abs(uv2 - uv).max() > .02:                 # crossed a seam
                break
            q, uv = q2, uv2
        return np.array(pts)


def grow_hairs(sk, masks, tracer):
    ink = np.zeros((TEX, TEX), np.float32)
    k = TEX / 4096

    def draw(pts, width, strength):
        q = np.round(np.stack([pts[:, 0] * TEX - .5, pts[:, 1] * TEX - .5], -1) * 16).astype(np.int32)
        for i in range(len(q) - 1):
            w = max(1, int(round(width * k * (1 - .5 * i / len(q)))))
            m = strength * (1 - .35 * i / len(q))
            cv2.line(ink, q[i].tolist(), q[i + 1].tolist(), float(m), w, cv2.LINE_AA, 4)
    p = sk.p
    count = 0

    def scatter(weight, n, way, length, width, strength, wild=.25, bend=.4):
        nonlocal count
        w = np.clip(weight, 0, None).astype(np.float64)
        for i in rng.choice(len(p), n, p=w / w.sum()):
            r = p[i]
            s_ = np.sign(r[0]) or 1
            d = np.array(way(np.abs(r[0]), r[1], r[2]), float) * [s_, 1, 1] + rng.normal(0, wild, 3)
            pts = tracer.hair(r, d, length * rng.uniform(.6, 1.25) * 1e-3, rng.uniform(-bend, bend) * .5)
            if len(pts) > 1:
                draw(pts, width * rng.uniform(.8, 1.25), strength * rng.uniform(.6, 1))
                count += 1
    zf = front(0, 675)[1]
    top = masks["beard"] * (p[:, 2] > zf - .004) * (p[:, 1] < side(585, 0)[0])
    low = masks["beard"] * (p[:, 2] <= zf - .004) * (p[:, 1] < side(620, 0)[0])
    jaw = masks["beard"] * (p[:, 1] >= side(600, 0)[0])
    scatter(top ** 1.5, 1500, lambda x, y, z: (.55, .1, -.85), 3.0, 2.0, .85, .18)
    scatter(low ** 1.5, 1900, lambda x, y, z: (x * 12, .3, -.9), 3.0, 2.0, .8, .14, .25)
    scatter(jaw ** 1.4, 1700, lambda x, y, z: (0, .42, -.9), 3.2, 2.0, .7, .13, .25)
    # short hairs that soften the hairline: temple, sideburn and nape
    edge = masks["scalp"] * (1 - masks["scalp"])
    lowpart = edge * (p[:, 1] > side(690, 0)[0])
    scatter(lowpart, 1500, lambda x, y, z: (0, .25, -.95) if y < .06 else (-.3, .1, -.95), 5.0, 2.2, .95, .15)
    scatter(edge * (p[:, 1] <= side(690, 0)[0]) * (p[:, 2] > .12), 700, lambda x, y, z: (.1, -.6, .5), 4.0, 2.0, .7, .2)
    # brow hairs under the modelled ones
    scatter(masks["brow"], 700, lambda x, y, z: (.9, .3, .5 - 22 * (x - .012)), 4.5, 2.4, .95, .06, .1)
    print(f"[3] {count:,} single hairs drawn")
    return ink


def spread(a, mask, px):
    """Bleed colours a little past every island so seams stay invisible."""
    d, idx = cv2.distanceTransformWithLabels((~mask).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(mask)
    lut = np.zeros(idx.max() + 1, np.int64)
    lut[idx[ys, xs]] = ys * mask.shape[1] + xs
    out = a.reshape(-1, a.shape[-1])[lut[idx]].reshape(a.shape)
    return np.where((d <= px)[..., None], out, a)


def write(name, a, colour=False):
    os.makedirs(TEXTURES, exist_ok=True)
    img = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)[::-1, :, ::-1]             # images start at the top, textures at the bottom
    cv2.imwrite(os.path.join(TEXTURES, name + ".jpg"), img, [cv2.IMWRITE_JPEG_QUALITY, 94])


def skin_material():
    m = material("MAT_Skin", (.6, .3, .2), .5)
    nt = m.node_tree
    b = nt.nodes["Principled BSDF"]
    b.inputs["Subsurface Weight"].default_value = .12
    b.inputs["Subsurface Radius"].default_value = (.012, .004, .002)
    b.inputs["Subsurface Scale"].default_value = .35
    b.inputs["Specular IOR Level"].default_value = .35
    t = {}
    for i, k in enumerate(("BC", "ORM", "N")):
        n = nt.nodes.new("ShaderNodeTexImage"); n.location = (-800, 300 - 320 * i)
        n.image = bpy.data.images.load(os.path.join(TEXTURES, f"T_Head_{k}.jpg"), check_existing=True)
        n.image.colorspace_settings.name = "sRGB" if k == "BC" else "Non-Color"
        t[k] = n
    sep, nm = nt.nodes.new("ShaderNodeSeparateColor"), nt.nodes.new("ShaderNodeNormalMap")
    sep.location, nm.location = (-400, 0), (-400, -340)
    nt.links.new(t["BC"].outputs[0], b.inputs["Base Color"])
    nt.links.new(t["ORM"].outputs[0], sep.inputs[0])
    nt.links.new(sep.outputs[1], b.inputs["Roughness"])
    nt.links.new(t["N"].outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], b.inputs["Normal"])
    occlusion(nt, sep.outputs[0])
    return m


def occlusion(nt, socket):
    """The glTF exporter reads soft shadows from a node group with exactly this name."""
    g = bpy.data.node_groups.get("glTF Material Output")
    if not g:
        g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")
        g.interface.new_socket("Occlusion", socket_type="NodeSocketFloat")
    n = nt.nodes.new("ShaderNodeGroup"); n.node_tree = g; n.location = (0, -450)
    nt.links.new(socket, n.inputs["Occlusion"])


def eye_texture():
    n = 1024
    y, x = (np.mgrid[0:n, 0:n] + .5) / n * 2 - 1
    r, a = np.hypot(x, y), np.arctan2(y, x)                                         # r: 0 front of the eye, 1 back
    white = np.repeat(np.repeat(hexs("#E9DED2")[None, None], n, 0), n, 1)
    white = white + (hexs("#C98F78") - white) * (smooth(.28, .6, r) * .55)[..., None]
    streak = .5 + .5 * np.sin(a * 41 + 3 * np.sin(a * 7)) * np.sin(a * 23 + 1)
    iris = hexs("#4A2B19") + (hexs("#8A5630") - hexs("#4A2B19")) * (smooth(.06, .17, r) * (.45 + .55 * streak))[..., None]
    iris = iris + (hexs("#1A0E0A") - iris) * smooth(.155, .182, r)[..., None]
    iris = iris + (hexs("#050303") - iris) * smooth(.082, .070, r)[..., None]
    out = white + (iris - white) * smooth(.190, .180, r)[..., None]
    write("T_Eye_BC", out)
    m = material("MAT_Eye", (1, 1, 1), .06)
    t = m.node_tree.nodes.new("ShaderNodeTexImage"); t.location = (-500, 200)
    t.image = bpy.data.images.load(os.path.join(TEXTURES, "T_Eye_BC.jpg"), check_existing=True)
    m.node_tree.links.new(t.outputs[0], m.node_tree.nodes["Principled BSDF"].inputs["Base Color"])
    return m


def run():
    load("2_sculpt")
    ob = bpy.data.objects["SM_Head_Skin"]
    clay, pos, nrm, ext, seen, ao = bake_maps(ob)
    sk = Skin(pos, nrm, ext, seen)
    print(f"[3] {seen.mean():.0%} of the texture is skin")
    col, rough, h, masks = paint(sk, ao[seen])
    hairs = grow_hairs(sk, masks, Tracer(ob, clay))
    hv = np.clip(hairs[seen], 0, 1)
    col = mix(col, C["hair"], hv * .8)
    BC = np.zeros((TEX, TEX, 3), np.float32); BC[seen] = col
    R = np.zeros((TEX, TEX, 1), np.float32); R[seen, 0] = rough
    H = np.zeros((TEX, TEX, 1), np.float32); H[seen, 0] = h + hv * .10
    H = spread(H, seen, 12)[..., 0]
    # slope of the bumps -> normal map. mm_px: how many millimetres one texture pixel covers
    dx = np.linalg.norm(np.roll(pos, -1, 1) - pos, axis=-1) * 1e3
    mm_px = np.full((TEX, TEX), np.median(dx[seen & np.roll(seen, -1, 1)]), np.float32)
    ok = seen & np.roll(seen, -1, 1) & (dx < 1)
    mm_px[ok] = np.clip(dx[ok], .03, 1)
    gx = (np.roll(H, -1, 1) - np.roll(H, 1, 1)) / 2 / mm_px
    gy = (np.roll(H, -1, 0) - np.roll(H, 1, 0)) / 2 / mm_px
    inner = cv2.erode(seen.astype(np.uint8), np.ones((5, 5))) > 0
    gx, gy = gx * inner, gy * inner
    N = np.stack([-gx, -gy, np.ones_like(gx)], -1)
    N /= np.linalg.norm(N, axis=-1, keepdims=True)
    A = np.clip(ao, 0, 1)[..., None] ** .8
    write("T_Head_BC", spread(BC, seen, 24))
    half = lambda a: cv2.resize(a.astype(np.float32), (TEX // 2, TEX // 2), interpolation=cv2.INTER_AREA)
    write("T_Head_N", N * .5 + .5)
    write("T_Head_ORM", half(spread(np.concatenate([A, R, np.zeros_like(R)], -1), seen, 24)))
    ob.data.materials.clear(); ob.data.materials.append(skin_material())
    em = eye_texture()
    for n in "LR":
        e = bpy.data.objects["SM_Head_Eye_" + n]
        e.data.materials.clear(); e.data.materials.append(em)
    save("3_paint")


if __name__ == "__main__":
    run()
