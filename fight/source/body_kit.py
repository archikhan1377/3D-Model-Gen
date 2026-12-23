"""The toolkit both fighters are built with: body, skeleton, straps, buckles, boxes, materials and face expressions."""
import os
import bpy
import numpy as np
from mathutils import Vector
from mathutils.bvhtree import BVHTree
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree
import human as H
import textures
from bl import Nodes, collection, mesh, rgb

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
TEX = textures.build(os.path.join(BUILD, "tex"))

SPEC = dict(
    volt=dict(race=dict(caucasian=.62, african=.20, asian=.18), age=.58, muscle=.74, weight=.46, height=.58, proportions=.9,
              detail={"nose/nose-hump-incr": .35, "nose/nose-scale-vert-incr": .25, "nose/nose-scale-horiz-incr": .10,
                      "nose/nose-point-down": .25, "eyebrows/eyebrows-trans-down": .45, "eyebrows/eyebrows-angle-down": .25,
                      "cheek/l-cheek-bones-incr": .45, "cheek/r-cheek-bones-incr": .45, "cheek/l-cheek-volume-decr": .35,
                      "cheek/r-cheek-volume-decr": .35, "chin/chin-width-incr": .15, "chin/chin-prominent-incr": .2,
                      "head/head-scale-vert-incr": .25, "head/head-rectangular": .25, "eyes/l-eye-height2-decr": .35,
                      "eyes/r-eye-height2-decr": .35, "torso/torso-vshape-incr": .35, "hands/l-hand-scale-incr": .3,
                      "hands/r-hand-scale-incr": .3}),
    cinder=dict(race=dict(caucasian=.9, african=.05, asian=.05), age=.66, muscle=1.0, weight=.62, height=.80, proportions=.8,
                detail={"nose/nose-scale-horiz-incr": .55, "nose/nose-compression-compress": .35, "nose/nose-hump-incr": .5,
                        "eyebrows/eyebrows-trans-down": .8, "eyebrows/eyebrows-angle-down": .5, "chin/chin-width-incr": .6,
                        "chin/chin-prominent-incr": .5, "head/head-square": .5, "neck/neck-scale-horiz-incr": .7,
                        "neck/neck-scale-depth-incr": .5, "torso/torso-vshape-incr": .6, "torso/torso-muscle-pectoral-incr": .9,
                        "torso/torso-muscle-dorsi-incr": .9, "torso/torso-scale-horiz-incr": .45, "torso/torso-scale-depth-incr": .35,
                        "arms/l-upperarm-scale-horiz-incr": .55, "arms/r-upperarm-scale-horiz-incr": .55,
                        "arms/l-upperarm-scale-depth-incr": .55, "arms/r-upperarm-scale-depth-incr": .55,
                        "arms/l-lowerarm-scale-horiz-incr": .4, "arms/r-lowerarm-scale-horiz-incr": .4,
                        "arms/l-lowerarm-scale-depth-incr": .4, "arms/r-lowerarm-scale-depth-incr": .4, "eyes/l-eye-height2-decr": .4, "eyes/r-eye-height2-decr": .4,
                        "hands/l-hand-scale-incr": .5, "hands/r-hand-scale-incr": .5}),
)
FACES = dict(        # named expressions, as amounts of MakeHuman's face movements
    angry={"eyebrows-left-down": 1, "eyebrows-right-down": 1, "nose-compression": .5, "mouth-compression": .4,
           "mouth-depression": .25},
    shout={"eyebrows-left-down": .8, "eyebrows-right-down": .8, "mouth-open": .75, "mouth-upward-retraction": .5,
           "nose-compression": .6},
    pain={"eyebrows-left-inner-up": .7, "eyebrows-right-inner-up": .7, "eye-left-closure": .85, "eye-right-closure": .85,
          "mouth-open": .45, "mouth-retraction": .6},
    blink={"eye-left-closure": 1, "eye-right-closure": 1},
)
FINGERS = ("thumb", "index", "middle", "ring", "pinky")


def sstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def unit(v):
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class Fighter:
    def __init__(self, name):
        self.name = name
        self.spec = SPEC[name]
        self.v = H.morph(self.spec)
        rest = H.to_blender(self.v)
        self.ground = np.array([0, 0, -rest[:H.BODY, 2].min()])
        self.co = rest + self.ground
        self.sk = {k: (a + self.ground, b + self.ground, p) for k, (a, b, p) in H.skeleton(self.v).items()}
        self.names, self.w = H.weights()
        self.coll = collection("COL_" + name.upper())
        self.parts = {}                    # material name -> list of (points, faces, weights)
        self.skin_tree = cKDTree(self.co[:H.BODY])
        self.mats = {}
        self.objects = []

    # ------------------------------------------------ where am I on the body?
    def along(self, p, bone):
        """0 at the start of a bone, 1 at its end."""
        a, b, _ = self.sk[bone]
        return (p - a) @ (b - a) / np.dot(b - a, b - a)

    def weight_of(self, w, *bones):
        return sum(w[:, self.names.index(b)] for b in bones)

    def fit(self, folder, v=None):
        c = H.fit(self.v if v is None else v, folder)
        c["co"] = c["co"] + self.ground
        return c

    # ------------------------------------------------ accessories
    def nearest_w(self, p, k=6):
        d, i = self.skin_tree.query(p, k=k)
        a = 1 / (d + 1e-3)
        return np.einsum("nk,nkb->nb", a / a.sum(1, keepdims=True), self.w[:H.BODY][i])

    def part(self, mat, co, faces, w=None, rigid=False):
        co = np.asarray(co, float)
        w = self.nearest_w(co) if w is None else w
        if rigid:
            w = np.tile(w.mean(0), (len(co), 1))
        self.parts.setdefault(mat, []).append((co, faces, w))

    def surface(self, *pieces):
        """Something that rays can hit: the body plus any clothes."""
        self.trees = [BVHTree.FromPolygons([Vector(p) for p in co], faces) for co, faces in pieces]

    def reach(self, c, d, limit):
        """How far the surface is from point c in direction d (outermost hit within limit)."""
        best = 0
        for t in self.trees:
            o, gone = Vector(c), 0
            for _ in range(8):
                hit, _, _, dist = t.ray_cast(o, Vector(d), limit - gone)
                if hit is None:
                    break
                gone += dist
                best = max(best, gone)
                o, gone = hit + Vector(d) * 1e-4, gone + 1e-4
        return best

    def reach_from_outside(self, o, d, limit=.5):
        hits = [t.ray_cast(Vector(o), Vector(d), limit)[3] for t in self.trees]
        return min([h for h in hits if h is not None], default=limit / 2)

    def band(self, mat, centre, axis, width, thick, limit, gap=.001, n=48, rows=3, rigid=False, arc=None, puff=0):
        """A strap wrapped around a limb: measures the surface all the way round, then lays a strip on it."""
        axis = unit(np.asarray(axis, float))
        ref = np.array([0, -1.0, 0]) if abs(axis[1]) < .8 else np.array([1.0, 0, 0])
        e1 = unit(ref - axis * (ref @ axis))
        e2 = np.cross(axis, e1)
        closed = arc is None
        th = np.linspace(0, 2 * np.pi, n, endpoint=False) if closed else np.linspace(arc[0], arc[1], n)
        d = np.cos(th)[:, None] * e1 + np.sin(th)[:, None] * e2
        r = np.array([max(self.reach(centre + axis * width * s, x, limit) for s in (-.45, 0, .45)) for x in d])
        good = r > 1e-3
        r = np.where(good, r, np.median(r[good]))
        for _ in range(3):
            r = np.maximum(r, (np.roll(r, 1) + np.roll(r, -1)) / 2) if closed else r
        prof = [(-.5, 0), (-.5, .7), (-.42, 1)]
        prof += [(s, 1 + puff * (1 - (2 * s) ** 2)) for s in np.linspace(-.25, .25, rows)]
        prof += [(.42, 1), (.5, .7), (.5, 0)]
        k = len(prof)
        co = np.concatenate([centre + axis * width * s + d * (r + gap + thick * t)[:, None] for s, t in prof])
        faces = []
        for j in range(k - 1):
            for i in range(n if closed else n - 1):
                a, b = i, (i + 1) % n
                faces.append((j * n + a, j * n + b, (j + 1) * n + b, (j + 1) * n + a))
        self.part(mat, co, faces, rigid=rigid)
        self.last = dict(centre=centre, axis=axis, d=d, r=r + gap + thick, th=th)
        return self.last

    def on_band(self, angle, shift=0.0, out=0.0):
        """Position and directions on the band made last, at an angle (degrees, 0 = front)."""
        b = self.last
        i = int(np.argmin(np.abs((b["th"] - np.radians(angle) + np.pi) % (2 * np.pi) - np.pi)))
        return b["centre"] + b["d"][i] * (b["r"][i] + out) + b["axis"] * shift, b["d"][i], b["axis"]

    def box(self, mat, pos, out, up, size, bevel=.25, taper=0.0):
        """A soft-edged box: size = (across, up, thickness)."""
        out, up = unit(out), unit(up - out * (up @ out))
        side = np.cross(up, out)
        m = 6
        g = np.linspace(-1, 1, m)
        co, faces = [], []
        for ax in range(3):
            for s in (-1, 1):
                base = len(co)
                for a in g:
                    for b in g:
                        q = np.zeros(3)
                        q[ax], q[(ax + 1) % 3], q[(ax + 2) % 3] = s, a, b
                        core = np.clip(q, -1 + bevel, 1 - bevel)
                        q = core + bevel * unit(q - core + 1e-12)
                        q[0] *= 1 + taper * q[1]
                        co.append(pos + side * q[0] * size[0] / 2 + up * q[1] * size[1] / 2 + out * q[2] * size[2] / 2)
                for i in range(m - 1):
                    for j in range(m - 1):
                        f = [base + i * m + j, base + (i + 1) * m + j, base + (i + 1) * m + j + 1, base + i * m + j + 1]
                        faces.append(f if s > 0 else f[::-1])
        self.part(mat, co, faces, rigid=True)

    def tube(self, mat, path, radius, sides=8, rigid=False, caps=True):
        path = np.asarray(path, float)
        t = unit(np.gradient(path, axis=0))
        ref = np.where(np.abs(t[:, 2:]) > .9, [[1.0, 0, 0]], [[0, 0, 1.0]])
        a = unit(np.cross(t, ref))
        b = np.cross(t, a)
        th = np.linspace(0, 2 * np.pi, sides, endpoint=False)
        rad = np.broadcast_to(np.asarray(radius, float), len(path))
        co = (path[:, None] + rad[:, None, None] * (np.cos(th)[None, :, None] * a[:, None] + np.sin(th)[None, :, None] * b[:, None])).reshape(-1, 3)
        f = [(i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j)
             for i in range(len(path) - 1) for j in range(sides)]
        if caps:
            f += [tuple(range(sides))[::-1], tuple(range((len(path) - 1) * sides, len(path) * sides))]
        self.part(mat, co, f, rigid=rigid)

    def buckle(self, pos, out, up, w, h, mat="metal"):
        out, up = unit(out), unit(up - out * (up @ out))
        s = np.cross(up, out)
        th = np.linspace(0, 2 * np.pi, 25)
        sq = lambda c: np.sign(c) * np.abs(c) ** .35
        loop = pos + out * .004 + np.outer(sq(np.cos(th)), s) * w / 2 + np.outer(sq(np.sin(th)), up) * h / 2
        self.tube(mat, loop, .0032, 6, rigid=True, caps=False)
        self.tube(mat, [pos + out * .005 - s * w * .45, pos + out * .007 + s * w * .5], .0022, 6, rigid=True)

    # ------------------------------------------------ materials
    def rest_uv(self, n, scale):
        a = n.add("ShaderNodeAttribute", dict(attribute_name="rest"))
        return n.add("ShaderNodeVectorMath", dict(operation="SCALE"), i0=a.outputs["Vector"], i3=scale).outputs[0]

    def attr(self, n, name):
        return n.add("ShaderNodeAttribute", dict(attribute_name=name)).outputs["Fac"]

    def triplanar(self, n, img, scale, color=True):
        """Projects a repeating picture from three sides, so any shape gets even texture without unwrapping."""
        t = n.image(f"{TEX}/{img}", color, self.rest_uv(n, scale))
        t.projection, t.projection_blend = "BOX", .3
        return t.outputs[0]

    def leather(self, name, color, wear, rough=.45, scale=9, bump=.35):
        n = Nodes(name)
        w = self.triplanar(n, "leather_wear.png", scale * .35, False)
        g = self.triplanar(n, "leather_wear.png", scale, False)
        c = n.mix(rgb(color), rgb(wear), n.ramp(w, (.52, 0), (.8, 1)))
        b = n.add("ShaderNodeBump", Strength=bump, Distance=.002, Height=g)
        r = n.math("ADD", rough - .12, n.math("MULTIPLY", w, .3))
        return n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=r, Normal=b.outputs[0]))

    def metal(self, name, color="#8E8F90", rough=.32):
        n = Nodes(name)
        w = self.triplanar(n, "leather_wear.png", 14, False)
        c = n.mix(rgb(color), rgb("#2A2624"), n.ramp(w, (.55, 0), (.85, .8)))
        return n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=c, Metallic=1.0, Roughness=rough))

    def fabric(self, name, color, dark, scale=6, folds=.5):
        n = Nodes(name)
        w = self.triplanar(n, "leather_wear.png", scale * .25, False)
        c = n.mix(rgb(color), rgb(dark), n.ramp(w, (.45, 0), (.85, 1)))
        h = self.triplanar(n, "fold_height.png", scale * .22, False)
        b = n.add("ShaderNodeBump", Strength=folds, Distance=.012, Height=h)
        fine = self.triplanar(n, "cloth_height.png", scale * 2.2, False)
        b2 = n.add("ShaderNodeBump", Strength=.25, Distance=.001, Height=fine, Normal=b.outputs[0])
        return n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=.85, Normal=b2.outputs[0],
                               Sheen_Weight=.15))

    def picture(self, name, path, rough=.5, alpha=False, tint=None, spec=.5, normal=None):
        n = Nodes(name)
        i = n.image(path)
        c = n.mix(i.outputs[0], tint, 1, "MULTIPLY") if tint else i.outputs[0]
        b = n.add("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=rough, Specular_IOR_Level=spec)
        if alpha:
            n.set(b, "Alpha", i.outputs[1])
        return n.surface(b)

    # ------------------------------------------------ assembling
    def object(self, name, co, faces, uv=None, uvi=None, mat=None, w=None, attrs=None, keys=None, subdiv=0, solid=0):
        ob = mesh(f"SM_{self.name}_{name}", co, faces, uv, uvi, mat, self.coll, w=w, names=self.names)
        me = ob.data
        a = me.attributes.new("rest", "FLOAT_VECTOR", "POINT")
        a.data.foreach_set("vector", np.asarray(co, np.float32).ravel())
        for k, x in (attrs or {}).items():
            at = me.attributes.new(k, "FLOAT", "POINT")
            at.data.foreach_set("value", np.asarray(x, np.float32))
        if keys:
            ob.shape_key_add(name="Basis")
            for k, d in keys.items():
                if np.abs(d).max() > 1e-5:
                    s = ob.shape_key_add(name=k)
                    s.data.foreach_set("co", (np.asarray(co) + d).astype(np.float32).ravel())
                    s.value = 0
        ob.parent = self.rig
        m = ob.modifiers.new("Armature", "ARMATURE")
        m.object = self.rig
        m.use_deform_preserve_volume = True
        if solid:
            s = ob.modifiers.new("Thickness", "SOLIDIFY")
            s.thickness, s.offset = solid, -1
        if subdiv:
            s = ob.modifiers.new("Smooth", "SUBSURF")
            s.levels, s.render_levels = 0, subdiv
        self.objects.append(ob)
        return ob

    def armature(self, extra=None):
        """The skeleton: Unreal-mannequin bone names, plus loose bones for cloth."""
        self.sk.update(extra or {})
        arm = bpy.data.armatures.new("ARM_" + self.name)
        self.rig = bpy.data.objects.new("ARM_" + self.name, arm)
        self.coll.objects.link(self.rig)
        bpy.context.view_layer.objects.active = self.rig
        bpy.ops.object.mode_set(mode="EDIT")
        for k, (a, b, p) in self.sk.items():
            e = arm.edit_bones.new(k)
            e.head, e.tail = a, b
        for k, (a, b, p) in self.sk.items():
            if p:
                arm.edit_bones[k].parent = arm.edit_bones[p]
        bpy.ops.object.mode_set(mode="OBJECT")
        for k in extra or {}:
            self.names = self.names + [k]
        if extra:
            self.w = np.pad(self.w, ((0, 0), (0, len(extra))))

    def pad(self, w):
        return np.pad(w, ((0, 0), (0, len(self.names) - w.shape[1])))

    def flush_parts(self, subdiv=0):
        for m, ps in self.parts.items():
            co = np.concatenate([p[0] for p in ps])
            w = np.concatenate([self.pad(p[2]) for p in ps])
            faces, o = [], 0
            for c, f, _ in ps:
                faces += [[i + o for i in q] for q in f]
                o += len(c)
            self.object(m, co, faces, mat=self.mats[m], w=w, subdiv=subdiv)

    def face_keys(self, get):
        """Turns the named expressions into point movements, for whatever `get` measures on the head."""
        race = max(self.spec["race"], key=self.spec["race"].get)
        base = get(self.v)
        out = {}
        for k, mix in FACES.items():
            v = self.v.copy()
            for t, a in mix.items():
                H.add(v, f"expression/units/{race}/{t}", a)
            out[k] = get(v) - base
        return out

    def head_parts(self, brow, brow_tint, eye="brown", lash="eyelashes01"):
        eye_tex = f"{H.MH}/eyes/materials/{eye}_eye.png"
        for nm, folder, mat in (
                ("Eyes", "eyes/high-poly", self.picture(f"MAT_{self.name}_eye", eye_tex, .08, True)),
                ("Brows", f"eyebrows/{brow}", self.picture(f"MAT_{self.name}_brow", f"{H.MH}/eyebrows/{brow}/{brow}.png", .7, True, brow_tint, .1)),
                ("Lashes", f"eyelashes/{lash}", self.picture(f"MAT_{self.name}_lash", f"{H.MH}/eyelashes/{lash}/{lash}.png", .7, True, (.02, .02, .02, 1), .1)),
                ("Teeth", "teeth/teeth_base", self.picture(f"MAT_{self.name}_teeth", f"{H.MH}/teeth/materials/teeth.png", .25, True))):
            c = self.fit(folder)
            self.object(nm, c["co"], c["faces"], c["uv"], c["uvi"], mat, self.pad(c["w"]),
                        keys=self.face_keys(lambda v: self.fit(folder, v)["co"]))

    def finger_line(self, p, side):
        """How far along the fingers a point is: 0 at the knuckles, 1 one finger-bone later. -9 on the rest of the body."""
        t = np.full(len(p), -9.0)
        wsum = np.zeros(len(p))
        for f in FINGERS:
            b = [f"{f}_0{k}_{side}" for k in (1, 2, 3)]
            w = self.weight_of(self.w[:len(p)], *b)
            hit = w > np.maximum(wsum, .05)
            t[hit], wsum = self.along(p, b[0])[hit], np.maximum(w, wsum)
        return t


def islands(c):
    n = len(c["co"])
    e = np.array([(f[i], f[(i + 1) % len(f)]) for f in c["faces"] for i in range(len(f))])
    return connected_components(coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (n, n)), False)[1]


def subset(c, keep):
    """Keeps only faces whose points are all in `keep`, and tidies up the numbering."""
    idx = [i for i, f in enumerate(c["faces"]) if keep[f].all()]
    used = np.unique(np.concatenate([c["faces"][i] for i in idx]))
    new = np.full(len(c["co"]), -1)
    new[used] = np.arange(len(used))
    return dict(co=c["co"][used], w=c["w"][used], faces=[new[c["faces"][i]].tolist() for i in idx],
                uv=c["uv"], uvi=[c["uvi"][i] for i in idx], used=used)


def smooth_points(co, faces, move, steps):
    """Relaxes points towards their neighbours, only where `move` is above 0."""
    e = np.array([(f[i], f[(i + 1) % len(f)]) for f in faces for i in range(len(f))])
    e = np.concatenate([e, e[:, ::-1]])
    m = coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), (len(co), len(co))).tocsr()
    m.data[:] = 1
    deg = np.maximum(np.asarray(m.sum(1)), 1)
    for _ in range(steps):
        co = co + (m @ co / deg - co) * (np.asarray(move)[:, None] * .5)
    return co


def normals(co, faces):
    n = np.zeros_like(co)
    for f in faces:
        a = np.cross(co[f[1]] - co[f[0]], co[f[2]] - co[f[0]]) + (np.cross(co[f[2]] - co[f[0]], co[f[3]] - co[f[0]]) if len(f) > 3 else 0)
        for i in f:
            n[i] += a
    return unit(n + 1e-12)
