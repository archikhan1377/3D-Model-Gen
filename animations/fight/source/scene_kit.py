"""Blender helpers: materials, meshes from sculpted parts, armature and skinning."""
import glob
import bpy
from mathutils import Matrix, Vector
from kit import *


def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    bpy.context.preferences.filepaths.save_version = 0


def collection(name):
    c = bpy.data.collections.get(name)
    if not c:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def tidy(x, steps):
    """Round to 1/steps. Nobody can see it, and the saved file becomes much smaller."""
    return (np.round(np.asarray(x, np.float64) * steps) / steps).astype(np.float32)


def add_mesh(name, v, f, coll, smooth_shade=True):
    """Fast mesh creation from numpy arrays. Quads whose last two corners match become triangles."""
    me = bpy.data.meshes.new(name)
    f = np.asarray(f, np.int32)
    if f.shape[1] == 4:
        tri = f[:, 2] == f[:, 3]
        loops = np.concatenate([f[~tri].ravel(), f[tri][:, :3].ravel()])
        n4, n3 = int((~tri).sum()), int(tri.sum())
    else:
        loops, n4, n3 = f.ravel(), 0, len(f)
    me.vertices.add(len(v))
    me.vertices.foreach_set("co", tidy(v, 1024 if name.startswith("FX_") else 8192).ravel())
    me.loops.add(len(loops))
    me.loops.foreach_set("vertex_index", loops)
    me.polygons.add(n4 + n3)
    me.polygons.foreach_set("loop_start", np.concatenate([np.arange(n4) * 4, n4 * 4 + np.arange(n3) * 3]).astype(np.int32))
    if smooth_shade:
        me.polygons.foreach_set("use_smooth", np.ones(n4 + n3, bool))
    me.update(calc_edges=True)
    ob = bpy.data.objects.new(name, me)
    collection(coll).objects.link(ob)
    return ob


def attr(ob, name, data, kind):
    a = ob.data.attributes.new(name, kind, "POINT")
    if name == "Col":                                              # finer steps in the dark, where the eye notices them
        data = np.round(np.sqrt(np.clip(data, 0, None)) * 255) ** 2 / 65025
    if name == "Fx":                                               # faint glows too: coarse steps turned their edges green
        data = np.round(np.sqrt(np.clip(data, 0, None)) * 64) ** 2 / 4096
    a.data.foreach_set({"FLOAT": "value", "FLOAT_VECTOR": "vector", "FLOAT2": "vector", "FLOAT_COLOR": "color"}[kind],
                       tidy(data, 8192 if kind == "FLOAT_VECTOR" else 4096 if name == "Fx" else 65536 if name == "Col" else 64).ravel())


class Nodes:
    """Tiny helper to write shader graphs as formulas."""
    def __init__(self, name):
        self.m = bpy.data.materials.new(name)
        if not self.m.node_tree:
            self.m.use_nodes = True
        self.t = self.m.node_tree
        self.t.nodes.clear()

    def node(self, kind, inputs=None, out=0, **props):
        n = self.t.nodes.new("ShaderNode" + kind)
        for k, v in props.items():
            setattr(n, k, v)
        for k, v in (inputs or {}).items():
            s = n.inputs[k]
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            else:
                s.default_value = v
        return n.outputs[out] if len(n.outputs) else n

    def attr(self, name, out="Color"):
        return self.node("Attribute", out=out, attribute_name=name)

    def math(self, op, a, b=0.0, c=0.0):
        n = self.t.nodes.new("ShaderNodeMath")
        n.operation = op
        for s, v in zip(n.inputs, (a, b, c)):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            else:
                s.default_value = v
        return n.outputs[0]

    def mix(self, a, b, t, blend="MIX"):
        n = self.t.nodes.new("ShaderNodeMix")
        n.data_type, n.blend_type = "RGBA", blend
        for s, v in ((n.inputs[0], t), (n.inputs[6], a), (n.inputs[7], b)):
            if isinstance(v, bpy.types.NodeSocket):
                self.t.links.new(v, s)
            else:
                s.default_value = v if np.ndim(v) == 0 else (*map(float, v[:3]), 1)
        return n.outputs[2]

    def finish(self, shader):
        self.node("OutputMaterial", {"Surface": shader})
        return self.m


GLOW = dict(hero=(.10, 1.0, .78), rival=(1.0, .28, .04))


def fighter_material(kind, mat):
    """One shader for everything a fighter wears: colours come from the sculpt, fine detail from noise."""
    name = f"MAT_{kind}_{mat}"
    if name in bpy.data.materials:
        return bpy.data.materials[name]
    N = Nodes(name)
    rest = N.attr("rest", "Vector")
    surf = N.node("SeparateColor", {"Color": N.attr("Surf")}).node
    rough, metal, bmp = surf.outputs
    col = N.attr("Col")
    fine = N.node("TexNoise", {"Vector": rest, "Scale": 260. if mat != "plaid" else 420., "Detail": 1.})
    if mat == "plaid":
        uv = N.node("SeparateXYZ", {"Vector": N.attr("uvp", "Vector")}).node
        u, v = uv.outputs[0], uv.outputs[1]
        teal, cream, dark = rgb("#1D6562"), rgb("#C6B696"), rgb("#0E383B")

        def bands(x, period, width, shift=0.):
            f = N.math("FRACT", N.math("ADD", N.math("DIVIDE", x, period), shift))
            d = N.math("ABSOLUTE", N.math("SUBTRACT", f, .5))
            return N.math("LESS_THAN", d, width / period / 2)
        P = .092
        cu, cv = bands(u, P, .034), bands(v, P * 1.08, .035)
        base = N.mix(teal, cream, N.math("ADD", N.math("MULTIPLY", N.math("ADD", cu, cv), .40), N.math("MULTIPLY", N.math("MULTIPLY", cu, cv), .15)))
        dk = N.math("MULTIPLY", N.math("ADD", bands(u, P, .030, .5), bands(v, P * 1.08, .032, .5)), .42)
        base = N.mix(base, dark, dk)
        line = None
        for x, per in ((u, P), (v, P * 1.08)):
            for s in (.215, .25, .285, .75):
                b = bands(x, per, .0023, s)
                line = b if line is None else N.math("MAXIMUM", line, b)
        base = N.mix(base, rgb("#E4D9BC"), N.math("MULTIPLY", line, .55))
        col = N.mix(base, col, 1., "MULTIPLY")
        col = N.mix(col, N.mix((.35, .33, .30), (1.15, 1.15, 1.15), fine), .55, "MULTIPLY")
    else:
        col = N.mix(col, N.mix((.55, .55, .55), (1.3, 1.3, 1.3), fine), .5, "MULTIPLY")
    normal = N.node("Bump", {"Height": fine, "Strength": bmp, "Distance": .004})
    g = N.attr("Glow", "Fac")
    if mat == "magma":
        warp = N.node("TexNoise", {"Vector": rest, "Scale": 9., "Detail": 1.}, out=1)
        pos = N.mix(rest, warp, .10)
        cell = N.node("TexVoronoi", {"Vector": pos, "Scale": 13.}, feature="DISTANCE_TO_EDGE", out=0)
        crack = N.math("POWER", N.math("SUBTRACT", 1., N.math("MINIMUM", N.math("MULTIPLY", cell, 11.), 1.)), 2.)
        g = N.math("MULTIPLY", g, crack)
        col = N.mix(col, (.02, .008, .006), N.math("MULTIPLY", crack, .8))
        normal.node.inputs["Height"].default_value = 0
        N.t.links.new(N.math("ADD", N.math("MULTIPLY", N.math("MINIMUM", cell, .12), 9.), N.math("MULTIPLY", fine, .4)), normal.node.inputs["Height"])
    power = N.node("Value")
    power.node.name = power.node.label = "GLOW POWER"
    power.default_value = {"hero": 0.0, "rival": 4.0}[kind]
    sub = {"Subsurface Weight": .12, "Subsurface Radius": (.02, .008, .004), "Subsurface Scale": .25} if mat == "skin" else {}
    b = N.node("BsdfPrincipled", {"Base Color": col, "Roughness": rough, "Metallic": metal, "Normal": normal,
                                  "Emission Color": (*GLOW[kind], 1), "Emission Strength": N.math("MULTIPLY", g, power), **sub})
    return N.finish(b)


def uncovered(P, over, name, reach=.09, margin=.035):
    """Faces of P that are not hidden deep under another garment. What isn't there can't poke through."""
    from mathutils.bvhtree import BVHTree
    from scipy.spatial import cKDTree
    v, f = P["v"].astype(float), P["f"]
    tree = BVHTree.FromPolygons(over["v"].tolist(), over["f"].tolist())
    n = np.zeros_like(v)
    fn = np.cross(v[f[:, 1]] - v[f[:, 0]], v[f[:, 2]] - v[f[:, 0]])
    for i in range(f.shape[1]):
        np.add.at(n, f[:, i], fn)
    n *= np.sign(((v - v.mean(0)) * n).sum())                       # make them point outward
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-12)
    side = v * (1, 1, 0) / np.maximum(np.linalg.norm(v[:, :2], axis=1, keepdims=True), 1e-6)
    low = v[:, 2] < over["v"][:, 2].max()
    hid = np.zeros(len(v), bool)
    hid[low] = [any(tree.ray_cast(Vector(p), Vector(d), reach)[0] is not None for d in ds) for p, *ds in zip(v[low], n[low], side[low])]
    if hid.all() or not hid.any():
        return f
    deep = hid & (cKDTree(v[~hid]).query(v)[0] > margin)
    if name == "tank":                                             # only the front shows between the open shirt halves
        deep |= (v[:, 1] > 0) | (np.abs(v[:, 0]) > .15)
    if name == "body":                                             # nothing of the neck shows once the hood is on
        deep |= hid & (v[:, 2] > 1.62) | (v[:, 2] > 1.70) & (np.hypot(v[:, 0], v[:, 1]) < .13)
    return f[~deep[f].all(1)]


def load_parts(kind, only=None):
    obs = []
    for path in sorted(glob.glob(f"{BUILD}/{kind}_*.npz")):
        name = os.path.basename(path)[len(kind) + 1:-4]
        if only and name not in only:
            continue
        P = dict(np.load(path, allow_pickle=False))
        over = {("hero", "tank"): "shirt", ("hero", "head"): "shirt", ("rival", "body"): "hood"}.get((kind, name))
        if over:
            P["f"] = uncovered(P, np.load(f"{BUILD}/{kind}_{over}.npz"), name)
        ob = add_mesh(f"SM_{kind}_{name}", P["v"], P["f"], f"COL_{kind}")
        attr(ob, "rest", P["v"], "FLOAT_VECTOR")
        one = np.ones((len(P["v"]), 1), np.float32)
        attr(ob, "Col", np.concatenate([P["col"], one], 1), "FLOAT_COLOR")
        attr(ob, "Surf", np.concatenate([np.stack([P["rough"], P["metal"], P["bump"]], 1), one], 1), "FLOAT_COLOR")
        attr(ob, "Glow", P["glow"], "FLOAT")
        if str(P["mat"]) == "plaid":
            attr(ob, "uvp", np.concatenate([P["uv"], one * 0], 1), "FLOAT_VECTOR")
        ob.data.materials.append(fighter_material(kind, str(P["mat"])))
        obs.append((ob, P))
    return obs


def aim(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def light(name, loc, target, power, size, color, coll="COL_Lights"):
    l = bpy.data.lights.new(name, "AREA")
    l.energy, l.size, l.color = power, size, color
    o = bpy.data.objects.new(name, l)
    o.location = loc
    aim(o, target)
    collection(coll).objects.link(o)
    return o


def settings(w, h, spp=12):
    """Cycles tuned for speed: few bounces, few samples, and a denoiser to clean up."""
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    c = s.cycles
    c.device, c.samples, c.use_denoising = "CPU", spp, True
    c.denoising_prefilter, c.denoising_quality = "FAST", "FAST"
    c.max_bounces, c.diffuse_bounces, c.glossy_bounces, c.transparent_max_bounces = 4, 2, 2, 64
    c.sample_clamp_direct, c.sample_clamp_indirect = 5., 3.           # keeps the edges of bright neon smooth
    c.caustics_reflective = c.caustics_refractive = False
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = .3
    s.render.resolution_x, s.render.resolution_y, s.render.resolution_percentage = w, h, 100
    s.render.image_settings.file_format = "PNG"
    s.render.use_persistent_data = True


def quick_render(path, w, h, spp=12):
    settings(w, h, spp)
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)
