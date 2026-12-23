"""Small Blender helpers shared by the build scripts."""
import os
import bpy
import numpy as np

bpy.context.preferences.filepaths.save_version = 0      # no .blend1 backups


def rgb(hex_, a=1.0):
    """'#RRGGBB' to the linear colour values Blender calculates with."""
    c = np.array([int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return (*np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4), a)


def clear():
    bpy.ops.wm.read_factory_settings(use_empty=True)


def collection(name):
    c = bpy.data.collections.get(name)
    if not c:
        c = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(c)
    return c


def mesh(name, co, faces, uv=None, uvi=None, mat=None, coll=None, smooth=True, w=None, names=None):
    """Makes a mesh object. uv/uvi are texture coordinates and which one each face corner uses.
    w[points, bones] with bone `names` adds skinning weights."""
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(co, float).tolist(), [], [list(map(int, f)) for f in faces])
    if uv is not None:
        lay = me.uv_layers.new(name="UVMap")
        flat = np.concatenate([np.asarray(u) for u in uvi]).astype(int)
        lay.data.foreach_set("uv", np.asarray(uv, np.float32)[flat].ravel())
    if smooth:
        me.polygons.foreach_set("use_smooth", np.ones(len(me.polygons), bool))
    me.update()
    ob = bpy.data.objects.new(name, me)
    (coll or bpy.context.scene.collection).objects.link(ob)
    for m in (mat if isinstance(mat, (list, tuple)) else [mat] if mat else []):
        me.materials.append(m)
    if w is not None:
        skin(ob, w, names)
    return ob


def skin(ob, w, names):
    keep = np.argsort(-w, 1)[:, :4]                      # at most four bones per point, like a game engine
    k = np.take_along_axis(w, keep, 1)
    k = k / np.maximum(k.sum(1, keepdims=True), 1e-9)
    for b, n in enumerate(names):
        hit, col = np.nonzero((keep == b) & (k > 0.002))
        if len(hit):
            g = ob.vertex_groups.new(name=n)
            for i, x in zip(hit.tolist(), k[hit, col].tolist()):
                g.add([i], x, "REPLACE")


class Nodes:
    """Shorthand for wiring up a material: n = Nodes('MAT_X'); n.add('ShaderNodeTexNoise', Scale=5)"""

    def __init__(self, name):
        self.mat = bpy.data.materials.new(name)
        self.mat.use_nodes = True
        self.t = self.mat.node_tree
        self.t.nodes.clear()
        self.out = self.t.nodes.new("ShaderNodeOutputMaterial")

    def add(self, kind, props=None, **inputs):
        n = self.t.nodes.new(kind)
        for k, v in (props or {}).items():
            setattr(n, k, v)
        for k, v in inputs.items():
            self.set(n, k.replace("_", " "), v)
        return n

    def set(self, node, key, v):
        s = node.inputs[int(key[1:]) if key[0] == "i" and key[1:].isdigit() else key]
        if isinstance(v, bpy.types.NodeSocket):
            self.t.links.new(v, s)
        elif isinstance(v, bpy.types.Node):
            self.t.links.new(v.outputs[0], s)
        else:
            s.default_value = v

    def image(self, path, color=True, uv=None, interp="Linear"):
        im = bpy.data.images.load(path, check_existing=True)
        if not color:
            im.colorspace_settings.name = "Non-Color"
        n = self.add("ShaderNodeTexImage", dict(image=im, interpolation=interp))
        if uv is not None:
            self.set(n, "Vector", uv)
        return n

    def math(self, op, a, b=0.5, c=None, clamp=False):
        n = self.add("ShaderNodeMath", dict(operation=op, use_clamp=clamp), i0=a, i1=b)
        if c is not None:
            self.set(n, "i2", c)
        return n.outputs[0]

    def mix(self, a, b, f=0.5, mode="MIX"):
        n = self.add("ShaderNodeMix", dict(data_type="RGBA", blend_type=mode, clamp_factor=True))
        self.set(n, "i0", f)
        self.set(n, "i6", a)
        self.set(n, "i7", b)
        return n.outputs[2]

    def ramp(self, f, *stops):
        n = self.add("ShaderNodeValToRGB", Fac=f)
        e = n.color_ramp.elements
        while len(e) < len(stops):
            e.new(0.5)
        for x, (p, c) in zip(e, stops):
            x.position = p
            x.color = c if hasattr(c, "__len__") else (c, c, c, 1)
        return n.outputs[0]

    def surface(self, s):
        self.set(self.out, "Surface", s)
        return self.mat


def principled(name, color, rough=0.5, metal=0.0, **kw):
    n = Nodes(name)
    b = n.add("ShaderNodeBsdfPrincipled", Base_Color=color, Roughness=rough, Metallic=metal, **kw)
    return n.surface(b)


def look_at(ob, target):
    from mathutils import Vector
    d = Vector(target) - ob.location
    ob.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()


def camera(name, loc, target, lens=50):
    c = bpy.data.objects.new(name, bpy.data.cameras.new(name))
    bpy.context.scene.collection.objects.link(c)
    c.location = loc
    c.data.lens = lens
    look_at(c, target)
    return c


def area(name, loc, target, size, power, color=(1, 1, 1), coll=None, size_y=None):
    l = bpy.data.lights.new(name, "AREA")
    l.energy, l.size, l.color = power, size, color[:3]
    if size_y:
        l.shape, l.size_y = "RECTANGLE", size_y
    o = bpy.data.objects.new(name, l)
    (coll or bpy.context.scene.collection).objects.link(o)
    o.location = loc
    look_at(o, target)
    return o


def cycles(w, h, spp):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = spp
    s.cycles.use_adaptive_sampling = True
    s.cycles.adaptive_threshold = 0.05
    s.cycles.use_denoising = True
    s.cycles.max_bounces = 4
    s.cycles.transparent_max_bounces = 12
    s.cycles.caustics_reflective = s.cycles.caustics_refractive = False
    s.cycles.sample_clamp_indirect = 4
    s.render.resolution_x, s.render.resolution_y = w, h
    s.render.resolution_percentage = 100
    s.render.use_persistent_data = True
    s.view_settings.view_transform = "AgX"
    return s


def studio(gray=0.18):
    """Neutral lighting for checking models."""
    s = bpy.context.scene
    s.world = bpy.data.worlds.new("Studio")
    s.world.use_nodes = True
    s.world.node_tree.nodes["Background"].inputs[0].default_value = (gray, gray, gray, 1)
    area("Key", (-2, -3, 3), (0, 0, 1.2), 1.5, 220)
    area("Fill", (3, -2.5, 1.5), (0, 0, 1), 2, 60)
    area("Rim", (1.5, 3, 2.5), (0, 0, 1.3), 1.2, 200)


def shot(cam, path):
    s = bpy.context.scene
    s.camera = cam
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
