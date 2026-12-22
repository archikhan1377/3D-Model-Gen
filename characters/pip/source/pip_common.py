"""Shared settings and helpers for building Pip. 1 Blender unit = 1 metre.
Pip faces -Y, stands on Z = 0, and Pip's left side is +X."""
import os
from concurrent.futures import ThreadPoolExecutor
import bpy
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("PIP_OUT", os.path.dirname(HERE))       # characters/pip
BUILD = os.environ.get("PIP_BUILD", os.path.join(OUT, "build"))   # working files, not committed
os.makedirs(BUILD, exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0        # no .blend1 backup copies

NAME = "Pip"
TEX = int(os.environ.get("PIP_TEX", 2048))        # texture size in pixels
VOXEL = float(os.environ.get("PIP_VOXEL", 0.0014))  # sculpt detail size in metres


# ---------------------------------------------------------------- colours
def rgb(hex_):
    """'#RRGGBB' to linear RGB, which is what Blender calculates with."""
    c = np.array([int(hex_[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(np.float32)


PALETTE = {k: rgb(v) for k, v in dict(
    skin="#EBCBA4", blush="#DE8468", mouth="#7A3B2E",
    hat="#2B6A70", hat_light="#58A39A", spot="#F2E6C6", gill="#E8D5B0", gill_dark="#A98A62",
    tunic="#76913F", tunic_dark="#4F6B30", trim="#E3B04B",
    trousers="#5E4A3C", boot="#7D4B2C", boot_dark="#4A2C1C", glove="#94602F",
    belt="#55321F", metal="#E2B34C", scarf="#E39A34", scarf_dark="#B8641F",
    basket="#C0904F", basket_dark="#7C5227", moss="#5F7F35",
    eye="#2A1A14", iris="#6B3E22", white="#FFFFFF", brow="#6A4630",
).items()}


# ---------------------------------------------------------------- maths
def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, centre, width):
    return np.exp(-((x - centre) / width) ** 2)


def mix(a, b, t):
    t = np.asarray(t)[..., None]
    return a * (1 - t) + b * t


def smin(a, b, k):
    h = np.clip(0.5 + 0.5 * (b - a) / k, 0, 1)
    return b * (1 - h) + a * h - k * h * (1 - h)


def smax(a, b, k):
    return -smin(-a, -b, k)


def noise(p, scale, seed=0):
    """Smooth 3D value noise in -1..1."""
    q = np.asarray(p, np.float32) * scale + 100.0
    i = np.floor(q).astype(np.int64)
    f = (q - i).astype(np.float32)
    f = f * f * (3 - 2 * f)
    out = 0
    for dx in (0, 1):
        for dy in (0, 1):
            for dz in (0, 1):
                h = (i[:, 0] + dx) * 374761393 + (i[:, 1] + dy) * 668265263 + (i[:, 2] + dz) * 2147483647 + seed * 1274126177
                h = ((h ^ (h >> 13)) * 1274126177) & 0xFFFFFFFF
                v = ((h ^ (h >> 16)) & 0xFFFF) / 32767.5 - 1
                w = (f[:, 0] if dx else 1 - f[:, 0]) * (f[:, 1] if dy else 1 - f[:, 1]) * (f[:, 2] if dz else 1 - f[:, 2])
                out = out + w * v
    return out.astype(np.float32)


def curve(xs, ys, n=400):
    """Smooth lookup table through a few hand-placed points."""
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    m = np.gradient(ys, xs)
    X = np.linspace(xs[0], xs[-1], n)
    k = np.clip(np.searchsorted(xs, X, side="right") - 1, 0, len(xs) - 2)
    h = xs[k + 1] - xs[k]
    t = (X - xs[k]) / h
    Y = ((2 * t**3 - 3 * t**2 + 1) * ys[k] + (t**3 - 2 * t**2 + t) * h * m[k]
         + (-2 * t**3 + 3 * t**2) * ys[k + 1] + (t**3 - t**2) * h * m[k + 1])
    return lambda x: np.interp(x, X, Y)


def par(f, p, chunk=60000):
    """Run f over many points using every CPU core."""
    if len(p) <= chunk:
        return f(p)
    with ThreadPoolExecutor(os.cpu_count()) as pool:
        out = list(pool.map(lambda i: f(p[i:i + chunk]), range(0, len(p), chunk)))
    if isinstance(out[0], tuple):
        return tuple(np.concatenate(o) for o in zip(*out))
    return np.concatenate(out)


# ---------------------------------------------------------------- Blender helpers
def reset():
    bpy.ops.wm.read_factory_settings(use_empty=True)
    s = bpy.context.scene
    s.unit_settings.system = "METRIC"
    s.render.fps = 30


def collection(name, parent=None):
    c = bpy.data.collections.get(name)
    if not c:
        c = bpy.data.collections.new(name)
        (parent or bpy.context.scene.collection).children.link(c)
    return c


def make_mesh(name, verts, faces, coll):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts).tolist(), [], [list(map(int, f)) for f in faces])
    me.validate()
    ob = bpy.data.objects.new(name, me)
    collection(coll).objects.link(ob)
    return ob


def make_quads(name, verts, quads, coll, triangles=()):
    """Fast path for meshes with hundreds of thousands of faces."""
    me = bpy.data.meshes.new(name)
    n, k = len(quads), len(triangles)
    me.vertices.add(len(verts))
    me.vertices.foreach_set("co", np.asarray(verts, np.float32).ravel())
    me.loops.add(n * 4 + k * 3)
    me.loops.foreach_set("vertex_index", np.concatenate(
        [np.asarray(quads, np.int32).ravel(), np.asarray(triangles, np.int32).ravel()]))
    me.polygons.add(n + k)
    me.polygons.foreach_set("loop_start", np.concatenate(
        [np.arange(0, n * 4, 4, dtype=np.int32), n * 4 + np.arange(0, k * 3, 3, dtype=np.int32)]))
    me.update(calc_edges=True)
    me.validate()
    ob = bpy.data.objects.new(name, me)
    collection(coll).objects.link(ob)
    shade_smooth(ob)
    return ob


def shade_smooth(ob):
    ob.data.polygons.foreach_set("use_smooth", np.ones(len(ob.data.polygons), bool))
    ob.data.update()


def paint(ob, colour, rough, metal=None):
    """Store colour and roughness/metallic on the vertices; the bake reads them back."""
    n = len(ob.data.vertices)
    for name, rgb_ in (("Col", colour),
                       ("Surf", np.stack([np.broadcast_to(rough, n),
                                          np.broadcast_to(0.0 if metal is None else metal, n),
                                          np.zeros(n)], -1))):
        a = ob.data.color_attributes.get(name) or ob.data.color_attributes.new(name, "FLOAT_COLOR", "POINT")
        a.data.foreach_set("color", np.concatenate([rgb_, np.ones((n, 1))], 1).astype(np.float32).ravel())


def coords(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3)


def set_coords(ob, co):
    ob.data.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
    ob.data.update()


def select(*obs):
    if bpy.context.object and bpy.context.object.mode != "OBJECT":
        bpy.ops.object.mode_set(mode="OBJECT")
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.hide_set(False)
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def save(stage):
    p = os.path.join(BUILD, stage + ".blend")
    bpy.ops.wm.save_as_mainfile(filepath=p, compress=True)
    return p


def load(stage):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(BUILD, stage + ".blend"))


# ---------------------------------------------------------------- preview renders
def studio(res=(900, 1000), samples=48):
    """Simple three-point lighting, used for previews only and never exported."""
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device = "CPU"
    s.cycles.samples = samples
    s.cycles.use_denoising = True
    s.render.resolution_x, s.render.resolution_y = res
    s.view_settings.view_transform = "AgX"
    s.view_settings.look = "AgX - Medium High Contrast"
    s.view_settings.exposure = 0.35
    if bpy.data.objects.get("CAM_Preview"):
        return
    w = bpy.data.worlds.new("WLD_Studio")
    s.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (0.62, 0.70, 0.78, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = 0.55
    lights = collection("COL_Lights")
    from mathutils import Vector
    for n, loc, power, size, col in (("Key", (-1.6, -2.2, 2.4), 95, 1.2, (1, .93, .84)),
                                     ("Fill", (2.4, -1.6, 1.0), 26, 2.0, (.80, .90, 1)),
                                     ("Rim", (1.0, 2.2, 2.0), 90, 0.9, (1, .96, .88))):
        l = bpy.data.lights.new("LGT_" + n, "AREA")
        l.energy, l.size, l.color = power, size, col
        o = bpy.data.objects.new("LGT_" + n, l)
        o.location = loc
        o.rotation_euler = (Vector((0, 0, .5)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        lights.objects.link(o)
    me = bpy.data.meshes.new("Floor")
    me.from_pydata([(-30, -30, 0), (30, -30, 0), (30, 30, 0), (-30, 30, 0)], [], [(0, 1, 2, 3)])
    fl = bpy.data.objects.new("Floor", me)
    m = bpy.data.materials.new("MAT_Floor")
    m.use_nodes = True
    m.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (.50, .47, .41, 1)
    m.node_tree.nodes["Principled BSDF"].inputs["Roughness"].default_value = .9
    me.materials.append(m)
    lights.objects.link(fl)
    cam = bpy.data.objects.new("CAM_Preview", bpy.data.cameras.new("CAM_Preview"))
    cam.data.lens = 85
    collection("COL_Cameras").objects.link(cam)
    s.camera = cam


def shoot(path, angle=0, height=.62, dist=2.75, target=(0, 0, .49)):
    """angle 0 is the front view; positive angles move toward Pip's left side."""
    from mathutils import Vector
    a = np.radians(angle)
    cam = bpy.data.objects["CAM_Preview"]
    cam.location = (dist * np.sin(a), -dist * np.cos(a), height)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    bpy.context.scene.render.filepath = path
    bpy.ops.render.render(write_still=True)


def attribute_material():
    """Shows the painted vertex colours directly, for looking at the sculpt before baking."""
    m = bpy.data.materials.get("MAT_Sculpt_Preview") or bpy.data.materials.new("MAT_Sculpt_Preview")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, bsdf = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeBsdfPrincipled")
    col, surf, sep = (nt.nodes.new("ShaderNodeAttribute"), nt.nodes.new("ShaderNodeAttribute"),
                      nt.nodes.new("ShaderNodeSeparateColor"))
    col.attribute_name, surf.attribute_name = "Col", "Surf"
    nt.links.new(col.outputs["Color"], bsdf.inputs["Base Color"])
    nt.links.new(surf.outputs["Color"], sep.inputs[0])
    nt.links.new(sep.outputs[0], bsdf.inputs["Roughness"])
    nt.links.new(sep.outputs[1], bsdf.inputs["Metallic"])
    nt.links.new(bsdf.outputs[0], out.inputs[0])
    return m


def montage(paths, out, cols=None):
    """Join preview images side by side."""
    ims = []
    for p in paths:
        im = bpy.data.images.load(p)
        w, h = im.size
        ims.append(np.array(im.pixels[:], np.float32).reshape(h, w, 4))
        bpy.data.images.remove(im)
    cols = cols or len(ims)
    rows = [np.concatenate(ims[i:i + cols], 1) for i in range(0, len(ims), cols)]
    a = np.concatenate(rows[::-1], 0)
    im = bpy.data.images.new("montage", a.shape[1], a.shape[0])
    im.pixels.foreach_set(a.ravel())
    im.filepath_raw, im.file_format = out, "PNG"
    im.save()
    bpy.data.images.remove(im)
