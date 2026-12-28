"""Shared settings and helpers. Units are metres. The head faces -Y, its left side is +X, and
Z = 0 is the bottom of the chin while building (stage 6 moves the origin to the base of the bust)."""
import os
import bpy
import numpy as np
from mathutils import Vector

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.environ.get("SHADES_OUT", os.path.dirname(HERE))
BUILD = os.environ.get("SHADES_BUILD", os.path.join(OUT, "build"))     # working files, not committed
DATA = os.environ.get("SHADES_DATA", os.path.join(BUILD, "mpfb", "data"))
os.makedirs(BUILD, exist_ok=True)
bpy.context.preferences.filepaths.save_version = 0

# ------------------------------------------------------------ measuring the two pictures
MM = 0.36e-3            # one pixel of the front picture, in metres
SIDE = 0.781            # the side picture is drawn bigger: this many front pixels per side pixel
FX, FZ = 613.5, 813     # front picture: middle of the face, bottom of the chin
SY, SZ = 700, 1068      # side picture: where Y = 0 is, bottom of the chin


def front(px, py):
    """Pixel in the front picture -> (X, Z)."""
    return np.array([(np.asarray(px) - FX) * MM, (FZ - np.asarray(py)) * MM])


def side(px, py):
    """Pixel in the side picture -> (Y, Z)."""
    return np.array([(np.asarray(px) - SY) * MM * SIDE, (SZ - np.asarray(py)) * MM * SIDE])


# ------------------------------------------------------------ maths
def srgb(h):
    c = np.array([int(h[i:i + 2], 16) / 255 for i in (1, 3, 5)])
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def smooth(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def bump(x, c, w):
    return np.exp(-((np.asarray(x) - c) / w) ** 2)


def spline(pts, n):
    """Smooth line through points (centripetal Catmull-Rom), n evenly spaced samples."""
    p = np.asarray(pts, float)
    if len(p) == 2:
        return p[0] + np.linspace(0, 1, n)[:, None] * (p[1] - p[0])
    p = np.vstack([2 * p[0] - p[1], p, 2 * p[-1] - p[-2]])
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1:i + 3]
        t0 = 0
        t1 = t0 + max(np.linalg.norm(b - a), 1e-9) ** .5
        t2 = t1 + max(np.linalg.norm(c - b), 1e-9) ** .5
        t3 = t2 + max(np.linalg.norm(d - c), 1e-9) ** .5
        t = np.linspace(t1, t2, 24, endpoint=False)[:, None]
        A1 = (t1 - t) / (t1 - t0) * a + (t - t0) / (t1 - t0) * b
        A2 = (t2 - t) / (t2 - t1) * b + (t - t1) / (t2 - t1) * c
        A3 = (t3 - t) / (t3 - t2) * c + (t - t2) / (t3 - t2) * d
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    q = np.vstack(out + [p[-2][None]])
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, q[:, k]) for k in range(q.shape[1])], -1)


# ------------------------------------------------------------ Blender helpers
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


def mesh(name, verts, faces, coll="COL_Head", smooth_=True, uvs=None):
    me = bpy.data.meshes.new(name)
    me.from_pydata(np.asarray(verts, float).tolist(), [], [list(map(int, f)) for f in faces])
    if uvs is not None:
        me.uv_layers.new(name="UVMap").data.foreach_set("uv", np.asarray(uvs, np.float32).ravel())
    me.polygons.foreach_set("use_smooth", np.full(len(me.polygons), smooth_))
    me.update()
    ob = bpy.data.objects.new(name, me)
    collection(coll).objects.link(ob)
    return ob


def coords(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("co", a)
    return a.reshape(-1, 3).astype(float)


def set_coords(ob, co):
    ob.data.vertices.foreach_set("co", np.asarray(co, np.float32).ravel())
    ob.data.update()


def normals(ob):
    a = np.empty(len(ob.data.vertices) * 3, np.float32)
    ob.data.vertices.foreach_get("normal", a)
    return a.reshape(-1, 3).astype(float)


def select(*obs):
    bpy.ops.object.select_all(action="DESELECT")
    for o in obs:
        o.select_set(True)
    bpy.context.view_layer.objects.active = obs[0]


def tris(ob):
    return sum(len(p.vertices) - 2 for p in ob.data.polygons)


def material(name, colour=(.8, .8, .8), rough=.5, metal=0., **extra):
    m = bpy.data.materials.get(name) or bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    c = srgb(colour) if isinstance(colour, str) else colour
    b.inputs["Base Color"].default_value = (*c, 1)
    b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal
    for k, v in extra.items():
        b.inputs[k.replace("_", " ")].default_value = v
    m.diffuse_color = (*c, 1)
    return m


def save(stage):
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(BUILD, stage + ".blend"), compress=True)


def load(stage):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(BUILD, stage + ".blend"))


# ------------------------------------------------------------ cameras that match the pictures
FRONT_SIZE, SIDE_SIZE = (1189, 1530), (1554, 2000)


def camera(name, view, ortho=True):
    """A camera whose picture lines up pixel for pixel with a reference picture."""
    cam = bpy.data.objects.get(name)
    if not cam:
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        collection("COL_Cameras").objects.link(cam)
    cam.data.type = "ORTHO"
    cam.data.clip_start, cam.data.clip_end = .01, 20
    if view == "front":
        w, h = FRONT_SIZE
        x, z = front(w / 2, h / 2)
        cam.location, cam.rotation_euler = (x, -2, z), (np.pi / 2, 0, 0)
        cam.data.ortho_scale = h * MM
    else:
        w, h = SIDE_SIZE
        y, z = side(w / 2, h / 2)
        cam.location, cam.rotation_euler = (2, y, z), (np.pi / 2, 0, np.pi / 2)
        cam.data.ortho_scale = h * MM * SIDE
    return cam


def aim(name, angle, height, dist, target, lens=85):
    """Perspective camera: angle 0 is the front, positive goes toward the head's left side."""
    cam = bpy.data.objects.get(name)
    if not cam:
        cam = bpy.data.objects.new(name, bpy.data.cameras.new(name))
        collection("COL_Cameras").objects.link(cam)
    a = np.radians(angle)
    cam.data.type, cam.data.lens = "PERSP", lens
    cam.data.clip_start, cam.data.clip_end = .01, 20
    cam.location = (target[0] + dist * np.sin(a), target[1] - dist * np.cos(a), height)
    cam.rotation_euler = (Vector(target) - cam.location).to_track_quat("-Z", "Y").to_euler()
    return cam


def shoot(path, cam, size, samples=24):
    s = bpy.context.scene
    s.render.engine = "CYCLES"
    s.cycles.device, s.cycles.samples, s.cycles.use_denoising = "CPU", samples, True
    s.render.resolution_x, s.render.resolution_y = size
    s.render.resolution_percentage = 100
    s.camera = cam
    s.render.filepath = path
    bpy.ops.render.render(write_still=True)
    return path


def clay_light():
    """Plain light for looking at shapes."""
    s = bpy.context.scene
    w = bpy.data.worlds.get("WLD_Clay") or bpy.data.worlds.new("WLD_Clay")
    s.world = w
    w.use_nodes = True
    w.node_tree.nodes["Background"].inputs[0].default_value = (.55, .6, .68, 1)
    w.node_tree.nodes["Background"].inputs[1].default_value = .5
    for n, loc, e, size, c in (("Key", (-.7, -1., .9), 14, .4, (1, .9, .78)), ("Fill", (1, -.8, .3), 4, .8, (.8, .88, 1)),
                               ("Rim", (.6, 1., .8), 14, .4, (1, 1, 1))):
        if bpy.data.objects.get("LGT_Clay" + n):
            continue
        l = bpy.data.lights.new("LGT_Clay" + n, "AREA")
        l.energy, l.size, l.color = e, size, c
        o = bpy.data.objects.new("LGT_Clay" + n, l)
        o.location = loc
        o.rotation_euler = (Vector((0, 0, .1)) - Vector(loc)).to_track_quat("-Z", "Y").to_euler()
        collection("COL_ClayLights").objects.link(o)


def sheet(paths, out, cols=None):
    from PIL import Image
    ims = [Image.open(p).convert("RGB") if isinstance(p, str) else p for p in paths]
    cols = cols or len(ims)
    h = max(i.height for i in ims)
    ims = [i.resize((round(i.width * h / i.height), h)) for i in ims]
    rows = [ims[i:i + cols] for i in range(0, len(ims), cols)]
    W = max(sum(i.width for i in r) for r in rows)
    im = Image.new("RGB", (W, h * len(rows)))
    for k, r in enumerate(rows):
        x = 0
        for i in r:
            im.paste(i, (x, k * h))
            x += i.width
    im.save(out)
