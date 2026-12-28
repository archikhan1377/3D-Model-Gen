"""Stage 7, rig: everything needed to make him move.

Face:  16 sliders on RIG_Shades (Object Properties > Custom Properties). Each one is a "shape key":
       a list of how far every point of the skin travels.
Head:  bones. neck and head turn him, glasses slides the sunglasses, and both eyes watch the bone called look."""
import numpy as np
from scipy.spatial import cKDTree
from common import *
from base_mesh import base
from face_shapes import units
from stage1_fit import EYE, EYE_R, vertex_normals
from stage2_sculpt import Clay
from stage5_wear import merge, outward, rounded, tube
from stage6_finish import LIFT

L, R = 1, -1
# slider: (what it does, {muscle movement: amount}, one side only?)
SLIDERS = {
    "blink_L": ("Close his left eye", {"eye-left-closure": .64}, None),
    "blink_R": ("Close his right eye", {"eye-right-closure": .64}, None),
    "wide": ("Open both eyes wide", {"eye-left-opened-up": 1.1, "eye-right-opened-up": 1.1}, None),
    "squint": ("Narrow both eyes", {"eye-left-slit": .6, "eye-right-slit": .6}, None),
    "brow_up_L": ("Raise his left eyebrow", {"eyebrows-left-up": 1.4, "eyebrows-left-extern-up": .7}, None),
    "brow_up_R": ("Raise his right eyebrow", {"eyebrows-right-up": 1.4, "eyebrows-right-extern-up": .7}, None),
    "brow_down": ("Angry eyebrows", {"eyebrows-left-down": 1, "eyebrows-right-down": 1}, None),
    "brow_worry": ("Worried eyebrows", {"eyebrows-left-inner-up": 1.3, "eyebrows-right-inner-up": 1.3}, None),
    "smile_L": ("Smile with the left half", {"mouth-corner-puller": .62, "eye-left-slit": .2}, L),
    "smile_R": ("Smile with the right half", {"mouth-corner-puller": .62, "eye-right-slit": .2}, R),
    "frown": ("Pull the mouth corners down", {"mouth-depression": 1.25}, None),
    "jaw": ("Open the mouth", {"mouth-open": .72}, None),
    "oo": ("Round lips, as in 'shoe'", {"mouth-pursing": .75}, None),
    "ee": ("Wide lips, as in 'cheese'", {"mouth-retraction": .7, "mouth-parling": 1.5}, None),
    "lip_up": ("Show the upper teeth", {"mouth-elevation": .8}, None),
    "sneer": ("Wrinkle the nose", {"nose-left-elevation": 1.1, "nose-right-elevation": 1.1, "mouth-elevation": .25}, None),
}
HINGE = np.array([0, .014, .072])                    # where the jaw turns, just in front of the ears


# ------------------------------------------------------------ shape keys
def skin_moves(skin):
    """{slider: travel of every point of the finished skin}"""
    cache = os.path.join(BUILD, "7_units.npz")
    if not os.path.exists(cache):
        np.savez_compressed(cache, **units())
    U = np.load(cache)
    bpy.ops.wm.append(directory=os.path.join(BUILD, "2_sculpt.blend", "Object") + "/", filename="SM_Head_Skin")
    full = next(o for o in bpy.context.selected_objects if o.type == "MESH")
    dense = coords(full)
    bpy.data.objects.remove(full)
    co = coords(skin)
    clay = Clay(skin)
    gap, i = cKDTree(dense).query(co)                                  # the finished skin is the sculpt minus hidden parts
    assert gap.max() < 1e-6, "skin and sculpt no longer match: rebuild from stage 2"
    out = {}
    for name, (_, mix, half) in SLIDERS.items():
        d = sum(U[u][i].astype(float) * a for u, a in mix.items())
        if half:
            d *= smooth(-.014, .014, co[:, 0] * half)[:, None]
        if any(u.startswith("mouth") for u in mix):
            d = clay.smooth(d, 16)                                      # rounds off corners in the lips' path
        out[name] = d
    for name, s in (("blink_L", L), ("blink_R", R)):                   # lids slide over the eyeball, never through it
        c = EYE * [s, 1, 1]
        near = np.linalg.norm(co - c, axis=1) < EYE_R * 1.5
        q = co + out[name] - c
        r = np.linalg.norm(q, axis=1)
        moved = near & (np.linalg.norm(out[name], axis=1) > 2e-4) & (co[:, 1] < c[1])
        front_ = np.clip(-q[:, 1] / np.maximum(r, 1e-9), 0, 1)
        need = EYE_R * (.965 + .075 * smooth(.80, .96, front_)) + .0005
        push = np.where(moved & (r < need), need / np.maximum(r, 1e-9), 1)
        out[name] += q * (push - 1)[:, None]
    return co, out


def follow(rest, moves, pts, normals=None, own=None):
    """Move other points along with the skin near them. Normals keep upper and lower lip apart."""
    d, i = cKDTree(rest).query(pts, k=12)
    w = 1 / (d + 3e-4) ** 2
    if normals is not None:
        w *= np.clip((normals[i] * own[:, None]).sum(-1), 0, 1) ** 2 + 1e-6
    w /= w.sum(1, keepdims=True)
    return {n: (m[i] * w[..., None]).sum(1) for n, m in moves.items()}


def add_keys(ob, moves, rig, tiny=2e-5):
    """Store the travels as shape keys and tie each one to its slider."""
    co = coords(ob)
    ob.shape_key_add(name="Basis")
    for name, d in moves.items():
        if np.abs(d).max() < tiny:
            continue
        far = np.linalg.norm(d, axis=1, keepdims=True)
        d = d * smooth(3e-5, 1.5e-4, far)                               # drop movements thinner than a hair: keeps the files small
        k = ob.shape_key_add(name=name)
        k.data.foreach_set("co", (co + d).astype(np.float32).ravel())
        k.slider_min, k.slider_max = 0, 1
        f = k.driver_add("value").driver
        f.type = "SUM"
        v = f.variables.new(); v.name, v.type = "s", "SINGLE_PROP"
        v.targets[0].id = rig
        v.targets[0].data_path = f'["{name}"]'


# ------------------------------------------------------------ inside the mouth
WIDTHS = [8.4, 6.6, 7.4, 6.8, 6.6, 9.2, 9.0]                       # front tooth to back tooth, mm


def dental_arch(front_y, wide, deep):
    """Horseshoe line the teeth stand on, measured by distance from the middle."""
    a = np.linspace(0, np.pi / 2, 400)
    p = np.stack([wide * np.sin(a) ** .92, front_y + deep * (1 - np.cos(a))], -1)
    p = np.vstack([p, p[-1] + [.001, .03]])                         # the jaw runs on straight behind the curve
    s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1))]
    return lambda q: np.stack([np.interp(q, s, p[:, k]) for k in (0, 1)], -1)


def tooth(at, turn, w, h, d, up):
    """A soft little block: rounder toward the biting edge."""
    n, m = 14, 9
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    b = np.linspace(-np.pi / 2, np.pi / 2, m)[1:-1]
    p = lambda x, e: np.sign(x) * np.abs(x) ** e
    V = [np.stack([p(np.cos(a), .45) * p(np.cos(t), .35) * w / 2, p(np.sin(a), .6) * p(np.cos(t), .35) * d / 2, np.full(n, p(np.sin(t), .7) * h / 2)], -1) for t in b]
    V = np.vstack(V + [[[0, 0, -h / 2]], [[0, 0, h / 2]]])
    V[:, 0] *= 1 - .10 * smooth(-h / 2, h / 2, V[:, 2] * up)         # narrower at the gum
    c, s = np.cos(turn), np.sin(turn)
    V = np.stack([V[:, 0] * c - V[:, 1] * s, V[:, 0] * s + V[:, 1] * c, V[:, 2]], -1) + at
    k = len(b)
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(k - 1) for j in range(n)]
    F += [[k * n, (j + 1) % n, j] for j in range(n)] + [[k * n + 1, (k - 1) * n + j, (k - 1) * n + (j + 1) % n] for j in range(n)]
    return V, F


def teeth(name, front_y, wide, deep, edge, height, up):
    """up = 1 for the upper row (gum above), -1 for the lower row."""
    arch = dental_arch(front_y, wide, deep)
    parts, s = [], .15e-3
    smile = lambda x: 3.2 * x ** 2
    for i, w in enumerate(WIDTHS):
        w = w * 1e-3 * (1 if up > 0 else [.68, .92, .92, 1, 1, 1.05, 1][i])
        p, q = arch(s + w / 2), arch(s + w / 2 + 1e-4) - arch(s + w / 2 - 1e-4)
        h = height * [1, .92, 1.03, .9, .86, .8, .76][i]
        z = edge + smile(p[0]) + up * h / 2 + up * [0, .5e-3, 0, .3e-3, .4e-3, .5e-3, .5e-3][i]
        for sx in (1, -1):
            parts.append(tooth(np.array([p[0] * sx, p[1], z]), np.arctan2(q[1], q[0] * sx) if sx > 0 else np.arctan2(-q[1], q[0]), w * 1.0, h, .0052 if i < 3 else .0085, up))
        s += w
    white = outward(mesh("SM_Mouth_" + name, *merge(parts)))
    t = np.linspace(-s, s, 61)
    line = np.array([[np.sign(q) * arch(abs(q))[0], arch(abs(q))[1] + .0012, edge + smile(arch(abs(q))[0]) + up * (height * .93 + .0026)] for q in t])
    gum = outward(mesh("SM_Mouth_Gum" + name, *tube(line, rounded(.0082, .0080, .0036, 5), (0, 0, 1))))
    white.data.materials.append(material("MAT_Teeth", "#EFE6D6", .22))
    gum.data.materials.append(material("MAT_Gum", "#A8483F", .3))
    return [white, gum]


def tongue():
    n, m = 28, 20
    a, b = np.linspace(0, 2 * np.pi, n, endpoint=False), np.linspace(0, np.pi, m)[1:-1]
    V = []
    for t in b:                                                      # rings from tip to root
        y = -np.cos(t)
        w = np.sin(t) ** .55
        V.append(np.stack([np.cos(a) * w * .0195, np.full(n, y * .0270), np.sin(a) * w * .0062], -1))
    V = np.vstack(V + [[[0, -.0270, 0]], [[0, .0270, 0]]])
    V[:, 2] += -.0022 * bump(V[:, 0], 0, .004) * (V[:, 2] > 0) + .0045 * smooth(-.01, .02, V[:, 1]) - .0015 * (V[:, 0] / .0195) ** 2
    k = m - 2
    F = [[i * n + j, i * n + (j + 1) % n, (i + 1) * n + (j + 1) % n, (i + 1) * n + j] for i in range(k - 1) for j in range(n)]
    F += [[k * n, (j + 1) % n, j] for j in range(n)] + [[k * n + 1, (k - 1) * n + j, (k - 1) * n + (j + 1) % n] for j in range(n)]
    ob = outward(mesh("SM_Mouth_Tongue", V + [0, -.0285, .0365], F))
    ob.data.materials.append(material("MAT_Tongue", "#B4564F", .28))
    return ob


def jaw_turn(rest, moves):
    """How far the jaw slider swings the chin, in radians around the hinge."""
    chin = (np.abs(rest[:, 0]) < .012) & (rest[:, 1] < -.055) & (rest[:, 2] < .024) & (rest[:, 2] > .008)
    a, b = (rest[chin] - HINGE)[:, 1:], (rest[chin] + moves["jaw"][chin] - HINGE)[:, 1:]
    return float(np.median(np.arctan2(b[:, 1], b[:, 0]) - np.arctan2(a[:, 1], a[:, 0]) + np.pi) % (2 * np.pi) - np.pi)


def swing(co, angle):
    q = co - HINGE
    c, s = np.cos(angle), np.sin(angle)
    return np.stack([q[:, 0], q[:, 1] * c - q[:, 2] * s, q[:, 1] * s + q[:, 2] * c], -1) - q


# ------------------------------------------------------------ bones
BONES = {  # name: (start, end, parent)
    "root": ((0, .045, -.20), (0, .045, -.10), None),
    "neck": ((0, .046, -.052), (0, .036, .030), "root"),
    "head": ((0, .036, .030), (0, .036, .150), "neck"),
    "L_eye": (EYE, EYE + [0, -.03, 0], "head"),
    "R_eye": (EYE * [-1, 1, 1], EYE * [-1, 1, 1] + [0, -.03, 0], "head"),
    "glasses": ((0, .044, .130), (0, -.06, .130), "head"),          # hinges at the ears, so the front can slide down the nose
    "look": ((0, -1.0, .118), (0, -1.0, .158), "root"),
}


def armature():
    d = bpy.data.armatures.new("RIG_Shades")
    rig = bpy.data.objects.new("RIG_Shades", d)
    collection("COL_Rig").objects.link(rig)
    rig.location.z = LIFT
    rig.show_in_front = True
    d.display_type = "STICK"
    select(rig)
    bpy.ops.object.mode_set(mode="EDIT")
    for n, (a, b, parent) in BONES.items():
        e = d.edit_bones.new(n)
        e.head, e.tail = Vector(a), Vector(b)
        e.use_deform = n in ("root", "neck", "head")
        if parent:
            e.parent = d.edit_bones[parent]
    bpy.ops.object.mode_set(mode="OBJECT")
    for p in rig.pose.bones:
        p.rotation_mode = "XYZ"
    for n in ("L_eye", "R_eye"):
        c = rig.pose.bones[n].constraints.new("DAMPED_TRACK")
        c.target, c.subtarget, c.track_axis = rig, "look", "TRACK_Y"
    for n, (text, _, _) in SLIDERS.items():
        rig[n] = 0.0
        rig.id_properties_ui(n).update(min=0., max=1., soft_min=0., soft_max=1., description=text)
    return rig


def neck_weights(co):
    """1 on the skull and jaw, fading to 0 at the collar; the neck bone takes the middle."""
    y = np.array([-.075, -.02, .005, .027, .06, .10])
    line = np.interp(co[:, 1], y, [-.004, -.004, .012, .030, .046, .048])
    h = smooth(-.050, -.002, co[:, 2] - line)
    low = smooth(-.085, -.045, co[:, 2])
    return h, (1 - h) * low, (1 - h) * (1 - low)


def attach(ob, rig, bone=None):
    """Hang an object on a bone without moving it."""
    m = ob.matrix_world.copy()
    ob.parent = rig
    if bone:
        ob.parent_type, ob.parent_bone = "BONE", bone
        bpy.context.view_layer.update()
    ob.matrix_world = m


def run():
    load("6_finish")
    D = bpy.data.objects
    rig = armature()
    skin, brow, ink = D["SM_Head_Skin"], D["SM_Head_Brows"], D["INK_Head_Skin"]
    rest, moves = skin_moves(skin)
    # the inside of the mouth gets its own dark, wet look
    k = skin.vertex_groups["inside"].index
    inside = np.array([any(g.group == k and g.weight > .5 for g in v.groups) for v in skin.data.vertices])
    throat = material("MAT_MouthInside", "#2C0B09", .9)
    throat.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = .1
    skin.data.materials.append(throat)
    for f in skin.data.polygons:
        if inside[list(f.vertices)].all():
            f.material_index = 1
    n = normals(skin)
    extra = [*teeth("Upper", -.0606, .0240, .0420, .0440, .0100, 1), *teeth("Lower", -.0550, .0215, .0390, .0468, .0088, -1), tongue()]
    turn = jaw_turn(rest, moves)
    print(f"[7] the jaw slider opens the mouth by {np.degrees(abs(turn)):.0f} degrees")
    add_keys(skin, moves, rig)
    add_keys(brow, follow(rest, moves, coords(brow)), rig)
    # the outline was made with the mouth shut: cut it open along the lips, or it would stretch across
    import bmesh
    lips = np.zeros(len(rest), int)
    for f in skin.data.polygons:
        lips[list(f.vertices)] |= 1 if f.material_index else 2
    far = cKDTree(rest[(lips == 3) & (rest[:, 1] < -.035)]).query(coords(ink))[0]
    bm = bmesh.new(); bm.from_mesh(ink.data)
    bmesh.ops.delete(bm, geom=[f for f in bm.faces if min(far[v.index] for v in f.verts) < .0075], context="FACES")
    bm.to_mesh(ink.data); bm.free()
    ink_n = -normals(ink)
    add_keys(ink, follow(rest, moves, coords(ink), n, ink_n), rig)
    for ob in extra[2:]:
        add_keys(ob, {"jaw": swing(coords(ob), turn)}, rig)
    old = D["Shades"]
    for ob in extra:
        ob.location.z = LIFT
    bpy.context.view_layer.update()
    for ob in [o for o in D if o.type == "MESH"]:
        if ob in (skin, ink):
            attach(ob, rig)
            ob.vertex_groups.clear()
            for g, w in zip(("head", "neck", "root"), neck_weights(coords(ob))):
                vg = ob.vertex_groups.new(name=g)
                for i in np.flatnonzero(w > 1e-4):
                    vg.add([int(i)], float(w[i]), "REPLACE")
            m = ob.modifiers.new("Rig", "ARMATURE"); m.object = rig
        elif "Shirt" in ob.name:
            attach(ob, rig)
        else:
            attach(ob, rig, {"SM_Head_Eye_L": "L_eye", "SM_Head_Eye_R": "R_eye"}.get(ob.name, "glasses" if "Glasses" in ob.name else "head"))
    bpy.data.objects.remove(old)
    print(f"[7] {len(SLIDERS)} face sliders, {len(BONES)} bones, {sum(tris(o) for o in extra):,} triangles of teeth, gums and tongue")
    for o in D:
        if o.type == "MESH":
            assert np.isfinite(coords(o)).all(), f"{o.name} has broken points"
    save("7_rig")


if __name__ == "__main__":
    run()
