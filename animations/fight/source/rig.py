"""Attach the sculpted parts to a skeleton: work out how much each bone pulls on each vertex, then bake motion."""
import importlib
import scipy.sparse as sp
from scene_kit import *
from skeleton import Solver

RADIUS = dict(hero=dict(hips=.13, spine1=.13, spine2=.14, chest=.145, clav=.055, uparm=.055, uparm2=.055, fore=.045, fore2=.035, thigh=.080,
                        thigh2=.072, shin=.055, foot=.045, toe=.04, neck=.055, head=.09),
              rival=dict(hips=.155, spine1=.155, spine2=.18, chest=.20, clav=.09, uparm=.09, uparm2=.08, fore=.07, fore2=.055, thigh=.10,
                         thigh2=.09, shin=.08, foot=.06, toe=.05, neck=.07, head=.11))


def tails(kind):
    return importlib.import_module("hero_body" if kind == "hero" else "rival").TAILS


def solver(kind):
    s = Solver(kind, tails(kind))
    J = importlib.import_module("hero_body" if kind == "hero" else "rival").J
    if kind == "hero":                                             # the hero's hands were sculpted slightly larger
        for n, (a, b, p) in list(s.bones.items()):
            if n.split(".")[0][:-1] in ("index", "middle", "ring", "pinky", "thumb"):
                f, k = n.split(".")[0][:-1], int(n.split(".")[0][-1])
                m = np.array([1 if n.endswith("L") else -1, 1, 1])
                s.bones[n] = (J[f"{f}{k}"] * m, J[f"{f}{k + 1}"] * m, p)
    return s


def segment(v, a, b):
    ab = b - a
    t = np.clip((v - a) @ ab / (ab @ ab), 0, 1)
    return np.linalg.norm(v - a - t[:, None] * ab, axis=1)


def weights(P, S):
    """Matrix of vertex x bone weights: the nearest bones share the pull, blended smoothly at the joints."""
    v, names = P["v"].astype(float), list(S.bones)
    W = np.zeros((len(v), len(names)), np.float32)
    group = P["groups"] if "groups" in P else np.zeros(len(v), int)
    lists = [g.split("|") for g in P["group_names"]] if "groups" in P else [list(P["bones"])]
    blend = float(P["blend"])
    for g, cand in enumerate(lists):
        m = group == g
        if not m.any():
            continue
        d = np.stack([segment(v[m], *S.bones[b][:2]) - RADIUS[S.kind].get(b.split(".")[0], .01 if "tail" not in b and "tab" not in b else .03)
                      for b in cand], 1)
        w = np.clip(1 - (d - d.min(1, keepdims=True)) / blend, 0, 1) ** 2
        for j, b in enumerate(cand):
            W[m, names.index(b)] = w[:, j]
    W /= W.sum(1, keepdims=True)
    f = P["f"]
    if len(lists) == 1 or blend > .021:                            # relax the weights over the surface
        e = np.concatenate([f[:, [i, (i + 1) % f.shape[1]]] for i in range(f.shape[1])])
        A_ = sp.coo_matrix((np.ones(len(e), np.float32), (e[:, 0], e[:, 1])), shape=(len(v),) * 2).tocsr()
        A_ = A_ + A_.T
        A_.data[:] = 1
        L = sp.diags(1 / np.maximum(np.asarray(A_.sum(1)).ravel(), 1)) @ A_
        lone = np.asarray(A_.sum(1)).ravel() == 0
        for _ in range(45 if blend > .04 else 4):
            W = np.where(lone[:, None], W, .4 * W + .6 * (L @ W))
    if "rigid" in P:                                               # e.g. the skull must not stretch
        k = P["rigid"].astype(np.float32)[:, None]                 # 1 = moves with that bone alone, 0 = as worked out above
        W = W * (1 - k)
        W[:, names.index(str(P["rigid_bone"]))] += k[:, 0]
    cut = np.sort(W, 1)[:, -4][:, None]
    W = np.where((W >= cut) & (W > .01), W, 0)
    return W / W.sum(1, keepdims=True), names


def armature(kind, S):
    data = bpy.data.armatures.new(f"ARM_{kind}")
    arm = bpy.data.objects.new(f"ARM_{kind}", data)
    collection(f"COL_{kind}").objects.link(arm)
    data.display_type, arm.show_in_front = "STICK", True
    bpy.context.view_layer.objects.active = arm
    bpy.ops.object.mode_set(mode="EDIT")
    for n, (a, b, _) in S.bones.items():
        e = data.edit_bones.new(n)
        e.head, e.tail = Vector(a), Vector(b)
    for n, (_, _, p) in S.bones.items():
        if p:
            data.edit_bones[n].parent = data.edit_bones[p]
    bpy.ops.object.mode_set(mode="OBJECT")
    for pb in arm.pose.bones:
        pb.rotation_mode = "QUATERNION"
    return arm


def attach(ob, P, S, arm):
    W, names = weights(P, S)
    Q = np.round(W * 80).astype(int)
    for j, n in enumerate(names):
        q = Q[:, j]
        if not q.any():
            continue
        g = ob.vertex_groups.new(name=n)
        order = np.argsort(q, kind="stable")
        lv, start = np.unique(q[order], return_index=True)
        for i, (l, s) in enumerate(zip(lv, start)):
            if l:
                g.add(order[s:start[i + 1] if i + 1 < len(lv) else None].tolist(), l / 80, "REPLACE")
    m = ob.modifiers.new("Skeleton", "ARMATURE")
    m.object = arm
    ob.parent = arm


def quats(R):
    """Rotation matrices (n,3,3) to quaternions without sudden sign flips."""
    q = np.array([Matrix(r).to_quaternion() for r in R])
    for i in range(1, len(q)):
        if q[i] @ q[i - 1] < 0:
            q[i] = -q[i]
    return q


def new_action(ob, name, kind="OBJECT"):
    """An empty action on anything animatable: kind is OBJECT, CAMERA, LIGHT, NODETREE..."""
    act = bpy.data.actions.new(name)
    slot = act.slots.new(id_type=kind, name=ob.name)
    bag = act.layers.new("Layer").strips.new(type="KEYFRAME").channelbag(slot, ensure=True)
    ad = ob.animation_data_create()
    ad.action, ad.action_slot = act, slot
    return bag


def set_curve(bag, path, index, frames, values, interpolation="LINEAR"):
    c = bag.fcurves.new(path, index=index)
    c.keyframe_points.add(len(frames))
    c.keyframe_points.foreach_set("co", np.stack([frames, values], 1).astype(np.float32).ravel())
    kind = {"CONSTANT": 0, "LINEAR": 1, "BEZIER": 2}[interpolation]
    c.keyframe_points.foreach_set("interpolation", np.full(len(frames), kind, np.int32))
    c.update()
    return c


def bake(arm, S, motion, first=1, name="AN_Fight"):
    """motion: one {bone: matrix} per frame. Writes ordinary keyframes on the bones."""
    bag = new_action(arm, name)
    frames = np.arange(first, first + len(motion))
    rest = {b.name: np.array(b.matrix_local) for b in arm.data.bones}
    posed = {n: np.stack([D[n] for D in motion]) @ rest[n] for n in S.bones}
    for n, (_, _, p) in S.bones.items():
        M = np.linalg.inv(rest[n])[None] @ (rest[p][None] @ np.linalg.inv(posed[p]) if p else np.eye(4)[None]) @ posed[n]
        q = quats(M[:, :3, :3])
        base = f'pose.bones["{n}"].'
        for i in range(4):
            set_curve(bag, base + "rotation_quaternion", i, frames, q[:, i])
        if not p or np.abs(M[:, :3, 3]).max() > 1e-5:
            for i in range(3):
                set_curve(bag, base + "location", i, frames, M[:, i, 3])


def build_fighter(kind, only=None):
    S = solver(kind)
    parts = load_parts(kind, only)
    arm = armature(kind, S)
    for ob, P in parts:
        attach(ob, P, S, arm)
    return arm, S
