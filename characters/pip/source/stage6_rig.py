"""Stage 6, rigging: skeleton, control bones and skin weights.

Bones named CTRL_ are handles for animating (leg IK). They are never exported."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *
from mathutils import Vector
import pip_shape as S
from pip_parts import BASKET_AT, TAIL_A, TAIL_B, eye_frame

J = S.J
TORSO, ARM, HAND, LEG, FOOT, HEAD = range(6)


def bones():
    """name: (head, tail, parent, deforms)"""
    b = {
        "root": ((0, 0, 0), (0, .10, 0), None, True),
        "pelvis": ((0, .004, .245), (0, .004, .300), "root", True),
        "spine_01": ((0, .004, .300), (0, .004, .360), "pelvis", True),
        "spine_02": ((0, .004, .360), (0, .004, .425), "spine_01", True),
        "spine_03": ((0, .004, .425), (0, .004, .490), "spine_02", True),
        "neck": ((0, .004, .490), (0, .002, .525), "spine_03", True),
        "head": ((0, .002, .525), (0, .002, .740), "neck", True),
        "basket": (tuple(BASKET_AT(np.array([[0, 0, -.08]]))[0]), tuple(BASKET_AT(np.array([[0, 0, .07]]))[0]), "spine_02", True),
        "tail_a_01": (TAIL_A[0], TAIL_A[2], "neck", True), "tail_a_02": (TAIL_A[2], TAIL_A[4], "tail_a_01", True),
        "tail_b_01": (TAIL_B[0], TAIL_B[3], "neck", True),
    }
    for side, k in (("L", 1), ("R", -1)):
        m = lambda p: (p[0] * k, p[1], p[2])
        e, place = eye_frame(k)
        fwd = place(np.array([[0, -.05, 0]], np.float32))[0]
        b.update({
            f"{side}_clavicle": (m((.022, .004, .462)), m(J["shoulder"]), "spine_03", True),
            f"{side}_arm_upper": (m(J["shoulder"]), m(J["elbow"]), f"{side}_clavicle", True),
            f"{side}_arm_lower": (m(J["elbow"]), m(J["wrist"]), f"{side}_arm_upper", True),
            f"{side}_hand": (m(J["wrist"]), m(J["wrist"] + S.HAND_X * .095), f"{side}_arm_lower", True),
            f"{side}_thumb": (m(J["thumb_a"]), m(J["thumb_b"]), f"{side}_hand", True),
            f"{side}_leg_upper": (m(J["hip"]), m(J["knee"]), "pelvis", True),
            f"{side}_leg_lower": (m(J["knee"]), m(J["ankle"]), f"{side}_leg_upper", True),
            f"{side}_foot": (m(J["ankle"]), m(J["toe"]), f"{side}_leg_lower", True),
            f"{side}_toe": (m(J["toe"]), m((.079, -.112, .022)), f"{side}_foot", True),
            f"{side}_eyelid": (tuple(e), tuple(fwd), "head", True),
            f"{side}_brow": (m((.062, -.115, .697)), m((.066, -.160, .697)), "head", True),
            f"CTRL_{side}_foot": (m(J["ankle"]), m(J["toe"]), "root", False),       # same rest pose as the foot
            f"CTRL_{side}_knee": (m((.069, -.30, .160)), m((.069, -.34, .160)), "root", False),
        })
    return b


def build_armature():
    data = bpy.data.armatures.new("ARM_Pip")
    arm = bpy.data.objects.new("ARM_Pip", data)
    collection("COL_Export").objects.link(arm)
    data.display_type = "STICK"
    arm.show_in_front = True
    select(arm)
    bpy.ops.object.mode_set(mode="EDIT")
    spec = bones()
    for n, (h, t, _, deform) in spec.items():
        e = data.edit_bones.new(n)
        e.head, e.tail, e.use_deform = Vector([float(x) for x in h]), Vector([float(x) for x in t]), deform
    for n, (_, _, parent, _) in spec.items():
        if parent:
            data.edit_bones[n].parent = data.edit_bones[parent]
    for e in data.edit_bones:                         # consistent roll: X stays sideways, so bends are always around X
        ax = (e.tail - e.head).normalized()
        if "arm" in e.name or "hand" in e.name or "thumb" in e.name or "clavicle" in e.name:
            e.align_roll(Vector((0, -1, 0)))
        elif abs(ax.z) > .7:
            e.align_roll(Vector((0, -1, 0)))
        else:
            e.align_roll(Vector((0, 0, 1)))
    bpy.ops.object.mode_set(mode="POSE")
    for side in "LR":
        c = arm.pose.bones[f"{side}_leg_lower"].constraints.new("IK")
        c.target, c.subtarget = arm, f"CTRL_{side}_foot"
        c.pole_target, c.pole_subtarget = arm, f"CTRL_{side}_knee"
        c.chain_count = 2
        c.pole_angle = pole_angle(arm, side)
        r = arm.pose.bones[f"{side}_foot"].constraints.new("COPY_ROTATION")
        r.target, r.subtarget = arm, f"CTRL_{side}_foot"
        r.target_space = r.owner_space = "POSE"
    for p in arm.pose.bones:
        p.rotation_mode = "QUATERNION"
    ctrl = data.collections.new("Controls")
    for b in data.bones:
        if b.name.startswith("CTRL_"):
            ctrl.assign(b)
            b.color.palette = "THEME09"
    bpy.ops.object.mode_set(mode="OBJECT")
    return arm


def pole_angle(arm, side):
    """Angle that makes the knee point at its handle without twisting the rest pose."""
    b, lo = arm.data.bones[f"{side}_leg_upper"], arm.data.bones[f"{side}_leg_lower"]
    pole = arm.data.bones[f"CTRL_{side}_knee"].head_local
    ik = lo.tail_local - b.head_local
    pn = ik.cross(pole - b.head_local)
    px = pn.cross(b.tail_local - b.head_local)
    x = b.matrix_local.col[0].to_3d()
    a = x.angle(px)
    return -a if x.cross(px).angle(b.tail_local - b.head_local) < 1 else a


def body_weights(ob):
    """Weights from position along each limb, blended softly at the joints, then smoothed."""
    co = coords(ob)
    n = len(co)
    reg = np.empty(len(ob.data.polygons), np.int32); ob.data.attributes["region"].data.foreach_get("value", reg)
    lv = np.empty(len(ob.data.loops), np.int32); ob.data.loops.foreach_get("vertex_index", lv)
    on = np.zeros((n, 6), bool); on[lv, np.repeat(reg, 4)] = True
    x, y, z = np.abs(co[:, 0]), co[:, 1], co[:, 2]
    left = co[:, 0] >= 0
    p = np.stack([x, y, z], 1)
    names = [b for b, v in bones().items() if v[3]]
    col = {b: i for i, b in enumerate(names)}
    W = np.zeros((n, len(names)), np.float32)

    def put(mask, name, w, sided=False):
        if sided:
            for s, m in (("L", left), ("R", ~left)):
                W[mask & m, col[f"{s}_{name}"]] += w[mask & m]
        else:
            W[mask, col[name]] += w[mask]

    # torso and head, by height
    core = on[:, TORSO] | on[:, HEAD]
    core &= ~(on[:, ARM] & ~on[:, TORSO])
    cuts = [(.300, .030), (.362, .028), (.430, .026), (.494, .012), (.522, .014)]
    step = [smooth(c - w, c + w, z) for c, w in cuts]
    chain = ["pelvis", "spine_01", "spine_02", "spine_03", "neck", "head"]
    by_height = {b: (step[i - 1] if i else np.ones(n)) * (1 - step[i] if i < 5 else np.ones(n)) for i, b in enumerate(chain)}
    for b in chain:
        put(core, b, by_height[b])
    # the tunic skirt follows the thighs a little
    skirt = (core & (z < .285)).astype(np.float32) * .38 * smooth(.285, .215, z) * smooth(.0, .07, x)
    W[core] *= (1 - skirt[core])[:, None]
    put(core, "leg_upper", skirt, True)
    # armpit: the crease is only millimetres wide, so arm and torso share the skin for several centimetres around it
    q = np.stack([x - .128, np.clip(np.abs(y) - .026, 0, None), z - .352], 1)
    pit = .5 * (1 - smooth(0, .085, np.linalg.norm(q, axis=1)))
    # shoulders
    d1 = S.axis(J["shoulder"], J["elbow"])
    a = (p - J["shoulder"]) @ d1
    sh = core.astype(np.float32) * smooth(-.040, .040, a) * smooth(.36, .41, z) * smooth(.50, .47, z)
    sh = np.maximum(sh, core * pit)
    cl = core.astype(np.float32) * smooth(.02, .075, x) * smooth(.40, .455, z) * smooth(.50, .47, z) * .5
    W[core] *= (1 - np.maximum(sh, 0))[core][:, None]; put(core, "arm_upper", sh, True)
    W[core] *= (1 - cl * (1 - sh))[core][:, None]; put(core, "clavicle", cl * (1 - sh), True)
    # arms
    arm = (on[:, ARM] | on[:, HAND]) & ~core
    mid = S.axis(np.zeros(3), d1 + S.axis(J["elbow"], J["wrist"]))
    el = smooth(-.024, .024, (p - J["elbow"]) @ mid)
    wr = smooth(-.010, .016, (p - J["wrist"]) @ S.HAND_X) * (on[:, HAND] & ~on[:, ARM])
    th = smooth(.018, .042, (p - J["thumb_a"]) @ S.axis(J["thumb_a"], J["thumb_b"]) + .012) * (on[:, HAND]) * (((p - J["thumb_a"]) @ S.HAND_X) < .035)
    base = smooth(-.055, .010, a)
    put(arm, "arm_upper", (1 - el) * base, True); put(arm, "clavicle", (1 - el) * (1 - base), True)
    put(arm, "arm_lower", el * (1 - wr), True)
    put(arm, "hand", el * wr * (1 - th), True); put(arm, "thumb", el * wr * th, True)
    W[arm] *= (1 - pit)[arm][:, None]
    for b in chain:
        put(arm, b, pit * by_height[b])
    # legs
    leg = (on[:, LEG] | on[:, FOOT]) & ~core
    kn = smooth(.186, .134, z)
    an = smooth(.098, .062, z + .25 * np.clip(-y - .02, 0, .1) * -1)
    toe = smooth(-.058, -.086, y) * (z < .08)
    hip = smooth(.240, .212, z)
    put(leg, "pelvis", 1 - hip); put(leg, "leg_upper", hip * (1 - kn), True)
    put(leg, "leg_lower", hip * kn * (1 - an), True)
    put(leg, "foot", hip * kn * an * (1 - toe), True); put(leg, "toe", hip * kn * an * toe, True)

    # soften transitions across the mesh, keep the four strongest bones per point
    ev = np.empty(len(ob.data.edges) * 2, np.int32); ob.data.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    deg = np.bincount(ev.ravel(), minlength=n)[:, None]
    for _ in range(3):
        s = np.zeros_like(W); np.add.at(s, ev[:, 0], W[ev[:, 1]]); np.add.at(s, ev[:, 1], W[ev[:, 0]])
        W = .5 * W + .5 * s / deg
    cut = np.sort(W, 1)[:, -4][:, None]
    W[(W < cut) | (W < .01)] = 0
    W /= W.sum(1, keepdims=True)
    for b, i in col.items():
        g = ob.vertex_groups.new(name=b)
        for v in np.flatnonzero(W[:, i]):
            g.add([int(v)], float(W[v, i]), "REPLACE")


def tail_weights(ob):
    """Scarf ends: the first bone hands over to the second along the cloth."""
    co = coords(ob)
    for tag, path, bn in (("tail_a", TAIL_A, ["neck", "tail_a_01", "tail_a_02"]), ("tail_b", TAIL_B, ["neck", "tail_b_01"])):
        old = ob.vertex_groups.get(tag)
        idx = [v.index for v in ob.data.vertices if any(g.group == old.index for g in v.groups)]
        z = co[idx, 2]
        top = smooth(path[0][2] - .002, path[0][2] - .030, z)
        w = [1 - top, top]
        if len(bn) == 3:
            lo = smooth(path[2][2] + .022, path[2][2] - .022, z)
            w = [1 - top, top * (1 - lo), top * lo]
        ob.vertex_groups.remove(old)
        for b, k in zip(bn, w):
            g = ob.vertex_groups.get(b) or ob.vertex_groups.new(name=b)
            for i, q in zip(idx, k):
                if q > .01:
                    g.add([i], float(q), "ADD")


def check(obs, arm):
    names = {b.name for b in arm.data.bones if b.use_deform}
    worst, total = 0, 0
    for ob in obs:
        gn = {g.index: g.name for g in ob.vertex_groups}
        assert set(gn.values()) <= names, (ob.name, set(gn.values()) - names)
        for v in ob.data.vertices:
            w = [g.weight for g in v.groups if g.weight > 0]
            worst = max(worst, len(w)); total += 1
            assert abs(sum(w) - 1) < .02, (ob.name, v.index, w)
    assert worst <= 4
    print(f"[6] {len(names)} game bones, {total:,} points weighted, at most {worst} bones per point")


def stretch(arm, ob):
    """Raise and swing the limbs, and measure how much the skin stretches. A tear shows up as a huge number."""
    from mathutils import Matrix
    ev = np.empty(len(ob.data.edges) * 2, np.int32); ob.data.edges.foreach_get("vertices", ev); ev = ev.reshape(-1, 2)
    rest = coords(ob)
    length = lambda c: np.linalg.norm(c[ev[:, 0]] - c[ev[:, 1]], axis=1)

    def posed(turns, moves=()):
        for b, ax, deg in turns:
            m = arm.data.bones[b].matrix_local.to_3x3()
            arm.pose.bones[b].rotation_quaternion = (m.inverted() @ Matrix.Rotation(np.radians(deg), 3, ax) @ m).to_quaternion()
        for b, v in moves:
            arm.pose.bones[b].location = arm.data.bones[b].matrix_local.to_3x3().inverted() @ Vector(v)
        bpy.context.view_layer.update()
        e = ob.evaluated_get(bpy.context.evaluated_depsgraph_get())
        a = np.empty(len(rest) * 3, np.float32); e.data.vertices.foreach_get("co", a)
        for p in arm.pose.bones:
            p.rotation_quaternion, p.location = (1, 0, 0, 0), (0, 0, 0)
        return length(a.reshape(-1, 3)) / length(rest)
    poses = {"arms up": ([("L_arm_upper", "Y", -90), ("R_arm_upper", "Y", 90)],),
             "arms forward": ([("L_arm_upper", "X", -80), ("R_arm_upper", "X", -80), ("L_arm_lower", "X", -70), ("R_arm_lower", "X", -70)],),
             "crouch": ([("spine_01", "X", 15)], [("pelvis", (0, .03, -.075))]),
             "high knee": ([("CTRL_L_foot", "X", -15)], [("CTRL_L_foot", (0, -.09, .06))]),
             "look round": ([("neck", "Z", 25), ("head", "Z", 40)],)}
    worst = {k: float(posed(*v).max()) for k, v in poses.items()}
    print("[6] biggest skin stretch: " + ", ".join(f"{k} {v:.1f}x" for k, v in worst.items()))
    return max(worst.values())


def run():
    load("5_texture")
    obs = [o for o in collection("COL_Export").objects if o.type == "MESH"]
    arm = build_armature()
    for ob in obs:
        if ob.name.endswith("_Body"):
            body_weights(ob)
        if ob.name.endswith("_Scarf"):
            tail_weights(ob)
        ob.parent = arm
        ob.modifiers.new("Armature", "ARMATURE").object = arm
    # the skeleton must not move anything while Pip is at rest
    dg = bpy.context.evaluated_depsgraph_get()
    for ob in obs:
        e = ob.evaluated_get(dg)
        a = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get("co", a)
        off = np.abs(a.reshape(-1, 3) - coords(ob)).max()
        assert off < 1e-3, f"{ob.name} shifts {off * 1000:.2f} mm at rest"
    check(obs, arm)
    assert stretch(arm, next(o for o in obs if o.name.endswith("_Body"))) < 12
    save("6_rig")


if __name__ == "__main__":
    run()
