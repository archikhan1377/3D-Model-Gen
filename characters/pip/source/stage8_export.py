"""Stage 8, export-pipeline: write GLB, FBX and an editable .blend, then load the GLB and
FBX back into an empty scene and compare them with the original."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *
from stage7_animate import CLIPS, play

GLB, FBX, BLEND = (os.path.join(OUT, n) for n in ("Pip.glb", "Pip.fbx", "Pip.blend"))


def skinned(names_like, frame):
    """All mesh points in world space, posed at a frame."""
    s = bpy.context.scene
    s.frame_set(int(frame), subframe=frame - int(frame))
    dg = bpy.context.evaluated_depsgraph_get()
    out = {}
    for o in bpy.data.objects:
        if o.type == "MESH" and names_like in o.name:
            e = o.evaluated_get(dg)
            a = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get("co", a)
            m = np.array(e.matrix_world)
            out[o.name] = a.reshape(-1, 3) @ m[:3, :3].T + m[:3, 3]
    return out


def furthest(a, b):
    """Every point of a: how far is the closest point of b? Returns the worst one."""
    from mathutils.kdtree import KDTree
    b = np.vstack(list(b.values()))
    tree = KDTree(len(b))
    for i, p in enumerate(b.tolist()):
        tree.insert(p, i)
    tree.balance()
    return max(tree.find(p)[2] for p in np.vstack(list(a.values())).tolist())


def run():
    load("7_animate")
    arm = bpy.data.objects["ARM_Pip"]
    s = bpy.context.scene
    meshes = [o for o in bpy.data.objects if o.name.startswith("SM_Char_Pip_")]
    want = {}
    for name, _, frames, _, _ in CLIPS:
        play(arm, name)
        want[name] = {f: skinned("SM_Char_Pip_", f) for f in (0, frames // 4, frames // 2)}
    # proof that the comparison notices a wrong pose: two different frames must not match
    assert furthest(want["AN_Pip_Walk"][0], want["AN_Pip_Walk"][6]) > .02
    tri = sum(tris(o) for o in meshes)
    for t in arm.animation_data.nla_tracks:
        t.mute = False
    arm.animation_data.action = None
    s.frame_set(0)
    select(arm, *meshes)
    bpy.ops.export_scene.gltf(filepath=GLB, export_format="GLB", use_selection=True, export_yup=True, export_apply=False,
                              export_animations=True, export_animation_mode="NLA_TRACKS", export_force_sampling=True,
                              export_def_bones=True, export_tangents=True, export_influence_nb=4, export_image_format="AUTO",
                              export_optimize_animation_size=False)
    bpy.ops.export_scene.fbx(filepath=FBX, use_selection=True, object_types={"ARMATURE", "MESH"}, apply_scale_options="FBX_SCALE_ALL",
                             axis_forward="-Z", axis_up="Y", apply_unit_scale=True, use_armature_deform_only=True, add_leaf_bones=False,
                             bake_anim=True, bake_anim_use_nla_strips=True, bake_anim_use_all_actions=False, bake_anim_simplify_factor=0,
                             mesh_smooth_type="FACE", use_tspace=True, path_mode="COPY", embed_textures=True)
    play(arm, "AN_Pip_Idle")
    bpy.ops.wm.save_as_mainfile(filepath=BLEND, compress=True, relative_remap=True)
    for i in bpy.data.images:
        if i.filepath:
            i.filepath = bpy.path.relpath(i.filepath)
    bpy.ops.wm.save_mainfile(compress=True)
    for p in (GLB, FBX, BLEND):
        print(f"[8] {os.path.basename(p)}: {os.path.getsize(p) / 1e6:.1f} MB")
    check(GLB, lambda: bpy.ops.import_scene.gltf(filepath=GLB), want, tri)
    check(FBX, lambda: bpy.ops.import_scene.fbx(filepath=FBX), want, tri)


def check(path, load_, want, tri):
    kind = os.path.basename(path)
    reset()
    load_()
    arm = next(o for o in bpy.data.objects if o.type == "ARMATURE")
    meshes = [o for o in bpy.data.objects if o.type == "MESH" and o.name.startswith("SM_Char_Pip_")]
    assert len(meshes) == 5, [o.name for o in bpy.data.objects]
    assert sum(tris(o) for o in meshes) == tri
    assert not any("CTRL" in b.name for b in arm.data.bones)
    most = max(sum(g.weight > 0 for g in v.groups) for o in meshes for v in o.data.vertices)
    assert most <= 4
    images = {i.name.split(".")[0] for i in bpy.data.images if i.size[0]}
    mats = {m.name.split(".")[0] for o in meshes for m in o.data.materials}
    if arm.animation_data:
        for t in arm.animation_data.nla_tracks:
            t.mute = True
    else:
        arm.animation_data_create()
    worst, found = 0, []
    for name, frames in want.items():
        act = next((a for a in bpy.data.actions if name in a.name), None)
        assert act, f"{name} missing from {kind}: {[a.name for a in bpy.data.actions]}"
        arm.animation_data.action = act
        arm.animation_data.action_slot = act.slots[0]
        first = act.frame_range[0]
        for f, points in frames.items():
            worst = max(worst, furthest(points, skinned("SM_Char_Pip_", f + first)))
        found.append(f"{name} ({(act.frame_range[1] - first) / bpy.context.scene.render.fps:.1f}s)")
    print(f"[8] {kind} re-imported: {tri:,} triangles, {len(arm.data.bones)} bones, max {most} per point, "
          f"materials {sorted(mats)}, images {sorted(images)}")
    print(f"[8]   clips {found}; every point is within {worst * 1000:.3f} mm of the original")
    assert worst < .002


if __name__ == "__main__":
    run()
