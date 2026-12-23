"""Blender side of the motion: loads the fighters and writes a performance onto their skeletons as keyframes."""
import os
import bpy
import numpy as np
from mocap import qinv, qmul, qnorm, qrot

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")


def bring(who):
    """Adds a finished fighter (from build/<who>.blend) to the open scene. Returns the skeleton object."""
    with bpy.data.libraries.load(os.path.join(BUILD, f"{who}.blend"), link=False) as (src, dst):
        dst.collections = [c for c in src.collections if c.startswith("COL_")]
    for c in dst.collections:
        bpy.context.scene.collection.children.link(c)
    return bpy.data.objects[f"ARM_{who}"]


def curve(block, path, values, index=0, start=1, how="LINEAR"):
    """Writes one number per frame to any animatable property, all in one go (much faster than keyframe_insert)."""
    ad = block.animation_data or block.animation_data_create()
    if ad.action is None:
        ad.action = bpy.data.actions.new("AN_" + block.name)
    fc = ad.action.fcurve_ensure_for_datablock(block, path, index=index)
    n = len(values)
    fc.keyframe_points.clear()
    fc.keyframe_points.add(n)
    co = np.empty(n * 2, np.float32)
    co[0::2], co[1::2] = np.arange(start, start + n), values
    fc.keyframe_points.foreach_set("co", co)
    it = bpy.types.Keyframe.bl_rna.properties["interpolation"].enum_items[how].value
    fc.keyframe_points.foreach_set("interpolation", np.full(n, it, np.int32))
    fc.update()
    return fc


def play(arm, rig, D, P, start=1):
    arm.scale = [rig.scale] * 3
    for k, n in enumerate(rig.names):
        if n == "Root":
            continue
        pb = arm.pose.bones[n]
        pb.rotation_mode = "QUATERNION"
        O, p = rig.orient[k], rig.parent[k]
        q = qnorm(qmul(qinv(O), qmul(qmul(qinv(D[:, p]), D[:, k]), O)))
        flip = np.cumprod(np.r_[1, np.where(np.sum(q[1:] * q[:-1], 1) < 0, -1, 1)])   # avoid needless full spins
        q = q * flip[:, None]
        for c in range(4):
            curve(arm, f'pose.bones["{n}"].rotation_quaternion', q[:, c], c, start)
        if n == "pelvis":
            loc = qrot(qinv(O), P - rig.head[k]) / rig.scale
            for c in range(3):
                curve(arm, f'pose.bones["{n}"].location', loc[:, c], c, start)
