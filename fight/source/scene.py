"""Puts everything together in Blender: fighters + motion + camera + arena + effects -> build/fight.blend"""
import json
import os
import sys
import bpy
import numpy as np
import bl
import camera
from perform import BUILD, bring, curve, play
from rig import Rig


def build(with_arena=True, with_fx=True):
    bl.clear()
    z = np.load(os.path.join(BUILD, "fight.npz"))
    e = json.load(open(os.path.join(BUILD, "fight.json")))
    N = e["FRAMES"]
    sc = bpy.context.scene
    sc.frame_start, sc.frame_end, sc.render.fps = 1, N, 30
    V, C = Rig("volt"), Rig("cinder", .93)
    arms = dict(V=bring("volt"), C=bring("cinder"))
    for tag, rig in (("V", V), ("C", C)):
        play(arms[tag], rig, z[tag + "D"].astype(float), z[tag + "P"].astype(float))
    for m in bpy.data.materials:                                          # glowing skin should not count as thousands of lamps
        m.cycles.emission_sampling = "NONE"
    cam = camera.plan()
    ob = bl.camera("CAM_Main", (0, -5, 1), (0, 0, 1), 35)
    ob.rotation_mode = "QUATERNION"
    for i in range(3):
        curve(ob, "location", cam["loc"][:, i], i)
    for i in range(4):
        curve(ob, "rotation_quaternion", cam["quat"][:, i], i)
    curve(ob.data, "lens", cam["lens"])
    ob.data.dof.use_dof, ob.data.dof.aperture_fstop = True, 1.5             # the city goes softly out of focus
    curve(ob.data, "dof.focus_distance", cam["focus"])
    sc.camera = ob
    if with_arena:
        import arena
        arena.build(e)
    else:
        bl.studio()
    if with_fx:
        import effects
        effects.build(e, z, cam, arms, dict(V=V, C=C))
    return e


if __name__ == "__main__":
    build("--plain" not in sys.argv, "--plain" not in sys.argv and "--nofx" not in sys.argv)
    out = os.path.join(BUILD, "fight_plain.blend" if "--plain" in sys.argv else "fight.blend")
    bpy.context.preferences.filepaths.save_version = 0
    bpy.ops.wm.save_as_mainfile(filepath=out, compress=False)
    print("saved", out)
