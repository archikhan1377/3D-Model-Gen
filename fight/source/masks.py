"""Draws each fighter's silhouette for every film frame (used to put the energy aura behind them).
python3 masks.py <first> <step>   -> build/masks/0000.png   red = Volt, green = Cinder"""
import os
import sys
import bpy
import cv2
import numpy as np
import camera
from perform import BUILD
from rig import qrot
from mocap import qinv

W, H = 640, 360
first, step = int(sys.argv[1]), int(sys.argv[2])
bpy.ops.wm.open_mainfile(filepath=os.path.join(BUILD, "fight.blend"))
cam = camera.plan()
sc = bpy.context.scene
for c in ("COL_ARENA", "COL_FX"):
    bpy.data.collections[c].hide_viewport = True
people = [[o for o in bpy.data.collections[c].objects if o.type == "MESH" and not o.name.endswith(("Eyes", "Teeth", "Lashes", "Brows"))] for c in ("COL_VOLT", "COL_CINDER")]
for o in people[0] + people[1]:
    for m in o.modifiers:
        if m.type in ("SUBSURF", "SOLIDIFY", "BEVEL"):
            m.show_viewport = False
os.makedirs(os.path.join(BUILD, "masks"), exist_ok=True)
for f in range(first, sc.frame_end, step):
    sc.frame_set(f + 1)
    dg = bpy.context.evaluated_depsgraph_get()
    out = np.zeros((H, W, 3), np.uint8)
    for ch, group in ((2, people[0]), (1, people[1])):
        img = np.zeros((H, W), np.uint8)
        for o in group:
            e = o.evaluated_get(dg)
            me = e.to_mesh()
            co = np.empty(len(me.vertices) * 3, np.float32)
            me.vertices.foreach_get("co", co)
            mw = np.array(o.matrix_world)
            p = co.reshape(-1, 3) @ mw[:3, :3].T + mw[:3, 3]
            if p[:, 2].max() > -20:
                v = qrot(qinv(cam["quat"][f]), p - cam["loc"][f])
                d = np.maximum(-v[:, 2], .05)
                s = cam["lens"][f] / 36 * W / d
                xy = np.clip(np.stack([W / 2 + v[:, 0] * s, H / 2 - v[:, 1] * s], -1) * 16, -30000, 30000).astype(np.int32)
                n = len(me.loops)
                vi = np.empty(n, np.int32)
                me.loops.foreach_get("vertex_index", vi)
                st = np.empty(len(me.polygons), np.int32)
                me.polygons.foreach_get("loop_start", st)
                q = np.stack([vi[st], vi[st + 1], vi[st + 2], vi[np.minimum(st + 3, n - 1)]], 1)
                tri = np.diff(np.r_[st, n]) < 4
                q[tri, 3] = q[tri, 0]
                for poly in xy[q]:
                    cv2.fillConvexPoly(img, poly, 255, cv2.LINE_8, 4)
            e.to_mesh_clear()
        out[..., ch] = img
    cv2.imwrite(os.path.join(BUILD, "masks", f"{f:04d}.png"), out)
print("masks done", first)
