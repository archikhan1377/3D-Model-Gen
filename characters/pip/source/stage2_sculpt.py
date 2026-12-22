"""Stage 2, sculpting: a dense mesh with folds, stitching, belt, laces, gills and weave.
This version is far too heavy for a game. Its detail gets baked into textures later."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *
import pip_shape as S
from pip_parts import PARTS, grid
from stage1_character import surface_nets, BOUNDS


def facing(ob):
    """Signed volume around the object's own centre: positive when faces point outward."""
    me = ob.data
    c, a, nrm = np.empty(len(me.polygons) * 3), np.empty(len(me.polygons)), np.empty(len(me.polygons) * 3)
    me.polygons.foreach_get("center", c); me.polygons.foreach_get("area", a); me.polygons.foreach_get("normal", nrm)
    c, nrm = c.reshape(-1, 3), nrm.reshape(-1, 3)
    mid = coords(ob).mean(0)
    if "Eye" in ob.name or "Lid" in ob.name:                 # shells: measure from the eyeball centre
        mid = S.J["eye"] * [1 if "L_" in ob.name else -1, 1, 1]
    return float((((c - mid) * nrm).sum(1) * a).sum())


def face_out(ob):
    if facing(ob) < 0:
        ob.data.flip_normals()


def run():
    reset()
    f = lambda p: S.body(p, detail=True)
    v, q = surface_nets(f, *BOUNDS, VOXEL)
    v = par(lambda p: S.snap(f, p, 1), v)
    ob = make_quads("HP_Body", v, q, "COL_HighPoly")
    face_out(ob)
    paint(ob, *par(S.body_paint, v))
    total = tris(ob)
    print(f"[2] body sculpt: {tris(ob):,} triangles")
    for part in PARTS:
        P, F, extra, U, V = grid(part, part["high"], True)
        ob = make_quads("HP_" + part["part"], P, F, "COL_HighPoly", extra)
        face_out(ob)
        paint(ob, *part["paint"](U, V, P))
        total += tris(ob)
    m = attribute_material()
    for ob in collection("COL_HighPoly").objects:
        ob.data.materials.append(m)
    print(f"[2] whole sculpt: {total:,} triangles in {len(PARTS) + 1} pieces")
    save("2_sculpt")


if __name__ == "__main__":
    if "--preview" not in sys.argv:
        run()
    load("2_sculpt")
    studio((640, 800), 32)
    ps = []
    for a in (0, 40, 90, 180):
        ps.append(os.path.join(BUILD, f"s{a}.png")); shoot(ps[-1], a)
    montage(ps, os.path.join(BUILD, "preview_2.png"))
    p = os.path.join(BUILD, "preview_2_face.png")
    bpy.context.scene.render.resolution_x = 900; bpy.context.scene.render.resolution_y = 800
    shoot(p, 18, .66, 1.25, (0, -.05, .60))
