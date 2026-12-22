"""Stage 4, uv-workflow: cut along the seams, flatten, and pack everything into one square."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *
from pip_parts import PARTS

HEAD = 5


def uv_array(ob):
    a = np.empty(len(ob.data.loops) * 2, np.float32)
    ob.data.uv_layers.active.data.foreach_get("uv", a)
    return a.reshape(-1, 2)


def set_uv(ob, a):
    ob.data.uv_layers.active.data.foreach_set("uv", a.astype(np.float32).ravel())


def loop_tris(ob):
    ob.data.calc_loop_triangles()
    a = np.empty(len(ob.data.loop_triangles) * 3, np.int32)
    ob.data.loop_triangles.foreach_get("loops", a)
    v = np.empty(len(ob.data.loops), np.int32)
    ob.data.loops.foreach_get("vertex_index", v)
    return a.reshape(-1, 3), v


def coverage(obs, n=2048):
    """Count how many times each texture pixel is used, to catch overlaps."""
    hits = np.zeros((n, n), np.uint8)
    for ob in obs:
        uv, (lt, _) = uv_array(ob) * n - .5, loop_tris(ob)
        for t in lt:
            p = uv[t]
            x0, y0 = np.floor(p.min(0)).astype(int); x1, y1 = np.ceil(p.max(0)).astype(int)
            X, Y = np.meshgrid(np.arange(x0, x1 + 1), np.arange(y0, y1 + 1))
            e = [(p[(i + 1) % 3, 0] - p[i, 0]) * (Y - p[i, 1]) - (p[(i + 1) % 3, 1] - p[i, 1]) * (X - p[i, 0]) for i in range(3)]
            s = np.sign((p[1, 0] - p[0, 0]) * (p[2, 1] - p[0, 1]) - (p[1, 1] - p[0, 1]) * (p[2, 0] - p[0, 0]))
            inside = np.all([k * s > .02 for k in e], 0)
            hits[np.clip(Y[inside], 0, n - 1), np.clip(X[inside], 0, n - 1)] += 1
    return hits


def run():
    load("3_retopo")
    obs = list(collection("COL_LowPoly").objects)
    density = {"LP_" + p["part"]: p["density"] for p in PARTS}
    for ob in obs:
        if not ob.data.uv_layers:
            ob.data.uv_layers.new(name="UVMap")
        select(ob)
        bpy.ops.object.mode_set(mode="EDIT")
        bpy.ops.mesh.select_all(action="SELECT")
        bpy.ops.uv.unwrap(method="MINIMUM_STRETCH", margin=0, iterations=40)
        bpy.ops.uv.select_all(action="SELECT")
        bpy.ops.uv.average_islands_scale()
        bpy.ops.object.mode_set(mode="OBJECT")
        # give every piece the same real-world scale, then favour the parts players look at
        uv, (lt, vi), co = uv_array(ob), loop_tris(ob), coords(ob)
        a, b, c = (co[vi[lt[:, i]]] for i in range(3))
        real = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
        p, q, r = (uv[lt[:, i]] for i in range(3))
        flat = np.abs((q - p)[:, 0] * (r - p)[:, 1] - (q - p)[:, 1] * (r - p)[:, 0]).sum() / 2
        uv *= np.sqrt(real / flat) * density.get(ob.name, 1.0)
        if ob.name == "LP_Body":
            reg = np.empty(len(ob.data.polygons), np.int32)
            ob.data.attributes["region"].data.foreach_get("value", reg)
            head = np.repeat(reg == HEAD, 4)
            uv[head] *= 1.25
        set_uv(ob, uv)
    select(*obs)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, rotate_method="ANY", scale=True, margin_method="FRACTION", margin=.0035, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")
    lo, hi = np.min([uv_array(o).min(0) for o in obs], 0), np.max([uv_array(o).max(0) for o in obs], 0)
    hits = coverage(obs)
    np.save(os.path.join(BUILD, "coverage.npy"), hits)
    print(f"[4] UV range {lo.round(3)} to {hi.round(3)}, texture used {np.mean(hits > 0):.0%}, overlapping pixels {np.sum(hits > 1)}")
    save("4_uv")


if __name__ == "__main__":
    run()
