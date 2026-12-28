"""Stage 2, sculpting: split every face into 16 smaller ones, then use brushes to add what the base lacks:
nostrils, nose wings, cheekbones, laugh lines, lips, ear folds, neck muscles.

A brush stroke is drawn on a picture (in pixels), shot straight onto the 3D surface, and then pushes the skin in or out."""
import numpy as np
from scipy.spatial import cKDTree
from common import *
from mathutils.bvhtree import BVHTree
from base_mesh import BODY, base
from stage1_fit import EYE, EYE_R, laplacian, vertex_normals

BOTTOM = -.125                 # where the bust is cut off


class Clay:
    def __init__(self, ob):
        self.ob = ob
        self.v = coords(ob)
        ob.data.calc_loop_triangles()
        t = np.empty(len(ob.data.loop_triangles) * 3, np.int32)
        ob.data.loop_triangles.foreach_get("vertices", t)
        self.tri = t.reshape(-1, 3)
        e = np.empty(len(ob.data.edges) * 2, np.int32)
        ob.data.edges.foreach_get("vertices", e)
        self.edges = e.reshape(-1, 2)
        self.refresh()

    def refresh(self):
        self.n = vertex_normals(self.v, self.tri)
        self.bvh = BVHTree.FromPolygons(self.v.tolist(), self.tri.tolist())

    def smooth(self, x, times=10):
        """Average with the neighbours."""
        n = len(self.v)
        a, b = self.edges.T
        deg = np.bincount(a, minlength=n) + np.bincount(b, minlength=n)
        x = np.asarray(x, float)
        for _ in range(times):
            s = np.zeros_like(x)
            np.add.at(s, a, x[b]); np.add.at(s, b, x[a])
            x = .4 * x + .6 * (s / (deg[:, None] if x.ndim > 1 else deg))
        return x

    def shoot(self, view, pts):
        """Pixels on a picture -> points on the surface (left half of the head)."""
        out = []
        for px, py in spline(pts, max(40, len(pts) * 14)) if len(pts) > 1 else pts:
            if view == "front":
                x, z = front(px, py)
                hit = self.bvh.ray_cast((x, -1, z), (0, 1, 0))
            else:
                y, z = side(px, py)
                hit = self.bvh.ray_cast((1, y, z), (-1, 0, 0))
            if hit[0]:
                out.append(hit[0][:])
        return np.array(out)

    def distance(self, view, pts):
        p = self.shoot(view, pts)
        q = np.abs(self.v[:, :1]) * [[1, 0, 0]] + self.v * [[0, 1, 1]]           # both halves at once
        d, k = cKDTree(p).query(q)
        return d, k / max(len(p) - 1, 1)

    def stroke(self, view, pts, width, push, sharp=2., taper=True, along=None):
        """push > 0 builds clay up, push < 0 carves. Sizes in millimetres."""
        d, t = self.distance(view, pts)
        w = np.exp(-(d / (width * 1e-3)) ** sharp)
        if taper and len(pts) > 1:
            w *= smooth(0, .18, t) * smooth(1, .82, t) * .85 + .15
        way = self.n if along is None else np.broadcast_to(np.asarray(along, float), self.v.shape) * np.where(self.v[:, :1] < 0, [[-1, 1, 1]], [[1, 1, 1]])
        self.v = self.v + way * (w * push * 1e-3)[:, None]
        self.refresh()

    def crisp(self, mask, amount, times=8):
        """Exaggerate the folds that are already there."""
        self.v = self.v + (self.v - self.smooth(self.v, times)) * (mask * amount)[:, None]
        self.refresh()

    def relax(self, mask, times=3):
        self.v = self.v + (self.smooth(self.v, times) - self.v) * mask[:, None]
        self.refresh()


def sculpt(c):
    v = c.v
    ear = smooth(.069, .074, np.abs(v[:, 0])) * smooth(.012, .022, v[:, 1]) * (v[:, 1] < .085) * smooth(.045, .055, v[:, 2]) * smooth(.145, .135, v[:, 2])
    c.crisp(ear, 1.1, 14)
    c.stroke("side", [(866, 700), (860, 664), (874, 637), (905, 624), (934, 634), (950, 664), (952, 706), (938, 748)], 2.0, -1.9)      # groove inside the rim
    c.stroke("side", [(893, 652), (918, 676), (926, 712), (912, 752), (886, 776)], 2.6, 1.5)                                          # inner ridge
    c.stroke("side", [(880, 706), (898, 728), (884, 756)], 6.0, -2.4, taper=False)                                                    # the bowl
    c.stroke("side", [(858, 706), (862, 724)], 2.6, 1.2, taper=False)                                                                 # little flap in front of it
    # ---- nose: flat bridge with clear sides, round tip, wings with a groove around them
    c.stroke("front", [(627, 470), (629, 520), (631, 565)], 3.6, .9)
    c.stroke("front", [(645, 490), (648, 530), (650, 560)], 4.5, -.7)
    c.stroke("front", [(626, 588), (627, 598)], 4.5, 1.0, taper=False)
    c.stroke("front", [(640, 566), (643, 580), (641, 594)], 2.8, -.5)                 # between tip and wing
    c.stroke("front", [(652, 578), (659, 590), (655, 603)], 6.6, 1.7)                # wing
    c.stroke("front", [(648, 548), (655, 566)], 8.0, 1.1, taper=False)                 # the wing melts into the side of the nose
    c.stroke("front", [(670, 580), (677, 592), (674, 608)], 2.2, -.9)    # groove around the wing
    c.stroke("front", [(629, 607), (640, 604.5), (651, 607.5)], 2.0, -4.0, along=(0, -.35, -.9), taper=False)
    c.stroke("front", [(628, 610), (640, 606.5), (652, 609.5)], 1.7, -3.2, along=(0, -.2, -1), taper=False)
    # ---- mouth
    c.stroke("front", [(605, 640), (606, 658)], 1.6, .45)
    c.stroke("front", [(613.5, 636), (613.5, 656)], 2.8, -.55, taper=False)            # groove under the nose
    c.stroke("front", [(613.5, 673), (640, 671), (670, 671)], 2.4, .8)                # upper lip
    c.stroke("front", [(613.5, 695), (640, 693), (665, 687)], 3.0, 1.1)               # lower lip
    c.stroke("front", [(613.5, 710), (640, 709), (662, 702)], 1.8, -.7)               # edge under it
    c.stroke("front", [(707, 667), (712, 664)], 2.6, -.8, taper=False)               # corner
    c.stroke("front", [(716, 655), (722, 668), (718, 684)], 3.2, .7)
    # ---- cheeks
    c.stroke("front", [(676, 594), (694, 616), (712, 642), (722, 664)], 2.4, -.8)     # laugh line
    c.stroke("front", [(690, 590), (712, 612), (732, 645)], 7, .8)
    c.stroke("side", [(560, 705), (640, 692), (720, 684), (800, 680)], 11, 1.7)      # cheekbone
    c.stroke("side", [(770, 760), (700, 815), (630, 880)], 19, -2.6)                  # hollow under it
    # ---- brow and eyes
    c.stroke("front", [(645, 415), (680, 402), (730, 398), (770, 415)], 6, 1.2)
    c.stroke("front", [(662, 452), (700, 446), (740, 452), (756, 464)], 1.5, -.9)     # fold above the eyelid
    c.stroke("front", [(672, 494), (700, 503), (735, 497)], 2.4, -.7)                 # bag under the eye
    c.stroke("side", [(640, 480), (650, 540), (640, 600)], 11, -1.4)                  # temple
    # ---- jaw and chin
    c.stroke("side", [(822, 850), (806, 905), (775, 950), (700, 1000), (600, 1040)], 3.5, .9)
    c.stroke("side", [(790, 985), (720, 1025), (650, 1058)], 6, -1.2)
    c.stroke("front", [(613.5, 775)], 9, .8)
    # ---- neck
    c.stroke("side", [(870, 880), (830, 1010), (770, 1130), (715, 1230)], 7, 2.6)
    c.stroke("side", [(790, 1010), (735, 1110), (695, 1200)], 6, -1.6)
    c.stroke("side", [(960, 930), (930, 1060), (890, 1180)], 7, 1.2)
    c.stroke("front", [(613.5, 868), (613.5, 885)], 6, 1.8, taper=False)              # Adam's apple
    lips = np.exp(-((v[:, 2] - front(0, 682)[1]) / .011) ** 2) * (np.abs(v[:, 0]) < .036) * (v[:, 1] < -.035)
    nose = smooth(.030, .020, np.abs(v[:, 0])) * smooth(.058, .066, v[:, 2]) * smooth(.125, .1, v[:, 2]) * (v[:, 1] < -.05)
    c.crisp(np.clip(lips * .5 + nose * .5, 0, 1), .7, 6)
    c.relax(np.clip(1 - ear - lips - nose, 0, 1) * .5, 2)
    cheek = smooth(.03, .042, np.abs(v[:, 0])) * smooth(-.045, -.035, v[:, 1]) * smooth(.03, .02, v[:, 1]) * smooth(.02, .035, v[:, 2]) * smooth(.118, .105, v[:, 2])
    c.relax(cheek * (1 - ear), 40)


def eyeballs():
    """Two balls with a slightly bulging clear front."""
    obs = []
    for s, n in ((1, "L"), (-1, "R")):
        nu, nv = 48, 32
        a = np.linspace(0, np.pi, nv + 1)[1:-1]                      # from the front of the eye to the back
        r = np.full(len(a), EYE_R * .965) + EYE_R * .07 * smooth(.62, .30, a)
        u = np.linspace(0, 2 * np.pi, nu, endpoint=False)
        ring = lambda R, A: np.stack([R * np.sin(A) * np.cos(u), np.full(nu, -R * np.cos(A)), R * np.sin(A) * np.sin(u)], -1)
        V = np.vstack([ring(R, A) for R, A in zip(r, a)] + [[[0, -EYE_R * 1.035, 0]], [[0, EYE_R * .965, 0]]])
        F, UV = [], []
        for i in range(len(a) - 1):
            for j in range(nu):
                F.append([i * nu + j, (i + 1) * nu + j, (i + 1) * nu + (j + 1) % nu, i * nu + (j + 1) % nu])
        m = len(a) * nu
        F += [[m, j, (j + 1) % nu] for j in range(nu)] + [[m + 1, (len(a) - 1) * nu + (j + 1) % nu, (len(a) - 1) * nu + j] for j in range(nu)]
        ang = np.arctan2(np.hypot(V[:, 0], V[:, 2]), -V[:, 1]) / np.pi
        th = np.arctan2(V[:, 2], V[:, 0])
        uv = np.stack([.5 + .5 * ang * np.cos(th), .5 + .5 * ang * np.sin(th)], -1)
        for f in F:
            UV += [uv[k] for k in f]
        ob = mesh("SM_Head_Eye_" + n, V + EYE * [s, 1, 1], F, uvs=UV)
        obs.append(ob)
    return obs


def ear_points(raw):
    """Which base points belong to the ears themselves, without the skin around them."""
    skin = {12351, 12360, 12347, 12366, 12342, 12333, 12332, 12324, 12362, 12352, 12364, 12336, 12335, 12356, 12353}
    left = [i for i in (*range(12011, 12147), *range(12163, 12371)) if i not in skin and raw[i, 0] > .055]
    m = np.zeros(len(raw), bool)
    m[left] = True
    m[cKDTree(raw[:BODY]).query(raw[left] * [-1, 1, 1])[1]] = True
    return m


def unwrap(ob, old_uv, raw):
    """Cut the skin along hidden places (back of the head, around the ears, inside mouth and eyes) and flatten it."""
    me = ob.data
    ids = np.load(os.path.join(BUILD, "2_base_ids.npy"))
    p = raw[ids]
    k = p[:, 2].max()
    earth = np.array([(np.abs(p[list(f.vertices), 0]) > .0672).all() and .075 < k - p[list(f.vertices), 2].mean() < .185
                      and -.075 < p[list(f.vertices), 1].mean() - (-.04) < .06 for f in me.polygons])
    g = ob.vertex_groups.new(name="ear")
    g.add(np.flatnonzero(ear_points(raw)[ids]).tolist(), 1., "REPLACE")
    eyes = [EYE * [s_, 1, 1] for s_ in (1, -1)]
    co = coords(ob)
    inner = np.array([min(np.linalg.norm(co[list(f.vertices)].mean(0) - e) for e in eyes) < EYE_R * 1.04 for f in me.polygons])
    corner = {}
    for f in me.polygons:
        for li, vi in zip(f.loop_indices, f.vertices):
            corner[f.index, vi] = tuple(np.round(old_uv[li], 5))
    sides = {}
    for f in me.polygons:
        for e in f.edge_keys:
            sides.setdefault(e, []).append(f.index)
    for e in me.edges:
        fs = sides.get(e.key, [])
        a, b = e.vertices
        cut = len(fs) == 2 and (any(corner[fs[0], q] != corner[fs[1], q] for q in (a, b)) or earth[fs[0]] != earth[fs[1]] or inner[fs[0]] != inner[fs[1]])
        e.use_seam = bool(cut)
    select(ob)
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.unwrap(method="ANGLE_BASED", margin=.004)
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.minimize_stretch(fill_holes=False, blend=0, iterations=400)
    bpy.ops.uv.average_islands_scale()
    bpy.ops.object.mode_set(mode="OBJECT")
    # islands: hidden ones get shrunk, the ears get enlarged
    parent = list(range(len(me.polygons)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]; i = parent[i]
        return i
    for e in me.edges:
        fs = sides.get(e.key, [])
        if len(fs) == 2 and not e.use_seam:
            parent[root(fs[0])] = root(fs[1])
    lay = me.uv_layers.active
    uv = np.empty(len(me.loops) * 2, np.float32); lay.data.foreach_get("uv", uv); uv = uv.reshape(-1, 2)
    groups = {}
    for f in me.polygons:
        groups.setdefault(root(f.index), []).append(f.index)
    for g in groups.values():
        loops = np.concatenate([list(me.polygons[i].loop_indices) for i in g])
        mouth = 300 < len(g) < 700 and not earth[g].any() and co[me.polygons[g[0]].vertices[0], 2] > 0
        if mouth:
            q = ob.vertex_groups.new(name="inside")
            q.add(sorted({int(i) for f in g for i in me.polygons[f].vertices}), 1., "REPLACE")
        hidden = inner[g].mean() > .5 or (len(g) < 700 and not earth[g].any() and np.abs(co[me.polygons[g[0]].vertices[0], 0]) < .05 and co[me.polygons[g[0]].vertices[0], 2] > 0)
        size = .3 if hidden else 1.35 if earth[g].mean() > .5 else 1 if len(g) > 1000 else .62
        mid = uv[loops].mean(0)
        uv[loops] = mid + (uv[loops] - mid) * size
        print(f"    island of {len(g)} faces, scale {size}")
    lay.data.foreach_set("uv", uv.ravel())
    bpy.ops.object.mode_set(mode="EDIT")
    bpy.ops.mesh.select_all(action="SELECT")
    bpy.ops.uv.select_all(action="SELECT")
    bpy.ops.uv.pack_islands(rotate=True, scale=True, margin=.004, shape_method="CONCAVE")
    bpy.ops.object.mode_set(mode="OBJECT")


def run():
    d = np.load(os.path.join(BUILD, "1_fit.npz"))
    v = d["v"]
    _, faces, vt, ft, _ = base()
    keep = [i for i, f in enumerate(faces) if max(f) < BODY and v[f][:, 2].min() > BOTTOM and np.abs(v[f][:, 0]).max() < .15]
    used = np.unique(np.concatenate([faces[i] for i in keep]))
    new = np.full(len(v), -1); new[used] = np.arange(len(used))
    F = [[new[k] for k in faces[i]] for i in keep]
    uv = np.concatenate([vt[ft[i]] for i in keep])
    reset()
    ob = mesh("SM_Head_Skin", v[used], F, uvs=uv)
    np.save(os.path.join(BUILD, "2_base_ids.npy"), used)
    from base_mesh import human
    from stage1_fit import RACE, TARGETS
    unwrap(ob, uv, human(RACE, TARGETS))
    m = ob.modifiers.new("Subdivision", "SUBSURF")
    m.levels = m.render_levels = 2
    m.uv_smooth = "PRESERVE_BOUNDARIES"
    select(ob)
    bpy.ops.object.modifier_apply(modifier=m.name)
    c = Clay(ob)
    sculpt(c)
    set_coords(ob, c.v)
    ob.data.materials.append(material("MAT_Skin", "#C48C66", .5))
    eyeballs()
    print(f"[2] skin: {tris(ob):,} triangles")
    save("2_sculpt")


if __name__ == "__main__":
    run()
