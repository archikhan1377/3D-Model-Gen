"""Stage 5, texture-workflow: copy the sculpt's detail and colour into textures.

T_Pip_BC   base colour
T_Pip_N    normal map (OpenGL style: green points up)
T_Pip_ORM  red = ambient occlusion, green = roughness, blue = metallic"""
import os, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *

TEXTURES = os.path.join(OUT, "textures")
# pieces in one group are far enough apart that their bakes cannot hit each other
GROUPS = [["Body"], ["Hat", "Basket", "L_Eye", "R_Eye", "TailA"], ["Wrap", "Moss"], ["TailB", "ShroomA", "L_Brow", "R_Brow"],
          ["Knot", "ShroomB"], ["ShroomC"], ["L_Lid", "R_Lid"]]


def bake_material():
    m = bpy.data.materials.new("MAT_Bake")
    m.use_nodes = True
    nt = m.node_tree
    nt.nodes.clear()
    out, em, at = nt.nodes.new("ShaderNodeOutputMaterial"), nt.nodes.new("ShaderNodeEmission"), nt.nodes.new("ShaderNodeAttribute")
    nt.links.new(at.outputs["Color"], em.inputs["Color"]); nt.links.new(em.outputs[0], out.inputs[0])
    return m, at


def grow(a, mask, px):
    """Spread colours past the edge of each island so seams stay hidden."""
    a, mask = a.copy(), mask.copy()
    for _ in range(px):
        acc, cnt = np.zeros_like(a), np.zeros(mask.shape, np.float32)
        for dy, dx in ((0, 1), (0, -1), (1, 0), (-1, 0), (1, 1), (1, -1), (-1, 1), (-1, -1)):
            m = np.roll(mask, (dy, dx), (0, 1))
            acc += np.roll(a, (dy, dx), (0, 1)) * m[..., None]; cnt += m
        new = ~mask & (cnt > 0)
        a[new] = acc[new] / cnt[new][:, None]
        mask |= new
    return a


SETTINGS = {"BC": (TEX, 6), "Surf": (TEX, 4), "N": (TEX, 6), "AO": (TEX // 2, 48)}      # size, samples


def bake(kinds):
    """Bake some of the maps and leave them in the build folder."""
    t0 = time.time()
    load("4_uv")
    s = bpy.context.scene
    s.render.engine, s.cycles.device = "CYCLES", "CPU"
    s.render.use_persistent_data = True
    high = {o.name[3:]: o for o in collection("COL_HighPoly").objects}
    low = {o.name[3:]: o for o in collection("COL_LowPoly").objects}
    mat, attr = bake_material()
    for o in high.values():
        o.data.materials.clear(); o.data.materials.append(mat)
    target = bpy.data.materials.new("MAT_Target"); target.use_nodes = True
    node = target.node_tree.nodes.new("ShaderNodeTexImage"); target.node_tree.nodes.active = node
    b = s.render.bake
    b.use_selected_to_active, b.use_cage, b.cage_extrusion, b.max_ray_distance, b.margin, b.use_clear = True, False, .009, .022, 0, False
    joined = []
    for g in GROUPS:                                      # one temporary object per group
        obs = [low[n] for n in g]
        copies = []
        for o in obs:
            c = o.copy(); c.data = o.data.copy(); collection("COL_Bake").objects.link(c); copies.append(c)
        select(*copies)
        if len(copies) > 1:
            bpy.ops.object.join()
        c = bpy.context.object
        c.data.materials.clear(); c.data.materials.append(target)
        joined.append(c)
    for o in [*low.values(), *joined]:
        o.hide_render = True

    for kind in kinds:
        size, spp = SETTINGS[kind]
        full, seen = np.zeros((size, size, 4), np.float32), np.zeros((size, size), bool)
        attr.attribute_name = {"BC": "Col"}.get(kind, "Surf")
        s.cycles.samples = spp
        for g, lo in zip(GROUPS, joined):
            alone = kind != "AO" or "L_Lid" in g             # lids rest inside the head, so shade them on their own
            for n, o in high.items():
                o.hide_render = alone and n not in g
            im = bpy.data.images.new("bake", size, size, alpha=True, float_buffer=True)
            im.colorspace_settings.name = "Non-Color"
            im.generated_color = (0, 0, 0, 0)
            node.image = im
            lo.hide_render = False
            select(lo, *[high[n] for n in g])
            bpy.ops.object.bake(type={"N": "NORMAL", "AO": "AO"}.get(kind, "EMIT"))
            lo.hide_render = True
            a = np.empty(size * size * 4, np.float32); im.pixels.foreach_get(a)
            a = a.reshape(size, size, 4); m = a[..., 3] > .5
            full[m & ~seen] = a[m & ~seen]; seen |= m
            bpy.data.images.remove(im)
        used = np.load(os.path.join(BUILD, "coverage.npy")).mean()
        assert abs(seen.mean() - used) < .03, f"{kind} covers {seen.mean():.0%}, the UV layout covers {used:.0%}"
        done = grow(full[..., :3], seen, 16 if size == TEX else 8)
        done[done.sum(-1) == 0] = {"N": (.5, .5, 1), "AO": (1, 1, 1)}.get(kind, (.3, .3, .3))
        np.save(os.path.join(BUILD, f"bake_{kind}.npy"), done.astype(np.float32))
        print(f"[5] baked {kind} at {size}px, {seen.mean():.0%} covered, {time.time() - t0:.0f}s so far")


def run():
    """Three bakes at once (about 9 GB of memory in total), then pack the results."""
    jobs = [subprocess.Popen([sys.executable, os.path.abspath(__file__), *k]) for k in (("BC", "Surf"), ("N",), ("AO",))]
    assert not any([j.wait() for j in jobs]), "a bake failed"
    pack()


def pack():
    maps = {k: np.load(os.path.join(BUILD, f"bake_{k}.npy")) for k in SETTINGS}
    load("4_uv")
    ao = maps["AO"][..., 0]
    ao = np.repeat(np.repeat(ao, 2, 0), 2, 1)
    for ax in (0, 1):                                       # soften the doubled-up pixels
        ao = (np.roll(ao, 1, ax) + 2 * ao + np.roll(ao, -1, ax)) / 4
    # lids were baked tucked inside the head, so give them the same shade as the skin around the eyes
    from pip_parts import eye_frame
    from stage4_uv import coverage, uv_array
    low = {o.name[3:]: o for o in collection("COL_LowPoly").objects}
    body = low["Body"]
    v = np.empty(len(body.data.loops), np.int32); body.data.loops.foreach_get("vertex_index", v)
    d = np.linalg.norm(coords(body)[v] - eye_frame(1)[0], axis=1)
    near = uv_array(body)[(d > .042) & (d < .058)]
    shade = np.median(ao[(near[:, 1] * TEX).astype(int), (near[:, 0] * TEX).astype(int)])
    lids = np.repeat((coverage([low["L_Lid"], low["R_Lid"]], TEX) > 0)[..., None], 3, -1).astype(np.float32)
    ao[grow(lids, lids[..., 0] > 0, 8)[..., 0] > 0] = shade
    print(f"[5] eyelid shade set to {shade:.2f}")
    orm = np.stack([np.clip(ao, 0, 1) ** .8, maps["Surf"][..., 0], maps["Surf"][..., 1]], -1)
    bc = np.clip(maps["BC"], 0, 1)
    bc = np.where(bc <= .0031308, bc * 12.92, 1.055 * bc ** (1 / 2.4) - .055)
    os.makedirs(TEXTURES, exist_ok=True)
    for name, a in (("BC", bc), ("N", maps["N"]), ("ORM", orm)):
        im = bpy.data.images.new(f"T_Pip_{name}", TEX, TEX, alpha=False)
        im.colorspace_settings.name = "sRGB" if name == "BC" else "Non-Color"
        im.pixels.foreach_set(np.concatenate([a, np.ones((TEX, TEX, 1))], -1).astype(np.float32).ravel())
        im.filepath_raw, im.file_format = os.path.join(TEXTURES, f"T_Pip_{name}.png"), "PNG"
        im.save()
    load("4_uv")
    finish()


def finish():
    """Keep only the game mesh: join pieces into five objects sharing one material."""
    from pip_parts import PARTS
    for o in list(collection("COL_HighPoly").objects):
        bpy.data.objects.remove(o)
    owner = {"LP_" + p["part"]: p for p in PARTS}
    m = game_material()
    groups = {}
    for o in list(collection("COL_LowPoly").objects):
        p = owner.get(o.name)
        o.hide_render = False
        o.data.materials.clear(); o.data.materials.append(m)
        if p:
            vg = o.vertex_groups.new(name=p["bone"])         # rigid pieces: remember which bone moves them
            vg.add(range(len(o.data.vertices)), 1.0, "REPLACE")
        groups.setdefault(p["ob"] if p else "Body", []).append(o)
    export = collection("COL_Export")
    for name, obs in groups.items():
        select(*obs)
        if len(obs) > 1:
            bpy.ops.object.join()
        o = bpy.context.object
        o.name = o.data.name = f"SM_Char_Pip_{name}"
        for c in list(o.users_collection):
            c.objects.unlink(o)
        export.objects.link(o)
    for c in ("COL_HighPoly", "COL_LowPoly", "COL_Bake"):
        if bpy.data.collections.get(c):
            bpy.data.collections.remove(bpy.data.collections[c])
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    save("5_texture")


def game_material():
    m = bpy.data.materials.new("MAT_Char_Pip")
    m.use_nodes = True
    m.use_backface_culling = True
    nt = m.node_tree
    bsdf = nt.nodes["Principled BSDF"]
    tex = {}
    for i, k in enumerate(("BC", "ORM", "N")):
        n = nt.nodes.new("ShaderNodeTexImage"); n.location = (-700, 300 - 300 * i)
        old = bpy.data.images.get(f"T_Pip_{k}")
        if old:
            bpy.data.images.remove(old)
        n.image = bpy.data.images.load(os.path.join(TEXTURES, f"T_Pip_{k}.png"))
        n.image.name = f"T_Pip_{k}"
        n.image.colorspace_settings.name = "sRGB" if k == "BC" else "Non-Color"
        tex[k] = n
    sep, nm = nt.nodes.new("ShaderNodeSeparateColor"), nt.nodes.new("ShaderNodeNormalMap")
    sep.location, nm.location = (-350, 0), (-350, -300)
    nt.links.new(tex["BC"].outputs[0], bsdf.inputs["Base Color"])
    nt.links.new(tex["ORM"].outputs[0], sep.inputs[0])
    nt.links.new(sep.outputs[1], bsdf.inputs["Roughness"]); nt.links.new(sep.outputs[2], bsdf.inputs["Metallic"])
    nt.links.new(tex["N"].outputs[0], nm.inputs["Color"]); nt.links.new(nm.outputs[0], bsdf.inputs["Normal"])
    g = bpy.data.node_groups.new("glTF Material Output", "ShaderNodeTree")     # the glTF exporter looks for this name
    g.interface.new_socket("Occlusion", socket_type="NodeSocketFloat")
    gn = nt.nodes.new("ShaderNodeGroup"); gn.node_tree = g; gn.location = (0, -400)
    nt.links.new(sep.outputs[0], gn.inputs["Occlusion"])
    return m


if __name__ == "__main__":
    bake(sys.argv[1:]) if len(sys.argv) > 1 else run()
