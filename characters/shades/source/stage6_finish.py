"""Stage 6, finishing: ink outlines, light and cameras like in the pictures, then the files."""
import numpy as np
from common import *
from stage2_sculpt import Clay

LIFT = .224                                    # so the bust stands on Z = 0


# ------------------------------------------------------------ ink outlines
def ink_material(name, colour):
    """Shows only the far side of the shell, so just a dark rim peeks out around the model."""
    m = material(name, colour, 1.0)
    m.node_tree.nodes["Principled BSDF"].inputs["Specular IOR Level"].default_value = 0
    m.use_backface_culling = True
    return m


def see_through(m):
    nt = m.node_tree
    out = next(n for n in nt.nodes if n.type == "OUTPUT_MATERIAL")
    c = nt.nodes["Principled BSDF"].inputs["Base Color"].default_value[:]
    geo, mix, em, tr = (nt.nodes.new(k) for k in ("ShaderNodeNewGeometry", "ShaderNodeMixShader", "ShaderNodeEmission", "ShaderNodeBsdfTransparent"))
    em.inputs[0].default_value = c
    nt.links.new(geo.outputs["Backfacing"], mix.inputs[0]); nt.links.new(em.outputs[0], mix.inputs[1]); nt.links.new(tr.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])


def outline(ob, width, mat, detail=1.):
    """A copy of the object, a hair bigger and turned inside out."""
    c = Clay(ob)
    faces = [list(p.vertices)[::-1] for p in ob.data.polygons]
    if ob.vertex_groups.get("inside"):                                  # no outline inside the mouth
        k = ob.vertex_groups["inside"].index
        inside = np.array([any(g.group == k and g.weight > .5 for g in q.groups) for q in ob.data.vertices])
        faces = [f for f in faces if not inside[f].all()]
    n = c.smooth(c.n, 2)
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-9)
    w = np.full(len(c.v), width * 1e-3)
    if "Skin" in ob.name:                                               # a finer line around the nose wings, or they look like piercings
        d = np.linalg.norm(c.v * [[1, 1, 1]] * np.where(c.v[:, :1] < 0, [[-1, 1, 1]], [[1, 1, 1]]) - [.0195, -.066, .080], axis=1)
        w *= 1 - .8 * smooth(.014, .007, d)
    o = mesh(ob.name.replace("SM_", "INK_"), c.v + n * w[:, None], faces, "COL_Ink")
    if detail < 1:
        q = o.modifiers.new("Lighter", "DECIMATE"); q.ratio = detail
        select(o); bpy.ops.object.modifier_apply(modifier=q.name)
    o.data.materials.append(mat)
    for k in ("visible_shadow", "visible_diffuse", "visible_glossy", "visible_transmission"):
        setattr(o, k, False)
    return o


# ------------------------------------------------------------ light and cameras
def studio():
    s = bpy.context.scene
    w = bpy.data.worlds.get("WLD_Studio") or bpy.data.worlds.new("WLD_Studio")
    s.world = w
    w.use_nodes = True
    nt = w.node_tree
    nt.nodes.clear()
    N = lambda k: nt.nodes.new(k)
    out, mix, lp, light, back, ramp, tc, sep = (N(k) for k in ("ShaderNodeOutputWorld", "ShaderNodeMixShader", "ShaderNodeLightPath", "ShaderNodeBackground",
                                                             "ShaderNodeBackground", "ShaderNodeValToRGB", "ShaderNodeTexCoord", "ShaderNodeSeparateXYZ"))
    light.inputs[0].default_value, light.inputs[1].default_value = (*srgb("#E6E1DC"), 1), .85
    ramp.color_ramp.elements[0].color, ramp.color_ramp.elements[1].color = (*srgb("#DDD6C9"), 1), (*srgb("#A89F95"), 1)
    ramp.color_ramp.elements[0].position, ramp.color_ramp.elements[1].position = .1, .85
    nt.links.new(tc.outputs["Window"], sep.inputs[0]); nt.links.new(sep.outputs[1], ramp.inputs[0]); nt.links.new(ramp.outputs[0], back.inputs[0])
    nt.links.new(lp.outputs["Is Camera Ray"], mix.inputs[0]); nt.links.new(light.outputs[0], mix.inputs[1]); nt.links.new(back.outputs[0], mix.inputs[2])
    nt.links.new(mix.outputs[0], out.inputs[0])
    aim_at = Vector((0, .01, LIFT + .11))
    for n, loc, e, size, c in (("Key", (-.55, -1.05, .75), 10, .55, "#FFF6EC"), ("Fill", (.95, -.9, .25), 3.6, 1.0, "#F4F3FF"),
                               ("Sun", (-.85, .55, .50), 17, .22, "#FFD9AE"), ("Rim", (.8, .75, .55), 5, .4, "#E4E9FF")):
        l = bpy.data.lights.new("LGT_" + n, "AREA")
        l.energy, l.size, l.color = e, size, srgb(c)
        o = bpy.data.objects.new("LGT_" + n, l)
        o.location = Vector(loc) + Vector((0, 0, LIFT + .11))
        o.rotation_euler = (aim_at - o.location).to_track_quat("-Z", "Y").to_euler()
        collection("COL_Lights").objects.link(o)
    s.view_settings.view_transform = "Khronos PBR Neutral"
    s.view_settings.exposure = 0
    s.cycles.transparent_max_bounces = 24
    s.cycles.max_bounces = 6


def cameras():
    for n, v in (("CAM_Front", "front"), ("CAM_Side", "side")):
        camera(n, v).location.z += LIFT
    t = (0, .012, LIFT + .014)
    aim("CAM_Hero", 27, LIFT + .09, 1.9, t, 95)
    aim("CAM_HeroRight", -38, LIFT + .11, 1.9, t, 95)
    aim("CAM_Back", 152, LIFT + .13, 1.9, t, 95)
    bpy.context.scene.camera = bpy.data.objects["CAM_Hero"]


def run():
    load("5_wear")
    brown, black = ink_material("MAT_Ink_Skin", "#32160E"), ink_material("MAT_Ink_Dark", "#0F0B0C")
    D = bpy.data.objects
    model = [o for o in D if o.type == "MESH"]
    ink = [outline(D["SM_Head_Skin"], .85, brown, .3), outline(D["SM_Head_HairLocks"], .55, black, .5),
           outline(D["SM_Glasses_Frame"], .38, black, .5), outline(D["SM_Glasses_Tips"], .38, black, .6),
           outline(D["SM_Shirt_Body"], .9, black, .35), outline(D["SM_Shirt_Collar"], .9, black, .6)]
    root = bpy.data.objects.new("Shades", None)
    collection("COL_Head").objects.link(root)
    root.empty_display_size = .05
    root.location.z = LIFT
    for o in model + ink:
        o.parent = root
    studio(); cameras()
    for c in ("COL_ClayLights",):
        if bpy.data.collections.get(c):
            bpy.data.collections.remove(bpy.data.collections[c])
    bpy.ops.outliner.orphans_purge(do_recursive=True)
    print(f"[6] model: {sum(tris(o) for o in model):,} triangles, outlines: {sum(tris(o) for o in ink):,}")
    save("6_export")                            # plain materials, for the exporter
    see_through(brown); see_through(black)
    save("6_scene")


if __name__ == "__main__":
    run()
