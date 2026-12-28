"""Stage 7: write Shades.blend and Shades.glb, then open the GLB again and compare it with the original."""
import json, shutil, struct
import numpy as np
from common import *


def bounds():
    bpy.context.view_layer.update()
    P = [np.array([o.matrix_world @ v.co for v in o.data.vertices]) for o in bpy.data.objects if o.type == "MESH"]
    P = np.vstack(P)
    return P.min(0), P.max(0)


def run():
    glb = os.path.join(OUT, "Shades.glb")
    load("6_export")
    obs = [o for o in bpy.data.objects if o.type == "MESH"]
    want = bounds(), sum(tris(o) for o in obs), len(obs)
    select(*[o for o in bpy.data.objects if o.type in ("MESH", "EMPTY")])
    bpy.ops.export_scene.gltf(filepath=glb, export_format="GLB", use_selection=True, export_yup=True, export_apply=True, export_image_format="AUTO",
                              export_tangents=False, export_animations=False, export_cameras=False, export_lights=False, export_vertex_color="NONE",
                              export_draco_mesh_compression_enable=False, export_extras=False)
    raw = open(glb, "rb").read()
    head = json.loads(raw[20:20 + struct.unpack("<I", raw[12:16])[0]])
    reset()
    bpy.ops.import_scene.gltf(filepath=glb)
    got = [o for o in bpy.data.objects if o.type == "MESH"]
    (a, b), (c, d) = want[0], bounds()
    assert np.abs(a - c).max() < 1e-4 and np.abs(b - d).max() < 1e-4, "the GLB has a different size"
    assert len(got) == want[2] and abs(sum(tris(o) for o in got) - want[1]) < want[1] * .002, (len(got), want[2], sum(tris(o) for o in got), want[1])
    assert all(o.data.materials and o.data.materials[0] for o in got), "a piece lost its material"
    print(f"[7] Shades.glb: {len(raw) / 1e6:.1f} MB, {want[1]:,} triangles, {want[2]} pieces, {len(head['materials'])} materials, {len(head['images'])} images, reopened OK")
    load("6_scene")
    for im in bpy.data.images:
        if im.source == "FILE" and im.filepath:
            im.filepath = "//textures/" + os.path.basename(bpy.path.abspath(im.filepath))
    bpy.ops.wm.save_as_mainfile(filepath=os.path.join(OUT, "Shades.blend"), compress=True, relative_remap=False)
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, "Shades.blend"))
    for im in bpy.data.images:
        if im.source == "FILE":
            assert os.path.exists(bpy.path.abspath(im.filepath)) and im.size[0] > 0, im.filepath
    print(f"[7] Shades.blend: {os.path.getsize(os.path.join(OUT, 'Shades.blend')) / 1e6:.1f} MB, all {len(bpy.data.images)} pictures found")


if __name__ == "__main__":
    run()
