"""Saves one tidy, self-contained Blender file to open and play with. python3 pack.py   -> ../Fight.blend"""
import os
import bpy
from rig import BUILD

bpy.ops.wm.open_mainfile(filepath=os.path.join(BUILD, "fight.blend"))
for im in list(bpy.data.images):
    if im.source != "FILE":
        continue
    if max(im.size) > 2048:                                              # huge pictures only make the file heavy
        im.scale(im.size[0] * 2048 // max(im.size), im.size[1] * 2048 // max(im.size))
    im.pack()
same = {}
for im in list(bpy.data.images):                                         # both fighters load some of the same pictures: keep one copy
    key = (im.filepath, im.colorspace_settings.name)
    if im.source == "FILE" and im.filepath:
        if key in same:
            im.user_remap(same[key])
        else:
            same[key] = im
bpy.ops.outliner.orphans_purge(do_recursive=True)
sc = bpy.context.scene
sc.cycles.samples, sc.frame_current = 32, 61
out = os.path.abspath(os.path.join(BUILD, "..", "Fight.blend"))
bpy.ops.wm.save_as_mainfile(filepath=out, compress=True)
lost = [i.name for i in bpy.data.images if i.source == "FILE" and not i.packed_file]
print("saved", out, f"{os.path.getsize(out) / 1e6:.0f} MB, pictures left outside the file: {lost}")
