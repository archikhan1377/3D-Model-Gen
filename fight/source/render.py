"""Renders film frames. python3 render.py <file.blend> <out folder> <first> <last> <step> <width>x<height>x<samples>
Frames that already exist are skipped, so it can be stopped and started again at any time."""
import os
import sys
import time
import bpy
import bl

src, out, a, b, step, size = sys.argv[1:7]
w, h, spp = map(int, size.split("x"))
bpy.ops.wm.open_mainfile(filepath=os.path.abspath(src))
sc = bpy.context.scene
lost = [i.filepath for i in bpy.data.images if i.source == "FILE" and not i.packed_file and not os.path.exists(bpy.path.abspath(i.filepath))]
if lost:                                                                # Blender would silently paint these bright pink
    sys.exit("missing pictures, stopping: " + ", ".join(lost[:5]))
bl.cycles(w, h, spp)
sc.cycles.max_bounces, sc.cycles.diffuse_bounces, sc.cycles.glossy_bounces = 3, 1, 2
sc.world.cycles.sampling_method = "NONE"
if "--threads" in sys.argv:
    sc.render.threads_mode, sc.render.threads = "FIXED", int(sys.argv[sys.argv.index("--threads") + 1])
if "--blur" in sys.argv:
    sc.render.use_motion_blur, sc.render.motion_blur_shutter = True, .45
sc.render.image_settings.file_format = "JPEG" if "--jpg" in sys.argv else "PNG"
sc.render.image_settings.quality = 96
ext = ".jpg" if "--jpg" in sys.argv else ".png"
os.makedirs(out, exist_ok=True)
t0, n = time.time(), 0
for f in range(int(a), int(b) + 1, int(step)):
    p = os.path.join(os.path.abspath(out), f"{f:04d}{ext}")
    if os.path.exists(p):
        continue
    open(p, "wb").close()                                               # claims the frame, so two renders can share the work
    sc.frame_set(f + 1)
    sc.render.filepath = p
    bpy.ops.render.render(write_still=True)
    n += 1
    print(f"frame {f}  {(time.time() - t0) / n:.2f} s each", flush=True)
