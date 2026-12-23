"""Render the film to still images. Stop and restart it whenever you like: finished frames are skipped.

    python render.py fight.blend frames/              everything (about 100 minutes on 4 processor cores)
    python render.py fight.blend frames/ 270 290      only some frames

Frames are done coarse to fine (every 16th first), so problems show up early.
Two copies can run side by side: each frame is claimed by whoever gets there first."""
import os, sys, time
import bpy

blend, out = os.path.abspath(sys.argv[1]), os.path.abspath(sys.argv[2])
os.makedirs(out, exist_ok=True)
bpy.ops.wm.open_mainfile(filepath=blend)
s = bpy.context.scene
a, b = (int(x) for x in sys.argv[3:5]) if len(sys.argv) > 4 else (s.frame_start, s.frame_end)
todo, seen = [], set()
for step in (16, 8, 4, 2, 1):
    todo += [f for f in range(a, b + 1) if (f - 1) % step == 0 and f not in seen and not seen.add(f)]
for f in todo:
    done, claim = f"{out}/{f:04d}.png", f"{out}/{f:04d}.claim"
    if os.path.exists(done):
        continue
    try:
        if os.path.exists(claim) and time.time() - os.path.getmtime(claim) > 300:       # left behind by a stopped run
            os.remove(claim)
        os.close(os.open(claim, os.O_CREAT | os.O_EXCL))
    except FileExistsError:
        continue
    t = time.time()
    s.frame_set(f)
    s.render.filepath = f"{out}/{f:04d}.part.png"
    bpy.ops.render.render(write_still=True)
    os.replace(s.render.filepath, done)
    os.remove(claim)
    print(f"frame {f}: {time.time() - t:.1f} s", flush=True)
