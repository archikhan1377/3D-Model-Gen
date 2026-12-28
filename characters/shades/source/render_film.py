"""Renders the short film shades_talk.mp4: he says his line, then peeks over his sunglasses.
python render_film.py            everything (about 15 minutes on 4 cores)
python render_film.py 0 2        only every 2nd frame starting at 0, for sharing the work between two runs"""
import subprocess, sys
import numpy as np
from common import *
from stage6_finish import LIFT
from stage8_perform import FPS, VOICE, curves

W, H, SAMPLES, MELT, RATE = 648, 810, 8, .45, 24                 # picture size, quality, seconds of overlap between the clips, frames per second
FRAMES = os.path.join(BUILD, "film")


def sample(act, frame):
    return {(c.data_path, c.array_index): c.evaluate(frame) for c in curves(act)}


def pose(rig, values):
    for (path, i), v in values.items():
        if path.startswith('["'):
            rig[path[2:-2]] = float(np.clip(v, 0, 1))
        else:
            bone, what = path.split('"')[1], path.rsplit(".", 1)[1]
            q = getattr(rig.pose.bones[bone], what); q[i] = v
            setattr(rig.pose.bones[bone], what, q)
    rig.update_tag()
    bpy.context.view_layer.update()


def run(first=0, step=1, only=None):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, "Shades.blend"))
    os.makedirs(FRAMES, exist_ok=True)
    s, rig = bpy.context.scene, bpy.data.objects["RIG_Shades"]
    a, b = bpy.data.actions["AN_Shades_Talk"], bpy.data.actions["AN_Shades_Peek"]
    rig.animation_data.action = None
    cut = a.frame_end - MELT * FPS
    total = int((cut + b.frame_end) / FPS * RATE) + 1
    s.render.use_persistent_data = True
    s.render.image_settings.file_format = "PNG"
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.glossy_bounces, s.cycles.transparent_max_bounces = 3, 1, 2, 10      # quicker light
    s.cycles.denoising_quality = s.cycles.denoising_prefilter = "FAST"
    bpy.data.materials["MAT_Skin"].node_tree.nodes["Principled BSDF"].inputs["Subsurface Weight"].default_value = 0
    for i in only or range(first, total, step):
        f = i / RATE * FPS
        v = sample(a, min(f, a.frame_end))
        if f >= cut:
            w, u = float(smooth(0, MELT * FPS, f - cut)), sample(b, f - cut)
            v = {k: v[k] * (1 - w) + u[k] * w for k in v}
        pose(rig, v)
        t = i / total                                            # the camera drifts in slowly
        cam = aim("CAM_Film", 17 - 9 * t, LIFT + .085, 1.62 - .30 * float(smooth(.45, .75, t)), (0, -.01, LIFT + .062 + .018 * float(smooth(.45, .75, t))), 100)
        shoot(os.path.join(FRAMES, f"{i:04d}.png"), cam, (W, H), SAMPLES)
    return total


def join():
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(RATE), "-i", os.path.join(FRAMES, "%04d.png"), "-i", os.path.join(VOICE, "line.wav"),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-shortest", "-movflags", "+faststart",
                    os.path.join(OUT, "shades_talk.mp4")], check=True)


if __name__ == "__main__":
    if sys.argv[1:] == ["join"]:
        join()
    elif len(sys.argv) > 2:
        run(int(sys.argv[1]), int(sys.argv[2]))
    else:
        run(); join()
