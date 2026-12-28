"""Renders the short films. Each takes a few minutes.
python render_film.py            shades_bangali.mp4 (he says his line) and shades_talk.mp4 (his other line, then the peek)
python render_film.py bangali    just that one"""
import subprocess, sys
import numpy as np
from common import *
from stage6_finish import LIFT
from stage8_perform import FPS, VOICE, curves

W, H, SAMPLES, MELT, RATE = 648, 810, 8, .45, 24                 # picture size, quality, seconds of overlap between the clips, frames per second
FILMS = {"bangali": (["Bangali"], "bangali.wav"), "talk": (["Talk", "Peek"], "line.wav")}       # clips, and the sound that starts with them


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


def run(film, only=None):
    bpy.ops.wm.open_mainfile(filepath=os.path.join(OUT, "Shades.blend"))
    frames = os.path.join(BUILD, "film_" + film)
    os.makedirs(frames, exist_ok=True)
    s, rig = bpy.context.scene, bpy.data.objects["RIG_Shades"]
    acts = [bpy.data.actions["AN_Shades_" + n] for n in FILMS[film][0]]
    a, b = acts[0], acts[-1]
    rig.animation_data.action = None
    for t in rig.animation_data.nla_tracks:
        t.mute = True
    cut = a.frame_end - MELT * FPS if len(acts) > 1 else a.frame_end + 1
    total = int((cut + b.frame_end if len(acts) > 1 else a.frame_end) / FPS * RATE) + 1
    s.render.use_persistent_data = True
    s.render.image_settings.file_format = "PNG"
    s.cycles.max_bounces, s.cycles.diffuse_bounces, s.cycles.glossy_bounces, s.cycles.transparent_max_bounces = 3, 1, 2, 10      # quicker light
    s.cycles.denoising_quality, s.cycles.denoising_prefilter = "FAST", "ACCURATE"                         # "FAST" twice makes the glint on his glasses grainy
    bpy.data.materials["MAT_Skin"].node_tree.nodes["Principled BSDF"].inputs["Subsurface Weight"].default_value = 0
    for i in only or range(total):
        f = i / RATE * FPS
        v = sample(a, min(f, a.frame_end))
        if f >= cut:
            w, u = float(smooth(0, MELT * FPS, f - cut)), sample(b, f - cut)
            v = {k: v[k] * (1 - w) + u[k] * w for k in v}
        pose(rig, v)
        t = i / total                                            # the camera drifts in slowly
        near = float(smooth(.45, .75, t)) if len(acts) > 1 else .55 + .45 * float(smooth(0, 1, t))
        cam = aim("CAM_Film", 17 - 9 * t, LIFT + .085, 1.62 - .30 * near, (0, -.01, LIFT + .062 + .018 * near), 100)
        shoot(os.path.join(frames, f"{i:04d}.png"), cam, (W, H), SAMPLES)
    return frames


def join(film, frames):
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(RATE), "-i", os.path.join(frames, "%04d.png"), "-i", os.path.join(VOICE, FILMS[film][1]),
                    "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-preset", "slow", "-c:a", "aac", "-b:a", "128k", "-af", "apad", "-shortest", "-movflags", "+faststart",
                    os.path.join(OUT, f"shades_{film}.mp4")], check=True)


if __name__ == "__main__":
    for f in sys.argv[1:] or FILMS:
        join(f, run(f))
