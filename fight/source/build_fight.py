"""Builds the film from nothing, step by step. python3 build_fight.py            everything
                                               python3 build_fight.py 3 4 6 8    only those steps
                                               python3 build_fight.py --quick    a small rough version in about 15 minutes"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
BUILD = os.path.join(HERE, "..", "build")
quick = "--quick" in sys.argv
frames = "../build/frames_quick" if quick else "../build/frames_hd"
size = "480x270x2" if quick else "1920x1080x5"
film = "../build/quick.mp4" if quick else "../VOLT_vs_CINDER.mp4"
STEPS = {
    1: ("download the free ingredients", [["get_data.py"]]),
    2: ("build both fighters", [["build_fighter.py", "volt"], ["build_fighter.py", "cinder"]]),
    3: ("plan the fight", [["fight.py"]]),
    4: ("build the scene", [["scene.py"]]),
    5: ("draw the silhouettes", [["masks.py", str(k), "4"] for k in range(4)]),
    6: ("render every frame (the slow one)", [["render.py", "../build/fight.blend", frames, "0", "817", "1", size]]),
    7: ("make the sound", [["sound.py"]]),
    8: ("add glow and health bars, save the film", [["post.py", frames, film]]),
}
todo = [int(a) for a in sys.argv[1:] if a.isdigit()] or list(STEPS)
for n in todo:
    name, jobs = STEPS[n]
    print(f"\n== step {n}: {name}", flush=True)
    if n == 6:
        for p in glob.glob(os.path.join(HERE, frames, "*")):              # an empty file is a frame that was interrupted
            if not os.path.getsize(p):
                os.remove(p)
    run = [subprocess.Popen([sys.executable] + j, cwd=HERE) for j in jobs] if n == 5 else None
    codes = [r.wait() for r in run] if run else [subprocess.run([sys.executable] + j, cwd=HERE).returncode for j in jobs]
    if any(codes):
        sys.exit(f"step {n} failed")
