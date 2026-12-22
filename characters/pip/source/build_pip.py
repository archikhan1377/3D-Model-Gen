"""Build Pip from nothing, or re-run part of the pipeline.

    python build_pip.py            every stage, in order
    python build_pip.py 7 8        only animation and export (needs the earlier stages' files)"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = {1: "stage1_character", 2: "stage2_sculpt", 3: "stage3_retopo", 4: "stage4_uv",
          5: "stage5_texture", 6: "stage6_rig", 7: "stage7_animate", 8: "stage8_export"}

for n in [int(a) for a in sys.argv[1:]] or STAGES:
    t = time.time()
    print(f"--- stage {n}: {STAGES[n]}", flush=True)
    code = f"import sys; sys.path.insert(0, {HERE!r}); import {STAGES[n]} as s; s.run()"
    subprocess.run([sys.executable, "-c", code], check=True, cwd=HERE)
    print(f"--- stage {n} finished in {time.time() - t:.0f} s", flush=True)
