"""Builds everything: python build_shades.py        or only some stages: python build_shades.py 7 8 9"""
import os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
STAGES = ["get_data", "stage1_fit", "stage2_sculpt", "stage3_paint", "stage4_hair", "stage5_wear", "stage6_finish", "stage7_rig", "stage8_perform", "stage9_export"]
for i in (map(int, sys.argv[1:]) if len(sys.argv) > 1 else range(len(STAGES))):
    t = time.time()
    r = subprocess.run([sys.executable, "-W", "ignore", os.path.join(HERE, STAGES[i] + ".py")], capture_output=True, text=True)
    if r.returncode:
        sys.exit(r.stdout[-800:] + r.stderr[-1500:])
    print("\n".join(l for l in r.stdout.splitlines() if l.startswith("[")), f"\n    {STAGES[i]} took {time.time() - t:.0f} s", flush=True)
