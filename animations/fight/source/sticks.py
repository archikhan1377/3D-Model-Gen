"""A contact sheet of the whole fight as stick figures. Takes seconds, so timing can be tuned quickly.
    python sticks.py out.png [start end step]"""
import pickle, sys
import cv2
from kit import *
import choreo, cameras, rig

M = pickle.load(open(f"{BUILD}/motion.pkl", "rb"))
Sx = {k: rig.solver(k) for k in ("hero", "rival")}
hips = {k: [Sx[k].at(D, "hips") for D in M[k]] for k in Sx}
CAM = cameras.path(hips["hero"], hips["rival"])
a, b, st = (float(x) for x in sys.argv[2:5]) if len(sys.argv) > 4 else (0, 20, .25)
W, Hh = 320, 180


def project(P, T, lens, p):
    f = unit(T - P)
    r = unit(np.cross(f, [0, 0, 1]))
    u = np.cross(r, f)
    q = np.asarray(p) - P
    z = q @ f
    s = lens / 36 * W / max(z, .05)
    return int(np.clip(W / 2 + (q @ r) * s, -4000, 4000)), int(np.clip(Hh / 2 - (q @ u) * s, -4000, 4000)), max(z, .05)


ims = []
for t in np.arange(a, b - 1e-6, st):
    i = int(round(t * choreo.FPS))
    im = np.full((Hh, W, 3), 40, np.uint8)
    P, T, L, _ = CAM[i]
    for x in np.arange(-9, 9.1, 1.5):
        cv2.line(im, project(P, T, L, (x, -3, 0))[:2], project(P, T, L, (x, 5.5, 0))[:2], (70, 70, 70), 1)
    for y in (-3, -1.5, 0, 1.5, 3, 5.5):
        cv2.line(im, project(P, T, L, (-9, y, 0))[:2], project(P, T, L, (9, y, 0))[:2], (70, 70, 70), 1)
    for k, c in (("rival", (60, 120, 255)), ("hero", (200, 230, 90))):
        S, D = Sx[k], M[k][i]
        for n in S.bones:
            if n == "root" or n[:-3] in ("index", "middle", "ring", "pinky", "thumb"):
                continue
            p, q = project(P, T, L, S.at(D, n, 0)), project(P, T, L, S.at(D, n, 1))
            if min(p[2], q[2]) < .2:
                continue
            th = max(1, int(rig.RADIUS[k].get(n.split(".")[0], .02) * 1.5 * L / 36 * W / p[2]))
            col = tuple(int(v * (.6 if n.endswith("R") else 1)) for v in c)
            cv2.line(im, p[:2], q[:2], col, th, cv2.LINE_AA)
    cv2.putText(im, f"{t:.2f}", (4, 14), 0, .45, (255, 255, 255), 1, cv2.LINE_AA)
    ims.append(im)
cols = 6
while len(ims) % cols:
    ims.append(np.zeros_like(ims[0]))
cv2.imwrite(sys.argv[1], np.vstack([np.hstack(ims[i:i + cols]) for i in range(0, len(ims), cols)]))
