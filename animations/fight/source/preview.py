"""Quick studio pictures of a sculpt.  python preview.py hero out.png front,side 0,-.1,1.7 0.55 [parts...]"""
import sys
from scene_kit import *

kind, out, views, target, dist = sys.argv[1:6]
target = [float(x) for x in target.split(",")]
dist = float(dist)
reset()
load_parts(kind, sys.argv[6:])
T = np.array(target)
light("Key", T + [-.9 * dist * 1.5, -1.6 * dist, 1.3 * dist], target, 16 * dist ** 2 * 2, .7 * dist, (1, .95, .88))
light("Fill", T + [1.8 * dist, -1.4 * dist, .2], target, 7 * dist ** 2 * 2, 1.2 * dist, (.7, .95, 1))
light("Rim", T + [.9 * dist, 1.8 * dist, 1.2 * dist], target, 26 * dist ** 2 * 2, .7 * dist, (.35, 1, .85))
w = bpy.data.worlds.new("W")
bpy.context.scene.world = w
w.node_tree.nodes["Background"].inputs[0].default_value = (.16, .18, .2, 1)
cam = bpy.data.objects.new("Cam", bpy.data.cameras.new("Cam"))
bpy.context.scene.collection.objects.link(cam)
bpy.context.scene.camera = cam
cam.data.lens = 85
W, H = 480, 600
ims = []
import cv2
for i, a in enumerate(views.split(",")):
    a = np.radians({"front": 0, "side": -90, "left": 90, "back": 180, "three": -38, "threel": 38}.get(a) if not a.lstrip("-").isdigit() else float(a))
    cam.location = T + np.array([np.sin(a), -np.cos(a), .06]) * dist * 4.2
    aim(cam, target)
    p = f"{BUILD}/_pv{i}.png"
    quick_render(p, W, H, 10)
    ims.append(cv2.imread(p))
cv2.imwrite(out, np.hstack(ims))
