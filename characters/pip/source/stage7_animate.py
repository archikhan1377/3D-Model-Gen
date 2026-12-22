"""Stage 7, animation: idle, walk and wave at 30 fps.

Every pose is a function of time, so loops close exactly. Angles are in degrees around
world axes: X leans forward, Y tips toward Pip's left, Z turns toward Pip's left.
Everything is in place (no root motion): the game moves the character."""
import os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from pip_common import *
from mathutils import Matrix, Vector
from mathutils.bvhtree import BVHTree
import pip_shape as S
from pip_parts import eye_frame

LID_TRAVEL = 94             # degrees from open to shut; further than this hides the lash line
sin, cos, TAU = np.sin, np.cos, 2 * np.pi
STRIDE = .050               # metres each foot travels in front of and behind the hips
WALK_FRAMES, IDLE_FRAMES, WAVE_FRAMES = 24, 90, 60
WALK_SPEED = 2 * STRIDE / (.5 * WALK_FRAMES / 30)      # metres per second that matches the feet


def boot_points():
    """Left boot: positions, and each point's share of the toe bone."""
    ob = bpy.data.objects["SM_Char_Pip_Body"]
    foot, toe = (ob.vertex_groups[n].index for n in ("L_foot", "L_toe"))
    got = []
    for v in ob.data.vertices:
        g = {x.group: x.weight for x in v.groups}
        if g.get(foot, 0) + g.get(toe, 0) > .98:
            got.append((*v.co, g.get(toe, 0)))
    got = np.array(got)
    return got[:, :3], got[:, 3]


class Poser:
    def __init__(self, arm):
        self.arm, self.last = arm, {}
        self.rest = {b.name: b.matrix_local.to_3x3() for b in arm.data.bones}
        self.boot = boot_points()
        self.begin()

    def begin(self):
        self.rot, self.loc = {}, {}

    def turn(self, bone, *steps):
        """steps: (axis, degrees) in the order they happen."""
        q = self.rot.get(bone, Matrix.Identity(3))
        for ax, deg in steps:
            v = {"X": (1, 0, 0), "Y": (0, 1, 0), "Z": (0, 0, 1)}[ax] if isinstance(ax, str) else ax
            q = Matrix.Rotation(np.radians(float(deg)), 3, Vector(v)) @ q
        self.rot[bone] = q

    def shift(self, bone, x=0, y=0, z=0):
        self.loc[bone] = self.loc.get(bone, Vector((0, 0, 0))) + Vector((float(x), float(y), float(z)))

    def key(self, frame=None):
        for p in self.arm.pose.bones:
            m = self.rest[p.name]
            q = (m.inverted() @ self.rot.get(p.name, Matrix.Identity(3)) @ m).to_quaternion()
            if p.name in self.last and q.dot(self.last[p.name]) < 0:
                q.negate()                                     # avoid the long way round between keys
            self.last[p.name] = q.copy()
            p.rotation_quaternion = q
            moves = p.name in ("pelvis", "CTRL_L_foot", "CTRL_R_foot")
            p.location = m.inverted() @ self.loc.get(p.name, Vector((0, 0, 0)))
            if frame is not None:
                p.keyframe_insert("rotation_quaternion", frame=frame, group=p.name)
                if moves:
                    p.keyframe_insert("location", frame=frame, group=p.name)
        self.begin()

    # ---- shared pieces of acting
    def arms_down(self, l=0, r=0, bend=14):
        for s, k, extra in (("L", 1, l), ("R", -1, r)):
            self.turn(f"{s}_arm_upper", ("Y", k * 25), ("X", -5 + extra))
            self.turn(f"{s}_arm_lower", ("X", -bend - .5 * max(0, -extra)))
            self.turn(f"{s}_hand", ("X", -4))

    def lids(self, closed):
        """0 is open, 1 is shut."""
        for s, k in (("L", 1), ("R", -1)):
            e, place = eye_frame(k)
            ax = place(np.array([[1, 0, 0]], np.float32))[0] - e
            self.turn(f"{s}_eyelid", (tuple(map(float, ax)), LID_TRAVEL * float(np.clip(closed, 0, 1))))

    def brows(self, up=0, tilt=0):
        for s, k in (("L", 1), ("R", -1)):
            self.turn(f"{s}_brow", ("X", -up), ("Y", k * tilt))

    def foot(self, side, y, lift, pitch):
        """pitch > 0 lifts the heel, < 0 lifts the toe. The real boot is measured, so it always just touches the floor."""
        a, ank = np.radians(pitch), S.J["ankle"]
        co, w = self.boot                                       # points of the boot, and how much each follows the toe bone
        spin = lambda p, c: (p[:, 1] - c[1]) * sin(a) + (p[:, 2] - c[2]) * cos(a)
        z = ank[2] + spin(co, ank)
        if pitch > 0:                                           # toe bone turns back, so the toes stay flat
            tj = S.J["toe"]
            flat = ank[2] + spin(tj[None], ank) + co[:, 2] - tj[2]
            z = z * (1 - w) + flat * w
        self.shift(f"CTRL_{side}_foot", 0, y, lift - z.min())
        self.turn(f"CTRL_{side}_foot", ("X", pitch))
        if pitch > 0:
            self.turn(f"{side}_toe", ("X", -pitch))             # toes stay on the ground as the heel lifts


def blink(f, *starts):
    """Quick close, slower open: about a fifth of a second."""
    v = 0
    for s in starts:
        v = max(v, float(np.interp(f, [s, s + 2, s + 3, s + 7], [0, 1, 1, 0])))
    return v


def idle(p, f):
    t = f / IDLE_FRAMES
    b, w = sin(2 * TAU * t), sin(TAU * t)                       # two breaths, one slow weight shift
    late = sin(2 * TAU * t - .9)
    p.shift("pelvis", .006 * w, 0, -.0055 + .0016 * b)
    p.turn("pelvis", ("Y", 1.2 * w))
    p.turn("spine_01", ("Y", -.9 * w)); p.turn("spine_02", ("X", -1.3 * b)); p.turn("spine_03", ("X", -1.2 * b), ("Y", -.8 * w))
    p.turn("neck", ("X", 1.2 * late)); p.turn("head", ("X", 1.0 * late), ("Y", 2.2 * sin(TAU * t - .7)), ("Z", 4.5 * sin(TAU * t + 1.1) - 4.5 * sin(1.1)))
    p.arms_down(1.6 * late, 1.6 * late)
    for s, k in (("L", 1), ("R", -1)):
        p.turn(f"{s}_clavicle", ("Y", -k * 1.8 * b)); p.turn(f"{s}_arm_upper", ("Y", -k * 1.4 * late))
    p.turn("basket", ("X", .7 * late))
    p.turn("tail_a_01", ("X", -1.5 * late), ("Y", 1.5 * w)); p.turn("tail_a_02", ("X", -1.6 * sin(2 * TAU * t - 1.7)), ("Y", 1.8 * sin(TAU * t - .8)))
    p.turn("tail_b_01", ("X", -1.5 * late), ("Y", 1.4 * w))
    p.lids(blink(f, 26, 68)); p.brows(1.5 * b)


def walk(p, f):
    t = f / WALK_FRAMES
    c, s, d = cos(TAU * t), sin(TAU * t), cos(2 * TAU * (t - .125))
    for side, ph in (("L", t % 1), ("R", (t + .5) % 1)):
        if ph < .5:                                             # foot on the ground, sliding back under the body
            y = -STRIDE + 2 * STRIDE * ph / .5
            pitch = -20 * (1 - smooth(0, .10, ph)) + 34 * smooth(.33, .5, ph)
            lift = 0
        else:                                                   # foot in the air, swinging forward
            q = (ph - .5) / .5
            y = STRIDE - 2 * STRIDE * (q - sin(TAU * q) / TAU * .55)
            pitch = float(np.interp(q, [0, .25, .7, 1], [34, 26, -12, -20]))
            lift = .024 * sin(np.pi * q) ** 1.3
        p.foot(side, y, float(lift), float(pitch))
    p.shift("pelvis", .011 * s, 0, -.0150 - .0055 * d)
    p.turn("pelvis", ("X", 2), ("Y", 3.6 * s), ("Z", -5 * c))
    p.turn("spine_01", ("Y", -2.4 * s), ("Z", 4 * c)); p.turn("spine_02", ("X", 1.5), ("Y", -2 * s), ("Z", 4 * c)); p.turn("spine_03", ("X", 1 + .8 * d), ("Z", 4 * c))
    p.turn("neck", ("X", -1.5), ("Z", -3 * c)); p.turn("head", ("X", -2 + 1.6 * cos(2 * TAU * (t - .2))), ("Y", 1.8 * sin(TAU * (t - .08))), ("Z", -4 * c))
    lag = cos(TAU * (t - .06))
    p.arms_down(26 * lag, -26 * lag, 24)
    p.turn("basket", ("X", 1.8 * cos(2 * TAU * (t - .22))), ("Y", -2.0 * sin(TAU * (t - .1))))
    p.turn("tail_a_01", ("X", -5 - 4 * cos(2 * TAU * (t - .2))), ("Y", 5 * sin(TAU * (t - .12)))); p.turn("tail_a_02", ("X", -4 - 6 * cos(2 * TAU * (t - .3))), ("Y", 7 * sin(TAU * (t - .22))))
    p.turn("tail_b_01", ("X", -5 - 5 * cos(2 * TAU * (t - .22))), ("Y", 6 * sin(TAU * (t - .14))))
    p.lids(0); p.brows(3)


RAISE = [20, 20, 60, 0, 6]    # waving arm: lift, swing forward, elbow bend, forearm tilt, wrist. Chosen to clear the hat brim


def wave(p, f):
    up = float(smooth(5, 17, f) * (1 - smooth(45, 57, f)))      # how far the arm is raised
    dip = float(bump(f, 5, 3.2) * smooth(0, 4, f))                                # small wind-up before the move
    over = float(bump(f, 18, 3.0))
    beat = sin(TAU * (f - 17) / 10) * float(smooth(14, 19, f) * (1 - smooth(43, 49, f)))
    beat2 = sin(TAU * (f - 19) / 10) * float(smooth(16, 21, f) * (1 - smooth(45, 51, f)))
    p.shift("pelvis", .009 * up, 0, -.0055 - .009 * dip + .001 * up)
    p.turn("pelvis", ("Y", 2.0 * up))
    p.turn("spine_02", ("X", 3 * dip - 1.5 * up), ("Y", 3.0 * up)); p.turn("spine_03", ("Y", 3.0 * up + .8 * beat), ("Z", -4 * up))
    p.turn("neck", ("Y", -2.5 * up)); p.turn("head", ("X", 3 * dip - 3 * up), ("Y", -8 * up - 1.2 * beat2), ("Z", -3 * up))
    p.arms_down(0, 0)
    p.turn("L_arm_upper", ("Y", -7 * up)); p.turn("L_arm_lower", ("X", -6 * up))
    p.turn("R_clavicle", ("Y", 12 * up))
    p.rot["R_arm_upper"] = p.rot["R_arm_upper"].lerp(turned(("Y", RAISE[0] + 6 * over), ("Z", RAISE[1])), up) if up else p.rot["R_arm_upper"]
    p.rot["R_arm_lower"] = p.rot["R_arm_lower"].lerp(turned(("Y", RAISE[2] + 15 * beat), ("X", RAISE[3])), up) if up else p.rot["R_arm_lower"]
    p.rot["R_hand"] = p.rot["R_hand"].lerp(turned(("Y", RAISE[4] + 16 * beat2)), up) if up else p.rot["R_hand"]
    p.turn("basket", ("Y", -1.5 * beat2), ("X", -1.5 * dip))
    p.turn("tail_a_01", ("Y", -4 * up + 2 * beat2)); p.turn("tail_a_02", ("Y", -4 * up + 4 * beat2)); p.turn("tail_b_01", ("Y", -4 * up + 3 * beat2))
    happy = float(smooth(20, 23, f) * (1 - smooth(35, 39, f)))  # eyes close in a grin mid-wave
    p.lids(max(happy, 0)); p.brows(9 * up, 3 * up)


def turned(*steps):
    q = Matrix.Identity(3)
    for ax, deg in steps:
        q = Matrix.Rotation(np.radians(float(deg)), 3, ax) @ q
    return q


CLIPS = [("AN_Pip_Idle", idle, IDLE_FRAMES, 2, True), ("AN_Pip_Walk", walk, WALK_FRAMES, 1, True), ("AN_Pip_Wave", wave, WAVE_FRAMES, 1, False)]


def run():
    load("6_rig")
    arm = bpy.data.objects["ARM_Pip"]
    ad = arm.animation_data_create()
    p = Poser(arm)
    for name, fn, frames, step, loop in CLIPS:
        act = bpy.data.actions.new(name)
        act.use_fake_user = True
        ad.action = act
        for f in range(0, frames + 1, step):
            fn(p, f)
            p.key(f)
        act.use_frame_range, act.frame_start, act.frame_end, act.use_cyclic = True, 0, frames, loop
        ad.action = None
        track = ad.nla_tracks.new(); track.name = name
        strip = track.strips.new(name, 0, act); strip.name = name
        track.mute = name != "AN_Pip_Idle"
        print(f"[7] {name}: {frames} frames, {frames / 30:.1f} s{', loops' if loop else ''}")
    bpy.context.scene.frame_start, bpy.context.scene.frame_end = 0, IDLE_FRAMES
    verify(arm)
    save("7_animate")
    print(f"[7] walk speed that matches the feet: {WALK_SPEED:.2f} m/s")


def play(arm, name):
    for t in arm.animation_data.nla_tracks:
        t.mute = t.name != name


def verify(arm):
    s = bpy.context.scene
    body = bpy.data.objects["SM_Char_Pip_Body"]

    def points(f):
        s.frame_set(f)
        e = body.evaluated_get(bpy.context.evaluated_depsgraph_get())
        a = np.empty(len(e.data.vertices) * 3, np.float32); e.data.vertices.foreach_get("co", a)
        return a.reshape(-1, 3)
    for name, _, frames, _, loop in CLIPS:
        play(arm, name)
        low = min(points(f)[:, 2].min() for f in range(0, frames, 3))
        gap = np.abs(points(0) - points(frames)).max()
        print(f"[7] {name}: start and end differ by {gap * 1000:.3f} mm, lowest point {low * 1000:+.1f} mm")
        assert gap < 5e-4 and low > -.002
    # the waving hand must never pass through the hat
    play(arm, "AN_Pip_Wave")
    hand = {body.vertex_groups[n].index for n in ("R_hand", "R_thumb")}
    ids = [v.index for v in body.data.vertices if sum(g.weight for g in v.groups if g.group in hand) > .5]
    gap = 9
    for f in range(0, WAVE_FRAMES, 2):
        p = points(f)[ids]
        hat = BVHTree.FromObject(bpy.data.objects["SM_Char_Pip_Hat"], bpy.context.evaluated_depsgraph_get())
        gap = min(gap, min(hat.find_nearest(Vector(map(float, q)))[3] for q in p))
    print(f"[7] closest the waving hand gets to the hat: {gap * 1000:.0f} mm")
    assert gap > .008
    play(arm, "AN_Pip_Idle"); s.frame_set(0)


if __name__ == "__main__":
    run()
