"""Stage 8, acting. Five clips at 30 frames per second, stored as Actions on RIG_Shades:

AN_Shades_Idle   10 s, loops: breathing, looking about, blinking
AN_Shades_Bangali  says "Ami Bangali!" (voice/bangali.wav), and he means it
AN_Shades_Talk   the line in voice/line.wav, with matching lips
AN_Shades_Peek   lets his sunglasses slide down for a look and a wink
AN_Shades_Wow    surprise, then a laugh

Times are in seconds. Sliders go from 0 to 1, turns are in degrees."""
import json
import numpy as np
from common import *
from stage7_rig import SLIDERS

FPS = 30
VOICE = os.path.join(HERE, "voice")
REST = {"smile_L": .0, "smile_R": .0}


class Clip:
    """Collects keys for sliders and bones, then writes them onto the rig."""
    def __init__(self, rig, name, length, loop=False):
        self.rig, self.name, self.length, self.loop, self.keys = rig, "AN_Shades_" + name, length, loop, {}

    def slide(self, name, *keys):
        self.keys.setdefault(("s", name, 0), []).extend(keys)

    def turn(self, bone, axis, *keys):
        """axis: nod (+ looks down), tilt (+ leans toward his left shoulder), look (+ turns to his left)"""
        i, sign = {"nod": (0, 1), "look": (1, 1), "tilt": (2, 1)}[axis]
        self.keys.setdefault(("r", bone, i), []).extend((t, sign * np.radians(v)) for t, v in keys)

    def move(self, bone, axis, *keys):
        self.keys.setdefault(("l", bone, "xyz".index(axis)), []).extend(keys)

    def gaze(self, *keys):
        """Where the eyes point: (time, sideways, up). The look bone hangs a metre in front of him; the eyes jump, they don't glide."""
        side_, up, last = [], [], None
        for t, x, z in keys:
            if last:
                side_.append((t - .05, last[0])); up.append((t - .05, last[1]))
            side_.append((t, x)); up.append((t, z)); last = x, z
        self.move("look", "x", *side_); self.move("look", "y", *up)

    def blink(self, *times, eyes="LR", hold=.0, deep=1.):
        for t in times:
            for e in eyes:
                self.slide("blink_" + e, (t - .07, 0), (t, deep), (t + .03 + hold, deep), (t + .17 + hold, 0))

    def write(self):
        rig = self.rig
        rig.animation_data_create()
        act = bpy.data.actions.new(self.name)
        act.use_fake_user = True
        rig.animation_data.action = act
        end = round(self.length * FPS)
        everything = [("s", n, 0) for n in SLIDERS] + [(k, b, i) for b in ("neck", "head") for k, i in (("r", 0), ("r", 1), ("r", 2))] + \
                     [("r", "glasses", 0), ("l", "glasses", 1), ("l", "look", 0), ("l", "look", 1)]
        for ch in everything:                                          # every clip sets every control, so clips never leak into each other
            kind, name, i = ch
            keys = sorted(self.keys.get(ch, [(0, 0.)]))
            if self.loop:
                keys = [k for k in keys if k[0] < self.length - 1e-6]
                keys.append((self.length, keys[0][1]))
            frames = {}
            for t, v in keys:
                frames[round(t * FPS)] = max(v, frames.get(round(t * FPS), v)) if kind == "s" else v
            target = rig if kind == "s" else rig.pose.bones[name]
            for f, v in frames.items():
                if kind == "s":
                    rig[name] = float(np.clip(v, 0, 1)); rig.keyframe_insert(f'["{name}"]', frame=f, group="Face")
                elif kind == "r":
                    e = target.rotation_euler; e[i] = v; target.rotation_euler = e
                    target.keyframe_insert("rotation_euler", index=i, frame=f, group=name)
                else:
                    e = target.location; e[i] = v; target.location = e
                    target.keyframe_insert("location", index=i, frame=f, group=name)
        act.use_frame_range = True
        act.frame_start, act.frame_end = 0, end
        act.use_cyclic = self.loop
        for c in curves(act):
            for k in c.keyframe_points:
                k.interpolation, k.handle_left_type, k.handle_right_type = "BEZIER", "AUTO_CLAMPED", "AUTO_CLAMPED"
            c.update()
        print(f"[8] {self.name}: {self.length:.1f} s, {sum(len(c.keyframe_points) for c in curves(act))} keys")
        return act


def curves(act):
    return [c for layer in act.layers for strip in layer.strips for bag in strip.channelbags for c in bag.fcurves]


# ------------------------------------------------------------ lip-sync
MOUTH = {  # speech sound: slider positions
    "h": dict(jaw=.22), "e": dict(jaw=.42, ee=.55), "ɛ": dict(jaw=.52, ee=.35), "a": dict(jaw=.68), "ɪ": dict(jaw=.22, ee=.55), "i": dict(jaw=.14, ee=.85),
    "u": dict(jaw=.12, oo=.8), "j": dict(jaw=.12, ee=.4, oo=.2), "l": dict(jaw=.28, ee=.15), "k": dict(jaw=.24, ee=.2), "ð": dict(jaw=.2, lip_up=.2),
    "ə": dict(jaw=.28), "ʃ": dict(jaw=.10, oo=.55, lip_up=.35), "ɜ": dict(jaw=.24, oo=.45), "t": dict(jaw=.12, ee=.35, lip_up=.15), "s": dict(jaw=.06, ee=.6, lip_up=.2),
    "ŋ": dict(jaw=.30, ee=.12), "p": dict(), "m": dict(), "b": dict(), "ɹ": dict(jaw=.14, oo=.5), "ᵻ": dict(jaw=.2, ee=.5)}
SILENT = set("^$ .!?,ˈˌ_")


def lipsync(clip, line="line", start=0.):
    """One mouth shape per speech sound. Lips arrive a touch early, as they do in real life."""
    d = json.load(open(os.path.join(VOICE, line + ".json")))
    marks, shapes = d["sounds"], []
    for i, (p, a, b) in enumerate(marks):
        if p == "ː" and shapes:                                         # "long" mark: hold the sound before it
            shapes[-1][2] = b
        elif p in MOUTH:
            shapes.append([p, a, b, i > 0 and marks[i - 1][0] in "ˈˌ"])
        elif p in "ˈˌ":                                                 # stress mark: its time belongs to the next vowel
            marks[i + 1][1] = a
        elif p in "^$!?." and (not shapes or shapes[-1][0] != "-"):
            shapes.append(["-", a, b, False])
    pop = -1.
    for i, (p, a, b, stressed) in enumerate(shapes):
        pose = MOUTH.get(p, {})
        t = start + a + (b - a) * (.35 if p in "ptbmk" else .62 if stressed else .45) - .075
        if p in "pbm":                                                  # lips stay pressed until the sound pops
            t, pop = start + a - (.03 if p == "m" else .055), start + b + .025
            for s in ("jaw", "ee", "oo", "lip_up"):
                clip.slide(s, (max(start + b - .02, t + .04), 0))
        else:
            t = max(t, pop)                                             # the next sound waits for the pop
        for s in ("jaw", "ee", "oo", "lip_up"):
            clip.slide(s, (t, pose.get(s, 0)))
            if b - a > .16 and pose:                                    # long sounds stay open
                clip.slide(s, (start + b - .06, pose.get(s, 0) * .85))
        if p == "-":
            clip.slide("jaw", (start + a + .06, 0)); clip.slide("ee", (start + a + .10, 0)); clip.slide("oo", (start + a + .08, 0)); clip.slide("lip_up", (start + a + .06, 0))
    return d["length"]


# ------------------------------------------------------------ the clips
def idle(rig):
    c = Clip(rig, "Idle", 10, loop=True)
    c.turn("neck", "nod", (0, 0), (1.6, .9), (3.4, 0), (5, .9), (6.7, 0), (8.4, .9))                                # breathing
    c.turn("head", "nod", (0, 0), (1.7, -1), (2.9, 1.5), (5.2, .5), (6.4, -1.5), (8.6, -.4))
    c.turn("head", "look", (0, 0), (2.2, 0), (2.9, 11), (5.0, 9), (5.8, -7), (8.0, -5), (8.9, 0))
    c.turn("head", "tilt", (0, 0), (2.9, 2), (5.0, 3), (6.0, -2.5), (8.2, -1), (9.2, 0))
    c.turn("neck", "look", (0, 0), (2.4, 0), (3.1, 3), (5.1, 2.5), (6.0, -2), (8.9, 0))
    c.gaze((0, 0, 0), (2.1, .32, .02), (3.6, .22, -.04), (5.5, -.25, .03), (7.1, -.12, .0), (8.4, 0, 0))
    c.blink(1.2, 2.15, 5.5, 5.85, 8.4)
    for s, k in (("L", 1), ("R", .7)):
        c.slide("smile_" + s, (0, 0), (3.2, .05), (4.0, .28 * k), (6.0, .2 * k), (7.4, .02))
        c.slide("brow_up_" + s, (0, 0), (2.0, 0), (2.4, .25), (3.6, .05), (5.4, 0), (5.8, .22 * k), (7.0, 0))
    return c.write()


def talk(rig):
    n = json.load(open(os.path.join(VOICE, "line.json")))["length"]
    c = Clip(rig, "Talk", n)
    lipsync(c)
    # "Hey!" - chin up, brows up
    c.turn("head", "nod", (0, 0), (.32, 2.5), (.62, -5.5), (1.15, -2), (1.55, -1))
    c.turn("head", "look", (0, 0), (.6, 4), (1.5, 2))
    c.turn("head", "tilt", (0, 0), (.6, 2), (1.5, 0))
    # "You like the shirt?" - leans in, glances down at it, tips his head for the question
    c.turn("head", "nod", (1.95, 2), (2.45, 9), (2.8, 5), (3.2, -1), (3.7, -1))
    c.turn("neck", "nod", (0, 0), (1.6, 0), (2.3, 5), (3.1, 3), (3.8, 1), (4.2, 3), (5.0, 0), (5.7, 2), (n - .3, 0))
    c.turn("head", "tilt", (2.0, -1), (2.9, 7), (3.7, 7.5))
    c.turn("head", "look", (2.3, -2), (3.0, 3), (3.7, 4))
    # "Yeah." - a slow, knowing nod
    c.turn("head", "nod", (3.95, -4), (4.25, 5), (4.6, 0), (4.95, 1))
    c.turn("head", "tilt", (4.3, 3), (4.9, 0))
    # "It's pretty peachy." - little shake, big finish
    c.turn("head", "look", (4.4, 2), (5.1, -4), (5.5, 4), (5.9, -3), (6.3, 3), (n, 2))
    c.turn("head", "nod", (5.45, 2), (5.98, 5), (6.35, -4), (n, -1))
    c.turn("head", "tilt", (5.6, -2), (6.35, -5), (n, -3))
    c.gaze((0, 0, 0), (2.2, .05, -.55), (2.75, 0, 0), (4.0, 0, 0), (5.1, -.1, .02), (5.9, 0, 0))
    c.blink(.40, 2.2, 2.75, 4.2, 5.75)
    for s, k in (("L", 1), ("R", .75)):
        c.slide("brow_up_" + s, (0, 0), (.35, 0), (.6, .8 * k), (1.2, .2), (2.3, .1), (2.75, .85 * k), (3.6, .7 * k), (3.95, .1), (5.0, .1), (5.9, .1), (6.1, .75 * k), (6.5, .5 * k), (n, .2 * k))
        c.slide("smile_" + s, (0, .1), (.6, .45 * k), (1.4, .25 * k), (2.6, .2 * k), (2.95, .5), (3.7, .75 * k), (4.1, .3), (4.55, .55 * k), (5.2, .3), (6.0, .6 * k), (6.45, 1.0 * k), (n, .7 * k))
    c.slide("squint", (0, 0), (6.0, .1), (6.45, .6), (n, .3))
    return c.write()


def bangali(rig):
    d = json.load(open(os.path.join(VOICE, "bangali.json")))
    n = d["length"]
    ami = d["sounds"][1][1]                                                # when "ami" and "bangali" start, and when he's done
    ban = next(a for p, a, _ in d["sounds"] if p == "b")
    end = next(b for p, _, b in reversed(d["sounds"]) if p == "i")
    c = Clip(rig, "Bangali", n)
    lipsync(c, "bangali")
    # chin dips, lifts on "ami", lands on BAN-gali, then stays up: proud
    c.turn("head", "nod", (0, 0), (ami - .12, 3.5), (ami + .16, -4), (ban + .12, 7), (end + .05, -8), (end + .55, -6), (end + .8, 1), (end + 1.05, -5), (n - .1, -3))
    c.turn("neck", "nod", (0, 0), (ami, .5), (ban + .15, 3), (end + .1, -3.5), (n - .1, -1.5))
    c.turn("head", "tilt", (0, 0), (ami + .1, 2), (ban + .1, -1), (end + .15, -5), (n - .1, -3.5))
    c.turn("head", "look", (0, 0), (ami, 3), (ban + .1, -2), (end + .15, 4), (n - .1, 2))
    c.gaze((0, 0, 0), (ami, 0, .02), (n - .2, 0, 0))
    c.blink(ami - .14, end + .22, end + .95)
    for s, k in (("L", 1), ("R", .8)):
        c.slide("brow_up_" + s, (0, 0), (ami - .15, 0), (ami + .1, .55 * k), (ban + .02, .15), (ban + .28, .5 * k), (end + .1, .95 * k), (end + .7, .75 * k), (n - .1, .3 * k))
        c.slide("smile_" + s, (0, .1), (ami, .35 * k), (ban, .4 * k), (end - .05, .55), (end + .2, 1), (n - .5, .95 * k), (n, .6 * k))
    c.slide("squint", (0, 0), (end, .05), (end + .25, .55), (n - .1, .3))
    c.slide("ee", (end + .12, .0), (end + .3, .35), (end + .9, .3), (n - .2, 0))                      # the grin shows some teeth
    c.slide("lip_up", (end + .12, 0), (end + .3, .25), (end + .9, .2), (n - .2, 0))
    return c.write()


def peek(rig):
    c = Clip(rig, "Peek", 5.6)
    # chin drops, the sunglasses follow a moment later and stop with a tiny bounce
    c.turn("head", "nod", (0, 0), (.25, -2.5), (.75, 12), (1.1, 9.5), (3.3, 10), (3.65, 12.5), (3.95, -7), (4.3, -2), (5.6, 0))
    c.turn("neck", "nod", (0, 0), (.8, 2), (3.6, 2), (4.0, -1), (4.6, 0))
    c.turn("glasses", "nod", (0, 0), (.62, 0), (.98, -14.5), (1.1, -13.2), (1.22, -14), (3.72, -14), (3.9, 1.6), (4.02, -1.2), (4.14, 0))
    c.move("glasses", "y", (0, 0), (.62, 0), (.98, .0105), (3.72, .0105), (3.9, 0))
    c.turn("head", "look", (0, 0), (.8, 2), (1.8, -5), (2.6, 5), (3.6, 3), (4.4, 0))
    c.turn("head", "tilt", (0, 0), (1.2, 2), (2.3, -2), (2.75, 6), (3.5, 5), (4.2, 0))
    c.gaze((0, 0, 0), (.5, 0, -.08), (1.35, -.30, -.09), (1.95, .28, -.09), (2.4, 0, -.09), (3.9, 0, 0), (5.0, 0, 0))
    c.blink(1.35, 1.92, 3.85)
    c.blink(2.85, eyes="R", hold=.22)                                                                              # the wink
    c.slide("squint", (0, 0), (2.7, 0), (2.85, .25), (3.2, 0))
    c.slide("wide", (0, 0), (.7, .0), (1.0, .8), (2.6, .75), (2.8, .2), (3.3, .6), (3.8, 0))
    c.slide("brow_up_L", (0, 0), (.9, .1), (1.25, .9), (2.6, .7), (2.85, 1), (3.4, .8), (3.9, .1), (5.6, 0))
    c.slide("brow_up_R", (0, 0), (.9, .1), (1.25, .55), (2.6, .45), (2.85, 0), (3.4, .3), (3.9, .1), (5.6, 0))
    c.slide("smile_L", (0, 0), (1.3, .15), (2.6, .35), (2.95, .6), (4.2, .7), (5.6, 0))
    c.slide("smile_R", (0, 0), (1.3, .1), (2.6, .25), (2.95, 1), (4.2, .7), (5.6, 0))
    c.slide("sneer", (0, 0), (3.55, 0), (3.78, .8), (4.05, 0))                                                    # a nose scrunch flicks them back up
    return c.write()


def wow(rig):
    c = Clip(rig, "Wow", 4.2)
    c.turn("head", "nod", (0, 0), (.18, 3), (.42, -9), (1.3, -7), (1.7, 3), (1.95, -3), (2.2, 3), (2.45, -3), (2.7, 2), (2.95, -2), (3.4, 0), (4.2, 0))
    c.turn("neck", "nod", (0, 0), (.42, -4), (1.3, -3), (1.9, 2), (3.4, 0))
    c.turn("head", "tilt", (0, 0), (.5, -2), (1.8, 4), (3.0, 3), (4.0, 0))
    c.turn("head", "look", (0, 0), (.5, 3), (1.8, -4), (3.2, -2), (4.1, 0))
    c.slide("jaw", (0, 0), (.16, 0), (.42, .85), (1.2, .75), (1.55, .3), (1.75, .6), (1.98, .35), (2.22, .6), (2.47, .3), (2.72, .45), (3.1, .12), (3.7, 0))
    c.slide("oo", (0, 0), (.42, .35), (1.2, .3), (1.55, 0))
    c.slide("wide", (0, 0), (.3, 1), (1.3, .9), (1.6, 0))
    c.slide("squint", (0, 0), (1.5, 0), (1.8, .8), (3.0, .6), (3.8, 0))
    c.slide("lip_up", (0, 0), (1.5, 0), (1.8, .35), (2.8, .3), (3.4, 0))
    c.slide("ee", (0, 0), (1.5, 0), (1.8, .35), (2.9, .3), (3.5, 0))
    for s, k in (("L", 1), ("R", .92)):
        c.slide("brow_up_" + s, (0, 0), (.14, 0), (.36, 1 * k), (1.3, .9 * k), (1.8, .35), (3.0, .25), (3.9, 0))
        c.slide("smile_" + s, (0, 0), (1.3, 0), (1.75, 1), (3.0, .85 * k), (4.1, 0))
    c.blink(.12, 1.5, 3.5)
    return c.write()


def run():
    load("7_rig")
    rig = bpy.data.objects["RIG_Shades"]
    s = bpy.context.scene
    s.render.fps = FPS
    acts = [f(rig) for f in (bangali, talk, peek, wow, idle)]
    s.timeline_markers.clear()
    rig.animation_data.action = acts[0]
    s.frame_start, s.frame_end = 0, int(acts[0].frame_end)
    s.frame_set(0)
    save("8_perform")


if __name__ == "__main__":
    run()
