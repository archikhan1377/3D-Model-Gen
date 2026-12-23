"""Put everything in one Blender scene: stage, fighters, motion, cameras, lights and effects.

    python film.py fight.blend            build and save the whole film
    python film.py --test 27 268 400      just render a few frames, to check the look"""
import pickle, sys, time
from multiprocessing import Pool
import cameras, choreo, fx, stage
from choreo import FPS, N, SMASH, BURST, SLAM, FIRE, Fighter, hero as HK, rival as RK
from rig import *


def setup():
    """The two fighters' motion and the camera for every frame."""
    M = pickle.load(open(f"{BUILD}/motion.pkl", "rb"))
    h, r = Fighter("hero", HK, 1), Fighter("rival", RK, -1)
    h.aim_all(r)
    h, r = fx.Body(h, M["hero"]), fx.Body(r, M["rival"])
    cam = cameras.path([h.at("hips", i) for i in range(N + 1)], [r.at("hips", i) for i in range(N + 1)])
    return h, r, cam


def fx_material(kind):
    n = Nodes(f"MAT_Fx{kind}")
    c = n.node("Attribute", attribute_name="Fx").node
    rgb_, a = c.outputs["Color"], c.outputs["Alpha"]
    if kind == "Rock":
        return n.finish(n.node("BsdfPrincipled", {"Base Color": rgb_, "Roughness": .8}))
    clear = n.node("BsdfTransparent", {"Color": n.node("CombineColor", {k: n.math("SUBTRACT", 1., a) for k in ("Red", "Green", "Blue")})})
    if kind == "Glow":
        m = n.finish(n.node("AddShader", {0: n.node("Emission", {"Color": rgb_, "Strength": 1.}), 1: clear}))
    else:
        m = n.finish(n.node("MixShader", {0: a, 1: n.node("BsdfTransparent"), 2: n.node("BsdfDiffuse", {"Color": rgb_})}))
    m.cycles.emission_sampling = "NONE"
    return m


_S = None


def _start():
    global _S
    h, r, cam = setup()
    _S = h, r, fx.contact(h, r), cam


def _frame(i):
    F = fx.make_frame(i, _S[0], _S[1], _S[2], _S[3][i])
    return i, {k: fx.pack(p) for k, p in (("Glow", F.glow), ("Dust", F.dust), ("Rock", F.rock))}


def effects(frames):
    """One small mesh per frame and kind; each is switched on for its own frame only."""
    with Pool(4, _start) as pool:
        made = pool.map(_frame, frames, chunksize=6)
    mats = {k: fx_material(k) for k in ("Glow", "Dust", "Rock")}
    total = 0
    for i, sets in made:
        for k, m in sets.items():
            if m is None:
                continue
            ob = add_mesh(f"FX_{k}_{i + 1:03d}", m[0], m[1], "COL_Effects", k == "Dust")
            attr(ob, "Fx", m[2], "FLOAT_COLOR")
            ob.data.materials.append(mats[k])
            total += len(m[0])
            if k != "Rock":
                ob.visible_shadow = ob.visible_diffuse = False
            bag = new_action(ob, f"AN_{ob.name}")
            for path in ("hide_render", "hide_viewport"):
                set_curve(bag, path, 0, [i, i + 1, i + 2], [1, 0, 1], "CONSTANT")
    return total


def key_light(name, frames, loc, power, color, size=.35):
    l = bpy.data.lights.new(name, "POINT")
    l.shadow_soft_size, l.color, l.energy = size, color, 0
    o = bpy.data.objects.new(name, l)
    collection("COL_Lights").objects.link(o)
    bag = new_action(o, f"AN_{name}")
    for k in range(3):
        set_curve(bag, "location", k, frames, np.array(loc)[:, k])
    set_curve(new_action(l, f"AN_{name}_power", "LIGHT"), "energy", 0, frames, power)


def flash(t, *hits):
    """Sum of quick flashes: (time, brightness, fade seconds)."""
    return sum(p * np.exp(-(t - t0) / d) for t0, p, d in hits if t >= t0 - 1e-6)


def build(frames=None):
    reset()
    s = bpy.context.scene
    s.name, s.frame_start, s.frame_end, s.render.fps = "Fight", 1, N, FPS
    stage.build()
    h, r, cam = setup()
    M = {"hero": h.M, "rival": r.M}
    arms = {}
    for kind in ("hero", "rival"):
        arm, S = build_fighter(kind)
        bake(arm, S, M[kind], 1, f"AN_{kind}_fight")
        arms[kind] = arm
    fr = np.arange(1, N + 2)
    T = (fr - 1) / FPS

    # the rival waits out of sight until his own entrance
    for ob in arms["rival"].children:
        bag = new_action(ob, f"AN_{ob.name}_entrance")
        for path in ("hide_render", "hide_viewport"):
            set_curve(bag, path, 0, [1, int(round(2.30 * FPS)) + 2 - 1], [1, 0], "CONSTANT")

    # eyes and cracks light up with each fighter's power
    glow = {"hero": [2.2 * max(fx.hero_power(t) - .55, 0) for t in T],
            "rival": [(.5 + 5.5 * min(fx.rival_power(t) + .22, 1.6)) * (1 if t < 17.2 else max(0, 1 - (t - 17.2) / .7)) * (.12 if t < 2.76 else 1) for t in T]}
    for m in bpy.data.materials:
        if m.node_tree and "GLOW POWER" in m.node_tree.nodes:
            kind = m.name.split("_")[1]
            bag = new_action(m.node_tree, f"AN_{m.name}_glow", "NODETREE")
            set_curve(bag, 'nodes["GLOW POWER"].outputs[0].default_value', 0, fr, glow[kind])

    # camera
    c = bpy.data.cameras.new("CAM_Fight")
    co = bpy.data.objects.new("CAM_Fight", c)
    collection("COL_Lights").objects.link(co)
    s.camera, co.rotation_mode, c.sensor_width, c.clip_start, c.clip_end = co, "QUATERNION", 36, .03, 600
    q, focus = [], []
    for i, (P, T_, L, roll) in enumerate(cam):
        q.append(np.array((Matrix.Rotation(roll, 3, Vector(T_ - P).normalized()) @ Vector(T_ - P).to_track_quat("-Z", "Y").to_matrix()).to_3x3()))
        t = i / FPS
        who = r if 2.3 <= t < 3.9 else h
        f = unit(T_ - P)
        focus.append((who.at("chest", i, 1) - P) @ f)
    bag = new_action(co, "AN_Camera")
    inter = np.array(["CONSTANT" if any(abs((i + 1) / FPS - k) < .5 / FPS for k in cameras.CUTS) else "LINEAR" for i in range(len(cam))])
    q = quats(q)
    curves = [set_curve(bag, "location", k, fr, [x[0][k] for x in cam]) for k in range(3)] + [set_curve(bag, "rotation_quaternion", k, fr, q[:, k]) for k in range(4)]
    bag = new_action(c, "AN_Lens", "CAMERA")
    curves += [set_curve(bag, "lens", 0, fr, [x[2] for x in cam]), set_curve(bag, "dof.focus_distance", 0, fr, focus),
               set_curve(bag, "dof.aperture_fstop", 0, fr, [1.6 if (t < 3.9 or t >= 18.1 or 15.2 <= t < 16.55) else 5.6 for t in T])]
    for k in curves:                                                 # hold the last frame of a shot instead of gliding into the next
        for p, m in zip(k.keyframe_points, inter):
            p.interpolation = m
    c.dof.use_dof = True

    # lights that follow the effects
    F0 = np.array([0, -.55, .25])
    pal = lambda i: (h.at("hand.L", i, mid=True) + h.at("hand.R", i, mid=True)) / 2
    key_light("LGT_HeroAura", fr, [h.at("spine2", i) + F0 for i in range(N + 1)],
              [55 * max(fx.hero_power(t) - .3, 0) * (1 + .25 * np.sin(t * 71) * np.sin(t * 43)) * (0 if 2.3 <= t < 3.9 else 1) for t in T], fx.TEAL)
    key_light("LGT_RivalAura", fr, [r.at("spine2", i) + F0 for i in range(N + 1)],
              [60 * max(fx.rival_power(t) - .3, 0) * (1 + .25 * np.sin(t * 67) * np.sin(t * 39)) * (0 if t < 2.3 else 1) for t in T], fx.ORANGE)
    hits = fx.contact(h, r)
    pos, pw = [], []
    for i, t in enumerate(T):
        past = [x for x in hits if x[0] <= t + 1e-6 and x[0] < 16.9]
        pos.append((past[-1][1] if past else np.zeros(3)) + [0, -.5, .1])
        pw.append(flash(t, *[(x[0], 90 * x[2], .07) for x in past[-1:]]))
    key_light("LGT_Hits", fr, pos, pw, (1., .82, .62))
    smash = (r.exact("hand.L", SMASH) + r.exact("hand.R", SMASH)) / 2 * [1, 1, 0] + [0, -.3, .7]
    key_light("LGT_Smash", [1, 2], [smash, smash], [0, 0], fx.ORANGE, .6)
    bag = bpy.data.lights["LGT_Smash"].animation_data
    bag.action = None
    set_curve(new_action(bpy.data.lights["LGT_Smash"], "AN_Smash_power", "LIGHT"), "energy", 0, fr, [flash(t, (SMASH, 900, .22)) for t in T])
    beam, bp = [], []
    for i, t in enumerate(T):
        p = pal(i) if t < 16.5 else h.at("hand.L", i, 1) + [.35, 0, 0] if t < 17.0 else (h.at("hand.L", i, 1) + r.at("chest", int(17.0 * FPS))) / 2
        beam.append(p + [0.1, -.35, .15])
        u = np.clip((t - 15.35) / 1.15, 0, 1)
        bp.append((12 + 60 * u) * (15.35 <= t < 16.62) * (1 + .3 * np.sin(t * 80)) + (260 * np.clip((17.62 - t) / .22, 0, 1) if t >= FIRE and t < 17.62 else 0) + flash(t, (17.0, 900, .12)) * (t < 18.1))
    key_light("LGT_Beam", fr, beam, bp, (.35, 1., .85), .3)

    # the world goes dark while the hero gathers the storm
    dim = np.array([np.interp(t, [15.2, 15.7, 16.6, 17.0, 17.7, 18.0], [1, .38, .30, .55, .75, 1]) for t in T])
    for name in ("LGT_Key", "LGT_Fill", "LGT_RimOrange"):
        l = bpy.data.lights[name]
        set_curve(new_action(l, f"AN_{name}_dim", "LIGHT"), "energy", 0, fr, dim * l.energy)
    w = s.world
    for n in w.node_tree.nodes:
        if n.type == "BACKGROUND":
            bag = new_action(w.node_tree, "AN_World_dim", "NODETREE")
            set_curve(bag, f'nodes["{n.name}"].inputs[1].default_value', 0, fr, dim * n.inputs[1].default_value)

    total = effects(range(N + 1) if frames is None else [f - 1 for f in frames])
    print(f"scene built: {len(bpy.data.objects)} objects, {total / 1e6:.1f} M effect vertices")
    for x in list(bpy.data.collections):
        if x.name == "COL_Effects" and x.name not in s.collection.children:
            s.collection.children.link(x)
    return s


if __name__ == "__main__":
    t0 = time.time()
    if sys.argv[1] == "--sheet":                                      # tiny frames, to check the whole film quickly
        out, a, b, step = sys.argv[2], *map(int, sys.argv[3:6])
        s = build(range(a, b, step))
        for f in range(a, b, step):
            s.frame_set(f)
            quick_render(f"{out}_{f:03d}.png", 384, 216, 3)
    elif sys.argv[1] == "--test":
        out, fr = sys.argv[2], [int(x) for x in sys.argv[3:]]
        s = build(fr)
        print(f"built in {time.time() - t0:.0f} s", flush=True)
        for f in fr:
            t0 = time.time()
            s.frame_set(f)
            quick_render(f"{out}_{f:03d}.png", 800, 450, 8)
            print(f"frame {f}: {time.time() - t0:.1f} s", flush=True)
    else:
        build()
        settings(1280, 720, 10)
        bpy.ops.wm.save_as_mainfile(filepath=os.path.abspath(sys.argv[1]), compress=True)
        print(f"saved in {time.time() - t0:.0f} s, {os.path.getsize(sys.argv[1]) / 1e6:.0f} MB")
