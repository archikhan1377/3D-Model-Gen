"""VOLT, from the reference picture: slicked black hair, stubble, open teal plaid shirt, white tank top, dark leather
trousers with thigh straps, fingerless gloves, wrist wraps and boots."""
import numpy as np
import human as H
from bl import Nodes, rgb
from body_kit import FINGERS, TEX, islands, normals, smooth_points, sstep, subset, unit

SUIT = "clothes/male_casualsuit05"
LIMB = ["upperarm", "lowerarm", "hand"] + [f"{f}_0{k}" for f in FINGERS for k in (1, 2, 3)]


def skin_layers(F, tank=True, glove_end=.55, wrap=(.60, .97)):
    """Distances (in metres) to the edges of the tank top, gloves and wraps, measured at every skin point.
    Positive means covered. The material switches at exactly zero, which gives a clean edge on any mesh."""
    p = F.co[:H.BODY]
    x, y, z = p.T
    sho, far = F.sk["upperarm_l"][0][2], np.full(len(p), -1.0)
    neck = np.where(y < .0, sho - .035 + .075 * (np.abs(x) / .095) ** 2.4, sho + .035)
    arms = F.weight_of(F.w[:H.BODY], *[f"{b}_{s}" for b in LIMB for s in "lr"])
    head = F.weight_of(F.w[:H.BODY], "head", "neck_01")
    sd_tank = np.where((arms > .5) | (head > .6) | (z < 1.0), far, neck - z) if tank else far
    sd_glove, sd_wrap, arm_v = far.copy(), far.copy(), np.zeros(len(p))
    for s in "lr":
        w = F.w[:H.BODY]
        t = F.finger_line(p, s)
        thumb = F.weight_of(w, f"thumb_02_{s}", f"thumb_03_{s}") > .4
        t = np.where(thumb, F.along(p, f"thumb_02_{s}") + .1, t)
        hand = F.weight_of(w, f"hand_{s}", *[f"{f}_0{k}_{s}" for f in ("thumb", "index", "middle", "ring", "pinky") for k in (1, 2, 3)])
        a, b, _ = F.sk[f"lowerarm_{s}"]
        L = np.linalg.norm(b - a)
        ta = F.along(p, f"lowerarm_{s}")
        lower = F.weight_of(w, f"lowerarm_{s}", f"hand_{s}") > .5
        inside = (hand > .3) | (lower & (ta > .9))
        sd_glove = np.where(inside, np.minimum((glove_end - t) * .035, (ta - .955) * L), sd_glove)
        sd_wrap = np.where(lower & (hand < .8), np.minimum(ta - wrap[0], wrap[1] - ta) * L, sd_wrap)
        arm_v = np.where(lower, ta * L, arm_v)
    return sd_tank, sd_glove, sd_wrap, arm_v


def body(F, tint, tank=True, stubble=.62, glow=None, hide=None, glove=("#161514", "#4A433C"), wrap_col="#A99A80",
         glove_end=.55, wrap=(.60, .97), texture="young_lightskinned_male_diffuse2.png", tank_col="#D6D2CA"):
    _, f, vt, ft, grp = H.base()
    F.keys = F.face_keys(lambda v: H.to_blender(v)[:H.BODY])
    sdt, sdg, sdw, armv = skin_layers(F, tank, glove_end, wrap)
    k = np.flatnonzero(grp == "body")
    faces, uvi = [f[i] for i in k], [ft[i] for i in k]
    co = F.co[:H.BODY].copy()
    torso = sstep(0, .02, sdt)
    co = smooth_points(co, faces, torso, 10)                      # cloth bridges over the muscles
    nm = normals(co, faces)
    puff = .0040 * sstep(-.001, .003, sdt) + .0026 * sstep(-.002, .002, sdg) + .0024 * sstep(-.002, .002, sdw) * (sdg < 0)
    co = co + nm * puff[:, None]

    p = F.co[:H.BODY]
    x, y, z = p.T
    h0, h1 = F.sk["head"][0], F.sk["head"][1]
    face_y = p[(np.abs(x) < .03) & (z > h0[2])][:, 1].min()
    nose_z = p[np.argmin(np.where((np.abs(x) < .02) & (z > h0[2]), y, 9))][2]
    lip_z = nose_z - .036
    back = np.clip((y - face_y - .03) / .09, 0, 1)                          # 0 at the chin, 1 at the ears
    top_edge = nose_z - .010 + .052 * back ** 1.6                           # the beard line climbs to the sideburns
    low_edge = nose_z - .098 + .050 * back
    jaw = sstep(top_edge + .006, top_edge - .010, z) * sstep(low_edge - .012, low_edge + .010, z)
    side = sstep(face_y + .128, face_y + .108, y)
    lips = np.exp(-((x / .027) ** 2 + ((z - lip_z) / .012) ** 2) ** 1.5) * (y < face_y + .045)
    head_w = F.weight_of(F.w[:H.BODY], "head", "neck_01") > .5
    beard = np.where(head_w, np.maximum(jaw, 0) * side * (1 - np.clip(lips * 1.6, 0, 1)), 0)

    sub = subset(dict(co=co, w=F.w[:H.BODY], faces=faces, uv=vt, uvi=uvi), ~hide if hide is not None else np.ones(H.BODY, bool))
    u = sub["used"]

    n = Nodes(f"MAT_{F.name}_body")
    img = n.image(f"{H.MH}/skins/textures/{texture}")
    c = n.mix(img.outputs[0], tint, 1, "MULTIPLY")
    pores = n.add("ShaderNodeTexNoise", Vector=F.rest_uv(n, 1), Scale=420.0, Detail=3.0)
    blotch = n.add("ShaderNodeTexNoise", Vector=F.rest_uv(n, 1), Scale=14.0, Detail=4.0)
    c = n.mix(c, n.mix(c, (.55, .30, .24, 1), .6, "MULTIPLY"), n.ramp(blotch.outputs[0], (.45, 0), (.75, .35)))
    hairs = n.add("ShaderNodeTexNoise", Vector=F.rest_uv(n, 1), Scale=900.0, Detail=1.0)
    bm = n.math("MULTIPLY", F.attr(n, "beard"), n.math("ADD", stubble, n.math("MULTIPLY", n.math("SUBTRACT", hairs.outputs[0], .5), 1.6)), clamp=True)
    c = n.mix(c, (.012, .010, .010, 1), bm)
    rough = n.math("ADD", .36, n.math("MULTIPLY", pores.outputs[0], .22))

    folds = F.triplanar(n, "fold_height.png", 1.5, False)
    weave = F.triplanar(n, "cloth_height.png", 14, False)
    dirt = F.triplanar(n, "leather_wear.png", 2.2, False)
    grain = F.triplanar(n, "leather_wear.png", 14, False)
    over = lambda a: n.math("GREATER_THAN", F.attr(n, a), 0.0)
    tk, gl, wr = over("sd_tank"), over("sd_glove"), over("sd_wrap")
    hem = n.math("COMPARE", F.attr(n, "sd_tank"), .008, .0012)
    tank_c = n.mix(n.mix(rgb(tank_col), rgb("#7E6750"), n.ramp(dirt, (.62, 0), (.95, .85))), rgb("#8C867C"), n.math("MULTIPLY", hem, .6))
    glove_c = n.mix(rgb(glove[0]), rgb(glove[1]), n.ramp(grain, (.55, 0), (.9, 1)))
    turn = n.math("FRACT", n.math("DIVIDE", F.attr(n, "arm_v"), .017))
    wrap_c = n.mix(n.mix(rgb(wrap_col), rgb("#5E4C3A"), n.ramp(dirt, (.45, 0), (.9, .8))), (.05, .04, .03, 1),
                   n.ramp(turn, (0, .8), (.12, 0)))
    c = n.mix(n.mix(n.mix(c, tank_c, tk), wrap_c, wr), glove_c, gl)
    rough = n.math("ADD", n.math("MULTIPLY", rough, n.math("SUBTRACT", 1.0, n.math("MAXIMUM", tk, wr))),
                   n.math("MULTIPLY", n.math("MAXIMUM", tk, wr), .9))
    rough = n.math("ADD", n.math("MULTIPLY", rough, n.math("SUBTRACT", 1.0, gl)), n.math("MULTIPLY", gl, .42))
    hgt = n.math("ADD", n.math("MULTIPLY", n.math("MULTIPLY", folds, tk), 14.0), n.math("MULTIPLY", weave, n.math("MAXIMUM", tk, wr)))
    hgt = n.math("ADD", hgt, n.math("MULTIPLY", n.math("MULTIPLY", turn, wr), 3.0))
    hgt = n.math("ADD", hgt, n.math("MULTIPLY", n.math("MULTIPLY", grain, gl), 1.2))
    hgt = n.math("ADD", hgt, n.math("MULTIPLY", pores.outputs[0], .22))
    bump = n.add("ShaderNodeBump", Strength=.55, Distance=.0011, Height=hgt)
    glow_mask, extra = np.zeros(len(p)), {}
    if glow:                                                                # branching veins of light under the skin
        glow_mask = glow[1](F, p)
        warp = n.add("ShaderNodeTexNoise", Vector=F.rest_uv(n, 1), Scale=22.0, Detail=3.0)
        at = n.add("ShaderNodeVectorMath", dict(operation="ADD"), i0=F.rest_uv(n, 1),
                   i1=n.add("ShaderNodeVectorMath", dict(operation="SCALE"), i0=warp.outputs[1], i3=.035).outputs[0])
        vor = n.add("ShaderNodeTexVoronoi", dict(feature="DISTANCE_TO_EDGE"), Vector=at.outputs[0], Scale=15.0)
        vein = n.math("MULTIPLY", n.ramp(vor.outputs[0], (0, 1), (.012, .8), (.035, .10), (.09, 0)), F.attr(n, "glow"))
        patch = n.add("ShaderNodeTexNoise", Vector=F.rest_uv(n, 1), Scale=glow[2], Detail=2.0)
        vein = n.math("MULTIPLY", vein, n.ramp(patch.outputs[0], (.46, 0), (.60, 1)))
        vein = n.math("MULTIPLY", vein, n.math("SUBTRACT", 1.0, n.math("MAXIMUM", tk, n.math("MAXIMUM", wr, gl))))
        power = n.add("ShaderNodeValue")
        power.name = power.label = "POWER"                                  # keyframed by the fight
        power.outputs[0].default_value = .4
        extra = dict(Emission_Color=rgb(glow[0]), Emission_Strength=n.math("MULTIPLY", vein, n.math("MULTIPLY", power.outputs[0], 9.0)))
        char = n.math("MULTIPLY", n.ramp(vor.outputs[0], (0, 1), (.16, 0)), n.math("MULTIPLY", F.attr(n, "glow"), n.ramp(patch.outputs[0], (.42, 0), (.62, 1))))
        c = n.mix(c, glow[3] if len(glow) > 3 else (.10, .05, .04, 1), n.math("MULTIPLY", char, .75))
    bs = n.add("ShaderNodeBsdfPrincipled", Base_Color=c, Roughness=rough, Normal=bump.outputs[0],
               Subsurface_Weight=.0, Specular_IOR_Level=.45, **extra)
    n.surface(bs)
    F.object("Body", sub["co"], sub["faces"], sub["uv"], sub["uvi"], n.mat, F.pad(sub["w"]),
             attrs=dict(sd_tank=sdt[u], sd_glove=sdg[u], sd_wrap=sdw[u], arm_v=armv[u], beard=beard[u], glow=glow_mask[u]),
             keys={a: d[u] for a, d in F.keys.items()}, subdiv=1)
    F.body_co, F.body_faces, F.beard = co, faces, beard


def torso_profile(phi):
    a, b = .19, .13
    return a * b / np.sqrt((b * np.sin(phi)) ** 2 + (a * np.cos(phi)) ** 2)


def shirt(F, suit, lab):
    """Turns the jacket pattern into an open flannel: sleeves cut at the elbow, front pulled open, hem flared."""
    keep = (lab == F.jacket) | ((lab == F.inner) & (suit["co"][:, 2] > F.sk["upperarm_l"][0][2] + .028))
    for s in "lr":
        lower = F.weight_of(suit["w"], f"lowerarm_{s}", f"hand_{s}") > .5
        keep &= ~(lower & (F.along(suit["co"], f"lowerarm_{s}") > .27))
    c = subset(suit, keep)
    co = c["co"].copy()
    arm = F.weight_of(c["w"], *[f"{b}_{s}" for b in ("upperarm", "lowerarm") for s in "lr"])
    yc = -.01
    phi, r = np.arctan2(co[:, 0], -(co[:, 1] - yc)), np.hypot(co[:, 0], co[:, 1] - yc)
    z = co[:, 2]
    top = F.sk["upperarm_l"][0][2]
    open_deg = np.interp(z, [.95, 1.1, 1.3, top - .06, top + .05], [56, 44, 30, 14, 0])
    a0, half = np.radians(6), np.radians(100)
    a1 = a0 + np.radians(open_deg)
    ap = np.abs(phi)
    new = np.where(ap < half, a1 + np.clip(ap - a0, 0, None) * (half - a1) / (half - a0), ap)
    new = ap + (new - ap) * (1 - sstep(.3, .7, arm))
    r2 = r * torso_profile(new) / torso_profile(ap)
    tail = sstep(1.13, .97, z)
    r2 = r2 + .030 * tail + .004
    sg = np.sign(phi)
    body_part = arm < .7
    co[body_part] = np.stack([np.sin(new) * sg * r2, yc - np.cos(new) * r2, z - .055 * tail], -1)[body_part]

    rest = co
    uv, uvi, period = [], [], .175
    for f in c["faces"]:
        q = rest[f]
        if arm[f].mean() > .55:
            s = "l" if q[:, 0].mean() > 0 else "r"
            low = F.weight_of(c["w"][f], f"lowerarm_{s}").mean() > .5
            a, b, _ = F.sk[f"{'lowerarm' if low else 'upperarm'}_{s}"]
            ax = unit(b - a)
            e1 = unit(np.array([0, -1.0, 0]) - ax * -ax[1])
            e2 = np.cross(ax, e1)
            d = q - a
            ang, v = np.arctan2(d @ e2, d @ e1), d @ ax
            u = np.unwrap(ang) * .062
        else:
            u, v = np.unwrap(np.arctan2(q[:, 0], -(q[:, 1] - yc))) * .155, q[:, 2]
        uvi.append(list(range(len(uv), len(uv) + len(f))))
        uv += np.stack([u / period, v / period], -1).tolist()
    # loose bones: six flaps around the hem share the cloth below the belt line
    w = F.pad(c["w"])
    ang = np.arctan2(co[:, 0], -(co[:, 1] - yc))
    share = np.stack([np.exp(-(((ang - np.radians(a) + np.pi) % (2 * np.pi) - np.pi) / .55) ** 2) for a in F.tail_angles.values()], 1)
    share /= share.sum(1, keepdims=True)
    k = (sstep(1.16, .99, co[:, 2]) * (arm < .3))[:, None]
    w = w * (1 - k)
    for i, b in enumerate(F.tail_angles):
        w[:, F.names.index(b)] += (share[:, i:i + 1] * k)[:, 0]
    n = Nodes("MAT_volt_plaid")
    img = n.image(f"{TEX}/plaid_color.png")
    dirt = F.triplanar(n, "leather_wear.png", 1.8, False)
    col = n.mix(img.outputs[0], rgb("#3B3126"), n.ramp(dirt, (.62, 0), (1, .55)))
    b1 = n.add("ShaderNodeBump", Strength=.55, Distance=.014, Height=F.triplanar(n, "fold_height.png", 1.7, False))
    b2 = n.add("ShaderNodeBump", Strength=.25, Distance=.0006, Height=n.image(f"{TEX}/plaid_height.png", False).outputs[0], Normal=b1.outputs[0])
    n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.88, Normal=b2.outputs[0], Sheen_Weight=.2))
    F.object("Shirt", co, c["faces"], np.array(uv), uvi, n.mat, w, subdiv=1, solid=.004)
    return co, c["faces"]


def trousers(F, c, color="#232120", wear="#51493F", hem=.115, puff=0.0, cloth=None, name="Trousers"):
    c = subset(c, c["co"][:, 2] > hem)
    co = c["co"].copy()
    nm = normals(co, c["faces"])
    knee_f = np.zeros(len(co))
    pad = np.full(len(co), -.05)
    bag = np.zeros(len(co))
    for s in "lr":
        a, b, _ = F.sk[f"calf_{s}"]
        d = co - a
        side = (co[:, 0] > 0) == (s == "l")
        up = unit(F.sk[f"thigh_{s}"][0] - a)
        t = np.where(d @ up > 0, d @ up, -(d @ unit(b - a)))
        front = sstep(.02, -.05, d[:, 1])
        knee_f = np.where(side, np.exp(-((t - .0) / .10) ** 2) * front, knee_f)
        pad = np.where(side, .13 - np.abs(t - .01), pad)
        low = np.linalg.norm(b - a) + t                                   # height above the ankle
        bag = np.where(side, sstep(.0, .10, low) * 0 + np.exp(-((low - .10) / .07) ** 2), bag)
    co = co + nm * (.002 + puff * sstep(1.05, .75, co[:, 2]) + .010 * bag)[:, None]
    if cloth:                                                       # soft cotton instead of leather
        n = Nodes(f"MAT_{F.name}_trousers")
        w = F.triplanar(n, "leather_wear.png", 1.4, False)
        nmap = n.add("ShaderNodeNormalMap", Color=n.image(f"{H.MH}/{SUIT}/male_casualsuit05_normal.png", False).outputs[0], Strength=2.6)
        b = n.add("ShaderNodeBump", Strength=.8, Distance=.016, Height=F.triplanar(n, "fold_height.png", 1.3, False), Normal=nmap.outputs[0])
        n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=n.mix(rgb(cloth[0]), rgb(cloth[1]), n.ramp(w, (.4, 0), (.8, 1))),
                        Roughness=.8, Normal=b.outputs[0], Sheen_Weight=.2))
        mat = n.mat
    else:
        n = Nodes(f"MAT_{F.name}_trousers")
        g = F.triplanar(n, "leather_wear.png", 7, False)
        w = F.triplanar(n, "leather_wear.png", 1.6, False)
        kn = F.attr(n, "knee")
        worn = n.math("ADD", n.math("MULTIPLY", kn, .42), w)
        col = n.mix(rgb(color), rgb(wear), n.ramp(worn, (.60, 0), (1.05, .9)))
        seam = n.math("COMPARE", F.attr(n, "pad"), 0.0, .0022)
        col = n.mix(col, (.01, .009, .008, 1), n.math("MULTIPLY", seam, .8))
        nmap = n.add("ShaderNodeNormalMap", Color=n.image(f"{H.MH}/{SUIT}/male_casualsuit05_normal.png", False).outputs[0], Strength=1.5)
        b = n.add("ShaderNodeBump", Strength=.4, Distance=.0015, Height=n.math("SUBTRACT", g, n.math("MULTIPLY", seam, 1.5)), Normal=nmap.outputs[0])
        n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=n.math("ADD", .38, n.math("MULTIPLY", w, .3)), Normal=b.outputs[0]))
        mat = n.mat
    F.object(name, co, c["faces"], c["uv"], c["uvi"], mat, F.pad(c["w"]), attrs=dict(knee=knee_f, pad=pad), subdiv=1)
    return co, c["faces"]


def boots(F):
    c = F.fit("clothes/shoes04")
    lab = islands(c)
    big = np.bincount(lab)
    shoe = big[lab] > 300
    co = c["co"].copy()
    nm = normals(co, c["faces"])
    co = np.where(shoe[:, None], co, co + nm * .009)
    low = shoe & (co[:, 2] < .03)
    flat = nm * [1, 1, 0]
    co = co + np.where(low[:, None], unit(flat + 1e-9) * .006 * (np.linalg.norm(flat, axis=1, keepdims=True) > .4), 0)
    sole = [bool(co[f][:, 2].max() < .034) and shoe[f[0]] for f in c["faces"]]
    F.mats["boot"] = F.leather("MAT_volt_boot", "#1B1A19", "#54493E", .42, 8, .45)
    F.mats["sole"] = F.leather("MAT_volt_sole", "#3A332C", "#6D5F50", .8, 10, .6)
    F.mats["lace"] = F.fabric("MAT_volt_lace", "#4A4640", "#2A2723", 20, .2)
    for m, want in (("boot", False), ("sole", True)):
        s = subset(dict(co=co, w=c["w"], faces=[f for f, q in zip(c["faces"], sole) if q == want], uv=c["uv"],
                        uvi=[u for u, q in zip(c["uvi"], sole) if q == want]), np.ones(len(co), bool))
        F.part(m, s["co"], s["faces"], s["w"])
    F.surface((co, c["faces"]))
    for s in "lr":
        x0 = F.sk[f"foot_{s}"][0]
        fwd = unit((F.sk[f"ball_{s}"][0] - x0) * [1, 1, 0])
        side = np.cross([0, 0, 1.0], fwd)
        pts = []
        for i in range(7):                                                # eyelet rows climb the tongue of the boot
            z, back = .075 + i * .021, .5
            row = []
            for sg in (-1, 1):
                o = x0 * [1, 1, 0] + side * sg * .021 + fwd * .25 + np.array([0, 0, z])
                d = F.reach_from_outside(o, -fwd)
                row.append(o - fwd * d + fwd * .004)
            pts.append(row)
        for i in range(6):
            for a, b in ((pts[i][0], pts[i + 1][1]), (pts[i][1], pts[i + 1][0])):
                m = (a + b) / 2 + fwd * .006
                F.tube("lace", [a, (a + m) / 2 + fwd * .002, m, (b + m) / 2 + fwd * .002, b], .0027, 6)
    return co, c["faces"]


def hair(F, tint=(.05, .05, .055, 1)):
    c = F.fit("hair/short04")
    co = c["co"].copy()
    top = co[:, 2].max()
    front = sstep(.02, -.10, co[:, 1] - F.sk["head"][0][1])
    lift = sstep(top - .075, top - .01, co[:, 2])
    part = np.exp(-((co[:, 0] + .038) / .010) ** 2) * front                # side parting on his right
    wave = np.sin((co[:, 1] * 60 + co[:, 0] * 25)) * .0025
    co[:, 2] += lift * (.014 + .026 * front * sstep(-.055, .0, co[:, 0]) + wave) - .009 * part * lift
    co[:, 1] -= .010 * lift * front
    n = Nodes("MAT_volt_hair")
    i = n.image(f"{H.MH}/hair/short04/short04_diffuse.png")
    col = n.mix(i.outputs[0], tint, 1, "MULTIPLY")
    b = n.add("ShaderNodeBump", Strength=.6, Distance=.002, Height=i.outputs[0])
    n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=col, Roughness=.42, Alpha=i.outputs[1], Normal=b.outputs[0],
                    Specular_IOR_Level=.6, Anisotropic=.5))
    F.object("Hair", co, c["faces"], c["uv"], c["uvi"], n.mat, F.pad(c["w"]), subdiv=1)


def gear(F, clothes):
    F.surface((F.body_co, F.body_faces), clothes[1])                       # the belt goes under the shirt
    F.mats.update(strap=F.leather("MAT_volt_strap", "#2A201A", "#4E3F34", .5, 10, .4), metal=F.metal("MAT_volt_metal"),
                  dark=F.leather("MAT_volt_dark", "#141312", "#453E37", .45, 10, .4))
    up = np.array([0, 0, 1.0])
    pel = F.sk["pelvis"][0]
    waist = np.array([0, pel[1], 1.075])
    b = F.band("strap", waist, [0, -.06, 1], .042, .005, .30, n=72)
    p, o, a = F.on_band(-4)
    F.buckle(p, o, a, .062, .052)
    for ang in (-30, -56, 24):
        p, o, a = F.on_band(ang)
        F.box("dark", p + o * .001, o, a, (.012, .056, .006))
    q0, o0, _ = F.on_band(-28, -.02, .004)
    q1, o1, _ = F.on_band(-66, -.02, .010)
    chain = q0, o0, q1, o1
    for ang in (36, 57):
        p, o, a = F.on_band(ang, -.012, .012)
        F.box("strap", p, o, a, (.062, .082, .034), .3, .05)
        F.box("dark", p + o * .017 + a * .022, o, a, (.066, .040, .008), .4)
        F.box("metal", p + o * .023 + a * .008, o, a, (.009, .009, .005), .9)
    F.surface((F.body_co, F.body_faces), *clothes)
    # chain: hangs between two belt loops on his right hip
    q0, o0, q1, o1 = chain
    t = np.linspace(0, 1, 23)
    path = q0 + (q1 - q0) * t[:, None] + (o0 + o1) * .010 * np.sin(np.pi * t)[:, None] - up * (.075 * 4 * t * (1 - t))[:, None]
    dirs = unit(np.gradient(path, axis=0))
    th = np.linspace(0, 2 * np.pi, 11)
    for i, (c, d) in enumerate(zip(path, dirs)):
        s = unit(np.cross(d, o0))
        s = s if i % 2 else np.cross(d, s)
        F.tube("metal", c + np.outer(np.cos(th), d) * .0072 + np.outer(np.sin(th), s) * .0045, .0016, 5, caps=False)
    # thigh rig on his right leg, cargo pocket on his left
    a, b, _ = F.sk["thigh_r"]
    ax = unit(a - b)
    for k, tt in enumerate((.30, .47)):
        F.band("strap", a + (b - a) * tt, unit(ax + [.10, 0, 0]), .034, .005, .135, n=48)
        p, o, u = F.on_band(-22)
        F.box("dark", p + o * .004, o, u, (.050, .040, .012), .35)
        F.buckle(p + o * .010, o, u, .036, .030)
    p, o, u = F.on_band(-98, .055, .016)
    F.box("dark", p, o, u, (.060, .165, .034), .3)
    F.box("strap", p + o * .012 + u * .070, o, u, (.066, .040, .036), .3)
    a, b, _ = F.sk["thigh_l"]
    F.band("dark", a + (b - a) * .47, unit(a - b), .004, .0005, .135, n=40)
    p, o, u = F.on_band(72, 0, .006)
    F.mats["pocket"] = F.leather("MAT_volt_pocket", "#2A2624", "#5F5448", .5, 7, .4)
    F.box("pocket", p, o, u, (.115, .150, .026), .25)
    F.box("pocket", p + o * .008 + u * .062, o, u, (.122, .046, .020), .35)
    F.box("metal", p + o * .020 + u * .050, o, u, (.010, .010, .005), .9)
    for s, sg in (("l", 1), ("r", -1)):
        a, b, _ = F.sk[f"upperarm_{s}"]
        F.band("strap", a + (b - a) * .66, b - a, .030, .004, .10, n=40)
        ang = max(np.arange(0, 360, 10), key=lambda g: F.on_band(g)[1] @ np.array([sg * .75, -.6, .3]))
        p, o, u = F.on_band(ang)
        F.box("dark", p + o * .003, o, u, (.040, .036, .010), .35)
        F.buckle(p + o * .008, o, u, .032, .028)
        a, b, _ = F.sk[f"lowerarm_{s}"]
        F.band("cuff", a + (b - a) * .20, unit(b - a), .052, .008, .085, n=44, puff=.35)
        F.band("cuff", a + (b - a) * .235, unit(b - a), .030, .004, .085, n=44, puff=.3)
        F.band("dark", a + (b - a) * .945, unit(b - a), .026, .004, .06, n=36)
        for g in range(0, 360, 40):
            p, o, u = F.on_band(g)
            F.box("metal", p, o, u, (.007, .007, .006), .9)
        knuckles(F, s)
    n = Nodes("MAT_volt_cuff")
    t = F.triplanar(n, "plaid_color.png", 1 / .175)
    n.surface(n.add("ShaderNodeBsdfPrincipled", Base_Color=t, Roughness=.88))
    F.mats["cuff"] = n.mat


def glow(F, p):
    """VOLT's lightning runs under the skin of his forearms."""
    m = np.zeros(len(p))
    for s in "lr":
        on = F.weight_of(F.w[:len(p)], f"lowerarm_{s}", f"upperarm_{s}") > .5
        m = np.where(on, sstep(-.2, .5, F.along(p, f"lowerarm_{s}")), m)
    return m


def knuckles(F, s):
    heads = [F.sk[f"{f}_01_{s}"][0] for f in ("index", "middle", "ring", "pinky")]
    fdir = unit(F.sk[f"middle_01_{s}"][1] - F.sk[f"middle_01_{s}"][0])
    back = np.cross(heads[-1] - heads[0], fdir)
    back = unit(back * np.sign(back[2]))
    F.back = getattr(F, "back", {}) | {s: back}
    for h in heads:
        d = F.reach(h, back, .05) or .012
        p = h + back * d
        th = np.linspace(0, 2 * np.pi, 13)
        e1 = unit(np.cross(back, fdir))
        e2 = np.cross(back, e1)
        ring = np.outer(np.cos(th), e1) + np.outer(np.sin(th), e2)
        F.tube("metal", p + back * .0015 + ring * .0065, .0026, 6, rigid=True, caps=False)
        F.box("metal", p + back * .001, back, fdir, (.009, .009, .006), .8)


def build(F):
    F.tail_angles = {"tail_fl": 48, "tail_sl": 100, "tail_bl": 155, "tail_br": -155, "tail_sr": -100, "tail_fr": -48}
    extra = {}
    for k, a in F.tail_angles.items():
        d = np.array([np.sin(np.radians(a)), -np.cos(np.radians(a)), 0])
        r = torso_profile(np.radians(a))
        extra[k] = (d * r + [0, 0, 1.13], d * (r + .02) + [0, 0, .92], "spine_01")
    F.armature(extra)
    suit = F.fit(SUIT)
    suit["w"] = F.pad(suit["w"])[:, :len(F.names)]
    lab = islands(suit)
    size = np.bincount(lab)
    order = np.argsort(-size)                      # biggest is the jacket, then the jeans; two more are collars
    zmin = [suit["co"][lab == i][:, 2].min() for i in range(len(size))]
    jeans = int(np.argmin(zmin))
    jacket = int(order[0])
    collars = [i for i in range(len(size)) if i not in (jeans, jacket)]
    F.jacket, F.inner = jacket, min(collars, key=lambda i: zmin[i])   # keep the inner shirt's collar, drop the blazer lapels

    x, y, z = F.co[:H.BODY].T
    w = F.w[:H.BODY]
    legs = F.weight_of(w, *[f"{b}_{s}" for b in ("thigh", "calf", "foot", "ball") for s in "lr"]) > .3
    upper = F.weight_of(w, "upperarm_l", "upperarm_r") > .55
    for s in "lr":
        upper &= ~((F.weight_of(w, f"lowerarm_{s}") > .1) & (F.along(F.co[:H.BODY], f"lowerarm_{s}") > .05))
    back = (y > .02) & (z > 1.0) & (z < F.sk["upperarm_l"][0][2] - .05) & (F.weight_of(w, "head", "neck_01") < .05)
    body(F, (.43, .285, .205, 1), glow=("#20F0D0", glow, 11.0), hide=legs | upper | back | (z < 1.0) & (np.abs(x) < .3))
    F.head_parts("eyebrow012", (.02, .018, .018, 1))
    hair(F)
    s = shirt(F, suit, lab)
    t = trousers(F, subset(suit, lab == jeans))
    b = boots(F)
    gear(F, [s, t])
    F.flush_parts()
