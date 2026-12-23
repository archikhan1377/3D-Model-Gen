"""The finishing touches: glow, sharper 1080p picture, health bars, titles and sound.

    python post.py frames/ sound.wav fight.mp4            the whole film
    python post.py frames/ --still 185 look.png           one finished frame (frame number, file)

Want other names? Change HERO and RIVAL below."""
import functools, os, subprocess, sys
from multiprocessing import Pool
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from choreo import FPS, N, HITS, SMASH, BURST, SLAM, FIRE

HERO, HERO_TITLE = "VOLT", "STREET LIGHTNING"
RIVAL, RIVAL_TITLE = "CINDER", "THE EMBER KNIGHT"
SUPER = "THUNDER PALM"
W, H = 1920, 1080
TEAL, ORANGE, WHITE, GOLD, INK = (70, 245, 205), (255, 112, 36), (255, 255, 255), (255, 208, 84), (10, 11, 20)
FONTS = ["/usr/share/fonts/opentype/inter/InterDisplay-BlackItalic.otf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", "arialbi.ttf", "Arial Bold Italic.ttf"]
FRAMES = None
ease = lambda u: (lambda v: v * v * (3 - 2 * v))(np.clip(u, 0, 1))
out3 = lambda u: 1 - (1 - np.clip(u, 0, 1)) ** 3


@functools.lru_cache(None)
def font(size):
    for f in FONTS:
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


@functools.lru_cache(None)
def title(s, size, top=WHITE, bottom=None, stroke=0, edge=INK, squeeze=.80, track=0, glow=None):
    """Chunky slanted lettering as a premultiplied RGBA picture (floats 0..1)."""
    f, pad = font(size), int(size * .45)
    xs, x = [], 0
    for ch in s:
        xs.append(x)
        x += f.getlength(ch) + track
    w, h = int(x + 2 * pad), int(size * 1.25 + 2 * pad)
    face, line = Image.new("L", (w, h)), Image.new("L", (w, h))
    for ch, cx in zip(s, xs):
        ImageDraw.Draw(line).text((pad + cx, pad), ch, 255, f, stroke_width=stroke)
        ImageDraw.Draw(face).text((pad + cx, pad), ch, 255, f)
    face, line = (np.asarray(i, np.float32) / 255 for i in (face, line))
    ramp = np.clip((np.arange(h) - pad - size * .25) / (size * .75), 0, 1)[:, None, None]
    col = np.array(top, np.float32) / 255 * (1 - ramp) + np.array(bottom or top, np.float32) / 255 * ramp
    a = np.maximum(face, line)
    rgb = col * face[..., None] + np.array(edge, np.float32) / 255 * (a - face)[..., None]
    if glow:
        g = cv2.GaussianBlur(a, (0, 0), size * .13) * .8
        rgb = rgb + np.array(glow, np.float32) / 255 * (g * (1 - a))[..., None]
        a = a + (g * (1 - a)) * .55
    im = np.dstack([rgb, a])
    return cv2.resize(im, None, fx=squeeze, fy=1, interpolation=cv2.INTER_AREA)


def stamp(im, art, x, y, alpha=1., scale=1., ax=.5, ay=.5):
    """Lay a picture on the frame. (ax, ay) says which point of it lands on (x, y)."""
    if alpha <= .003:
        return
    if scale != 1:
        art = cv2.resize(art, None, fx=scale, fy=scale, interpolation=cv2.INTER_LINEAR if scale > 1 else cv2.INTER_AREA)
    h, w = art.shape[:2]
    x0, y0 = int(round(x - ax * w)), int(round(y - ay * h))
    a, b, c, d = max(x0, 0), max(y0, 0), min(x0 + w, W), min(y0 + h, H)
    if a >= c or b >= d:
        return
    p = art[b - y0:d - y0, a - x0:c - x0] * alpha
    im[b:d, a:c] = im[b:d, a:c] * (1 - p[..., 3:]) + p[..., :3]


def shape(im, pts, color, alpha=1., grad=None):
    """A filled polygon with smooth edges; grad = second colour at the right end."""
    if alpha <= .003:
        return
    pts = np.asarray(pts, float)
    x0, y0 = np.maximum(np.floor(pts.min(0)).astype(int) - 2, 0)
    x1, y1 = np.minimum(np.ceil(pts.max(0)).astype(int) + 3, (W, H))
    if x0 >= x1 or y0 >= y1:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((pts - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    m = (m.astype(np.float32) / 255 * alpha)[..., None]
    c = np.array(color, np.float32) / 255
    if grad is not None:
        u = np.linspace(0, 1, x1 - x0, dtype=np.float32)[None, :, None]
        c = c * (1 - u) + np.array(grad, np.float32) / 255 * u
    im[y0:y1, x0:x1] = im[y0:y1, x0:x1] * (1 - m) + c * m


def slab(x0, x1, y0, y1, slant=.35):
    s = (y1 - y0) * slant
    return [(x0 + s, y0), (x1 + s, y0), (x1, y1), (x0, y1)]


# ------------------------------------------------------------ the state of the game at any moment
def health(who, t, lag=0.):
    """Health left, 0..1. With lag, the pale 'just lost' part that drains a moment later."""
    v = 100.
    for t0, victim, dmg, *_ in HITS:
        hit = victim if victim != "block" else "rival"
        if hit == who:
            v -= dmg * (ease((t - t0 - lag) / .45) if lag else float(t >= t0))
    return max(v, 0) / 100


def meter(t):
    v = .12 + sum(.085 * (t >= x[0]) for x in HITS[:4]) + .10 * ease((t - 9.) / .3) + sum(.075 * (t >= x[0]) for x in HITS[5:11])
    return min(v + .25 * ease((t - 12.0) / .7), 1) if t < FIRE else max(0, 1 - (t - FIRE) / .35)


def combo(t):
    for run in ((7.10, 7.62), (12.95, 13.20, 13.42, 13.64, 13.90, 14.50, 17.0)):
        k = sum(t >= x for x in run)
        if k >= 2 and t < run[k - 1] + (2.6 if len(run) > 2 and k == 6 else .95):
            return k, t - run[k - 1], run[k - 1]
    return None


def portrait(who):
    """Small face picture for the health bar, cut from the film itself."""
    f, (x, y, r) = {"hero": (49, PORTRAIT["hero"]), "rival": (65, PORTRAIT["rival"])}[who]
    p = f"{FRAMES}/{f:04d}.png"
    if not os.path.exists(p):
        return None
    im = cv2.imread(p)[y - r:y + r, x - r:x + r, ::-1]
    return cv2.resize(im, (150, 150), interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255


PORTRAIT = {"hero": (645, 172, 58), "rival": (660, 128, 64)}
portrait = functools.lru_cache(None)(portrait)


def hud(im, t):
    show = out3((t - 3.92) / .35) * (1 - ease((t - 18.02) / .08))
    if show <= 0:
        return
    dy = -170 * (1 - show)
    jolt = lambda who: sum(10 * p * np.exp(-(t - t0) / .07) * np.sin((t - t0) * 95) for t0, v, _, _, p in HITS if v == who and t >= t0)
    L, gap = 690, 86
    for who, sgn, name, c1, c2 in (("hero", -1, HERO, (20, 150, 140), TEAL), ("rival", 1, RIVAL, ORANGE, (170, 36, 14))):
        y = 62 + dy + jolt(who)
        X = lambda u: W / 2 + sgn * (gap + u * L)                                 # u: 0 at the centre, 1 at the far end
        bar = lambda a, b, g=0: [(X(a) - sgn * g, y - 17 - g), (X(b) + sgn * g, y - 17 - g), (X(b) + sgn * (14 + g), y + 17 + g), (X(a) + sgn * (14 - g), y + 17 + g)]
        shape(im, bar(0, 1, 7), INK, .88)
        shape(im, bar(0, 1), (52, 50, 66), .9)
        v, ghost = health(who, t), health(who, t, .35)
        shape(im, bar(1 - ghost, 1), (255, 240, 225), .95)
        if v > 0:
            low = v < .3 and int(t * 8) % 2
            a, b = (c1, c2) if sgn < 0 else (c1, c2)
            shape(im, bar(1 - v, 1), a if not low else (255, 60, 40), 1, b if not low else (255, 90, 60))
            shape(im, [(X(1 - v), y - 17), (X(1), y - 17), (X(1) + sgn * 4, y - 8), (X(1 - v) + sgn * 4, y - 8)], WHITE, .28)
        p = portrait(who)
        px, py = X(1) + sgn * 76, y + 22
        quad = [(px - 58 + 12, py - 58), (px + 58 + 12, py - 58), (px + 58 - 12, py + 58), (px - 58 - 12, py + 58)]
        shape(im, [(a + (5 if a > px else -5), b + (5 if b > py else -5)) for a, b in quad], c2 if sgn < 0 else c1, 1)
        if p is not None:
            x0, y0 = int(px - 75), int(py - 75)
            if y0 > -150:
                m = np.zeros((150, 150), np.uint8)
                cv2.fillPoly(m, [np.round((np.array(quad) - (x0, y0)) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
                k = max(0, -y0)
                m = (m[k:].astype(np.float32) / 255)[..., None]
                im[y0 + k:y0 + 150, x0:x0 + 150] = im[y0 + k:y0 + 150, x0:x0 + 150] * (1 - m) + p[k:] * m
        stamp(im, title(name, 40, stroke=4, track=2), X(.985), y + 50, ax=1. if sgn > 0 else 0.)
        for k in range(2):                                                        # round lamps
            cx, won = X(.02 + .045 * k), sgn < 0 and k == 0 and t >= 17.35
            pts = [(cx + 11 * np.cos(a), y + 44 + 11 * np.sin(a)) for a in np.linspace(0, 2 * np.pi, 20)]
            shape(im, [((a - cx) * 1.35 + cx, (b - y - 44) * 1.35 + y + 44) for a, b in pts], INK, .85)
            shape(im, pts, GOLD if won else (70, 68, 84))
    shape(im, slab(W / 2 - 72, W / 2 + 58, 22 + dy, 112 + dy, .16), INK, .88)
    left = 60 - int(max(0, min(t, 17.0) - 5.2))
    stamp(im, title(str(left), 78, WHITE, (255, 214, 120), 0, squeeze=.86), W / 2, 66 + dy)
    # the hero's storm meter
    v, y = meter(t), 1016 + 150 * (1 - show)
    full = v >= .995
    x0, x1 = 70, 560
    shape(im, slab(x0 - 8, x1 + 8, y - 17, y + 17), INK, .85)
    shape(im, slab(x0, x1, y - 10, y + 10), (46, 48, 62), .9)
    if v > .01:
        hot = .5 + .5 * np.sin(t * 26)
        c = tuple(np.array(TEAL) * (1 - hot * .55) + np.array(WHITE) * hot * .55) if full else TEAL
        shape(im, slab(x0, x0 + (x1 - x0) * v, y - 10, y + 10), (24, 130, 150), 1, c)
    for k in (1, 2):
        xk = x0 + (x1 - x0) * k / 3
        shape(im, slab(xk - 2, xk + 2, y - 10, y + 10), INK, .9)
    stamp(im, title("STORM", 34, stroke=4, track=2), x0 - 6, y - 38, ax=0.)
    if full:
        stamp(im, title("MAX", 46, WHITE, TEAL, 4, glow=TEAL), x1 + 62, y - 6, .75 + .25 * np.sin(t * 26))
    c = combo(t)
    if c:
        k, dt, _ = c
        a = 1 - ease((dt - (.72 if k != 6 else 2.35)) / .2)
        s = 1 + .9 * np.exp(-dt / .045)
        stamp(im, title(str(k), 190, WHITE, GOLD, 10, glow=ORANGE), 190, 372, a, s)
        stamp(im, title("HITS", 74, WHITE, GOLD, 7), 262, 412, a, 1, ax=0.)


def card(im, t, t0, t1, name, sub, color, right):
    """Name plate that slides in during the entrances."""
    if not t0 <= t < t1:
        return
    u = out3((t - t0) / .22)
    x = (W + 40 - 1130 * u) if right else (-860 + 900 * u)
    x += (t - t0) * (-14 if right else 14)
    y = 792
    shape(im, slab(x - 60, x + (1400 if right else 960), y - 6, y + 128), INK, .80)
    shape(im, slab(x - 60, x + (1400 if right else 960), y + 128, y + 138), color, 1)
    shape(im, slab(x - 60, x + (1400 if right else 960), y - 16, y - 6), color, 1)
    stamp(im, title(name, 150, WHITE, color, 0, squeeze=.84, track=4), x + 26, y + 50, ax=0.)
    stamp(im, title(sub, 38, color, None, 0, squeeze=.92, track=7), x + 86 + title(name, 150, WHITE, color, 0, squeeze=.84, track=4).shape[1] * .86, y + 88, ease((t - t0 - .12) / .15), ax=0.)


def bang(im, t, t0, t1, s, size, bottom, glow, y=500, band=None):
    """Huge word that slams in, holds, and blows away."""
    if not t0 <= t < t1:
        return
    a, b = (t - t0), (t1 - t)
    scale = 1 + 2.2 * np.exp(-a / .040) + a * .05 + .5 * max(0, 1 - b / .10) ** 2
    alpha = min(ease(a / .05), ease(b / .10))
    if band:
        k = out3(a / .12) * ease(b / .10)
        shape(im, slab(-60, W * k + 60, y - 118, y + 118, .4), band, .62)
        shape(im, slab(W * (1 - k) - 60, W + 60, y - 130, y - 122, .4), glow, .95 * alpha)
        shape(im, slab(-60, W * k + 60, y + 122, y + 130, .4), glow, .95 * alpha)
    stamp(im, title(s, size, WHITE, bottom, max(8, size // 22), glow=glow, track=4), W / 2, y, alpha, scale)


def grade(im, t):
    """Glow around bright things, a little contrast, darker corners. Works at 1280x720, returns 1920x1080."""
    im = im.astype(np.float32) / 255
    lum = im.max(2, keepdims=True)
    hot = im * np.clip((lum - .72) / .25, 0, 1) ** 1.5
    small = cv2.resize(hot, (640, 360), interpolation=cv2.INTER_AREA)
    glow = sum(w * cv2.GaussianBlur(small, (0, 0), s) for s, w in ((3, .34), (9, .26), (28, .22)))
    im = cv2.resize(im, (W, H), interpolation=cv2.INTER_LANCZOS4)
    im = im + .55 * (im - cv2.GaussianBlur(im, (0, 0), 1.6))                       # sharpen after enlarging
    im = np.clip(im, 0, 1)
    im = 1 - (1 - im) * (1 - np.clip(cv2.resize(glow, (W, H), interpolation=cv2.INTER_LINEAR), 0, 1) * .75)
    im = im + .10 * (im * im * (3 - 2 * im) - im) * 2                              # gentle contrast curve
    g = im.mean(2, keepdims=True)
    im = g + (im - g) * 1.10
    y, x = np.mgrid[-1:1:H * 1j, -1:1:W * 1j].astype(np.float32)
    return np.clip(im * (1 - .26 * np.clip((x * x + y * y) / 2 - .18, 0, 1) ** 1.2)[..., None], 0, 1)


def punch_zoom(im, t):
    """For a couple of frames after a heavy blow the picture streaks outward."""
    k = max([.050 * p * np.exp(-(t - t0) / .055) for t0, _, _, _, p in HITS if p >= 1 and 0 <= t - t0 < .20] + [.07 * np.exp(-(t - SMASH) / .07) if 0 <= t - SMASH < .25 else 0])
    if k < .004:
        return im
    out = im.copy()
    for j in range(1, 7):
        z = 1 + k * j / 6
        M = np.float32([[z, 0, W / 2 * (1 - z)], [0, z, H / 2 * (1 - z)]])
        out += cv2.warpAffine(im, M, (W, H), flags=cv2.INTER_LINEAR)
    return out / 7


def finish(f):
    """Frame number -> finished 1080p picture (RGB bytes)."""
    t = (f - 1) / FPS + 1e-4
    im = cv2.imread(f"{FRAMES}/{f:04d}.png")[..., ::-1]
    im = punch_zoom(grade(im, t), t)
    for t0, a, d in ((17.0, .85, .07), (SMASH, .45, .05), (BURST, .30, .05), (SLAM, .25, .05), (14.5, .30, .04), (9.0, .30, .04), (7.62, .25, .04)):
        if 0 <= t - t0 < d * 4:
            im = im + (1 - im) * a * np.exp(-(t - t0) / d)
    im = im.astype(np.float32)
    bars = max(1 - ease((t - 3.72) / .2), ease((t - 15.2) / .15) * (1 - ease((t - 16.5) / .08)), ease((t - 18.1) / .3) if t >= 18.1 else 0)
    if bars > 0:
        h = int(76 * bars)
        im[:h] = im[H - h:] = 0
    card(im, t, 1.22, 2.30, HERO, HERO_TITLE, TEAL, False)
    card(im, t, 3.00, 3.90, RIVAL, RIVAL_TITLE, ORANGE, True)
    if not 15.2 <= t < 16.55:
        hud(im, t)
    bang(im, t, 3.98, 4.62, "ROUND 1", 210, (170, 215, 235), (60, 120, 160))
    bang(im, t, 4.72, 5.30, "FIGHT!", 300, GOLD, ORANGE)
    if 15.42 <= t < 16.55:
        a, u = t - 15.42, out3((t - 15.42) / .18)
        shape(im, slab(-80, 1010 * u, 806, 912, .5), INK, .72)
        shape(im, slab(-80, 1010 * u - 30, 916, 924, .5), TEAL, 1)
        stamp(im, title("SUPER MOVE", 34, TEAL, None, 0, track=8, squeeze=.9), 74 - 500 * (1 - u), 786, u, ax=0.)
        stamp(im, title(SUPER, 112, WHITE, TEAL, 0, track=3, glow=(30, 140, 130)), 40 - 700 * (1 - u) + a * 16, 850, u, ax=0.)
    bang(im, t, 17.42, 18.42, "K.O.", 430, (255, 120, 60), ORANGE, 520)
    bang(im, t, 18.80, 20.5, f"{HERO} WINS", 210, TEAL, (30, 190, 170), 870)
    im *= ease((t + .05) / .30) * (1 - ease((t - 19.72) / .25))
    return (np.clip(im, 0, 1) * 255 + .5).astype(np.uint8)


def start(frames):
    global FRAMES
    FRAMES = frames
    cv2.setNumThreads(1)


if __name__ == "__main__":
    if sys.argv[2] == "--still":
        start(sys.argv[1])
        Image.fromarray(finish(int(sys.argv[3]))).save(sys.argv[4])
        sys.exit()
    frames, sound, out = sys.argv[1:4]
    missing = [f for f in range(1, N + 1) if not os.path.exists(f"{frames}/{f:04d}.png")]
    assert not missing, f"{len(missing)} frames are not rendered yet, e.g. {missing[:5]}"
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-i", sound,
                           "-c:v", "libx264", "-preset", "slow", "-crf", "17", "-pix_fmt", "yuv420p", "-vf", "scale=out_color_matrix=bt709:out_range=tv",
                           "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-c:a", "aac", "-b:a", "256k", "-aac_pns", "0", "-aac_tns", "0", "-af", "volume=-1dB", "-t", f"{N / FPS}", "-movflags", "+faststart", out], stdin=subprocess.PIPE)
    with Pool(4, start, (frames,)) as pool:
        for i, im in enumerate(pool.imap(finish, range(1, N + 1), chunksize=4), 1):
            ff.stdin.write(im.tobytes())
            if i % 96 == 0:
                print(f"{i} of {N} frames finished", flush=True)
    ff.stdin.close()
    assert ff.wait() == 0
    print(f"wrote {out}, {os.path.getsize(out) / 1e6:.1f} MB")
