"""Finishing: energy auras, glow, motion trails, impact zooms, screen flashes and the whole game HUD.
Blender's frames go in, the finished film comes out. python3 post.py <frames folder> <out.mp4> [first last]"""
import json
import math
import os
import subprocess
import sys
import cv2
import numpy as np
from concurrent.futures import ProcessPoolExecutor
from PIL import Image, ImageDraw, ImageFilter, ImageFont
import camera
from rig import BUILD

HERE = os.path.dirname(os.path.abspath(__file__))
W, H = 1920, 1080
S = W / 1280                                                     # all sizes below are for a 1280 x 720 picture
FONT = os.path.join(HERE, "fonts", "BigShoulders-Bold.ttf")
TEAL, ORANGE, WHITE, GOLD = np.array([40, 255, 224.]), np.array([255, 104, 28.]), np.array([255, 255, 255.]), np.array([255, 206, 84.])
E = json.load(open(os.path.join(BUILD, "fight.json")))
FX = json.load(open(os.path.join(BUILD, "effects.json")))
Z = dict(np.load(os.path.join(BUILD, "fight.npz")))                # read fully, so parallel workers do not share one open file
CAM = camera.plan()
N = E["FRAMES"]
J = json.load(open(os.path.join(BUILD, "volt_rig.json")))["bones"], json.load(open(os.path.join(BUILD, "cinder_rig.json")))["bones"]


def joint_index(k):
    from rig import Rig
    return Rig(("volt", "cinder")[k]).i


IX = dict(V=joint_index(0), C=joint_index(1))


def on_screen(p, f):
    """3D point(s) -> picture position at film frame f, in a 1280 x 720 picture."""
    p = np.atleast_2d(np.asarray(p, float))
    xy, d = camera.project(CAM, p, np.full(len(p), f))
    return xy, d


def ramp(f, *pts):
    x, y = zip(*pts)
    return float(np.interp(f, x, y))


def out3(u):
    return 1 - (1 - min(max(u, 0), 1)) ** 3


# ================================================================== lettering
_txt = {}


def lettering(text, size, fill=(WHITE, (190, 205, 225)), edge=(8, 10, 24), edge_w=5, glow=None, slant=.20, spacing=0):
    """Slanted game lettering with a two-tone face, a dark edge and an optional coloured glow. Returns a RGBA picture."""
    key = (text, size, str(fill), str(edge), edge_w, str(glow), slant, spacing)
    if key in _txt:
        return _txt[key]
    size = int(size * S)
    ew = int(edge_w * S)
    font = ImageFont.truetype(FONT, size)
    wd = [font.getlength(c) + spacing * S for c in text]
    pad = int(size * .45) + ew
    w, h = int(sum(wd) + 2 * pad + size * slant), int(size * 1.15 + 2 * pad)

    def draw(extra):
        im = Image.new("L", (w, h))
        d, x = ImageDraw.Draw(im), pad
        for c, a in zip(text, wd):
            d.text((x, pad), c, 255, font, stroke_width=extra)
            x += a
        return im.transform((w, h), Image.AFFINE, (1, slant, -slant * h * .55, 0, 1, 0), Image.BICUBIC)
    face, line = draw(0), draw(ew)
    y = np.linspace(0, 1, h)[:, None, None]
    cut = 1 / (1 + np.exp(-(y - .52) * 60))
    col = np.array(fill[0]) * (1 - cut) + np.array(fill[1]) * cut
    a_face, a_line = np.array(face, float)[..., None] / 255, np.array(line, float)[..., None] / 255
    rgb = np.array(edge, float) * (1 - a_face) + col * a_face
    alpha = np.maximum(a_line, a_face)
    if glow is not None:
        g = np.array(line.filter(ImageFilter.GaussianBlur(size * .13)), float)[..., None] / 255 * 1.1
        g = np.clip(g, 0, 1)
        total = alpha + g * (1 - alpha)
        rgb = (rgb * alpha + np.array(glow) * g * (1 - alpha)) / np.maximum(total, 1e-4)
        alpha = total
    _txt[key] = np.concatenate([rgb, alpha], -1).astype(np.float32)
    return _txt[key]


def paste(img, spr, cx, cy, scale=1.0, alpha=1.0, anchor=.5, squash=1.0):
    """Puts a RGBA picture on the frame. cx, cy in 1280 x 720 units; anchor 0 = left edge, .5 = centre, 1 = right edge."""
    h, w = spr.shape[:2]
    sx, sy = scale, scale * squash
    M = np.float32([[sx, 0, cx * S - w * sx * anchor], [0, sy, cy * S - h * sy / 2]])
    x0, x1 = int(max(M[0, 2] - 2, 0)), int(min(M[0, 2] + w * sx + 2, W))
    y0, y1 = int(max(M[1, 2] - 2, 0)), int(min(M[1, 2] + h * sy + 2, H))
    if x1 <= x0 or y1 <= y0 or alpha <= 0:
        return
    M[0, 2] -= x0
    M[1, 2] -= y0
    pre = spr.copy()
    pre[..., :3] *= pre[..., 3:]
    r = cv2.warpAffine(pre, M, (x1 - x0, y1 - y0), flags=cv2.INTER_AREA if scale < .7 else cv2.INTER_LINEAR)
    img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - r[..., 3:] * alpha) + r[..., :3] * alpha


def slam(img, spr, cx, cy, age, hold, big=2.6, out=9, squeeze=True):
    """Text that flies in big, lands, waits, then stretches away."""
    if age < 0 or age > hold + out:
        return
    u = out3(age / 6)
    s = big + (1 - big) * u
    a = min(1, (age + 1) / 4)
    q = 1.0
    if age > hold:
        v = (age - hold) / out
        a, s, q = 1 - v, s * (1 + .9 * v), 1 - .75 * v if squeeze else 1
    s *= 1 + .012 * math.sin(age * .5)
    paste(img, spr, cx, cy, s, a, squash=q)


def poly(img, pts, col, alpha=1.0, add=False):
    pts = np.asarray(pts, float) * S
    x0, y0 = np.floor(pts.min(0)).astype(int) - 2
    x1, y1 = np.ceil(pts.max(0)).astype(int) + 2
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)
    if x1 <= x0 or y1 <= y0:
        return
    m = np.zeros((y1 - y0, x1 - x0), np.uint8)
    cv2.fillPoly(m, [np.round((pts - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    m = m[..., None].astype(np.float32) / 255 * alpha
    r = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = r + m * np.asarray(col, np.float32) if add else r * (1 - m) + m * np.asarray(col, np.float32)


# ================================================================== HUD
HURT = dict(V=[("BLOCK", .03), ("FACE", .19)], C=[("P1", .07), ("P2", .07), ("P3", .09), ("SIDE", .15), ("UPPER", .20), ("SPLASH", .05), ("SUPER", 1.0)])
FIGHT_ON = E["CUT_ROUND1"] + 52
FULL = E["UPPER"]


def health(tag, f, lag=0):
    h = 1.0
    for n, d in HURT[tag]:
        if lag:
            k = min(max((f - E[n] - 16) / 12, 0), 1)
        else:
            k = 1.0 if f >= E[n] else 0.0
        h -= d * k
    return max(h, 0)


def portrait(folder, f, joint, tag, size):
    """The little face pictures next to the health bars are cut out of the film itself."""
    p = find(folder, f)
    if p is None:
        return None
    im = cv2.imread(p)
    if im is None:
        return None
    k = im.shape[1] / 1280
    (xy,), (d,) = on_screen((Z[tag + "H"][f, IX[tag]["head"]] + Z[tag + "T"][f, IX[tag]["head"]]) / 2, f)
    r = CAM["lens"][f] / 36 * 1280 / d * (.180 if tag == "V" else .165)
    x, y = xy
    M = np.float32([[size / (2 * r * k), 0, size / 2 - x * k * size / (2 * r * k)], [0, size / (2 * r * k), size / 2 - (y + r * (.24 if tag == "V" else -.02)) * k * size / (2 * r * k)]])
    q = cv2.warpAffine(im, M, (size, size), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[..., ::-1].astype(np.float32)
    return np.clip((q / 255) ** .72 * 255 * 1.12, 0, 255)


def hud(img, f, faces):
    a = E["CUT_ROUND1"] + 6
    slide = out3((f - a) / 14) - out3((f - E["CUT_WIN"] + 14) / 12)
    if f < a or slide <= 0 or E["CUT_CHARGE"] <= f < E["CUT_RUN"]:
        return
    if f >= E["CUT_RUN"]:
        slide = min(slide, out3((f - E["CUT_RUN"] + 4) / 8))
    dy = -110 * (1 - slide)
    jolt = lambda tag: max([5 * math.exp(-(f - E[n]) / 4) * math.sin((f - E[n]) * 2.4) for n, _ in HURT[tag] if f >= E[n]] + [0], key=abs)
    for tag, sgn, name, col in (("V", -1, "VOLT", TEAL), ("C", 1, "CINDER", ORANGE)):
        cx, y = 640, 34 + dy + jolt(tag)
        L = 452
        X = lambda d: cx + sgn * d                                       # distance from the middle of the screen
        bar = lambda d0, d1, y0, y1, sl=10: [(X(d0 + sl), y0), (X(d1 + sl), y0), (X(d1), y1), (X(d0), y1)]
        poly(img, bar(50, 50 + L + 8, y - 4, y + 26, 13), (6, 8, 20), .82)
        poly(img, bar(54, 54 + L, y, y + 22), (70, 16, 26), .95)
        h, g = health(tag, f), health(tag, f, 1)
        poly(img, bar(54, 54 + L * g, y, y + 22), (235, 60, 52), .95)
        low = h < .3
        c0, c1 = (np.array([255, 208, 60.]), np.array([255, 120, 30.])) if low else ((np.array([150, 255, 214.]), np.array([20, 196, 160.])) if tag == "V" else (np.array([255, 222, 120.]), np.array([240, 128, 26.])))
        if h > 0:
            poly(img, bar(54, 54 + L * h, y, y + 22), c1)
            poly(img, bar(54 + 5, 54 + L * h + 5, y, y + 11, 5), c0)
            poly(img, bar(54 + 8, 54 + L * h + 8, y + 1.5, y + 4, 1), (255, 255, 255), .55)
        hit = [f - E[n] for n, _ in HURT[tag] if 0 <= f - E[n] < 5]
        if hit:
            poly(img, bar(54, 54 + L * g, y, y + 22), WHITE, .75 * (1 - min(hit) / 5))
        # power gauge under the bar
        w = 250
        gauge = ramp(f, (a, .30), (E["P1"], .38), (E["SIDE"], .68), (E["UPPER"], 1), (E["SUPER"] - 1, 1), (E["SUPER"] + 8, 0)) if tag == "V" else ramp(f, (a, .22), (E["FACE"], .42), (E["SPLASH"], .75), (E["SUPER"], .8))
        poly(img, bar(54, 54 + w + 4, y + 30, y + 40, 5), (6, 8, 20), .80)
        poly(img, bar(56, 56 + w * gauge, y + 32, y + 38, 3), col * (1 if gauge < 1 else .75 + .35 * math.sin(f * .9)), .95)
        paste(img, lettering(name, 30, edge_w=3, glow=col * .55), X(54 + L - 4), y + 44, 1, 1, 1 if sgn > 0 else 0)
        # face picture
        r, px, py = 37, X(54 + L + 52), y + 20
        t = np.linspace(0, 2 * np.pi, 7)[:-1]
        hexa = lambda q: np.stack([px + q * np.cos(t), py + q * np.sin(t)], -1)
        poly(img, hexa(r + 5), (6, 8, 20), .9)
        poly(img, hexa(r + 2.5), col)
        face = faces.get(tag)
        if face is not None:
            n = face.shape[0]
            x0, y0 = int(px * S - n / 2), int(py * S - n / 2)
            m = np.zeros((n, n), np.uint8)
            cv2.fillPoly(m, [np.round((hexa(r) * S - [x0, y0]) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            ya, yb, xa, xb = max(y0, 0), min(y0 + n, H), max(x0, 0), min(x0 + n, W)
            if yb > ya and xb > xa:
                q = face[ya - y0:yb - y0, xa - x0:xb - x0]
                if hit:
                    q = q * [1, .45, .4]
                if tag == "C" and f >= E["CRASH"]:
                    q = np.repeat(q.mean(-1, keepdims=True), 3, -1) * .6
                k = m[ya - y0:yb - y0, xa - x0:xb - x0, None] / 255.
                img[ya:yb, xa:xb] = img[ya:yb, xa:xb] * (1 - k) + q * k
        # round win marks
        for q in range(2):
            won = tag == "V" and q == 0 and f >= E["CRASH"] + 14
            z = 6.5
            dx, dyy = X(68 + q * 22), y + 52
            poly(img, [(dx, dyy - z - 1.5), (dx + z + 1.5, dyy), (dx, dyy + z + 1.5), (dx - z - 1.5, dyy)], (6, 8, 20), .9)
            poly(img, [(dx, dyy - z), (dx + z, dyy), (dx, dyy + z), (dx - z, dyy)], GOLD if won else (74, 80, 104))
    # clock
    left = 60 - max(0, min(f, E["SUPER"]) - FIGHT_ON) / 30
    y = 47 + dy
    poly(img, [(640 - 46, y - 20), (640 - 32, y - 34), (640 + 32, y - 34), (640 + 46, y - 20), (640 + 46, y + 16), (640 + 32, y + 30), (640 - 32, y + 30), (640 - 46, y + 16)], (6, 8, 20), .88)
    paste(img, lettering(f"{int(math.ceil(left)):02d}", 50, fill=(GOLD, (255, 150, 40)), edge_w=3, slant=0), 640, y - 5)


COMBO = [("P1", 1), ("P2", 2), ("P3", 3), ("SIDE", 4)]


def words(img, f):
    a = E["CUT_CINDER"]
    for start, stop, name, line, col, x in ((E["BURST1"] + 5, a, "VOLT", "THE STORM IN THE STREET", TEAL, 78), (E["ROAR"] + 5, E["CUT_ROUND1"], "CINDER", "THE FIST THAT BURNS", ORANGE, 78)):
        if start <= f < stop:
            u = out3((f - start) / 9)
            fade = min(1, (stop - f) / 5)
            y = 560
            poly(img, [(0, y + 40), (x + 470 * u, y + 40), (x + 455 * u, y + 46), (0, y + 46)], col, .95 * fade)
            paste(img, lettering(name, 124, glow=col * .8), x - 40 - 380 * (1 - u), y - 26, 1, fade, 0)
            if f > start + 5:
                paste(img, lettering(line, 34, edge_w=3, spacing=2.5), x - 6 - 200 * (1 - out3((f - start - 5) / 9)), y + 74, 1, fade, 0)
    slam(img, lettering("ROUND 1", 150, glow=(60, 130, 255)), 640, 330, f - (E["CUT_ROUND1"] + 10), 32)
    slam(img, lettering("FIGHT!", 210, fill=((255, 244, 190), (255, 120, 24)), glow=(255, 60, 20)), 640, 330, f - FIGHT_ON, 17, 3.2, 8)
    slam(img, lettering("K.O.", 300, fill=((255, 246, 200), (255, 70, 30)), edge_w=8, glow=(255, 30, 20)), 640, 345, f - (E["CRASH"] + 3), 21, 3.4, 7)
    k = f - (E["CUT_WIN"] + 24)
    if k >= 0:
        u = out3(k / 9)
        poly(img, [(1280, 520), (1280 - 640 * u, 520), (1280 - 612 * u, 640), (1280, 640)], (6, 10, 24), .62)
        poly(img, [(1280, 640), (1280 - 612 * u, 640), (1280 - 611 * u, 645), (1280, 645)], TEAL, .95)
        paste(img, lettering("VOLT WINS", 118, fill=((236, 255, 250), (70, 240, 212)), glow=TEAL * .7), 1262 + 400 * (1 - u), 578, 1, 1, 1)
    # combo counter
    done = [(E[n], c) for n, c in COMBO if f >= E[n]]
    if done and f < E["SIDE"] + 34:
        k0, c = done[-1]
        fade = 1 - out3((f - E["SIDE"] - 24) / 10)
        pop = 1 + .55 * math.exp(-(f - k0) / 2.2)
        if c > 1:
            paste(img, lettering(str(c), 120, fill=((255, 246, 200), (255, 150, 30)), glow=(255, 90, 20)), 112, 210, pop, fade)
            paste(img, lettering("HITS", 52, edge_w=4), 192, 228, 1, fade)
    k = f - E["UPPER"]
    if 4 <= k < 50:
        u, fade = out3((k - 4) / 7), 1 - out3((k - 40) / 10)
        paste(img, lettering("LAUNCHER!", 66, fill=((236, 255, 250), (70, 240, 212)), glow=TEAL * .6), 40 - 200 * (1 - u), 215, 1, fade, 0)
    k = f - (E["CUT_RUN"] + 12)
    if 0 <= k < 36:
        paste(img, lettering("SUPER", 60, fill=((236, 255, 250), (70, 240, 212)), glow=TEAL * .6), 34 - 200 * (1 - out3(k / 7)), 215, 1, 1 - out3((k - 27) / 9), 0)


# ================================================================== energy, trails, dust
def noise_tile(seed, n=512, cells=(6, 12, 24, 48)):
    r, out = np.random.default_rng(seed), np.zeros((n, n), np.float32)
    for i, c in enumerate(cells):
        g = r.random((c, c)).astype(np.float32)
        g = np.pad(g, 2, "wrap")
        big = cv2.resize(g, (int(n * (c + 4) / c),) * 2, interpolation=cv2.INTER_CUBIC)
        o = int(2 * n / c)
        out += big[o:o + n, o:o + n] * .5 ** i
    out -= out.min()
    return out / out.max()


class Aura:
    """Flames made of flowing brightness: every frame the old picture is pushed upwards through swirling noise."""

    def __init__(self, tag):
        self.tag = tag
        self.b = np.zeros((360, 640), np.float32)
        self.y, self.x = np.mgrid[0:360, 0:640].astype(np.float32)
        self.n = [noise_tile(s) for s in (11, 12, 13)]
        self.last = None

    def look(self, k, dx, dy, zoom=1.0):
        return cv2.remap(self.n[k], ((self.x * zoom + dx) % 511).astype(np.float32), ((self.y * zoom + dy) % 511).astype(np.float32), cv2.INTER_LINEAR)

    def step(self, f, mask, power):
        hip = Z[self.tag + "P"][f]
        (p,), (d,) = on_screen(hip, f)
        p = p / 2
        size = float(np.clip(4.2 / d, .5, 2.2))
        mv = (p - self.last) * .55 if self.last is not None else p * 0
        self.last = p
        z = 1.5 / size                                                    # near fighters get bigger flames
        seed = None
        if power > 0 and mask.max() > 0:
            k = int(2.5 * size) * 2 + 1
            fat = cv2.GaussianBlur(cv2.dilate(mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))), (0, 0), 1.2 * size)
            seed = fat * min(.35 + .75 * power, 1.2)
        for q in range(3):                                                # three small steps per picture keep the flames smooth
            g = f + q / 3
            u = (self.look(0, g * 1.7, g * 9.0, z) - .5) * 12 * size + (self.look(1, g * 4.1, g * 14.0, z * 2.4) - .5) * 10 * size
            v = (5.5 + 9.0 * self.look(2, 90, g * 8.0, z)) * size          # hot air rises, some of it faster
            self.b = cv2.remap(self.b, (self.x - (u + float(mv[0])) / 3).astype(np.float32), (self.y + (v - float(mv[1])) / 3).astype(np.float32), cv2.INTER_LINEAR, borderValue=0)
            bite = self.look(1, 200 + g * 2.3, g * 12.0, z * 2.6)          # cold air eats holes: that makes the tongues
            self.b = np.clip(self.b * .978 - .006 - .085 * np.clip(bite - .34, 0, 1), 0, 2)
            if seed is not None:
                self.b = np.maximum(self.b, seed * np.clip((self.look(2, g * 1.3, g * 11.0, 2.2) - .36) * 3.2, 0, 1))
        lick = cv2.remap(self.n[0], ((self.x * 3.4 * z + (self.look(1, 0, f * 9.0, z * 2) - .5) * 60) % 511).astype(np.float32), ((self.y * .95 * z + f * 11.5) % 511).astype(np.float32), cv2.INTER_LINEAR)
        return self.b * np.clip(.30 + 2.1 * (lick - .28), .12, 1.25)


def colour(b, col, core):
    """Dim edge, saturated body, white-hot heart."""
    b = cv2.GaussianBlur(b, (0, 0), .6)[..., None]
    s = np.clip((b - .05) / .50, 0, 1)
    s = s * s * (3 - 2 * s)
    return s * col * (.38 + .55 * np.clip(b, 0, 1)) + np.clip(b - .66, 0, 1) ** 1.1 * 1.7 * core


def screen(a, b):
    return 255 - (255 - np.clip(a, 0, 255)) * (255 - np.clip(b, 0, 255)) / 255


TRAILS = [("V", "hand_r", "P1", TEAL), ("V", "hand_l", "P2", TEAL), ("V", "hand_r", "P3", TEAL), ("V", "foot_r", "SIDE", TEAL), ("V", "hand_l", "UPPER", TEAL), ("V", "foot_r", "SUPER", TEAL),
          ("C", "hand_l", "BLOCK", ORANGE), ("C", "hand_l", "FACE", ORANGE), ("C", "foot_l", "ROUND", ORANGE)]


def trails(f):
    """The glowing ribbon that follows a striking fist or foot."""
    lay = np.zeros((360, 640, 3), np.float32)
    for tag, joint, ev, col in TRAILS:
        k = E[ev]
        a, b = k - (24 if ev == "SUPER" else 8), k + 9
        if not a <= f <= b:
            continue
        s, i = joint[-1], IX[tag]
        far = Z[tag + "T"][:, i[("middle_01_" if joint[0] == "h" else "ball_") + s]]
        near = Z[tag + "H"][:, i[("lowerarm_" if joint[0] == "h" else "calf_") + s]]
        fr = np.arange(max(a, f - 7), f + 1)
        P = np.concatenate([far[fr], near[fr] * .55 + far[fr] * .45]).astype(float)
        xy, _ = on_screen(P, f)
        xy = xy / 2
        n = len(fr)
        fade = 1 - max(0, (f - k) / 9)
        for q in range(n - 1):
            m = np.zeros((360, 640), np.uint8)
            cv2.fillPoly(m, [np.round(np.clip(np.stack([xy[q], xy[q + 1], xy[n + q + 1], xy[n + q]]), -900, 1500) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
            lay += m[..., None].astype(np.float32) / 255 * col.astype(np.float32) * (.62 * ((q + 1) / n) ** 1.6 * fade)
    return cv2.GaussianBlur(lay, (0, 0), 1.6) if lay.any() else lay


def dust(img, f):
    """Soft puffs of dust and steam where something heavy meets the floor."""
    for nme, tag, amount, tint in (("BURST1", "V", 9, (120, 210, 205)), ("ROAR", "C", 9, (230, 150, 110)), ("BURST2", "V", 12, (120, 210, 205)), ("RAGE", "C", 9, (230, 150, 110)), ("SPLASH", "C", 10, (165, 165, 190)), ("CRASH", "C", 13, (175, 165, 185))):
        age = f - E[nme]
        if not 0 <= age < 34 or CAM["cut"][f] != CAM["cut"][E[nme]]:
            continue
        r = np.random.default_rng(E[nme])
        c = Z[tag + "P"][E[nme]] * [1, 1, 0]
        lay = np.zeros((180, 320), np.float32)
        for q in range(amount * 2):
            an, sp, up, big = r.uniform(0, 2 * np.pi), r.uniform(.4, 1.9), r.uniform(.05, .55), r.uniform(.18, .42)
            g = 1 - math.exp(-age / 9)
            p = c + [math.cos(an) * sp * g * 1.3, math.sin(an) * sp * g * .8, .08 + up * g]
            (xy,), (d,) = on_screen(p, f)
            rad = CAM["lens"][f] / 36 * 1280 / max(d, .5) * big * (.35 + g) / 4
            x, y = xy / 4
            if -rad < x < 320 + rad and -rad < y < 180 + rad:
                m = np.zeros((180, 320), np.float32)
                cv2.circle(m, (int(x), int(y)), max(1, int(rad * .55)), 1.0, -1, cv2.LINE_AA)
                lay = lay + cv2.GaussianBlur(m, (0, 0), max(rad * .38, .8)) * .22 * (1 - lay)
        n = cv2.resize(noise_tile(3, 256)[:180, :], (320, 180))
        lay = lay * (.35 + 1.1 * np.roll(n, age * 2, 1)) * (1 - age / 34) ** 1.2
        a = cv2.resize(lay, (W, H), interpolation=cv2.INTER_CUBIC)[..., None]
        a = np.clip(a, 0, .7)
        img[:] = img * (1 - a) + np.array(tint, np.float32) * a


def zoom_blur(img, centre, amount, steps=14):
    """Smears the picture outwards from the hit."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    c = np.array(centre) / 1280 * (w // 2)
    acc = small.copy()
    for k in range(1, steps):
        s = 1 + amount * k / steps
        acc += cv2.warpAffine(small, np.float32([[s, 0, c[0] * (1 - s)], [0, s, c[1] * (1 - s)]]), (w // 2, h // 2), borderMode=cv2.BORDER_REPLICATE)
    acc = cv2.resize(acc / steps, (w, h), interpolation=cv2.INTER_LINEAR)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    r = np.hypot(x - centre[0] * S, y - centre[1] * S) / (w * .30)
    m = np.clip(r - .45, 0, 1)[..., None]
    return img * (1 - m) + acc * m


def speed_lines(img, centre, strength, seed):
    r = np.random.default_rng(seed)
    lay = np.zeros((H // 2, W // 2), np.uint8)
    c = np.array(centre) * S / 2
    for _ in range(90):
        a, r0, w = r.uniform(0, 2 * np.pi), r.uniform(250, 430) * S / 2, r.uniform(.002, .010)
        far = 1200 * S / 2
        p = [c + r0 * np.array([math.cos(a), math.sin(a)]), c + far * np.array([math.cos(a - w), math.sin(a - w)]), c + far * np.array([math.cos(a + w), math.sin(a + w)])]
        cv2.fillPoly(lay, [np.round(np.array(p) * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)
    k = cv2.resize(lay, (W, H)).astype(np.float32)[..., None] / 255 * strength
    return img + k * np.array([190, 255, 246], np.float32) * .55


def glow(img, gain):
    """Bright things bleed light into their surroundings."""
    s = cv2.resize(img, (W // 4, H // 4), interpolation=cv2.INTER_AREA)
    hot = np.clip(s.max(-1, keepdims=True) - 168, 0, 90) / 90
    sat = s.max(-1, keepdims=True) - s.min(-1, keepdims=True)
    b = s * hot * (.35 + np.clip(sat / 120, 0, 1))
    out = sum(cv2.GaussianBlur(b, (0, 0), q) * g for q, g in ((2, .50), (6, .42), (18, .40)))
    return screen(img, cv2.resize(out, (W, H), interpolation=cv2.INTER_CUBIC) * gain)


# colours are nudged like a film print
def grade(img, f):
    x = np.clip(img / 255, 0, 1)
    x = x ** .90
    x = x + .16 * (x - .5) * (1 - np.abs(2 * x - 1))                     # a bit more contrast
    g = x.mean(-1, keepdims=True)
    x = g + (x - g) * 1.13
    x = x * VIG
    return x * 255


_y, _x = np.mgrid[0:H, 0:W].astype(np.float32)
VIG = (1 - .30 * np.clip(((_x / W - .5) ** 2 + (_y / H - .5) ** 2) * 2 - .15, 0, 1) ** 1.2)[..., None]
HITS = {e["name"]: e for e in FX["events"]}


def find(folder, f):
    for ext in (".png", ".jpg"):
        p = os.path.join(folder, f"{f:04d}{ext}")
        if os.path.exists(p) and os.path.getsize(p):
            return p
    return None


def run(args):
    folder, tmp, a, b, warm = args
    cv2.setNumThreads(1)
    size = int(80 * S)
    faces = {t: portrait(folder, f, "head", t, size) for t, f in (("V", E["CUT_CHARGE"]), ("C", E["RAGE"] + 9))}
    aura = dict(V=Aura("V"), C=Aura("C"))
    for f in range(warm, b):
        if f and CAM["cut"][f] != CAM["cut"][f - 1]:
            aura = dict(V=Aura("V"), C=Aura("C"))
        mp = os.path.join(BUILD, "masks", f"{f:04d}.png")
        mk = cv2.imread(mp).astype(np.float32) / 255 if os.path.exists(mp) else np.zeros((360, 640, 3), np.float32)
        mv, mc = mk[..., 2], mk[..., 1]
        pv = np.clip((FX["power_v"][f] - .75) / 2.2, 0, 1.12)
        pc = np.clip((FX["power_c"][f] - 1.0) / 2.6, 0, 1.05)
        av, ac = aura["V"].step(f, mv, pv), aura["C"].step(f, mc, pc)
        if f < a:
            continue
        src = find(folder, f)
        img = cv2.imread(src)[..., ::-1].astype(np.float32) if src else np.zeros((720, 1280, 3), np.float32)
        if img.shape[1] != W:
            img = cv2.resize(img, (W, H), interpolation=cv2.INTER_LANCZOS4)
            img = np.clip(img + .45 * (img - cv2.GaussianBlur(img, (0, 0), 1.3)), 0, 255)
        lay = np.zeros((360, 640, 3), np.float32)
        if av.max() > .01:
            keep = 1 - .86 * cv2.GaussianBlur(mv, (0, 0), 1.0) - .5 * mc * (1 - mv)
            lay += colour(av, TEAL * .85, WHITE) * np.clip(keep, 0, 1)[..., None]
        if ac.max() > .01:
            keep = 1 - .86 * cv2.GaussianBlur(mc, (0, 0), 1.0) - .5 * mv * (1 - mc)
            lay += colour(ac, ORANGE * .85, GOLD) * np.clip(keep, 0, 1)[..., None]
        lay += trails(f)
        if lay.any():
            img = screen(img, cv2.resize(lay, (W, H), interpolation=cv2.INTER_CUBIC))
        dust(img, f)
        for n in ("BLOCK", "FACE", "P1", "P2", "P3", "SIDE", "UPPER", "SUPER"):    # a hot flash in the heart of every hit star
            k = f - E[n]
            if 0 <= k < 8:
                (c,), (d,) = on_screen(HITS[n]["pos"], f)
                r = CAM["lens"][f] / 36 * W / d * .085 * HITS[n]["size"] ** .95 * (1 - k / 10)
                m = np.exp(-(((_x - c[0] * S) ** 2 + (_y - c[1] * S) ** 2) / (2 * r * r)) ** .8)[..., None] * (1 - k / 8) ** .6
                img = screen(img, m * np.array([255, 252, 240], np.float32) * 1.25)
        img = glow(img, 1.15)
        for n, zoom, dur in (("FACE", .05, 5), ("P3", .04, 4), ("SIDE", .07, 6), ("UPPER", .08, 8), ("SUPER", .11, 14)):
            k = f - E[n]
            if 0 <= k < dur:
                (c,), _ = on_screen(HITS[n]["pos"], f)
                img = zoom_blur(img, c, zoom * (1 - k / dur))
        if E["SUPER"] - 26 <= f < E["SUPER"] + 18:
            (c,), _ = on_screen(HITS["SUPER"]["pos"], f)
            img = speed_lines(img, c, ramp(f, (E["SUPER"] - 26, 0), (E["SUPER"] - 12, .55), (E["SUPER"], 1), (E["SUPER"] + 18, 0)), f // 2)
        img = grade(img, f)
        for n, g, dur, col in (("BURST1", .65, 6, (205, 255, 250)), ("ROAR", .55, 5, (255, 220, 190)), ("RAGE", .45, 5, (255, 220, 190)), ("BLOCK", .10, 2, WHITE), ("FACE", .32, 3, WHITE), ("P3", .18, 3, WHITE), ("SIDE", .35, 3, WHITE), ("UPPER", .6, 4, WHITE),
                               ("BURST2", .72, 8, (205, 255, 250)), ("SUPER", .75, 7, WHITE)):
            k = f - E[n]
            if 0 <= k < dur:
                q = g * (1 - k / dur) ** 1.4
                img = img * (1 - q) + np.array(col, np.float32) * q
        # cinema bars during the introductions and the power-up
        bars = max(ramp(f, (E["CUT_ROUND1"], 1), (E["CUT_ROUND1"] + 12, 0)), ramp(f, (E["CUT_CHARGE"] - 1, 0), (E["CUT_CHARGE"], 1), (E["CUT_RUN"] - 1, 1), (E["CUT_RUN"] + 5, 0)), ramp(f, (E["CUT_WIN"] - 1, 0), (E["CUT_WIN"], 1)))
        n = int(58 * S * bars)
        if n:
            img[:n] = img[H - n:] = 0
        hud(img, f, faces)
        words(img, f)
        fade = ramp(f, (0, 0), (9, 1), (N - 16, 1), (N - 1, 0))
        img = np.clip(img * fade, 0, 255).astype(np.uint8)
        cv2.imwrite(os.path.join(tmp, f"{f:04d}.jpg"), img[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 97])
    return b - a


def main():
    folder, out = sys.argv[1:3]
    a, b = (int(sys.argv[3]), int(sys.argv[4])) if len(sys.argv) > 4 else (0, N)
    tmp = os.path.join(BUILD, "post")
    os.makedirs(tmp, exist_ok=True)
    cuts = [0] + [k for k in range(1, N) if CAM["cut"][k] != CAM["cut"][k - 1]] + [N]
    jobs = []
    for x, y in zip(cuts[:-1], cuts[1:]):
        for s in range(x, y, 60):
            p, q = max(s, a), min(s + 60, y, b)
            if q > p:
                jobs.append((folder, tmp, p, q, max(x, p - 30)))
    with ProcessPoolExecutor(4) as ex:
        print(sum(ex.map(run, jobs)), "frames finished")
    if len(sys.argv) <= 4 or "--video" in sys.argv:
        snd = os.path.join(BUILD, "sound.wav")
        extra = ["-i", snd, "-c:a", "aac", "-b:a", "192k", "-shortest"] if os.path.exists(snd) else []
        subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", "30", "-start_number", str(a), "-i", os.path.join(tmp, "%04d.jpg"), *extra,
                        "-c:v", "libx264", "-crf", "19", "-preset", "medium", "-pix_fmt", "yuv420p", "-movflags", "+faststart", out], check=True)
        print("saved", out)


if __name__ == "__main__":
    main()
