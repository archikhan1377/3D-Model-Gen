"""The whole soundtrack, made from maths: music, punches, thunder, crowd. Only the announcer is a (free) speech model.
python3 sound.py   -> build/sound.wav"""
import json
import os
import sys
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, resample_poly, sosfilt, sosfiltfilt
import camera
from rig import BUILD, Rig

HERE = os.path.dirname(os.path.abspath(__file__))
SR = 48000
E = json.load(open(os.path.join(BUILD, "fight.json")))
FX = json.load(open(os.path.join(BUILD, "effects.json")))
Z = dict(np.load(os.path.join(BUILD, "fight.npz")))
CAM = camera.plan()
N = E["FRAMES"]
LEN = int(N / 30 * SR)
T = {k: v / 30 for k, v in E.items()}
T["FIGHT"] = T["CUT_ROUND1"] + 52 / 30
R = np.random.default_rng(7)


# ------------------------------------------------------------------ building blocks
def tt(d):
    return np.arange(int(d * SR)) / SR


def noise(d):
    return R.standard_normal(int(d * SR))


def filt(x, kind, f, order=2):
    return sosfilt(butter(order, f, kind, fs=SR, output="sos"), x)


def sweep(d, f0, f1, bend=.05):
    t = tt(d)
    return np.sin(2 * np.pi * np.cumsum(f1 + (f0 - f1) * np.exp(-t / bend)) / SR)


def saw(f, d, detune=0.0):
    t = tt(d)
    return 2 * ((f * (1 + detune) * t + R.random()) % 1) - 1


def env(d, a, r):
    """Quick rise, then fades with time constant r."""
    t = tt(d)
    return np.minimum(t / max(a, 1e-4), 1) * np.exp(-np.maximum(t - a, 0) / r) * np.minimum((d - t) / .008, 1).clip(0)


def crush(x, g):
    return np.tanh(x * g) / np.tanh(g)


class Track:
    def __init__(self):
        self.a = np.zeros((LEN + SR * 6, 2))

    def put(self, x, t, gain=1.0, pan=0.0):
        """pan: -1 left ... 1 right"""
        i = int(t * SR)
        if i < 0:
            x, i = x[-i:], 0
        x = x[:max(0, len(self.a) - i)]
        th = (np.clip(pan, -1, 1) + 1) * np.pi / 4
        if x.ndim == 1:
            x = np.stack([x * np.cos(th), x * np.sin(th)], 1) * 1.2
        self.a[i:i + len(x)] += x * gain


def room(x, d, bright=5000, mix=.25):
    """Adds the echo of a place."""
    t = tt(d)
    ir = np.stack([filt(R.standard_normal(len(t)), "low", bright) for _ in range(2)], 1) * np.exp(-t / d * 5)[:, None]
    ir[:int(.012 * SR)] = 0
    ir /= np.sqrt((ir ** 2).sum(0))
    return x + mix * np.stack([fftconvolve(x[:, k], ir[:, k])[:len(x)] for k in (0, 1)], 1)


def side(p, f):
    """Where something sits on the screen, as left/right in the headphones."""
    xy, _ = camera.project(CAM, np.atleast_2d(np.asarray(p, float)), np.array([f]))
    return float(np.clip(xy[0, 0] / 640 - 1, -1, 1)) * .7


# ------------------------------------------------------------------ sound effects
def hit(power):
    """A film punch is three sounds at once: a deep thump, a slap, and a crunchy crack."""
    d = .35 + .5 * power
    x = np.zeros(int(d * SR))
    x += 1.15 * sweep(d, 190, 48 - 8 * power, .035) * env(d, .001, .07 + .11 * power)
    x += .55 * filt(noise(d), "band", [700, 3600]) * env(d, .0005, .022 + .015 * power)
    x += .40 * filt(noise(d), "high", 2600) * env(d, .0005, .010)
    for _ in range(3 + int(4 * power)):
        k = R.uniform(.004, .05 + .04 * power)
        q = filt(noise(.03), "band", [900, 5200]) * env(.03, .0004, .005)
        i = int(k * SR)
        x[i:i + len(q)] += .5 * q
    return crush(x, 1.6 + power)


def whoosh(d, lo, hi):
    """Air rushing past a fast fist: noise whose pitch rises and falls."""
    t = np.linspace(0, 1, int(d * SR))
    shape = np.exp(-((t - .62) / .20) ** 2)
    n, out = noise(d), np.zeros(len(t))
    bands = np.geomspace(lo, hi, 7)
    for k, f in enumerate(bands):
        out += filt(n, "band", [f * .8, f * 1.25]) * np.exp(-((shape * 6 - k) / 1.3) ** 2)
    return out * shape * 1.5


def boom(d, deep=32):
    t = tt(d)
    x = sweep(d, 130, deep, .10) * np.exp(-t / (d * .28)) + .6 * filt(noise(d), "low", 240) * np.exp(-t / (d * .16))
    return crush(x * np.minimum(t / .002, 1), 2.2)


def thunder(d):
    t = tt(d)
    x = filt(noise(d), "high", 1400) * np.exp(-t / .045) * .9
    rum = filt(noise(d), "low", 190, 3) * 3.0
    wob = np.interp(t, np.linspace(0, d, 24), R.uniform(.25, 1, 24))
    crack = np.zeros(len(t))
    for _ in range(16):
        i = int(R.uniform(0, .28) * SR)
        q = filt(noise(.05), "band", [500, 6500]) * env(.05, .0004, .010)
        crack[i:i + len(q)] += q[:len(crack) - i] * R.uniform(.3, 1)
    return crush(x + crack * .8 + rum * wob * np.exp(-t / (d * .32)) * np.minimum(t / .02, 1), 1.8)


def debris(d, n):
    x = np.zeros(int(d * SR))
    for _ in range(n):
        i, f = int(R.beta(1.2, 3) * d * SR), R.uniform(900, 4200)
        q = filt(noise(.05), "band", [f * .8, f * 1.2]) * env(.05, .0005, R.uniform(.004, .012)) * R.uniform(.2, 1)
        q = q[:len(x) - i]
        x[i:i + len(q)] += q
    return x


def electricity():
    """Crackle that follows how much lightning is on screen."""
    rate = np.interp(np.arange(LEN) / SR * 30, np.arange(N), FX["rate"])
    x = np.zeros(LEN)
    t = 0.0
    while t < LEN / SR - .1:
        r = rate[int(t * SR)]
        t += R.exponential(1 / (2 + 26 * min(r, 6))) if r > .02 else .05
        if r <= .02 or t >= LEN / SR - .1:
            continue
        d = R.uniform(.012, .07)
        q = filt(noise(d), "band", [1600, 9500]) * env(d, .0004, d * .3) * R.uniform(.2, 1)
        if R.random() < .5:
            q *= np.sign(np.sin(2 * np.pi * R.uniform(90, 240) * tt(d)))
        i = int(t * SR)
        x[i:i + len(q)] += q * min(1, .35 + r / 6)
    hum = np.sign(np.sin(2 * np.pi * 100 * np.arange(LEN) / SR)) * .3 + saw(50, LEN / SR)[:LEN] * .3
    hum = filt(hum, "band", [180, 2200]) * np.clip(rate / 8, 0, 1) ** .8 * np.interp(np.arange(LEN), np.linspace(0, LEN, 900), R.uniform(.2, 1, 900))
    return x + .35 * hum


def flame(power, base):
    """Roaring fire: low rumbling noise that swells with the aura."""
    p = np.interp(np.arange(LEN) / SR * 30, np.arange(N), np.clip((np.array(power) - base) / 5, 0, 1))
    n = R.standard_normal(LEN)
    flick = np.interp(np.arange(LEN), np.linspace(0, LEN, 500), R.uniform(.45, 1, 500))
    return (filt(n, "band", [60, 420]) * 1.6 + filt(n, "band", [700, 2400]) * .35) * p * flick


def crowd(swells):
    """Hundreds of shapeless voices: noise pushed through the resonances of an open mouth."""
    out = np.zeros((LEN, 2))
    t = np.arange(LEN) / SR
    g = np.full(LEN, .10)
    for a, up, hold, down, h in swells:
        g = np.maximum(g, h * np.interp(t, [a, a + up, a + up + hold, a + up + hold + down], [0, 1, .85, 0], 0, 0))
    for c in (0, 1):
        for f, w, a in ((520, 1.5, 1), (900, 1.35, .8), (1350, 1.3, .45), (2500, 1.25, .22)):
            wob = np.interp(t, np.linspace(0, t[-1], 260), R.uniform(.45, 1, 260))
            out[:, c] += filt(R.standard_normal(LEN), "band", [f / w, f * w]) * a * wob
    # a few hundred individual "woo" voices on top of the wash
    for _ in range(170):
        a = swells[R.integers(len(swells))]
        s = a[0] + R.uniform(.02, a[1] + a[2] + a[3] * .5)
        d = R.uniform(.35, .95)
        i = int(s * SR)
        if i + int(d * SR) >= LEN:
            continue
        x = tt(d)
        f0 = R.uniform(190, 520)
        pitch = f0 * (1 + .35 * np.sin(np.pi * x / d) ** 1.5) * (1 + .012 * np.sin(2 * np.pi * 6 * x))
        v = 2 * ((np.cumsum(pitch) / SR) % 1) - 1
        v = filt(v, "band", [600, 1500]) * np.sin(np.pi * x / d) ** .7
        pan = R.random()
        out[i:i + len(v)] += np.stack([v * pan, v * (1 - pan)], 1) * a[4] * R.uniform(.05, .26)
    return filt(out.T, "low", 6000).T * g[:, None]


# ------------------------------------------------------------------ music
NOTE = {n: 440 * 2 ** ((k - 9) / 12) for k, n in enumerate("C C# D D# E F F# G G# A A# B".split())}


def hz(n):
    return NOTE[n[:-1]] * 2 ** (int(n[-1]) - 4)


def kick():
    return crush(sweep(.32, 210, 47, .022) * env(.32, .001, .085) + .25 * filt(noise(.32), "high", 3000) * env(.32, .0004, .004), 1.8)


def snare():
    return crush(.6 * sweep(.24, 320, 185, .02) * env(.24, .001, .05) + .9 * filt(noise(.24), "band", [1100, 8500]) * env(.24, .0008, .06), 1.5)


def hat(open_=False):
    d = .22 if open_ else .05
    return filt(noise(d), "high", 7500) * env(d, .0006, .07 if open_ else .014)


def tom(f, d=.55):
    return crush(sweep(d, f * 1.9, f, .035) * env(d, .001, .16) + .22 * filt(noise(d), "low", 900) * env(d, .001, .03), 1.7)


def crash_cymbal(d=2.2):
    return filt(noise(d), "high", 4200) * env(d, .002, d * .27)


def guitar(root, d, mute=False):
    """Power chord: three notes through a 'broken amplifier', then through a speaker box."""
    f = hz(root)
    x = sum(saw(f * m, d, dt) for m in (1, 1.4983, 2) for dt in (-.0025, .003))
    e = env(d, .002, .06) if mute else env(d, .002, max(d * .9, .2))
    x = crush(filt(x * e, "low", 4000) * (1.5 if mute else 1.1), 5)
    x = filt(filt(x, "high", 75), "low", 3300 if not mute else 2100, 3)
    return x * np.minimum((d - tt(d)) / .012, 1).clip(0) * .5


def bass(root, d):
    f = hz(root) / 2
    return crush(filt(saw(f, d) + .8 * np.sin(2 * np.pi * f * tt(d)), "low", 520) * env(d, .003, d * .8), 2.4) * .75


def lead(n, d):
    t, f = tt(d), hz(n)
    vib = 1 + .006 * np.sin(2 * np.pi * 5.6 * t) * np.clip((t - .12) / .15, 0, 1)
    ph = np.cumsum(f * vib) / SR
    x = sum(2 * ((ph * (1 + q) + k * .3) % 1) - 1 for k, q in enumerate((-.004, 0, .004))) + np.sign(np.sin(np.pi * ph * 2)) * .5
    return filt(x, "low", 4600) * env(d, .006, max(d * .8, .12)) * .20


def beat_loop(m, dr, start, stop, bpm, riff, tune, density=1):
    """Drums, bass, guitars and melody from start to stop. riff: root note per beat, tune: (beat, note, beats)."""
    b = 60 / bpm
    n = int(round((stop - start) / b))
    for k in range(n):
        t = start + k * b
        dr.put(kick(), t, .95)
        if density > 1 or k % 4 == 3:
            dr.put(kick(), t + b * .5, .75)
        if k % 2 == 1:
            dr.put(snare(), t, .75, .05)
        for q in range(4):
            dr.put(hat(q == 2), t + q * b / 4, (.20, .10, .17, .10)[q] * (1.2 if density > 1 else 1), .3)
        root = riff[k % len(riff)]
        for q, g in ((0, 1), (1, .8), (2, .95), (3, .8)):
            m.put(bass(root, b * .23), t + q * b / 4, .52 * g)
        mute = k % 4 != 0
        if mute:
            for q in (0, 1, 2, 3) if density > 1 else (0, 2, 3):
                x = guitar(root, b * .24, True)
                m.put(x, t + q * b / 4, .30, -.65)
                m.put(guitar(root, b * .24, True), t + q * b / 4 + .006, .30, .65)
        else:
            for p in (-.75, .75):
                m.put(guitar(root, b * .95), t, .30, p)
    for k, note, d in tune:
        if start + k * b < stop - .01:
            m.put(lead(note, d * b), start + k * b, .55, .1)
            m.put(lead(note, d * b), start + (k + .75) * b, .18, -.5)


def drone(d, notes, swell=1.5):
    t = tt(d)
    x = sum(saw(hz(n), d, q) for n in notes for q in (-.004, .005)) / len(notes)
    lfo = 300 + 500 * np.clip(t / d, 0, 1)
    a, b = filt(x, "low", 320), filt(x, "low", 1100)
    k = (lfo - 300) / 500
    return (a * (1 - k) + b * k) * np.minimum(t / swell, 1) * np.minimum((d - t) / .15, 1).clip(0) * .5


def riser(d):
    t = tt(d)
    u = t / d
    f = 180 * 2 ** (u * 3)
    x = .35 * (2 * ((np.cumsum(f) / SR) % 1) - 1)
    n = noise(d)
    x = filt(x, "low", 3500) + .5 * filt(n, "band", [800, 3000]) * (1 - u) + .7 * filt(n, "band", [2500, 9000]) * u
    return x * u ** 2.0


# ------------------------------------------------------------------ putting it together
def voice(name, deeper=.88):
    sr, a = wavfile.read(os.path.join(HERE, "voice", name + ".wav"))
    a = a.astype(float) / 32768
    a = resample_poly(a, int(SR / deeper / 50), int(sr / 50))                    # slower + deeper = bigger announcer
    a = filt(a, "high", 90)
    a = crush(a + .5 * filt(a, "low", 260), 2.2)
    keep = np.nonzero(np.abs(a) > .03)[0]
    return a[keep[0]:keep[-1] + 2000]


def main():
    music, drums, fx, say = Track(), Track(), Track(), Track()

    # ---- music follows the story
    music.put(drone(T["FIGHT"] + .05, ["E2", "B2", "E3"], 1.0), 0, .55)
    for k, n in enumerate(("E2", "F2")):
        music.put(guitar(n, 2.0), (T["BURST1"], T["ROAR"])[k], .55, -.3)
        music.put(guitar(n, 2.0), (T["BURST1"], T["ROAR"])[k] + .012, .55, .3)
    for t in np.arange(T["BURST1"] + .82, T["CUT_CINDER"] - .1, .41):
        drums.put(tom(R.choice([62, 74])), t, .45, R.uniform(-.4, .4))
    for t in np.arange(T["ROAR"] + .82, T["CUT_ROUND1"] - .05, .41):
        drums.put(tom(R.choice([55, 66])), t, .45, R.uniform(-.4, .4))
    music.put(riser(1.6), T["FIGHT"] - 1.6, .30)
    for k in range(8):
        drums.put(tom(58 + 7 * (k % 4)), T["FIGHT"] - .8 + k * .1, .22 + .05 * k, -.5 + k / 7)

    span = T["UPPER"] - T["FIGHT"]
    bpm = 60 / (span / 16)                                                        # 16 beats end exactly on the uppercut
    fight_tune = [(0, "E5", .5), (.5, "G5", .5), (1, "A5", 1), (2, "B5", .5), (2.5, "A5", .5), (3, "G5", 1), (4, "E5", .5), (4.5, "G5", .5), (5, "D5", 1), (6, "E5", 2),
                  (8, "E5", .5), (8.5, "G5", .5), (9, "A5", 1), (10, "B5", .5), (10.5, "D6", .5), (11, "B5", 1), (12, "C6", 1), (13, "B5", 1), (14, "A5", 1), (15, "D#5", 1)]
    beat_loop(music, drums, T["FIGHT"], T["UPPER"], bpm, ["E2"] * 4 + ["G2"] * 2 + ["D2"] * 2 + ["E2"] * 4 + ["C2"] * 2 + ["D2", "B1"], fight_tune)
    drums.put(crash_cymbal(), T["FIGHT"], .35, -.3)
    drums.put(crash_cymbal(3), T["UPPER"], .42, .3)
    music.put(drone(T["CUT_CHARGE"] - T["UPPER"] + .1, ["C2", "G2", "E3"], .05), T["UPPER"], .60)      # he hangs in the air: only a held chord
    music.put(drone(T["BURST2"] - T["CUT_CHARGE"], ["D2", "A2", "D3"], .3), T["CUT_CHARGE"], .55)
    music.put(riser(T["BURST2"] - T["CUT_CHARGE"]), T["CUT_CHARGE"], .55)
    for t, n in ((T["BURST2"], "E2"), (T["RAGE"], "F2")):
        for p in (-.7, .7):
            music.put(guitar(n, 1.6), t + abs(p) * .01, .55, p)
        drums.put(crash_cymbal(2.4), t, .40)
    for k, t in enumerate(np.arange(T["BURST2"] + .4125, T["CUT_RUN"] - .05, .4125 / 2)):
        drums.put(tom((58, 70, 58, 84)[k % 4]), t, .38, (-.4, .4)[k % 2])
    beat_loop(music, drums, T["CUT_RUN"], T["SUPER"] - .36, 60 / ((T["SUPER"] - .36 - T["CUT_RUN"]) / 4), ["E2", "E2", "G2", "A2"], [(0, "E5", .5), (.5, "G5", .5), (1, "B5", .5), (1.5, "D6", .5), (2, "E6", 2)], 2)
    music.put(riser(1.3), T["SUPER"] - 1.32, .50)
    ring = tt(2.6)
    music.put(np.sin(2 * np.pi * 3150 * ring) * np.exp(-ring / .8) * .05, T["SUPER"] + .02, 1)          # ears ring after the big one
    music.put(drone(T["CRASH"] - T["SUPER"], ["E1", "B1"], .2), T["SUPER"], .8)
    for k in range(4):                                                                                # heartbeat in slow motion
        for q, g in ((0, .8), (.17, .5)):
            drums.put(sweep(.25, 80, 42, .03) * env(.25, .004, .07), T["SUPER"] + .62 + k * .52 + q, g)
    w = T["CUT_WIN"] - .02
    b = .4125
    for k, (n, d) in enumerate((("E2", 1.5), ("G2", .5), ("A2", 1), ("C3", 1), ("D3", 1), ("E3", 3))):
        t = w + b * sum(q for _, q in (("E2", 1.5), ("G2", .5), ("A2", 1), ("C3", 1), ("D3", 1), ("E3", 3))[:k])
        for p in (-.75, .75):
            music.put(guitar(n, d * b * .97 if k < 5 else 1.3), t + abs(p) * .008, .46, p)
        music.put(bass(n, d * b * .9 if k < 5 else 1.2), t, .6)
        drums.put(kick(), t, .9)
        drums.put(snare(), t, .45)
        if k in (0, 5):
            drums.put(crash_cymbal(2.0), t, .36, (-.4, .4)[k == 5])
    for k, n, d in ((0, "B5", 1), (1, "D6", 1), (2, "E6", 1), (3, "G6", 1), (4, "F#6", 1), (5, "E6", 2.2)):
        music.put(lead(n, d * b), w + k * b, .62, .1)
        music.put(lead(n, d * b), w + (k + .5) * b, .2, -.5)

    # ---- hits
    P = lambda n: side(next(e["pos"] for e in FX["events"] if e["name"] == n), E[n])
    for n, pw, g in (("BLOCK", .15, .62), ("FACE", .45, .95), ("P1", .3, .85), ("P2", .35, .85), ("P3", .5, .95), ("SIDE", .75, 1.05), ("UPPER", 1.0, 1.2), ("SUPER", 1.0, 1.35)):
        fx.put(hit(pw), T[n], g, P(n))
    q = filt(noise(.12), "band", [1500, 5200]) * env(.12, .0005, .03)
    fx.put(q, T["BLOCK"], .35, P("BLOCK"))
    for n, d, lo, hi, g in (("BLOCK", .30, 260, 2200, .5), ("FACE", .30, 260, 2200, .55), ("P1", .24, 320, 2800, .5), ("P2", .22, 340, 2900, .5), ("P3", .26, 300, 2600, .55), ("SIDE", .40, 200, 1900, .7), ("ROUND", .48, 170, 2100, .85), ("UPPER", .40, 200, 2200, .7), ("SUPER", .95, 120, 1700, .95)):
        fx.put(whoosh(d, lo, hi), T[n] - d * .72, g, P(n) if n != "ROUND" else -.1)
    for n, d, g in (("BURST1", 2.2, .95), ("ROAR", 2.0, .85), ("BURST2", 2.8, 1.15), ("RAGE", 1.8, .85), ("UPPER", 1.6, .70), ("SUPER", 3.0, 1.25), ("SPLASH", 1.0, .60), ("CRASH", 1.6, .95)):
        fx.put(boom(d), T[n], g)
    for n, d, g in (("BURST1", 2.4, .38), ("BURST2", 3.0, .75), ("UPPER", 1.6, .35), ("SUPER", 3.0, .75)):
        fx.put(thunder(d), T[n], g, R.uniform(-.2, .2))
    for n, g in (("SPLASH", .5), ("CRASH", .6)):
        fx.put(hit(.55), T[n], g, side(Z["CP"][E[n]], E[n]))
        fx.put(debris(1.0, 40), T[n] + .02, .35, side(Z["CP"][E[n]], E[n]))
    for n, k in (("BURST1", 60), ("ROAR", 45), ("BURST2", 90), ("RAGE", 40)):
        fx.put(debris(1.6, k), T[n] + .03, .30)
    fx.put(boom(1.2, 38), T["CUT_CINDER"], .35)
    fx.put(whoosh(.5, 200, 1600), T["CUT_ROUND1"] - .2, .45)
    fx.put(whoosh(.5, 200, 1600), T["CUT_RUN"] - .2, .45)

    # ---- footsteps: wherever a moving foot comes to rest
    for who, tag, soft in (("volt", "V", 1.0), ("cinder", "C", .7)):
        ix = Rig(who).i
        for s in "lr":
            p = Z[tag + "T"][:, ix["ball_" + s]]
            v = np.linalg.norm(np.diff(p, axis=0, prepend=p[:1]), axis=1) * 30
            last = -99
            for f in range(3, N - 1):
                if v[f - 1] > .9 and v[f] <= .9 and p[f, 2] < .09 and f - last > 6 and CAM["cut"][f] == CAM["cut"][f - 3]:
                    last = f
                    fast = min(v[f - 3:f].max() / 4, 1)
                    q = sweep(.12, 150, 70, .012) * env(.12, .001, .025) + .5 * filt(noise(.12), "band", [500, 2600]) * env(.12, .001, .018)
                    fx.put(q, f / 30, (.12 + .30 * fast) * soft, side(p[f], f))

    fx.put(electricity(), 0, .34)
    fx.put(flame(FX["power_v"], 1.0), 0, .30, -.1)
    fx.put(flame(FX["power_c"], 1.2), 0, .30, .1)

    # ---- crowd: gasps at the big hits, goes wild at the end
    cheer = crowd([(T["BURST1"], .3, .4, 1.0, .28), (T["ROAR"], .3, .4, .9, .28), (T["FIGHT"], .12, .6, 1.2, .50), (T["FACE"], .06, .1, .6, .35), (T["P3"], .06, .2, .5, .38), (T["SIDE"], .06, .2, .8, .45),
                   (T["UPPER"], .1, 1.2, 1.4, .62), (T["BURST2"], .1, .5, 1.2, .50), (T["SUPER"], .10, .5, 1.4, .60), (T["CRASH"], .10, 1.6, 2.4, .95)])

    # ---- announcer
    for n, t, g in (("volt", T["BURST1"] + .80, 1.9), ("cinder", T["ROAR"] + .30, .9), ("round1", T["CUT_ROUND1"] + .33, 1.0), ("fight", T["FIGHT"] - .02, 1.15), ("ko", T["CRASH"] + .10, 1.25), ("wins", T["CUT_WIN"] + .80, 1.35)):
        say.put(voice(n), t, g)

    # ---- mix: music steps back when someone speaks or a big hit lands
    t = np.arange(len(music.a)) / SR
    duck = np.ones(len(t))
    for n, d in (("volt", 1.0), ("cinder", 1.0), ("round1", 1.2), ("fight", .7), ("ko", 1.2), ("wins", 1.4)):
        a = dict(volt=T["BURST1"] + .80, cinder=T["ROAR"] + .30, round1=T["CUT_ROUND1"] + .33, fight=T["FIGHT"], ko=T["CRASH"] + .1, wins=T["CUT_WIN"] + .8)[n]
        duck = np.minimum(duck, np.interp(t, [a - .05, a, a + d, a + d + .3], [1, .55, .55, 1]))
    for n, k in (("SIDE", .6), ("UPPER", .3), ("SUPER", .15), ("BURST2", .5), ("CRASH", .4)):
        duck = np.minimum(duck, np.interp(t, [T[n] - .01, T[n], T[n] + .25, T[n] + .9], [1, k, k, 1]))
    muffled = filt(music.a.T, "low", 700).T
    slow = np.interp(t, [T["UPPER"], T["UPPER"] + .05, T["SPLASH"] - .1, T["SPLASH"]], [0, 1, 1, 0])[:, None]
    mus = music.a * (1 - slow) + muffled * slow
    quiet = np.interp(t, [T["BURST1"] + .70, T["BURST1"] + .80, T["BURST1"] + 1.35, T["BURST1"] + 1.7], [1, .28, .28, 1])[:, None]     # let his name through
    stems = dict(music=room(mus, 1.0, 4500, .14) * duck[:, None] * .44, drums=room(drums.a, .8, 5000, .12) * np.sqrt(duck)[:, None] * .52, fx=room(fx.a, 1.7, 4200, .22) * .80 * quiet,
                 announcer=room(say.a, 1.9, 3800, .26) * .82, crowd=np.pad(cheer * .80, ((0, len(music.a) - LEN), (0, 0))))
    if "--stems" in sys.argv:                                            # for checking the balance of the layers
        np.savez(os.path.join(BUILD, "stems.npz"), **{k: v[:LEN:4].astype(np.float32) for k, v in stems.items()})
    mix = sum(stems.values())
    mix = mix[:LEN]
    mix = sosfiltfilt(butter(1, 28, "high", fs=SR, output="sos"), mix, axis=0)
    fade = np.interp(np.arange(LEN) / SR, [0, .05, LEN / SR - 1.1, LEN / SR], [0, 1, 1, 0])[:, None]
    # gentle automatic volume, then a soft ceiling so nothing ever distorts harshly
    lvl = np.sqrt(sosfiltfilt(butter(1, 3, "low", fs=SR, output="sos"), (mix ** 2).mean(1)).clip(1e-8))
    mix *= ((.30 / np.maximum(lvl, .30)) ** .45)[:, None]
    mix = np.tanh(mix * .95) * .92 * fade
    os.makedirs(BUILD, exist_ok=True)
    wavfile.write(os.path.join(BUILD, "sound.wav"), SR, (mix * 32767).astype(np.int16))
    print(f"sound: {LEN / SR:.1f} s, loudest {np.abs(mix).max():.2f}, clipped {(np.abs(mix) > .915).mean() * 100:.2f} %, music {bpm:.0f} beats per minute")


if __name__ == "__main__":
    main()
