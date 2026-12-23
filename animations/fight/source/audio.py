"""The whole soundtrack, made from sine waves and noise: music, impacts, lightning, fire and an announcer.

    python audio.py out.wav

The announcer uses the free program espeak-ng if it is installed; without it you just get no voice."""
import os, shutil, subprocess, sys, tempfile
import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, resample, sosfilt
from choreo import HITS, SMASH, BURST, SLAM, FIRE

SR, LEN = 48000, 20.0
n = int(SR * LEN)
rng = np.random.default_rng(3)
T = lambda d: np.arange(int(SR * d)) / SR
music, sfx, voice, wet = (np.zeros((n, 2)) for _ in range(4))


def filt(x, kind, f, order=2):
    return sosfilt(butter(order, np.clip(np.asarray(f) / (SR / 2), 1e-4, .98), kind, output="sos"), x)


def noise(d):
    return rng.normal(0, .35, int(SR * d))


def env(d, attack, decay):
    t = T(d)
    return np.minimum(t / max(attack, 1e-4), 1) * np.exp(-t / decay)


def drive(x, k):
    return np.tanh(x * k) / np.tanh(k)


def put(bus, t, x, gain=1., pan=0., send=0.):
    """Add a sound to a bus at time t (seconds). send = how much goes to the reverb."""
    i = int(round(t * SR))
    if i < 0:
        x, i = x[-i:], 0
    x = x[:max(0, n - i)]
    if not len(x):
        return
    lr = np.stack([np.cos((pan + 1) * np.pi / 4), np.sin((pan + 1) * np.pi / 4)]) * 1.414
    y = x[:, None] * lr * gain
    bus[i:i + len(x)] += y
    if send:
        wet[i:i + len(x)] += y * send


def sweep(d, f0, f1, shape=1.):
    """A sine whose pitch slides from f0 to f1."""
    u = np.linspace(0, 1, int(SR * d)) ** shape
    return np.sin(2 * np.pi * np.cumsum(f0 * (f1 / f0) ** u) / SR)


def saw(f, d, detune=(0,), vib=0.):
    t = T(d)
    out = 0
    for c in detune:
        p = f * 2 ** (c / 1200) * t + vib * np.sin(2 * np.pi * 5.5 * t) + rng.random()
        out = out + 2 * (p % 1) - 1
    return out / len(detune) ** .7


def moving_filter(x, f0, f1, width=1.6, blocks=48):
    """Noise through a band whose pitch moves: the basis of every whoosh."""
    m = len(x) // blocks
    out, win = np.zeros(len(x) + 2 * m), np.hanning(2 * m)
    for k in range(blocks):
        f = f0 * (f1 / f0) ** (k / blocks)
        a, b = max(0, (k - 1) * m), min(len(x), (k + 1) * m)
        y = filt(x[a:b], "bandpass", (f / width, f * width))
        out[a:b] += y * win[:len(y)]
    return out[:len(x)]


# ------------------------------------------------------------ sound effects
def whoosh(d, f0=400, f1=2200, peak=.6):
    u = np.linspace(0, 1, int(SR * d))
    e = np.where(u < peak, (u / peak) ** 2.2, ((1 - u) / (1 - peak)) ** 1.6)
    return moving_filter(noise(d), f0, f1) * e * 2.2


def punch(p):
    """Thump + crack + a little crunch. p is the power of the blow."""
    d = .28 + .25 * p
    low = sweep(d, 190 - 30 * p, 38, .45) * env(d, .001, .07 + .06 * p)
    crack = filt(noise(d), "bandpass", (900, 5200)) * env(d, .0005, .018 + .012 * p)
    slap = filt(noise(d), "bandpass", (300, 1200)) * env(d, .001, .05)
    return drive(low * 1.5 + crack * 2.6 + slap * 1.6, 1.4 + p) * (.55 + .30 * p)


def clang(d=.9, base=420):
    t = T(d)
    x = sum(np.sin(2 * np.pi * base * r * t + i) * np.exp(-t / (.30 / (1 + .5 * i))) for i, r in enumerate((1, 1.51, 2.27, 2.93, 4.11, 5.43)))
    return x * .22 + filt(noise(d), "highpass", 3000) * env(d, .0005, .02)


def zap(d, density=60, bright=1.):
    """Electric crackle: hundreds of tiny random snaps over a mains-like buzz."""
    m = int(SR * d)
    imp = np.zeros(m)
    k = rng.integers(0, m, int(density * d))
    imp[k] = rng.normal(0, 1, len(k)) * rng.random(len(k)) ** 2 * 7
    snaps = fftconvolve(imp, filt(noise(.03), "highpass", 1500) * env(.03, .0002, .005), "same")
    gate = np.repeat((rng.random(int(d * 45) + 2) < .5) * rng.uniform(.3, 1, int(d * 45) + 2), SR // 45)[:m]
    buzz = filt(drive(saw(97, d) + .6 * saw(194.5, d), 3) * gate, "bandpass", (700, 6500))
    return snaps * 1.2 * bright + buzz * .26


def fire(d, f=700):
    x = filt(noise(d), "lowpass", f)
    wob = np.abs(filt(noise(d), "lowpass", 9)) * 9
    return x * (.5 + np.clip(wob, 0, 1.6)) * 1.3


def boom(d=1.8, f=95):
    low = sweep(d, f, 24, .35) * env(d, .002, d * .26)
    body = filt(noise(d), "lowpass", 420) * env(d, .002, d * .17)
    crack = filt(noise(d), "highpass", 1500) * env(d, .0005, .05)
    return drive(low * 1.6 + body * 2.6 + crack * 1.0, 2.2)


def swell(d, *edges):
    u = np.linspace(0, 1, int(SR * d))
    return np.interp(u, *zip(*edges))


def rubble(d, k=60):
    out = np.zeros(int(SR * d))
    for _ in range(k):
        t0, f = rng.random() ** 1.6 * (d - .1), rng.uniform(300, 1800)
        g = filt(noise(.06), "bandpass", (f, f * 1.8)) * env(.06, .001, .012) * rng.uniform(.2, 1)
        i = int(t0 * SR)
        out[i:i + len(g)] += g
    return out


# Volt powers up
put(sfx, .0, fire(2.3, 260) * swell(2.3, (0, .4), (1, .4)), .10)
put(sfx, .45, zap(.72, 90) * swell(.72, (0, 0), (1, 1)), .5, -.1, .2)
put(sfx, .55, whoosh(.6, 200, 3000, .95), .7, 0, .2)
put(sfx, BURST, boom(1.6, 110), .85, 0, .35)
put(sfx, BURST, zap(1.2, 160) * swell(1.2, (0, 1), (1, .15)), .75, .1, .3)
# Cinder powers up
put(sfx, 2.3, fire(1.6, 420) * swell(1.6, (0, .1), (.4, .7), (1, .2)), .55, .1, .1)
put(sfx, 2.62, whoosh(.34, 250, 1200, .9), .7, .1)
put(sfx, SLAM, clang(1.4, 300), .55, .1, .5)
put(sfx, SLAM, boom(1.4, 85), .75, .1, .35)
put(sfx, SLAM, fire(1.0, 1500) * swell(1., (0, 1), (1, 0)), .9, .1, .2)
# blows
for t, who, _, stop, p in HITS[:-1]:
    side = -.15 if who == "hero" else .15
    put(sfx, t - .15, whoosh(.17, 500, 2600 - 600 * p, .85), .55 + .3 * p, -side)
    if who == "block":
        put(sfx, t, clang(.6, 640), .55, side, .25)
        put(sfx, t, punch(.2), .6, side, .1)
    else:
        put(sfx, t, punch(p), 1.0, side, .16 + .12 * p)
        if who == "rival" and t > 12:
            put(sfx, t, zap(.22, 260) * env(.22, .001, .10), .7, side, .2)
        if p >= 1:
            put(sfx, t, boom(1.1, 80), .55, side, .3)
put(sfx, 6.70, whoosh(.30, 260, 1500, .55), .95, .1)                              # the hook that misses
for t in (5.55, 8.10, 8.36, 14.10, 12.80):                                        # steps
    put(sfx, t, filt(noise(.12), "lowpass", 700) * env(.12, .002, .025), .55, .1, .1)
put(sfx, 8.36, fire(.7, 900) * swell(.7, (0, 0), (.9, 1), (1, 0)), .9, .3, .2)
put(sfx, 8.72, whoosh(.32, 180, 900, .9), 1.1, .2)
scrape = filt(noise(.62), "bandpass", (900, 3800)) * swell(.62, (0, 0), (.08, 1), (1, 0)) * (1 + .5 * np.sin(2 * np.pi * 38 * T(.62)))
put(sfx, 9.58, scrape, .75, -.35, .15)
put(sfx, 9.62, filt(noise(.2), "lowpass", 300) * env(.2, .002, .05), 1.2, -.3)
# leap, backflip, ground smash
put(sfx, 10.62, whoosh(.5, 180, 1100, .35), .9, .3, .1)
put(sfx, 11.05, fire(.42, 900) * swell(.42, (0, .2), (1, 1)), .8, .1)
put(sfx, 11.17, whoosh(.34, 350, 1700, .5), .7, -.4)
put(sfx, 11.28, whoosh(.18, 2200, 260, .9), 1.0, .05)
put(sfx, SMASH, boom(2.4, 120), 1.35, 0, .45)
put(sfx, SMASH, punch(1.4), .9, 0, .3)
put(sfx, SMASH + .04, rubble(1.5), 1.1, .1, .15)
put(sfx, SMASH, fire(1.3, 1300) * swell(1.3, (0, 1), (1, 0)), .9, 0, .2)
put(sfx, 11.80, filt(noise(.15), "lowpass", 500) * env(.15, .002, .04), 1.0, -.5, .1)
# Volt answers
put(sfx, 12.00, zap(.72, 110) * swell(.72, (0, .1), (1, 1)), .6, -.4, .25)
put(sfx, 12.60, whoosh(.34, 500, 3600, .5), 1.1, -.3, .1)
put(sfx, 14.52, whoosh(.7, 300, 2400, .25), .8, .2, .25)
# the storm gathers
put(sfx, 15.2, zap(1.32, 210) * swell(1.32, (0, .15), (.95, 1), (1, 0)), .75, -.1, .3)
rise = (sweep(1.30, 70, 420, 1.6) * .5 + filt(saw(55, 1.30, (-9, 0, 11)), "lowpass", 900) * .4) * swell(1.30, (0, 0), (.96, 1), (1, 0))
put(sfx, 15.24, rise, .55, 0, .3)
put(sfx, 15.3, whoosh(1.24, 160, 4200, .97), .8, 0, .2)
# fire!
put(sfx, FIRE, boom(1.0, 150), .9, -.1, .3)
d = 1.05
beam = drive(filt(saw(82, d, (-14, 0, 13)) + saw(165, d, (-7, 8)) * .7, "lowpass", 3600) + filt(noise(d), "bandpass", (800, 7000)) * 1.1, 2.0)
put(sfx, FIRE, beam * swell(d, (0, 0), (.02, 1), (.85, .8), (1, 0)), .55, .05, .35)
put(sfx, FIRE, zap(1.35, 330) * swell(1.35, (0, 1), (.7, .8), (1, 0)), .8, .1, .3)
put(sfx, 17.0, boom(2.8, 130), 1.5, .2, .55)
put(sfx, 17.0, punch(1.6), .9, .2, .3)
put(sfx, 17.25, whoosh(.5, 1500, 260, .3), .6, .5)
put(sfx, 17.80, punch(.5), .75, .5, .2)
put(sfx, 18.12, punch(.1), .55, .55, .2)
put(sfx, 18.55, whoosh(.28, 300, 2400, .9), .6, -.1)
put(sfx, 18.79, boom(1.6, 100), .7, 0, .4)
put(sfx, 18.79, zap(1.2, 130) * swell(1.2, (0, 1), (1, .1)), .55, 0, .3)

# ------------------------------------------------------------ music: E minor, 150 beats per minute
B = .4
note = lambda s: 41.203 * 2 ** (s / 12)                                          # semitones above a low E


def kick():
    return drive(sweep(.30, 170, 42, .35) * env(.30, .001, .085) + filt(noise(.30), "highpass", 2500) * env(.30, .0005, .004), 1.8)


def snare():
    return filt(noise(.26), "bandpass", (700, 8500)) * env(.26, .001, .065) * 1.5 + sweep(.26, 260, 170) * env(.26, .001, .05) * .6


def hat(open_=False):
    return filt(noise(.18), "highpass", 7500) * env(.18, .0005, .06 if open_ else .016)


def bass(s, d):
    x = saw(note(s), d, (-8, 7)) + .8 * np.sign(np.sin(2 * np.pi * note(s) * T(d)))
    return drive(filt(x, "lowpass", 1100), 2.2) * env(d, .003, d * .8) * np.minimum((d - T(d)) / .01, 1)


def stab(chord, d, f=3200, decay=.35):
    x = sum(saw(note(s), d, (-13, -4, 5, 12)) for s in chord)
    return filt(x, "lowpass", f) * env(d, .004, decay) * np.minimum((d - T(d)) / .02, 1) * .3


def pad(chord, d, f=900):
    x = sum(saw(note(s), d, (-10, 0, 9)) for s in chord)
    return filt(x, "lowpass", f) * swell(d, (0, 0), (.25, 1), (.85, 1), (1, 0)) * .22


K, S_, H_ = kick(), snare(), hat()
put(music, 0, pad((0, 12, 19), 4.2, 420), .8, 0, .3)
for i in range(10):                                                              # heartbeat during the entrances
    put(music, .3 + i * .4, K, .32 if i % 2 else .5)
put(music, 3.9, whoosh(.8, 300, 6000, .97), .5, 0, .2)
for i in range(8):
    put(music, 3.9 + i * .1, S_, .10 + .045 * i, 0, .1)

RIFF = (0, 0, 12, 0, 3, 0, 10, 0, 0, 0, 12, 0, 7, 6, 3, 2)
LEAD = (24, None, 31, None, 34, 31, None, 29, 27, None, 29, 27, 24, None, 22, None)
CHORDS = ((0, 7, 12, 15), (0, 7, 12, 15), (-4, 3, 8, 12), (-2, 5, 10, 14))


def groove(t0, t1, level, lead):
    beats = int(round((t1 - t0) / B))
    for b in range(beats):
        t = t0 + b * B
        put(music, t, K, .95)
        if b % 2:
            put(music, t, S_, .62, 0, .14)
        for q in range(4):
            put(music, t + q * B / 4, H_, .20 if q % 2 else .32, .25)
            s = RIFF[(b * 4 + q) % 16] + {0: 0, 1: 0, 2: -4, 3: -2}[(b // 4) % 4]
            put(music, t + q * B / 4, bass(s, B / 4), .42 * level)
        if lead:
            for q in range(2):
                s = LEAD[(b * 2 + q) % 16]
                if s is not None:
                    x = filt(saw(note(s), B * .7, (-9, 0, 8), .004), "lowpass", 4200) * env(B * .7, .004, .16)
                    put(music, t + q * B / 2, x, .30, -.2, .4)
        if b % 4 == 0:
            put(music, t, stab(CHORDS[(b // 4) % 4], B * 3.6), .75 * level, 0, .25)


groove(4.7, 11.1, .9, False)
put(music, SMASH, pad((0, 7, 12), 1.5, 500), 1.0, 0, .4)
for i in range(6):
    put(music, 12.0 + i * .1, S_, .10 + .05 * i, 0, .1)
groove(12.70, 15.10, 1.05, True)
put(music, 15.2, pad((0, 7, 12, 15, 19, 24), 1.38, 2200) * swell(1.38, (0, .5), (1, 1.6)), 1.2, 0, .5)
for i in range(12):
    put(music, 15.3 + 1.2 * (i / 12) ** .8, K, .25 + .03 * i)
put(music, 17.0, stab((0, 7, 12, 19, 24), 1.7, 2600, .8), 1.1, 0, .5)
for t, c, k in ((18.0, (-4, 3, 8, 12, 20), .75), (18.4, (-2, 5, 10, 14, 22), .75), (18.8, (0, 7, 12, 16, 19, 24, 28), 2.0)):         # ends on a bright major chord
    put(music, t, stab(c, k if k < 1 else 1.2, 4200, .6 if k < 1 else 1.0), 1.15, 0, .45)
    put(music, t, bass(c[0], .5), .5)
    put(music, t, K, .9)
put(music, 18.8, hat(True), .6, 0, .3)


# ------------------------------------------------------------ announcer
def say(text, t, speed=130, pitch=18, gain=1.):
    if not shutil.which("espeak-ng"):
        return
    with tempfile.TemporaryDirectory() as d:
        subprocess.run(["espeak-ng", "-v", "en-us", "-s", str(speed), "-p", str(pitch), "-a", "180", "-w", f"{d}/v.wav", text], check=True)
        r, x = wavfile.read(f"{d}/v.wav")
    x = x.astype(float) / 32768
    x = resample(x, int(len(x) * SR / r * 1.12))                                  # a little deeper and slower
    x = x[np.argmax(np.abs(x) > .02):]
    x = drive(filt(filt(x, "highpass", 110), "lowpass", 6500), 2.6)
    low = np.interp(np.arange(len(x)) * .75, np.arange(len(x)), x)                # an octave-ish voice underneath
    put(voice, t, x * .8 + low * .0, gain, 0, .55)


say("Round, one!", 3.98, 150)
say("Fight!", 4.72, 120, 25, 1.15)
say("K. O.!", 17.42, 105, 15, 1.2)
say("Volt wins!", 18.72, 175)

# ------------------------------------------------------------ mix
t = np.arange(n) / SR
ir = rng.normal(0, 1, (int(SR * 1.6), 2)) * np.exp(-np.arange(int(SR * 1.6)) / SR / .38)[:, None]
ir = np.stack([filt(filt(ir[:, k], "lowpass", 5200), "highpass", 180) for k in (0, 1)], 1)
rev = np.stack([fftconvolve(wet[:, k], ir[:, k])[:n] for k in (0, 1)], 1) * .035
duck = np.ones(n)                                                                 # big hits push the music down for a moment
for t0, depth, d in [(x[0], .30 + .2 * x[4], .16) for x in HITS] + [(SMASH, .8, .45), (17.0, .8, .4), (4.72, .4, .3), (17.42, .4, .5)]:
    duck *= 1 - depth * np.where(t >= t0, np.exp(-np.maximum(t - t0, 0) / d), 0)
tame = lambda x: x - .45 * np.stack([filt(x[:, k], "lowpass", 75) for k in (0, 1)], 1)       # keep the deep rumble from eating the volume
music, sfx, voice, rev = music * .58, tame(sfx) * .36, voice * .85, tame(rev) * .55
talk = np.convolve((np.abs(voice[:, 0]) > .02).astype(float), np.hanning(4800) / np.hanning(4800).sum(), "same")
under = 1 - .55 * np.clip(talk * 1.6, 0, 1)[:, None]                              # everything steps back while the announcer speaks
mix = (music * duck[:, None] + sfx + rev) * under + voice * 1.25
mix = np.stack([filt(mix[:, k], "highpass", 28) for k in (0, 1)], 1)
mix = np.tanh(mix * .95) * .72
mix *= np.interp(t, [0, .02, 19.68, 20], [0, 1, 1, 0])[:, None]
wavfile.write(sys.argv[1], SR, (np.clip(mix, -1, 1) * 32767).astype(np.int16))
if len(sys.argv) > 2:                                                             # save the layers too, for checking
    np.savez(sys.argv[2], music=music * under, sfx=sfx * under, voice=voice * 1.25, rev=rev * under, mix=mix)
rms = lambda x: 20 * np.log10(np.sqrt((x ** 2).mean()) + 1e-9)
print("level per second (dB):", " ".join(f"{rms(mix[k * SR:(k + 1) * SR]):.0f}" for k in range(20)))
print(f"peak {np.abs(mix).max():.2f}; music {rms(music):.0f} dB, effects {rms(sfx):.0f} dB, voice {rms(voice):.0f} dB, reverb {rms(rev):.0f} dB")
