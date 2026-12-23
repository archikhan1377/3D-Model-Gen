"""Every shot in the film: where the camera is, what it looks at, and how it shakes."""
from kit import *
from choreo import FPS, N, HITS, SMASH, BURST, SLAM, FIRE

CUTS = [0.0, 2.30, 3.90, 8.30, 10.40, 12.70, 15.20, 16.55, 18.10]


def lerp(a, b, u):
    return np.asarray(a, float) * (1 - u) + np.asarray(b, float) * u


def ease(u):
    u = np.clip(u, 0, 1)
    return u * u * (3 - 2 * u)


def shot(t, hx, rx, hz, rz):
    """Returns camera position, look-at point and lens length (mm)."""
    k = max(i for i, c in enumerate(CUTS) if c <= t + 1e-6)
    u = (t - CUTS[k]) / ((CUTS + [20.0])[k + 1] - CUTS[k])
    mid = (hx + rx) / 2
    if k == 0:                                                   # hero power-up: low, circling in
        a = np.radians(lerp(58, 34, ease(u)))
        d = lerp(3.9, 3.15, ease(u * 1.15))
        return (hx + d * np.sin(a) + .1, -d * np.cos(a), lerp(.55, .95, ease(u))), (hx + .10, 0, lerp(.95, 1.00, ease(u))), 32
    if k == 1:                                                   # rival power-up: lower and closer
        a = np.radians(lerp(-30, -50, ease(u)))
        d = lerp(3.0, 2.5, ease(u))
        return (rx + d * np.sin(a), -d * np.cos(a), lerp(.50, .80, ease(u))), (rx - .05, 0, lerp(1.10, 1.30, ease(u))), 32
    if k == 2:                                                   # the classic side view
        d = lerp(6.0, 4.7, ease((t - 4.6) / 1.1))
        d = lerp(d, 4.1, ease((t - 6.9) / .6)) if t < 7.7 else lerp(4.1, 5.0, ease((t - 7.7) / .4))
        return (mid, -d, 1.30), (mid, 0, 1.10), 36
    if k == 3:                                                   # behind the hero's shoulder, then chase him as he flies
        w = ease((t - 9.0) / .55)
        a = lerp((hx - 1.5, -2.5, 1.45), (hx + 1.9, -3.5, .62), w)
        return a, lerp((mid + .15, 0, 1.15), (hx + .25, 0, .80), w), 32
    if k == 4:                                                   # leap and smash: from the floor, looking up
        w = ease((t - 11.45) / .8)
        return lerp((-3.3, -5.4, .36), (-3.3, -5.3, .75), w), lerp((lerp(rx, -3.0, .55), 0, max(1.0, .52 * rz + .60)), (-3.1, 0, .95), w), 27
    if k == 5:                                                   # combo: close side view, tilting up with the launch
        w = ease((t - 14.45) / .35)
        return lerp((mid + .10, -3.7, 1.15), (mid - .35, -4.7, .62), w), lerp((mid, 0, 1.12), (mid, 0, 1.45), w), lerp(36, 32, w)
    if k == 6:                                                   # the calm before the strike: push in on the face
        e = ease(u)
        return lerp((hx + 2.3, -2.0, 1.00), (hx + 1.45, -1.35, 1.02), e), lerp((hx + .10, 0, 1.02), (hx + .14, -.04, 1.13), e), lerp(34, 39, e)
    if k == 7:                                                   # the beam
        w = ease((t - 16.95) / .5)
        return lerp((-1.9, -4.0, 1.0), (1.5, -6.5, 1.15), w), lerp((.1, 0, 1.28), (1.70, 0, 1.08), w), 28
    e = ease(u * 1.1)                                            # victory
    a = np.radians(lerp(50, 30, e))
    d = lerp(4.3, 3.45, e)
    return (hx + d * np.sin(a), -d * np.cos(a), lerp(.70, .95, e)), (hx + .25, 0, lerp(.98, 1.02, e)), 32


SHAKES = [(t, .05 * p + .015, .30 + .12 * p) for t, _, _, _, p in HITS] + [(SMASH, .19, .8), (BURST, .055, .5), (SLAM, .05, .4), (FIRE, .06, .5)]


def path(hero_hips, rival_hips):
    """Camera position, target and lens for every frame, with shake."""
    out, prev, last_cut = [], None, None
    s = lambda t, k: np.sin(t * 61.7 + k * 1.9) * .6 + np.sin(t * 97.3 + k * 4.1) * .4
    for i in range(N + 1):
        t = i / FPS
        h, r = hero_hips[i], rival_hips[i]
        P, T, L = shot(t, h[0], r[0], h[2], r[2])
        P, T = np.array(P, float), np.array(T, float)
        cut = max(c for c in CUTS if c <= t + 1e-6)
        if cut == last_cut:                                      # smooth follow
            P, T = prev[0] + (P - prev[0]) * .42, prev[1] + (T - prev[1]) * .42
        prev, last_cut = (P.copy(), T.copy()), cut
        hand = .010
        P = P + hand * np.array([np.sin(t * 1.7), np.sin(t * 1.3 + 1), np.sin(t * 2.1 + 2)])
        amp = sum(a * np.exp(-(t - t0) / (d * .35)) for t0, a, d in SHAKES if 0 <= t - t0 < d * 1.6)
        T = T + amp * np.array([s(t, 0), 0, s(t, 1)])
        P = P + amp * .35 * np.array([s(t, 2), 0, s(t, 3)])
        out.append((P, T, float(L), amp * .10 * s(t, 5)))
    return out
