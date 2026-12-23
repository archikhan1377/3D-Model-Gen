"""Effects: lightning, flames, sparks, shockwaves, rubble, dust and the final beam.

Every frame gets its own small mesh. Colour and brightness live on the vertices:
red/green/blue is the light it gives off, alpha is how much it hides what is behind it."""
import pickle
from kit import *
from choreo import FPS, N, HITS, STRIKE, SMASH, BURST, SLAM, FIRE, Fighter, hero as HK, rival as RK, retime
from rig import RADIUS

TEAL_FIRE, ORANGE_FIRE = (A(.12, 1., .72), A(.0, .30, .34)), (A(1., .42, .05), A(.75, .045, .0))
TEAL, ORANGE, WHITE, GOLD = A(.06, 1., .74), A(1., .26, .035), A(1., 1., 1.), A(1., .62, .16)


def interp(t, *pts):
    x, y = zip(*pts)
    return float(np.interp(t, x, y))


def hero_power(t):
    return interp(t, (0, 0), (.8, .12), (1.08, .5), (1.12, 1.5), (1.5, 1.), (2.6, .9), (4., .12), (8.9, .12), (9.0, .05), (11.8, .10), (12.2, .75),
                  (12.7, 1.0), (14.5, 1.0), (15.2, 1.0), (16.5, 1.7), (17.3, 1.3), (17.9, .25), (18.7, .25), (18.8, 1.5), (19.1, 1.), (20.1, .9))


def rival_power(t):
    return interp(t, (0, 0), (2.6, .1), (2.93, .4), (2.97, 1.5), (3.4, 1.), (3.9, .8), (4.2, .15), (8.3, .15), (8.7, 1.1), (9.1, 1.1), (9.5, .3), (10.6, .4),
                  (10.85, 1.2), (11.45, 1.5), (11.7, .5), (12.6, .15), (14.6, .05), (20.1, 0))


class Fx:
    def __init__(self, cam, tgt):
        self.cam, self.glow, self.dust, self.rock = cam, [], [], []
        self.f = unit(tgt - cam)
        self.r = unit(np.cross(self.f, [0, 0, 1]))
        self.u = np.cross(self.r, self.f)

    def ribbon(self, path, width, color, alpha=0., soft=True):
        """A strip that always faces the camera. color: (n, 3) or (3,); fades to nothing at its edges when soft."""
        path = np.asarray(path, float)
        n = len(path)
        T = np.gradient(path, axis=0)
        side = unit(np.cross(T, path - self.cam))
        w = np.broadcast_to(width, n)[:, None]
        across = np.array([-1, -.45, 0, .45, 1]) if soft else np.array([-1, 1.])
        k = np.array([0, .55, 1, .55, 0]) if soft else np.array([1, 1.])
        v = path[:, None] + side[:, None] * (w * across)[..., None]
        c = np.broadcast_to(np.asarray(color, float), (n, 3))[:, None] * k[None, :, None]
        a = np.broadcast_to(alpha, n)[:, None] * k[None]
        i = np.arange(n * len(k)).reshape(n, -1)
        q = np.stack([i[:-1, :-1], i[1:, :-1], i[1:, 1:], i[:-1, 1:]], -1).reshape(-1, 4)
        self.glow.append((v.reshape(-1, 3).astype(np.float32), q.astype(np.int32), np.concatenate([c, a[..., None]], -1).reshape(-1, 4)))

    def tube(self, path, r, color, sides=5):
        v, f = tube(path, r, sides, up=(.3, .8, .5))
        self.glow.append((v, f, np.tile(np.r_[color, 1.], (len(v), 1))))

    def disc(self, c, R, color, alpha=0., power=3.2, n=32, squash=1., normal=None, edge=None):
        """Soft round glow, bright in the middle."""
        r_, u_ = (self.r, self.u) if normal is None else (lambda n_: (n_, np.cross(unit(normal), n_)))(unit(np.cross(normal, (.31, .9, .2))))
        rs = np.array([0, .06, .13, .21, .30, .40, .52, .66, .82, 1.])
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        k = np.exp(-power * 2.2 * rs ** 1.5) * (1 - rs) ** 1.5
        v = np.asarray(c) + (R * rs[:, None, None] * (np.cos(a)[None, :, None] * r_ + squash * np.sin(a)[None, :, None] * u_))
        col = np.concatenate([np.asarray(color)[None, None] * k[:, None, None] * np.ones((1, n, 1)), (alpha * k)[:, None, None] * np.ones((1, n, 1))], -1)
        i = np.arange(len(rs) * n).reshape(len(rs), n)
        j = np.roll(i, -1, 1)
        q = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
        self.glow.append((v.reshape(-1, 3).astype(np.float32), q.astype(np.int32), col.reshape(-1, 4)))

    def ring(self, c, R, width, color, normal=(0, 0, 1), alpha=0., n=72, wobble=0., seed=0):
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        x = unit(np.cross(normal, (.31, .9, .2)))
        y = np.cross(unit(normal), x)
        d = np.cos(a)[:, None] * x + np.sin(a)[:, None] * y
        w = 1 + wobble * np.sin(a * 7 + seed) * np.sin(a * 3 + seed * 2)
        rs = np.stack([R - width, R - width * .3, np.full(n, R) if np.ndim(R) else R + 0 * a, R + width * .35], 1) if np.ndim(R) else np.stack([(R - width) * w, (R - width * .3) * w, R * w, (R + width * .35) * w], 1)
        k = np.array([0, .45, 1, 0])
        v = np.asarray(c) + rs[..., None] * d[:, None]
        col = np.concatenate([np.asarray(color)[None, None] * k[None, :, None] * np.ones((n, 1, 1)), (alpha * k)[None, :, None] * np.ones((n, 1, 1))], -1)
        i = np.arange(n * 4).reshape(n, 4)
        j = np.roll(i, -1, 0)
        q = np.stack([i[:, :-1], j[:, :-1], j[:, 1:], i[:, 1:]], -1).reshape(-1, 4)
        self.glow.append((v.reshape(-1, 3).astype(np.float32), q.astype(np.int32), col.reshape(-1, 4)))

    def streaks(self, p, v, width, color, length=.045):
        """Many sparks at once, stretched along their motion."""
        if not len(p):
            return
        d = v * length
        side = unit(np.cross(d, p - self.cam)) * np.broadcast_to(width, len(p))[:, None]
        V = np.stack([p - d, p + side, p + d * .35, p - side], 1).reshape(-1, 3)
        c = np.repeat(np.concatenate([np.broadcast_to(color, (len(p), 3)), np.ones((len(p), 1)) * .6], 1), 4, 0)
        c[::4, :3] *= .15
        q = np.arange(len(p) * 4).reshape(-1, 4)
        self.glow.append((V.astype(np.float32), q.astype(np.int32), c))

    def star(self, c, R, color, seed, spikes=11):
        """The spiky comic-book flash of a clean hit."""
        g = np.random.default_rng(seed)
        a = np.linspace(0, 2 * np.pi, spikes * 2, endpoint=False) + g.uniform(-.09, .09, spikes * 2) + g.uniform(0, 6)
        r = np.where(np.arange(spikes * 2) % 2, .24, g.uniform(.55, 1.15, spikes * 2)) * R
        for k, (s, col) in enumerate(((1., color * 3.5), (.62, WHITE * 9.))):
            v = c - self.f * (.02 * k + .25) + s * r[:, None] * (np.cos(a)[:, None] * self.r + np.sin(a)[:, None] * self.u)
            v = np.concatenate([v, [c - self.f * (.02 * k + .25)]])
            n = len(a)
            i = np.arange(n)
            col4 = np.tile(np.r_[col, .9], (n + 1, 1))
            if k == 0:
                col4[:-1:2, :] *= .35
            self.glow.append((v.astype(np.float32), np.stack([i, (i + 1) % n, np.full(n, n), np.full(n, n)], 1).astype(np.int32), col4))

    def puff(self, c, R, shade, alpha):
        n, rs = 18, np.array([0, .35, .7, 1.])
        a = np.linspace(0, 2 * np.pi, n, endpoint=False)
        v = np.asarray(c) + R * rs[:, None, None] * (np.cos(a)[None, :, None] * self.r + .8 * np.sin(a)[None, :, None] * self.u)
        v[..., 2] = np.maximum(v[..., 2], .005)
        al = alpha * np.array([1, .75, .28, 0])
        col = np.concatenate([np.full((4, n, 3), shade), np.broadcast_to(al[:, None, None], (4, n, 1))], -1)
        i = np.arange(4 * n).reshape(4, n)
        j = np.roll(i, -1, 1)
        q = np.stack([i[:-1], i[1:], j[1:], j[:-1]], -1).reshape(-1, 4)
        self.dust.append((v.reshape(-1, 3).astype(np.float32), q.astype(np.int32), col.reshape(-1, 4)))

    def stone(self, c, size, seed, spin):
        g = np.random.default_rng(seed)
        p = (1 + 5 ** .5) / 2
        v = unit(np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)]))
        f = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6),
                      (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
        v = v * g.uniform(.65, 1.2, (12, 1)) * g.uniform(.6, 1.1, 3)
        v = v @ Raxis(g.normal(size=3), spin).T * size + c
        self.rock.append((v.astype(np.float32), f.astype(np.int32), np.tile(np.r_[np.full(3, g.uniform(.05, .13)), 1.], (12, 1))))


def jag(p0, p1, amount, g, levels=5, bulge=None):
    """A lightning path: keep splitting the line and nudging the middle."""
    P = [np.asarray(p0, float), np.asarray(p1, float)]
    if bulge is not None:
        P.insert(1, (P[0] + P[1]) / 2 + bulge)
        levels -= 1
    s = amount * np.linalg.norm(P[-1] - P[0])
    for _ in range(levels):
        Q = [P[0]]
        for a, b in zip(P[:-1], P[1:]):
            Q += [(a + b) / 2 + g.normal(0, s, 3), b]
        P, s = Q, s * .56
    return np.array(P)


def bolt(F, p0, p1, r, g, color=TEAL, amount=.10, bulge=None, branches=2, heat=16.):
    P = jag(p0, p1, amount, g, 5, bulge)
    P[:, 2] = np.maximum(P[:, 2], .01)
    n = len(P)
    taper = np.sin(np.pi * np.linspace(.06, .94, n)) ** .5
    F.tube(P, r * taper, (color * .55 + WHITE * .45) * heat, 5)
    F.ribbon(P, r * 9 * taper, color * .55, 0.)
    for _ in range(branches):
        i = g.integers(3, n - 4)
        d = unit(P[i + 2] - P[i - 2]) + g.normal(0, .8, 3)
        L = np.linalg.norm(P[-1] - P[0]) * g.uniform(.12, .32)
        B = jag(P[i], P[i] + unit(d) * L, .13, g, 3)
        F.tube(B, r * .55 * np.linspace(1, .1, len(B)), (color * .7 + WHITE * .3) * heat * .7, 4)


class Body:
    """Lets effects start from anywhere on a fighter, at any time."""
    def __init__(self, fighter, motion):
        self.F, self.S, self.M = fighter, fighter.S, motion
        self.names = [n for n in self.S.bones if n.split(".")[0] in RADIUS[fighter.kind] and "toe" not in n]
        L = np.array([np.linalg.norm(self.S.bones[n][1] - self.S.bones[n][0]) * RADIUS[fighter.kind][n.split(".")[0]] for n in self.names])
        self.w = L / L.sum()

    def pick(self, g, n=1):
        """Random skin points as (bone, position at rest)."""
        out = []
        for b in g.choice(len(self.names), n, p=self.w):
            a, c, _ = self.S.bones[self.names[b]]
            d = unit(g.normal(size=3))
            ax = unit(c - a)
            d = unit(d - (d @ ax) * ax)
            out.append((self.names[b], a + (c - a) * g.random() + d * RADIUS[self.F.kind][self.names[b].split(".")[0]] * 1.08))
        return out

    def where(self, q, i):
        D = self.M[int(np.clip(i, 0, N))][q[0]]
        return D[:3, :3] @ q[1] + D[:3, 3]

    def at(self, bone, i, end=0, mid=False):
        D = self.M[int(np.clip(i, 0, N))]
        return (self.S.at(D, bone, 0) + self.S.at(D, bone, 1)) / 2 if mid else self.S.at(D, bone, end)

    def exact(self, bone, t, end=1):
        """Position between frames, for smooth trails."""
        D = self.F.S.solve(self.F.pose_at(retime(t)), self.F.facing)
        return self.S.at(D, bone, end)


def contact(h, r):
    """Where and in which direction every hit lands."""
    out = []
    for t, who, _, d, p in HITS:
        att, vic = (r, h) if who == "hero" else (h, r)
        Da, Dv = att.F.S.solve(att.F.pose_at(t), att.F.facing), vic.F.S.solve(vic.F.pose_at(t), vic.F.facing)
        c = vic.S.at(Dv, "chest") if t == 17.0 else att.S.at(Da, STRIKE[t], 1) + [.06 * att.F.sign, 0, 0]
        out.append((t, c, p, WHITE * .5 + ORANGE * .5 if who == "hero" else TEAL * .5 + GOLD * .5, who, att.F.sign))
    return out


TRAILS = [("hero", "hand.L", 5.62, 5.86, TEAL), ("hero", "hand.R", 6.00, 6.22, TEAL), ("rival", "hand.R", 6.58, 6.95, ORANGE), ("rival", "hand.L", 6.58, 6.95, ORANGE),
          ("hero", "hand.L", 6.98, 7.18, TEAL), ("hero", "foot.R", 7.46, 7.84, TEAL), ("rival", "clav.R", 8.72, 9.1, ORANGE), ("rival", "hand.L", 11.2, 11.5, ORANGE),
          ("rival", "hand.R", 11.2, 11.5, ORANGE), ("hero", "hand.R", 12.80, 13.03, TEAL), ("hero", "hand.L", 13.10, 13.28, TEAL), ("hero", "hand.R", 13.33, 13.5, TEAL),
          ("hero", "hand.L", 13.55, 13.72, TEAL), ("hero", "foot.R", 13.76, 13.98, TEAL), ("hero", "hand.R", 14.38, 14.85, TEAL)]


def flames(F, B, i, power_at, colors, seed, rate=15, height=.50):
    """Aura: tongues of fire that cling to the body, stretch upward and thin out."""
    life, (hot, deep) = 11, colors
    for j in range(max(0, i - life), i + 1):
        p = power_at(j / FPS)
        g = np.random.default_rng(seed * 100003 + j)
        count = int(rate * max(p - .45, 0) + g.random())
        for q in B.pick(g, count):
            age = (i - j + g.random()) / life
            sway, h, w, ph = g.normal(0, .10, 2), height * g.uniform(.45, 1.35), g.uniform(.020, .050), g.uniform(0, 6.3)
            if age >= 1:
                continue
            o = B.where(q, j) * .35 + B.where(q, i) * .65 + F.f * [.24, .24, 0]    # stay with the moving body, but behind it
            s = np.linspace(0, 1, 9)
            z = h * (.55 * age ** 1.5 + s * (.30 + .95 * np.sin(np.pi * age ** .7)))
            path = np.stack([o[0] + sway[0] * (z + age * .4) + .030 * s * np.sin(z * 11 + ph - age * 9), o[1] + sway[1] * z + .05, o[2] + z - .08], 1)
            fade = np.sin(np.pi * np.clip(age * .92 + .08, 0, 1)) ** .7
            width = w * (1.15 - .4 * age) * np.minimum(s / .22 + .15, 1) * (1 - s) ** .75 + .0008
            heat = ((1 - s) ** 1.3 * (1 - .6 * age))[:, None]
            F.ribbon(path, width, (hot * heat * 1.5 + deep * (1 - heat)) * fade * (.6 + .4 * min(p, 1.6)), .55 * fade * (1 - s) ** .5)


def crackle(F, B, i, p, color, seed, big=1.):
    """Lightning that crawls over the body and arcs away from it."""
    g = np.random.default_rng(seed * 7919 + i // 2)
    for _ in range(int(p * 5.2 + g.random())):
        a, b = B.pick(g, 2)
        pa, pb = B.where(a, i), B.where(b, i)
        c = B.at("spine2", i)
        L = np.linalg.norm(pb - pa)
        if L < .15:
            continue
        out = unit((pa + pb) / 2 - c + g.normal(0, .12, 3))
        bolt(F, pa, pb, g.uniform(.0028, .0062) * big, g, color, .085, out * g.uniform(.08, .34) * min(p, 1.4), int(g.integers(0, 3)))


def sparks(F, t, t0, c, n, speed, color, seed, life=.55, direction=None, spread=1., gravity=5.5, width=.0034):
    dt = t - t0
    if not 0 <= dt < life:
        return
    g = np.random.default_rng(seed)
    d = unit(g.normal(size=(n, 3)))
    if direction is not None:
        d = unit(d * spread + np.asarray(direction))
    v = d * speed * g.uniform(.25, 1., (n, 1))
    drag = np.exp(-2.6 * dt)
    p = c + v * (1 - drag) / 2.6 + np.array([0, 0, -.5 * gravity]) * dt ** 2
    vel = v * drag + np.array([0, 0, -gravity]) * dt
    lf = g.uniform(.45, 1., n) * life
    on = (dt < lf) & (p[:, 2] > .01)
    heat = (1 - dt / lf)[:, None]
    F.streaks(p[on], vel[on], (width * (.5 + heat[:, 0]))[on], (np.asarray(color) * heat * 11 + WHITE * heat ** 3 * 9)[on])


def rubble(F, t, t0, c, n, speed, seed, size=.05, life=1.5):
    dt = t - t0
    if not 0 <= dt < life:
        return
    g = np.random.default_rng(seed)
    for k in range(n):
        a = g.uniform(0, 2 * np.pi)
        v = np.array([np.cos(a), np.sin(a) * .8, 0]) * g.uniform(.3, 1.) * speed + [0, 0, g.uniform(.6, 1.5) * speed]
        p = c + v * dt + np.array([0, 0, -4.9]) * dt ** 2
        s = size * g.uniform(.25, 1.) ** 1.5
        fade = np.clip((life - dt) / .3, 0, 1)
        if p[2] < s * .5:
            tl = v[2] / 4.9
            p = c + np.array([v[0], v[1], 0]) * (tl + .10 * (1 - np.exp(-6 * (dt - tl))))
            p[2] = s * .5
        F.stone(p, s * fade + 1e-4, seed * 1000 + k, dt * g.uniform(3, 14))


def dust(F, t, t0, c, n, spread, seed, life=1.0, size=.35, up=.5, drift=(0, 0, 0), alpha=.30):
    dt = t - t0
    if not 0 <= dt < life:
        return
    g = np.random.default_rng(seed)
    u = dt / life
    for k in range(n):
        a = g.uniform(0, 2 * np.pi)
        r = spread * g.uniform(.3, 1.) * (1 - np.exp(-3.5 * u)) + .08
        p = c + np.array([np.cos(a) * r, np.sin(a) * r * .8, .06 + up * g.uniform(.1, 1) * u]) + np.asarray(drift) * dt
        F.puff(p, size * g.uniform(.6, 1.2) * (.45 + 1.1 * u), g.uniform(.20, .34), alpha * (1 - u) ** 1.4 * g.uniform(.5, 1.))


def cracks(F, t, t0, c, seed):
    """Glowing fissures in the roof after the smash."""
    dt = t - t0
    if not 0 <= dt < 1.6:
        return
    g = np.random.default_rng(seed)
    grow, heat = min(dt / .10, 1), np.exp(-1.9 * dt)
    for k in range(11):
        a = 2 * np.pi * k / 11 + g.uniform(-.2, .2)
        L = g.uniform(.7, 1.6)
        P = jag(c, c + np.array([np.cos(a), np.sin(a), 0]) * L, .055, g, 4)
        P = P[:max(2, int(len(P) * grow))]
        P[:, 2] = .008
        s = np.linspace(0, 1, len(P))
        n = unit(np.cross(np.gradient(P, axis=0), [0, 0, 1])) * (.030 * (1 - s) ** .8 + .002)[:, None]
        v = np.concatenate([P - n, P + n])
        i = np.arange(len(P))
        q = np.stack([i[:-1], i[1:], i[1:] + len(P), i[:-1] + len(P)], 1)
        col = np.concatenate([ORANGE[None] * (5.5 * heat * (1 - .6 * s))[:, None], np.ones((len(P), 1))], 1)
        F.glow.append((v.astype(np.float32), q.astype(np.int32), np.tile(col, (2, 1))))


def make_frame(i, h, r, hits, cam):
    t = i / FPS
    F = Fx(cam[0], cam[1])
    ph, pr = hero_power(t), rival_power(t)
    intro_h, intro_r = t < 2.30 - 1e-6, 2.30 - 1e-6 <= t < 3.90 - 1e-6
    if not intro_r:
        flames(F, h, i, hero_power, TEAL_FIRE, 1)
        crackle(F, h, i, ph, TEAL, 2)
    if not intro_h:
        flames(F, r, i, rival_power, ORANGE_FIRE, 3, 17, .55)
        if pr > .6:
            crackle(F, r, i, (pr - .6) * .5, ORANGE, 4)
        g = np.random.default_rng(50 + i)                                     # embers always drift off the rival
        for j in range(max(0, i - 20), i + 1):
            g = np.random.default_rng(9000 + j)
            if g.random() < .30 + pr * .8:
                q = r.pick(g, 1)[0]
                age = (i - j) / 20
                p = r.where(q, j) + np.array([g.normal(0, .10) * age, -.05, .75 * age + .02 * np.sin(age * 9)])
                F.streaks(p[None], np.array([[g.normal(0, .1), 0, .30]]), .0045 * (1 - age), ORANGE * 9 * (1 - age), .03)

    # power-ups
    hc, rc = h.at("spine2", i), r.at("spine2", i)
    for t0, B, col, sd in ((BURST, h, TEAL, 11), (18.79, h, TEAL, 12), (SLAM, r, ORANGE, 13)):
        dt = t - t0
        if 0 <= dt < .55:
            root = B.at("hips", int(t0 * FPS) + 1) * [1, 1, 0]
            F.ring(root + [0, 0, .03], .25 + 4.2 * (1 - np.exp(-4 * dt)), .30 * (1 - dt / .6), col * 2.6 * (1 - dt / .55), wobble=.05, seed=sd)
            if dt < .13:
                F.disc(B.at("chest", i) + [0, .25, 0], 1.25, col * 2.2 * (1 - dt / .13))
        sparks(F, t, t0, B.at("chest", int(t0 * FPS) + 1), 70, 5.5, col, sd, .7)
        dust(F, t, t0, B.at("hips", int(t0 * FPS) + 1) * [1, 1, 0], 16, 1.5, sd, .9, .34, .35, alpha=.22)
    # stones lifted by the hero's power, as in the reference picture
    for a, b in ((.95, 2.35), (15.2, 17.0), (18.75, 20.2)):
        if a <= t < b:
            w = np.clip((t - a) / .5, 0, 1) * np.clip((b - t) / .3 + .3, 0, 1)
            g = np.random.default_rng(77)
            for k in range(26):
                an, R_ = g.uniform(0, 2 * np.pi), g.uniform(.55, 1.35)
                z = (.08 + g.uniform(.05, .95) * ease_out(w) + .05 * np.sin(t * 2.4 + k)) if w > 0 else .03
                F.stone(np.array([hc[0] + R_ * np.cos(an), R_ * np.sin(an) * .9, z]), .012 + .055 * g.random() ** 3, 400 + k, t * g.uniform(.5, 2.) + k)

    # hits
    for k, (t0, c, p, col, who, sg) in enumerate(hits):
        dt = t - t0
        if t0 == 17.0:
            continue
        if 0 <= dt < .125:
            F.star(c, (.15 + .20 * p) * (1.12 - dt * 3.0), col, 900 + k * 10 + int(dt * FPS))
            F.disc(c - F.f * .18, .8 + .7 * p, col * .9 * (1 - dt / .13))
        if 0 <= dt < .30:
            F.ring(c, .10 + (1.5 + p) * dt * 1.6, .035 * (1 - dt / .3), (ORANGE if who == 'hero' else TEAL) * 2.0 * (1 - dt / .30), normal=(1, .25, .1))
        sparks(F, t, t0, c, int(34 + 46 * p), 3.6 + 2.6 * p, col, 60 + k, .5, (sg * .8, 0, .25), .9)
        if who == "hero":
            sparks(F, t, t0, c, 50, 6., ORANGE, 160 + k, .7, (-1, 0, .4), .8)
    # trails behind fists and feet
    for who, bone, a, b, col in TRAILS:
        if a <= t < b + .10:
            B = h if who == "hero" else r
            ts = np.linspace(max(a, t - .16), min(t, b), 14)
            if ts[-1] - ts[0] > .02:
                P = np.array([B.exact(bone, x) for x in ts])
                if np.linalg.norm(P[-1] - P[0]) > .08:
                    s = np.linspace(0, 1, len(P))
                    w = (.085 if who == "hero" else .13) * (.75 if "clav" not in bone else 2.2)
                    fade = np.clip((b + .10 - t) / .10, 0, 1)
                    F.ribbon(P, w * (.25 + .75 * s), (col[None] * s[:, None] ** 1.5 * 1.7 + WHITE * .35 * s[:, None] ** 6) * fade, .35 * s ** 2 * fade)
    # hero slides across the roof
    for k, t0 in enumerate(np.arange(9.60, 10.02, .055)):
        for b in ("foot.L", "foot.R"):
            dust(F, t, t0, h.at(b, int(t0 * FPS), 1) * [1, 1, 0], 3, .20, 300 + k, .75, .26, .32, (-.7, 0, 0), .30)
        sparks(F, t, t0, h.at("hand.R", int(t0 * FPS), 1), 7, 2.6, GOLD, 340 + k, .35, (1, 0, .6), .6, width=.004)
    # take-offs and landings
    for t0, B, s in ((10.66, r, 1.), (11.22, h, .7), (11.80, h, .8), (14.53, h, .7), (14.55, r, .6), (12.66, h, .9), (17.80, r, 1.3), (18.12, r, .7)):
        dust(F, t, t0, B.at("hips", int(round(t0 * FPS))) * [1, 1, 0], int(13 * s), .9 * s, 500 + int(t0 * 10), .85, .30 * s, .30, alpha=.28)
    # the ground smash
    hit_at = (r.exact("hand.L", SMASH) + r.exact("hand.R", SMASH)) / 2 * [1, 1, 0]
    dt = t - SMASH
    if 0 <= dt < 1.6:
        cracks(F, t, SMASH, hit_at, 21)
        rubble(F, t, SMASH, hit_at, 46, 3.4, 22, .11)
        sparks(F, t, SMASH, hit_at + [0, 0, .1], 150, 8.0, ORANGE, 23, .9, (0, 0, .8), 1., width=.0045)
        dust(F, t, SMASH, hit_at, 20, 2.3, 24, 1.25, .60, .8, alpha=.34)
        for k, sp in enumerate((6.5, 4.0)):
            if dt < .5:
                F.ring(hit_at + [0, 0, .03 + .02 * k], .2 + sp * (1 - np.exp(-3.2 * dt)) * .75, .55 * (1 - dt / .55), ORANGE * 3.4 * (1 - dt / .5), wobble=.07, seed=k)
        if dt < .17:
            F.disc(hit_at + [0, -.1, .25], 2.0, (ORANGE * 2.6 + WHITE * .5) * (1 - dt / .17))
            F.star(hit_at + [0, -.2, .20], .72 * (1.1 - dt * 3), ORANGE, 950 + i)
        g = np.random.default_rng(29)                                          # a crown of fire
        if dt < .55:
            for k in range(34):
                a, R_ = g.uniform(0, 2 * np.pi), g.uniform(.35, 1.15) * (.5 + 1.3 * dt / .55)
                H_ = g.uniform(.5, 1.5) * np.sin(np.pi * min(dt / .5 * g.uniform(.8, 1.1), 1)) + .02
                s = np.linspace(0, 1, 8)
                P = hit_at + np.stack([np.cos(a) * (R_ + .25 * s * H_), np.sin(a) * (R_ + .25 * s * H_) * .8, s * H_ + .02], 1)
                P[:, 0] += .05 * np.sin(s * 8 + k + t * 20)
                F.ribbon(P, .11 * np.sin(np.pi * np.clip(s * .9 + .06, 0, 1)) ** .7, (ORANGE_FIRE[0] * 1.5 * (1 - s[:, None]) + ORANGE_FIRE[1] * s[:, None]) * (1 - dt / .55), .6 * (1 - s) * (1 - dt / .55))
    # speed lines while the hero dashes back in
    if 12.62 <= t < 12.95:
        g = np.random.default_rng(i)
        for k in range(12):
            q = h.pick(g, 1)[0]
            p = h.where(q, i)
            L = g.uniform(.5, 1.5)
            F.ribbon(np.linspace(p - [L, 0, 0], p, 6), .012, TEAL[None] * np.linspace(0, 1.6, 6)[:, None], 0.)
    # gathering the storm
    palm = (h.at("hand.L", i, mid=True) * .5 + h.at("hand.R", i, mid=True) * .5) if t < 16.5 else h.at("hand.L", i, 1) + [.12, 0, .0]
    if 15.35 <= t < 16.62:
        u = np.clip((t - 15.35) / 1.15, 0, 1)
        R_ = .025 + .050 * u + .005 * np.sin(t * 50)
        c = palm + np.array([.04, -.02, .02])
        ang = np.linspace(0, np.pi, 9)
        F.tube(np.stack([0 * ang, 0 * ang, -np.cos(ang) * R_], 1) + c, np.maximum(np.sin(ang), .02) * R_, WHITE * 3.0 + TEAL * 4.5, 20)
        F.disc(c, R_ * 9, TEAL * 3.0 * (.6 + u))
        for k in range(3):
            F.ring(c, R_ * (1.35 + .25 * k), .008, TEAL * 5, normal=(np.sin(t * 9 + k * 2), np.cos(t * 7 + k), np.sin(t * 5 + k * 3)))
        g = np.random.default_rng(3000 + i // 2)
        for _ in range(int(3 + 6 * u)):
            d = unit(g.normal(size=3))
            bolt(F, c + d * R_ * .9, c + d * g.uniform(.22, .30 + .45 * u), .0035, g, TEAL, .14, None, 1)
        for k in range(26):                                                     # light is drawn inward
            g2 = np.random.default_rng(3500 + k)
            ph_ = (t * g2.uniform(1.3, 2.2) + g2.random()) % 1
            d = unit(g2.normal(size=3))
            R2 = (1 - ph_) * 1.1 + .1
            F.streaks((c + d * R2)[None], (-d * 2.4)[None], .0055 * ph_, TEAL * 9 * ph_, .05)
    # the beam
    if FIRE <= t < 17.62:
        dt = t - FIRE
        target = r.at("chest", i)
        d = unit(target - palm) if t < 17.02 else unit(r.at("chest", int(17.0 * FPS)) - palm)
        reach = min(dt / .13, 1) * (np.linalg.norm(target - palm) if t < 17.0 else 9.) if t >= 17.0 or dt < .13 else np.linalg.norm(target - palm)
        if t < 17.0:
            reach = min(dt / .30, 1) * np.linalg.norm(target - palm)
        end = np.clip((17.62 - t) / .22, 0, 1)
        flick = 1 + .10 * np.sin(t * 90) + .06 * np.sin(t * 143)
        s = np.linspace(0, 1, 26)
        P = palm + d * reach * s[:, None]
        R_ = .105 * end * flick * (.55 + .45 * np.clip(s * 6, 0, 1)) * (1 + .10 * np.sin(s * 40 - t * 70))
        F.tube(P, R_ * .62, WHITE * 9 + TEAL * 9, 14)
        F.ribbon(P, R_ * 3.0, TEAL * 3.2, 0.)
        F.ribbon(P, R_ * 6.0, TEAL * .75, 0.)
        g = np.random.default_rng(4000 + i // 2)
        for k in range(8):
            a, b = sorted(g.uniform(0, 1, 2))
            o1, o2 = g.normal(0, .16, 3), g.normal(0, .16, 3)
            if reach * (b - a) > .2:
                bolt(F, palm + d * reach * a + o1, palm + d * reach * b + o2, .0065, g, TEAL, .07, None, 2)
        F.disc(palm, 1.0 * end * flick, TEAL * 2.6 + WHITE * .5)
        F.star(palm + d * .05, .42 * end, TEAL, 1200 + i, 9)
        for k in range(3):                                                      # rings racing along the beam
            q = (t * 3.2 + k / 3) % 1
            F.ring(palm + d * reach * q, .16 + .16 * q, .05, TEAL * 2.2 * end, normal=d)
        if t < 17.0 and dt < .30:
            F.disc(palm + d * reach, .45, TEAL * 3 + WHITE * 2)
    dt = t - 17.0
    if 0 <= dt < 1.0:
        c = r.at("chest", int(17.0 * FPS))
        sparks(F, t, 17.0, c, 190, 9.5, TEAL, 31, .95, (.6, 0, .2), 1., width=.005)
        sparks(F, t, 17.0, c, 70, 7.5, ORANGE, 32, .95, (.8, 0, .2), .9, width=.0045)
        if dt < .22:
            F.star(c, 1.25 * (1.1 - dt * 2.2), TEAL, 1300 + i, 15)
            F.disc(c, 3.2, (TEAL * 3.0 + WHITE * .8) * (1 - dt / .22))
        for k, n_ in enumerate(((1, .1, .3), (.4, .5, 1), (1, -.6, -.2))):
            if dt < .55:
                F.ring(c, .2 + (3.6 - .7 * k) * (1 - np.exp(-4 * dt)), .28 * (1 - dt / .56), TEAL * 3.0 * (1 - dt / .55), normal=n_)
    if 17.0 <= t < 18.1:
        crackle(F, r, i, 1.5 * np.clip((18.1 - t) / .9, 0, 1), TEAL, 6, 1.2)
    if 14.5 <= t < 15.2:
        crackle(F, r, i, .8, TEAL, 7)
    return F


def ease_out(u):
    return 1 - (1 - np.clip(u, 0, 1)) ** 2.5


def pack(parts):
    if not parts:
        return None
    return join([(v, f, c) for v, f, c in parts])
