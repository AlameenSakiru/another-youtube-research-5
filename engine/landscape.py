"""Procedural scrolling landscapes. Layers are painted once as wide wrapping tiles, then slid at
different speeds, so a full 1080p scene costs only a few image copies per frame."""
import math

import numpy as np
import skia

from creature import crom, curve, paint, rgb, solid_tube

# sky top, sky bottom, far, mid, near ground, ground edge, plant, light on animals, extras
BIOMES = {
    "savanna": dict(sky=((.56, .42, .88), (.09, .30, 1.)), far=(.60, .22, .76), mid=(.17, .30, .66), ground=(.115, .46, .74), plant=(.24, .50, .46), light=(1.05, 1., .92), sun=(.80, .30, .07), trees="acacia", n=9, grass=1.),
    "forest": dict(sky=((.52, .30, .90), (.22, .13, .99)), far=(.45, .26, .74), mid=(.38, .38, .56), ground=(.27, .50, .50), plant=(.34, .58, .40), light=(.98, 1.02, .95), sun=(.25, .22, .06), trees="round", n=16, grass=1.),
    "ice": dict(sky=((.60, .38, .92), (.55, .08, 1.)), far=(.58, .20, .90), mid=(.57, .13, .95), ground=(.57, .06, .99), plant=(.55, .25, .70), light=(.95, .99, 1.07), sun=(.70, .24, .05), trees="conifer", n=5, grass=0., snow=1.),
    "desert": dict(sky=((.55, .36, .93), (.08, .26, 1.)), far=(.045, .34, .82), mid=(.065, .44, .84), ground=(.085, .44, .93), plant=(.29, .40, .48), light=(1.07, 1., .90), sun=(.60, .20, .06), trees="spire", n=5, grass=.12),
    "dark": dict(sky=((.70, .66, .09), (.66, .55, .22)), far=(.68, .52, .20), mid=(.67, .55, .16), ground=(.68, .48, .13), plant=(.49, .70, .30), light=(.62, .72, 1.05), sun=None, trees="mushroom", n=12, grass=.5, stars=1., glow=1.),
    "volcanic": dict(sky=((.98, .45, .22), (.05, .78, .74)), far=(.97, .42, .28), mid=(.98, .40, .20), ground=(.03, .30, .17), plant=(.03, .40, .16), light=(1.08, .84, .72), sun=(.35, .28, .05), trees="dead", n=7, grass=.1, ash=1.),
    "sea": dict(sky=((.53, .55, .80), (.60, .86, .30)), far=(.57, .72, .46), mid=(.58, .76, .36), ground=(.12, .30, .52), plant=(.42, .62, .40), light=(.78, .96, 1.08), sun=(.45, .0, .10), trees="kelp", n=14, grass=.3, water=1.),
    "alien": dict(sky=((.80, .36, .62), (.03, .34, 1.)), far=(.83, .32, .66), mid=(.86, .42, .50), ground=(.90, .42, .46), plant=(.93, .62, .60), light=(1.04, .94, 1.02), sun=(.72, .34, .09), trees="bulb", n=11, grass=.7),
}


def lin(y0, y1, cols, pos=None):
    return skia.GradientShader.MakeLinear([skia.Point(0, y0), skia.Point(0, y1)], cols, pos)


def tone(c, v=1., s=1., a=1.):
    return rgb(c[0], c[1] * s, c[2] * v, a)


def ridge(n, seed, rough=.5, octaves=6):
    """periodic 1-D noise in 0..1"""
    rng = np.random.default_rng(seed); x = np.linspace(0, 2 * np.pi, n, endpoint=False); y = np.zeros(n)
    for o in range(octaves):
        f = 2 ** o
        for k in (f, f + 1): y += rough ** o * np.sin(k * x + rng.uniform(0, 6.28)) * rng.uniform(.5, 1)
    return (y - y.min()) / (y.max() - y.min())


class Landscape:
    def __init__(self, W, H, biome="savanna", seed=0, ground=.80):
        self.W, self.H, self.b, self.seed, self.gy = W, H, BIOMES[biome], seed, ground * H; self.name = biome; self.light = self.b["light"]; self.T = int(W * 2.0); b = self.b
        self.sky = self._sky(); self.layers = [(self._hills(.50, .27, b["far"], 1, .62, None), .06), (self._hills(.62, .15, b["mid"], 2, .50, .45), .18), (self._ground(), 1.), ]; self.front = (self._front(), 1.65)

    def _surf(self, w):
        return skia.Surface(w, self.H)

    def _sky(self):
        s = self._surf(self.W); c = s.getCanvas(); b = self.b; W, H = self.W, self.H; c.drawPaint(paint(shader=lin(0, self.gy, [tone(b["sky"][0]), tone(b["sky"][1])], [0, 1])))
        rng = np.random.default_rng(self.seed + 5)
        if b.get("stars"):
            for _ in range(420): c.drawCircle(rng.uniform(0, W), rng.uniform(0, H * .62), rng.uniform(.5, 1.9), paint(skia.Color4f(1, 1, 1, rng.uniform(.15, .95))))
        if b["sun"] and not b.get("water"):
            x, y, r = b["sun"]; x *= W; y *= H; r *= H; c.drawCircle(x, y, r * 6, paint(shader=skia.GradientShader.MakeRadial(skia.Point(x, y), r * 6, [skia.Color4f(1, .95, .80, .62), skia.Color4f(1, .93, .78, .16), skia.Color4f(1, .9, .7, 0)], [0, .35, 1]))); c.drawCircle(x, y, r, paint(skia.Color4f(1, .985, .92, 1)))
        if b.get("water"):
            for i in range(9): x = W * (.05 + .115 * i + .03 * math.sin(i * 5)); w = W * (.02 + .025 * ((i * 7) % 5) / 5); p = skia.Path(); p.moveTo(x, -10); p.lineTo(x + w, -10); p.lineTo(x + w * 3.2 - W * .10, H * .85); p.lineTo(x - w * 1.4 - W * .10, H * .85); p.close(); c.drawPath(p, paint(shader=lin(0, H * .85, [skia.Color4f(.75, .95, 1, .17), skia.Color4f(.6, .9, 1, 0)]), blur=14))
        return s.makeImageSnapshot()

    def clouds(self, c, t):
        b = self.b
        if b.get("water") or b.get("stars"): return
        rng = np.random.default_rng(self.seed + 9)
        for i in range(6):
            w = self.W * rng.uniform(.10, .24); x = (rng.uniform(0, 1.3) * self.W + t * rng.uniform(5, 12)) % (self.W * 1.35) - self.W * .17; y = self.H * rng.uniform(.06, .34); a = rng.uniform(.30, .62) * (.55 if b.get("ash") else 1); g = .25 if b.get("ash") else 1.
            for _ in range(7): dx = rng.uniform(-.45, .45) * w; r = w * rng.uniform(.10, .20) * (1 - abs(dx) / w * .9); c.drawOval(skia.Rect.MakeXYWH(x + dx - r * 1.5, y - r * .62 + abs(dx) * .06, r * 3, r * 1.05), paint(skia.Color4f(g, g * .98, g, a), blur=r * .28))

    def _hills(self, base, amp, col, k, rough, trees):
        s = self._surf(self.T); c = s.getCanvas(); n = 700; y = self.H * (base - amp * ridge(n, self.seed * 31 + k, rough) + .04); x = np.linspace(0, self.T, n, endpoint=False); b = self.b; p = skia.Path(); p.moveTo(0, self.H)
        for a, q in zip(x, y): p.lineTo(float(a), float(q))
        p.lineTo(self.T, float(y[0])); p.lineTo(self.T, self.H); p.close(); fog = tone(b["sky"][1], .98); mix = lambda f: skia.Color4f(*[u * (1 - f) + v * f for u, v in zip((tone(col).fR, tone(col).fG, tone(col).fB), (fog.fR, fog.fG, fog.fB))], 1)
        if trees:
            rng = np.random.default_rng(self.seed * 7 + k)
            for _ in range(int(b["n"] * 4)): i = int(rng.integers(0, n)); h = self.H * rng.uniform(.030, .062); [self._plant(c, b["trees"], float(x[i]) + o, float(y[i]) + 6, h, rng.integers(1e9), mix(.34 + .10 * rng.random())) for o in ((0,) if self.T * .1 < x[i] < self.T * .9 else (0, -self.T, self.T))]
        c.drawPath(p, paint(shader=lin(float(y.min()), self.gy, [mix(.12 if k == 2 else .34), mix(.50 if k == 2 else .80)])))
        if b.get("snow") or (self.name in ("savanna", "forest", "alien") and k == 1):  # light catching the ridge line
            c.drawPath(curve(np.stack([x, y + 2], 1)[::3], False), paint(skia.Color4f(1, 1, 1, .35 if b.get("snow") else .16), blur=3, stroke=7))
        return s.makeImageSnapshot()

    def _ground(self):
        s = self._surf(self.T); c = s.getCanvas(); b = self.b; rng = np.random.default_rng(self.seed * 13 + 3); n = 260; yy = self.gy - self.H * .028 - self.H * .020 * ridge(n, self.seed + 77, .45, 4); x = np.linspace(0, self.T, n, endpoint=False); col = b["ground"]
        for _ in range(b["n"]):
            px = rng.uniform(0, self.T); h = self.H * rng.uniform(.17, .36); y0 = float(np.interp(px, x, yy)) + 8
            for o in ((0,) if self.T * .15 < px < self.T * .85 else (0, -self.T, self.T)): self._plant(c, b["trees"], px + o, y0, h, int(px * 1e3), None)
        p = skia.Path(); p.moveTo(0, self.H)
        for a, q in zip(x, yy): p.lineTo(float(a), float(q))
        p.lineTo(self.T, float(yy[0])); p.lineTo(self.T, self.H); p.close(); c.drawPath(p, paint(shader=lin(float(yy.min()), self.H, [tone(col, 1.06), tone(col, .92), tone(col, .58, 1.1)], [0, .35, 1])))
        c.save(); c.clipPath(p, True)
        for _ in range(150): px, py = rng.uniform(0, self.T), self.gy + rng.uniform(-.02, .19) * self.H; w = rng.uniform(30, 200) * (py / self.H) ** 3; c.drawOval(skia.Rect.MakeXYWH(px, py, w * 2, w * .13), paint(tone(col, rng.choice([.80, 1.13]), 1, .40), blur=3))
        for _ in range(34):
            px, py = rng.uniform(40, self.T - 40), self.gy + rng.uniform(.03, .17) * self.H; r = rng.uniform(5, 24) * (py / self.H) ** 2; st = (b["mid"][0], b["mid"][1] * .5, min(1, col[2] * .80)); c.drawOval(skia.Rect.MakeXYWH(px - r * 1.2, py + r * .25, r * 2.8, r * .5), paint(skia.Color4f(0, 0, 0, .22), blur=3)); c.drawPath(curve([(px - r, py + r * .5), (px - r * .9, py - r * .3), (px - r * .2, py - r * .75), (px + r * .7, py - r * .4), (px + r * 1.1, py + r * .5)]), paint(shader=lin(py - r, py + r * .6, [tone(st, 1.25), tone(st, .60)])))
        c.restore()
        if b["grass"]:
            for _ in range(int(1500 * b["grass"])):
                px = rng.uniform(0, self.T); d = rng.random() ** 1.4; py = float(np.interp(px, x, yy)) + 4 + d * self.H * .20; h = (9 + 26 * d) * rng.uniform(.6, 1.2); g = b["plant"]; v = rng.uniform(.8, 1.5) * (1 + .1 * d); q = skia.Path(); q.moveTo(px, py); q.quadTo(px + rng.uniform(-3, 3), py - h * .6, px + rng.uniform(-.5, .5) * h, py - h); c.drawPath(q, paint(rgb(.48, .5, .8, .5) if b.get("glow") and rng.random() < .22 else tone((g[0] * .55 + col[0] * .45 if abs(g[0] - col[0]) < .5 else g[0], g[1], min(1, (g[2] + col[2]) / 2)), v, 1, .85), stroke=1.4 + 2.0 * d))
        return s.makeImageSnapshot()

    def _front(self):
        s = self._surf(self.T); c = s.getCanvas(); rng = np.random.default_rng(self.seed * 17 + 4); b = self.b
        if b["grass"] > .2:
            for _ in range(9):
                px = rng.uniform(80, self.T - 80)
                for _ in range(16): h = self.H * rng.uniform(.05, .17); l = rng.uniform(-.55, .55); q = skia.Path(); q.moveTo(px + rng.uniform(-30, 30), self.H + 20); q.quadTo(px + l * h * .3, self.H - h * .5, px + l * h * 1.3, self.H - h); c.drawPath(q, paint(tone(b["plant"], .42, 1.05, .88), stroke=rng.uniform(5, 11), blur=2.4))
        return s.makeImageSnapshot()

    def _plant(self, c, kind, x, y, h, seed, flat):
        """flat = single distance-hazed colour for far trees; None = fully shaded"""
        rng = np.random.default_rng(int(seed)); g = self.b["plant"]; bark = (.07, .42, .34) if not self.b.get("glow") else (.70, .45, .20); f = lambda v=1., s=1., q=g: flat if flat is not None else tone(q, v * rng.uniform(.93, 1.07), s); lean = rng.uniform(-.06, .06) * h
        trunk = lambda w0, w1, top: c.drawPath(solid_tube(crom([(x, y + 6), (x + lean * .3, y - top * .5), (x + lean, y - top)], 12), np.linspace(w0, w1, 12)), paint(f(1, 1, bark)))
        blob = lambda cx, cy, rx, ry, v: c.drawPath(curve([(cx + rx * math.cos(a) * rng.uniform(.86, 1.12), cy + ry * math.sin(a) * rng.uniform(.86, 1.12)) for a in np.arange(0, 6.28, .52)]), paint(f(v)))
        if kind == "acacia":
            trunk(h * .032, h * .016, h * .74)
            for q in (-1, 1): c.drawPath(solid_tube(crom([(x + lean * .5, y - h * .42), (x + lean + q * h * .13, y - h * .64), (x + lean + q * h * .27, y - h * .78)], 10), np.linspace(h * .016, h * .007, 10)), paint(f(1, 1, bark)))
            for i, v in ((0, .74), (1, .95), (2, 1.18)):
                for z in (-1, 0, 1): blob(x + lean + z * h * .24 * (1 - .12 * i), y - h * (.80 + .045 * i) - (z == 0) * h * .035, h * (.25 - .035 * i), h * (.062 - .010 * i), v)
        elif kind == "conifer":
            trunk(h * .022, h * .008, h * .9)
            for i in range(6): w = h * .23 * (1 - i / 6.6); yy = y - h * (.16 + .14 * i); c.drawPath(curve([(x + lean * i / 6 - w, yy + h * .03), (x + lean * i / 6 - w * .3, yy - h * .10), (x + lean * i / 6, yy - h * .19), (x + lean * i / 6 + w * .3, yy - h * .10), (x + lean * i / 6 + w, yy + h * .03), (x, yy + h * .005)]), paint(f(.62 + .09 * i))); flat is None and self.b.get("snow") and c.drawPath(curve([(x + lean * i / 6 - w * .55, yy - h * .025), (x + lean * i / 6, yy - h * .175), (x + lean * i / 6 + w * .55, yy - h * .025), (x + lean * i / 6, yy - h * .07)]), paint(skia.Color4f(1, 1, 1, .88)))
        elif kind == "round":
            trunk(h * .036, h * .018, h * .6)
            for i, (dx, dy, r, v) in enumerate(((-.16, .56, .17, .70), (.17, .58, .17, .74), (0, .70, .22, .84), (-.11, .76, .14, 1.02), (.08, .82, .13, 1.18))): blob(x + lean + dx * h, y - dy * h, r * h, r * h * .88, v)
        elif kind == "spire":
            for q, z, w in ((0, 1, .07), (-1, .52, .046), (1, .66, .046)):
                bx = x + q * h * .16; top = y - h * z; P = crom([(x, y - h * .20), (bx, y - h * .26), (bx, top)] if q else [(x, y + 5), (x + lean * .2, y - h * .5), (x, top)], 16); c.drawPath(solid_tube(P, np.full(16, h * w)), paint(f(.95))); flat is None and c.drawPath(curve(P[2:] + np.array([-h * w * .35, 0]), False), paint(tone(g, 1.4, .8, .5), stroke=h * w * .35, blur=2))
        elif kind == "mushroom":
            trunk(h * .04, h * .026, h * .72); r = h * rng.uniform(.20, .32); cx, cy = x + lean, y - h * .72
            if flat is None: c.drawCircle(cx, cy, r * 1.5, paint(rgb(.48, .70, .9, .16), blur=r * .4))
            c.drawPath(curve([(cx - r, cy + r * .16), (cx - r * .82, cy - r * .34), (cx, cy - r * .74), (cx + r * .82, cy - r * .34), (cx + r, cy + r * .16), (cx, cy + r * .02)]), paint(shader=lin(cy - r * .7, cy + r * .2, [tone(g, 1.0), rgb(.48, .75, .85)])) if flat is None else paint(flat))
            if flat is None: [c.drawCircle(cx + rng.uniform(-.6, .6) * r, cy - rng.uniform(.05, .42) * r, r * rng.uniform(.03, .08), paint(rgb(.47, .25, 1, .85))) for _ in range(7)]
        elif kind == "dead":
            trunk(h * .034, h * .010, h * .92)
            for i in range(5): q = 1 if i % 2 else -1; a = y - h * (.38 + .11 * i); c.drawPath(solid_tube(crom([(x + lean * .5, a), (x + q * h * .14, a - h * .10), (x + q * h * .22, a - h * .24)], 9), np.linspace(h * .013, h * .003, 9)), paint(f(1, 1, bark)))
        elif kind == "kelp":
            for i in range(4): ox = (i - 1.5) * h * .085; P = crom([(x + ox + math.sin(z * 1.5 + i + lean) * h * .045, y - z * h * .25 * rng.uniform(.9, 1.05)) for z in range(6)], 26); c.drawPath(solid_tube(P, np.linspace(h * .014, h * .004, 26)), paint(f(.8 + .12 * i))); [c.drawOval(skia.Rect.MakeXYWH(float(P[z, 0]) + (0 if z % 4 else -h * .075), float(P[z, 1]) - h * .012, h * .075, h * .026), paint(f(.95 + .1 * i))) for z in range(3, 26, 2)]
        else:  # bulb: invented alien plant
            trunk(h * .026, h * .014, h * .74); cx, cy = x + lean, y - h * .78; r = h * .13
            for a in np.linspace(-1.25, 1.25, 7): tip = (cx + math.sin(a) * h * .26, cy - math.cos(a) * h * .20); c.drawPath(solid_tube(crom([(cx, cy), ((cx + tip[0]) / 2, (cy + tip[1]) / 2 - h * .04), tip], 8), np.linspace(h * .011, h * .005, 8)), paint(f(.8))); c.drawCircle(*tip, h * .030, paint(f(1.45, .7)))
            c.drawOval(skia.Rect.MakeXYWH(cx - r * .7, cy - r * .6, r * 1.4, r * 1.5), paint(f(1.12)))

    def draw_back(self, c, t, scroll):
        c.drawImage(self.sky, 0, 0); self.clouds(c, t)
        for im, k in self.layers: self._slide(c, im, scroll * k)

    def _slide(self, c, im, sx):
        o = -(sx % self.T); o0 = o
        while o < self.W: c.drawImage(im, float(o), 0); o += self.T

    def draw_front(self, c, t, scroll):
        b = self.b; self._slide(c, self.front[0], scroll * self.front[1]); rng = np.random.default_rng(self.seed + 21); W, H = self.W, self.H
        if b.get("snow") or b.get("ash") or b.get("glow") or b.get("water"):
            m = 170 if b.get("snow") else 90; q = rng.random((m, 4)); vy, vx = ((95, -45) if b.get("snow") else (34, -22) if b.get("ash") else (-16, 9) if b.get("glow") else (-30, 5))
            X = (q[:, 0] * W + t * vx * (1 + q[:, 2]) - scroll * (.5 + q[:, 2]) + 14 * np.sin(t * .9 + q[:, 3] * 9)) % W; Y = (q[:, 1] * H + t * vy * (.6 + q[:, 2])) % H; col = skia.Color4f(1, 1, 1, .85) if b.get("snow") else skia.Color4f(1, .55, .25, .75) if b.get("ash") else rgb(.46, .45, 1, .75) if b.get("glow") else skia.Color4f(.85, .97, 1, .32)
            for i in range(m): r = 1 + 3.2 * q[i, 2] ** 2; c.drawCircle(float(X[i]), float(Y[i]), float(r), paint(col, blur=.8 if r > 2 else 0))
        c.drawPaint(paint(shader=skia.GradientShader.MakeRadial(skia.Point(W / 2, H * .48), W * .66, [skia.Color4f(0, 0, 0, 0), skia.Color4f(0, 0, 0, 0), skia.Color4f(.02, .01, .05, .34)], [0, .62, 1])))
