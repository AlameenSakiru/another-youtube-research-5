"""More shots: camera moves, weather, 100-world grids, line-ups, labelled bodies, population races, end card."""
import functools
import math

import numpy as np
import skia

import creature as C
import evolve as V
import landscape as L
import scenes as N
from creature import paint, rgb
from scenes import FRAME, INK, RED, SKY, SUN, WHITE, T, _CAM, count, ease, fixed, globe, hud, kilos, land, nickname, panel_y, pill, ramp, sprite, stand, tall, text, unit_m, width, wrap

LINEAR = skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)
grey = lambda k=.25, a=1.: skia.Color4f(k, k, k * 1.08, a)


# ---------- weather ----------
@functools.lru_cache(24)
def _motes(kind, seed, n): return np.random.default_rng([seed, sum(map(ord, kind))]).random((n, 5))


def _dots(c, x, y, r, col, a):
    """many round dots in a few calls, grouped by size"""
    o = np.argsort(r); n = max(1, len(r) // 5)
    for i in range(0, len(r), n): k = o[i:i + n]; c.drawPoints(skia.Canvas.kPoints_PointMode, [skia.Point(float(u), float(v)) for u, v in zip(x[k], y[k])], skia.Paint(Color4f=skia.Color4f(col[0], col[1], col[2], float(a * (.6 + .4 * (i / max(1, len(r)))))), StrokeWidth=float(2 * r[k].mean()), StrokeCap=skia.Paint.kRound_Cap, Style=skia.Paint.kStroke_Style, AntiAlias=True))


def air(c, kind, t, seed=0, k=1.):
    """snow, spores, bubbles, petals, ash, dust or rain drifting through the frame"""
    W, H = FRAME; q = _motes(kind, seed, dict(snow=210, spores=80, bubbles=60, petals=46, ash=70, dust=60, rain=170)[kind]); a, b, d, e, f = q.T; wob = np.sin(t * (.5 + e) + 9 * f); sp = lambda vx, vy: ((a * (W + 120) + t * vx) % (W + 120) - 60, (b * (H + 120) + t * vy) % (H + 120) - 60)
    if kind == "snow": x, y = sp(-40 - 70 * d, 80 + 210 * d); _dots(c, x + 26 * wob, y, 1.6 + 5.5 * d ** 2, (1, 1, 1), .92 * k)
    elif kind == "spores": x, y = sp(10 + 16 * d, -12 - 26 * d); [_dots(c, x + 30 * wob, y, (2.2 + 4 * d) * m, (.42, 1., .90), v * k) for m, v in ((3.2, .10), (1., .85))]
    elif kind == "bubbles": x, y = sp(6 * d, -60 - 120 * d); _dots(c, x + 14 * wob, y, 2 + 7 * d ** 2, (.85, .97, 1), .42 * k)
    elif kind == "petals": x, y = sp(46 + 50 * d, -8 - 20 * d); _dots(c, x + 22 * wob, y + 16 * wob, 2.5 + 4.5 * d, (1, .80, .93), .85 * k)
    elif kind == "ash": x, y = sp(-60 - 60 * d, 240 + 260 * d); _dots(c, x, y, 1.6 + 3 * d, (.35, .12, .08), .60 * k)
    elif kind == "dust": x, y = sp(-90 - 160 * d, 6 * d); _dots(c, x, y + 20 * wob, 1.5 + 4 * d, (1, .93, .75), .40 * k)
    else: x, y = sp(-260, 1500 + 500 * d); p = []; [p.extend((skia.Point(float(u), float(v)), skia.Point(float(u) - 9, float(v) + 46))) for u, v in zip(x, y)]; c.drawPoints(skia.Canvas.kLines_PointMode, p, skia.Paint(Color4f=skia.Color4f(.85, .92, 1, .30 * k), StrokeWidth=2.2, AntiAlias=True))


class Cam:
    """a slow camera move and weather over any shot; counters and panels stay put"""

    def __init__(s, shot, z0=1., z1=1.09, x=.48, y=.68, weather=None, seed=0): s.shot, s.z0, s.z1, s.x, s.y, s.w, s.seed, s.dur = shot, z0, z1, x, y, weather, seed, shot.dur
    def setup(s, W, H): s.W, s.H = W, H; s.shot.setup(W, H)

    def draw(s, c, t):
        u = min(1, t / s.dur); u = .45 * ease(u) + .55 * u; z = s.z0 + (s.z1 - s.z0) * u; q = []; _CAM.append(q); X, Y = s.W * s.x, s.H * s.y; c.save(); c.translate(X, Y); c.scale(z, z); c.translate(-X, -Y); s.shot.draw(c, t); c.restore(); _CAM.pop(); s.w and air(c, s.w, t, s.seed)
        for f, a, k in q: f(*a, **k)


class Words:
    """big words over a shot: [(start, end, big, small, place)] with place 'top', 'mid' or 'low'"""

    def __init__(s, shot, items): s.shot, s.items, s.dur = shot, items, shot.dur
    def setup(s, W, H): s.W, s.H = W, H; s.shot.setup(W, H)

    def draw(s, c, t):
        s.shot.draw(c, t)
        for a, b, big, small, *place in s.items:
            if a <= t < b: words(c, big, small, place[0] if place else "top", ramp(t, a, a + .28) * (1 - ramp(t, b - .25, b)))


@fixed
def words(c, big, small, place, k, size=150, col=WHITE):
    W, H = FRAME; lim = W - (120 if tall() else 260); ls = wrap(big, size, "wide", lim) if tall() else [big]; z = min(size, size * lim / max(1, max(width(q, size, "wide") for q in ls))); y = dict(top=.30, mid=.47, low=.70)[place] * H + (1 - k) * 22
    for i, q in enumerate(ls): text(c, q, W / 2, y + i * z * 1.05, z, "wide", col, "c", a=k, shadow=.9, stroke=z * .10, scol=skia.Color4f(.03, .04, .09, .9))
    small and text(c, small, W / 2, y + (len(ls) - 1) * z * 1.05 + z * .62 + 14, min(56, 56 * lim / max(1, width(small, 56, "black"))), "black", SUN, "c", a=k, shadow=.9, stroke=9, scol=skia.Color4f(.03, .04, .09, .9))


# ---------- 100 runs at a glance ----------
@functools.lru_cache(12)
def _ball(kind, seed, px, dead=False):
    a = globe(kind, seed).frame(px, px, .8 + seed, px / 2, px / 2, px * .41, (-.5, .45, .74)); im = skia.Image.fromarray(a.copy(), colorType=skia.kRGBA_8888_ColorType); sf = skia.Surface(px, px); c = sf.getCanvas(); c.clipPath(skia.Path().addCircle(px / 2, px / 2, px * .43), True); f = skia.ColorFilters.Matrix([.16, .16, .16, 0, .02, .15, .15, .15, 0, .02, .17, .17, .17, 0, .04, 0, 0, 0, 1, 0]) if dead else None; c.drawImage(im, 0, 0, skia.SamplingOptions(), skia.Paint(ColorFilter=f) if f else None); return sf.makeImageSnapshot()


class Hundred:
    """100 copies of one planet; each goes dark (or lights up) in the year it happened in that run"""

    def __init__(s, kind, years, y1, dur, big="STILL ALIVE", tag="", mine=None, seed=3.7, turn=False, small="", col=None, hold=1.6): s.kind, s.ev, s.y1, s.dur, s.big, s.tag, s.mine, s.seed, s.turn, s.small, s.col, s.hold = kind, years, y1, dur, big, tag, mine, seed, turn, small, col, hold
    def setup(s, W, H): s.W, s.H = W, H; s.on, s.off = _ball(s.kind, s.seed, 192), _ball(s.kind, s.seed, 192, True); s.bg = globe(s.kind, s.seed)

    def draw(s, c, t):
        W, H = s.W, s.H; c.drawPaint(paint(shader=L.lin(0, H, [skia.Color4f(.045, .055, .12, 1), skia.Color4f(.09, .085, .19, 1)]))); u = min(1, max(0, (t - .7) / max(.1, s.dur - .7 - s.hold))); y = s.y1 * u; cell = 98 if not tall() else 98; gx, gy = (W - 60 - cell * 10, (H - cell * 10) / 2) if not tall() else ((W - cell * 10) / 2, 560); n = 0
        for i in range(100):
            e = s.ev.get(i + 1); hit = e is not None and e <= y; a = ramp(t, .004 * i, .004 * i + .3); x, v = gx + (i % 10) * cell, gy + (i // 10) * cell; lit = hit if s.turn else not hit; n += lit; f = max(0., 1 - (y - e) / (s.y1 * .035)) if hit else 0.
            m = 1 + .22 * f; c.drawImageRect(s.on if lit else s.off, skia.Rect.MakeXYWH(x + cell / 2 * (1 - .92 * m), v + cell / 2 * (1 - .92 * m), cell * .92 * m, cell * .92 * m), LINEAR, skia.Paint(Alphaf=a * (1. if lit or not s.turn else .55)))
            if f: c.drawCircle(x + cell / 2, v + cell / 2, cell * (.42 + .25 * (1 - f)), paint(skia.Color4f(1, .85 if s.turn else .35, .25, .9 * f), stroke=6))
            if not s.turn and hit: r = cell * .15; X, Y = x + cell / 2, v + cell / 2; [c.drawLine(X - r, Y - r * d, X + r, Y + r * d, paint(skia.Color4f(1, .36, .32, .95 * a), stroke=7)) for d in (1, -1)]
            if s.mine == i + 1: c.drawCircle(x + cell / 2, v + cell / 2, cell * .47, paint(SUN, stroke=5))
        X = (60 + gx) / 2 if not tall() else W / 2; Y = H * .52 if not tall() else 420; z = 300 if not tall() else 190; k = ramp(t, .2, .8); text(c, str(n), X, Y, z, "wide", s.col or (SUN if s.turn else WHITE), "c", a=k); text(c, "OF 100 RUNS", X, Y + z * .30, 46, "black", al="c", a=k)
        for i, q in enumerate(wrap(s.big, 60, "black", 700)): text(c, q, X, Y + z * .30 + 84 + 66 * i, 60, "black", SUN, "c", a=k)
        s.mine and not tall() and text(c, "ringed: the run you are watching", X, H - 60, 30, "bold", al="c", a=.75 * k); s.small and text(c, s.small, X, Y + z * .30 + 210, 32, "bold", al="c", a=.8 * k); hud(c, y, "" if tall() else s.tag)


# ---------- finished animals side by side ----------
def _tank(c, x, y, w, h, t):
    """a wheeled glass tank, for guests that cannot walk"""
    for q in (-.34, .34): c.drawCircle(x + w * q, y - 13, 20, paint(skia.Color4f(.13, .14, .20, 1))); c.drawCircle(x + w * q, y - 13, 8, paint(skia.Color4f(.75, .78, .85, 1)))
    c.drawRoundRect(skia.Rect.MakeXYWH(x - w / 2 - 12, y - 42, w + 24, 22), 8, 8, paint(skia.Color4f(.22, .24, .33, 1))); p = skia.Path(); top = y - 42 - h * .90; p.moveTo(x - w / 2, y - 42); p.lineTo(x - w / 2, top); [p.lineTo(x - w / 2 + w * i / 24, top + 5 * math.sin(i * .9 + t * 3)) for i in range(25)]; p.lineTo(x + w / 2, y - 42); p.close(); c.drawPath(p, paint(shader=L.lin(top, y, [skia.Color4f(.45, .85, 1, .70), skia.Color4f(.08, .38, .75, .88)])))


class Parade:
    """finished animals side by side; sizes are squeezed so they all fit. items: dicts with z, look, name, col, tank"""

    def __init__(s, items, dur, biome="savanna", style=None, title="", tag="", march=True, seed=0, out=None, stagger=.45, kg=True, year=None, first=.3, weather=None): s.items, s.dur, s.biome, s.style, s.title, s.tag, s.march, s.seed, s.out, s.stagger, s.kg, s.year, s.first, s.w = items, dur, biome, style, title, tag, march, seed, out or {}, stagger, kg, year, first, weather

    def setup(s, W, H):
        s.W, s.H = W, H; n = len(s.items); slot = (W - 60) / n if not tall() else W; s.a = []; us = [unit_m(V.genome_of(q["z"], q.get("look", "tiger")), q["z"][0]) for q in s.items]; mx = max(us)
        for i, (q, u) in enumerate(zip(s.items, us)): g = V.genome_of(q["z"], q.get("look", "tiger")); ll = C.dims(g)[0] + .55 + .95 * g["tail"] + .45 * g["neck"]; px = min(slot * (.98 if n > 2 else .8) / ll, H * (.44 if not tall() else .20) / max(C.height(g), .75)) * max(.62, (u / mx) ** .20); s.a.append(dict(q, g=g, px=px, x=30 + slot * (i + .5) + .16 * g["tail"] * px, h=C.height(g) * px, w=ll * px))

    def draw(s, c, t):
        l = land(s.biome, 7 + s.seed, s.style, s.W, s.H); v = 120. if s.march else 0.; l.draw_back(c, t, v * t); W, H = s.W, s.H
        for i, a in enumerate(s.a):
            k = ramp(t, s.first + s.stagger * i, s.first + s.stagger * i + .5); dead = s.out.get(a["name"]) is not None and t >= s.out[a["name"]]; f = ramp(t, s.out[a["name"]], s.out[a["name"]] + .7) if dead else 0.
            if k <= 0: continue
            y = l.gy + H * (.06 if i % 2 else .035); x = a["x"] - (1 - k) * 260; b = skia.Rect.MakeWH(W, H)
            if f: c.saveLayer(b, skia.Paint(Alphaf=1 - .72 * f, ColorFilter=skia.ColorFilters.Matrix([1 - .7 * f, .5 * f, .2 * f, 0, 0, .25 * f, 1 - .55 * f, .2 * f, 0, 0, .25 * f, .5 * f, 1 - .75 * f, 0, 0, 0, 0, 0, 1, 0])))
            if a.get("tank"):
                w, h = a["w"] * .98, max(190, a["px"] * .72); xx = x - .16 * a["g"]["tail"] * a["px"]; _tank(c, xx, y + 14, w, h, t); C.draw(c, a["g"], t, x, y - 42 - h * .42 + .5 * a["px"], a["px"] * .90, seed=i, light=l.light, swim=1., shadow=0); r = skia.Rect.MakeLTRB(xx - w / 2, y - 28 - h, xx + w / 2, y - 28); c.drawRect(r, paint(skia.Color4f(.35, .75, 1, .16))); c.drawRoundRect(r, 8, 8, paint(skia.Color4f(1, 1, 1, .75), stroke=5)); a["top"] = y - h - 44
            else: C.draw(c, a["g"], t, x, y, a["px"], seed=i, light=l.light, dim=.7 if l.b.get("stars") else 1., walk=1. if v and not dead else 0., rate=min(1.7, v / max(1e-6, C.ground_speed(a["g"]) * a["px"])) if v else 1.); a["top"] = y - a["h"] - 26
            f and c.restore(); sz = min(38, 38 * (W / len(s.a) - 26) / max(1, width(a["name"], 38, "black"))) if not tall() else 38; ty = max(210, a["top"] - 46); w = max(width(a["name"], sz, "black"), 130) + 34; X = min(max(x, w / 2 + 14), W - w / 2 - 14); pill(c, X - w / 2, ty - sz - 8, w, 84 if s.kg else 56, .62 * k, r=15); text(c, a["name"], X, ty - 2, sz, "black", a.get("col") or WHITE, "c", a=k * (1 - .4 * f), shadow=0); s.kg and text(c, kilos(10 ** a["z"][0]) if not dead else "GONE", X, ty + 31, 27, "mono", RED if dead else SUN, "c", a=k, shadow=0)
        l.draw_front(c, t, v * t); s.w and air(c, s.w, t); s.title and text(c, s.title, W / 2, 124, min(66, 66 * (W - 160) / width(s.title, 66, "black")), "black", al="c", a=ramp(t, .1, .5)); s.year is not None and hud(c, s.year, s.tag)


class Change:
    """one body before and after, with labels on the parts that changed; notes: (part, big, small, x, y) in frame fractions"""

    def __init__(s, z0, z1, look, notes, dur, biome="savanna", style=None, tag="", name="", seed=0, year=None, weather=None, t0=1.0, morph=1.8): s.z0, s.z1, s.look, s.notes, s.dur, s.biome, s.style, s.tag, s.name, s.seed, s.year, s.w, s.t0, s.morph = z0, z1, look, notes, dur, biome, style, tag, name, seed, year, weather, t0, morph

    def setup(s, W, H): s.W, s.H = W, H; s.a, s.b = V.genome_of(s.z0, s.look), V.genome_of(s.z1, s.look); f = lambda g: min(W * .50 / (C.dims(g)[0] + .55 + .95 * g["tail"] + .4 * g["neck"]), H * .50 / max(.9, C.height(g))); s.pa, s.pb = f(s.a), f(s.b)

    def draw(s, c, t):
        l = land(s.biome, 17 + s.seed, s.style, s.W, s.H); l.draw_back(c, t, 40); u = ease((t - s.t0) / s.morph); g = C.blend(s.a, s.b, u); px = s.pa + (s.pb - s.pa) * u; y = l.gy + s.H * .06; sea = s.biome == "sea"; fl = g["flip"]
        if sea: y = l.gy - s.H * .22 + px * .15
        q = C.draw(c, g, t, s.W * .52, y, px, seed=3, walk=0., swim=1. if sea and fl > .35 else 0., light=l.light, dim=.7 if l.b.get("stars") else 1., shadow=0 if sea else .3); l.draw_front(c, t, 40); s.w and air(c, s.w, t); e = s.t0 + s.morph + .1; gap = max(.4, (s.dur - e - 1.6) / max(1, len(s.notes)))
        for i, (part, big, small, x, yy) in enumerate(s.notes):
            k = ramp(t, e + gap * i, e + gap * i + .45)
            if k <= 0: continue
            X, Y = x * s.W, yy * s.H; w = max(width(big, 50, "black"), width(small, 30, "bold")) + 48; ax, ay = q[part]; bx, by = min(max(ax, X - w / 2), X + w / 2), Y + (40 if ay > Y else -62); ex, ey = bx + (ax - bx) * k, by + (ay - by) * k; c.drawLine(bx, by, ex, ey, paint(skia.Color4f(.03, .04, .09, .55 * k), stroke=10)); c.drawLine(bx, by, ex, ey, paint(skia.Color4f(1, 1, 1, k), stroke=5)); c.drawCircle(ex, ey, 12, paint(skia.Color4f(.03, .04, .09, .7 * k))); c.drawCircle(ex, ey, 8, paint(skia.Color4f(SUN.fR, SUN.fG, SUN.fB, k))); pill(c, X - w / 2, Y - 62, w, 104, .72 * k, r=16); text(c, big, X, Y - 12, 50, "black", SUN, "c", a=k, shadow=0); text(c, small, X, Y + 26, 30, "bold", al="c", a=k, shadow=0)
        if s.name: w = width(s.name, 50, "black") + 60; k = ramp(t, s.t0 + s.morph * .6, s.t0 + s.morph); pill(c, s.W * .52 - w / 2, panel_y() + 66, w, 78, .62 * k, r=16); text(c, s.name, s.W * .52, panel_y() + 122, 50, "black", al="c", a=k, shadow=0)
        s.year is not None and hud(c, s.year, s.tag)


class Album:
    """picture cards of every species in a family that is alive; ids from a history"""

    def __init__(s, hist, ids, year, dur, look="tiger", tag="", title="", names=None, cols=4): s.h, s.ids, s.y, s.dur, s.look, s.tag, s.title, s.names, s.cols = hist, ids, year, dur, look, tag, title, names or {}, cols
    def setup(s, W, H): s.W, s.H = W, H; s.a = [(k, *s.h.at(k, s.y)[:3]) for k in s.ids]

    def draw(s, c, t):
        W, H = s.W, s.H; c.drawPaint(paint(shader=L.lin(0, H, [skia.Color4f(.99, .90, .72, 1), skia.Color4f(.97, .74, .55, 1)]))); n = len(s.a); cols = min(s.cols, n) if not tall() else 2; rows = math.ceil(n / cols); top = 190 if not tall() else 480; cw = (W - 80) / cols; ch = min((H - top - 60) / rows, cw * .82); x0 = (W - cw * cols) / 2; y0 = top + (H - top - 60 - ch * rows) / 2 if not tall() else top
        for i, (k, z, r, m) in enumerate(s.a):
            q = ramp(t, .3 + (s.dur * .55) * i / n, .3 + (s.dur * .55) * i / n + .4); x, y = x0 + (i % cols) * cw + 10, y0 + (i // cols) * ch + 10 + (1 - q) * 40; w, h = cw - 20, ch - 20
            if q <= 0: continue
            c.drawRoundRect(skia.Rect.MakeXYWH(x + 5, y + 9, w, h), 22, 22, paint(skia.Color4f(.35, .15, .05, .30 * q), blur=9)); c.drawRoundRect(skia.Rect.MakeXYWH(x, y, w, h), 22, 22, paint(skia.Color4f(1, .985, .955, q))); im = sprite((V.FOUNDERS[s.look]["look"], tuple(np.round(z, 2))), 300, 200); ih = h - 96; iw = min(w - 24, ih * 1.5); ih = iw / 1.5; c.drawImageRect(im, skia.Rect.MakeXYWH(x + (w - iw) / 2, y + (h - 92 - ih) / 2 + 4, iw, ih), LINEAR, skia.Paint(Alphaf=q)); nm = s.names.get(k) or nickname(z, s.look); sz = min(36, 36 * (w - 30) / width(nm, 36, "black")); text(c, nm, x + w / 2, y + h - 54, sz, "black", INK, "c", a=q, shadow=0); text(c, f"{kilos(10 ** z[0])}  ·  {count(m)} alive", x + w / 2, y + h - 20, 25, "bold", skia.Color4f(.62, .25, .08, 1), "c", a=q, shadow=0)
        s.title and text(c, s.title, W / 2 if tall() else 560, 440 if tall() else 112, 50, "black", INK, "c" if tall() else "l", a=ramp(t, .1, .5), shadow=0); hud(c, s.y, s.tag)


class Race:
    """one bar per family, following the simulated head counts year by year; rows: dicts with name, col, z, v"""

    def __init__(s, years, rows, dur, title="", biome="savanna", style=None, hold=1.6, tag="", seed=0, span=None, top=None): s.years, s.rows, s.dur, s.title, s.biome, s.style, s.hold, s.tag, s.seed, s.span, s.top = np.asarray(years, float), rows, dur, title, biome, style, hold, tag, seed, span, top
    def setup(s, W, H): s.W, s.H = W, H; s.end = [next((s.years[i] for i in range(len(s.years)) if np.all(np.asarray(r["v"])[i:] <= 0)), None) for r in s.rows]; s.a, s.b = s.span or (s.years[0], s.years[-1])

    def draw(s, c, t):
        W, H = s.W, s.H; l = land(s.biome, 29 + s.seed, s.style, W, H); l.draw_back(c, t, 12 * t); c.drawPaint(paint(skia.Color4f(.03, .04, .10, .62))); u = min(1, max(0, (t - .6) / max(.1, s.dur - .6 - s.hold))); y = s.a + (s.b - s.a) * u; vals = [float(np.interp(y, s.years, r["v"])) for r in s.rows]; m = max(max(vals), .45 * max(np.asarray(r["v"], float)[0] for r in s.rows), 1); m = max(m, s.top or 0); n = len(s.rows); y0 = 250 if not tall() else 560; rh = min(150, (H - y0 - (70 if not tall() else 500)) / n); x0, x1 = (640, W - 250) if not tall() else (300, W - 210)
        lab = f"YEAR {round(y / 1000) * 1000:,.0f}"; text(c, lab, W - 70 if not tall() else W / 2, 130 if not tall() else 380, 92, "wide", SUN, "r" if not tall() else "c"); s.title and text(c, s.title, 70 if not tall() else W / 2, 120 if not tall() else 480, min(58, 58 * (W - 160 - (width(lab, 92, "wide") if not tall() else 0)) / width(s.title, 58, "black")), "black", al="l" if not tall() else "c", a=ramp(t, .1, .5))
        for i, (r, v, e) in enumerate(zip(s.rows, vals, s.end)):
            yy = y0 + rh * i; k = ramp(t, .1 + .12 * i, .5 + .12 * i); dead = e is not None and y >= e; im = sprite((V.FOUNDERS[r.get("look", "tiger")]["look"], tuple(np.round(r["z"], 2)))); iw = min(200, rh * 1.45); f = skia.ColorFilters.Matrix([.2, .2, .2, 0, .02, .2, .2, .2, 0, .02, .2, .2, .2, 0, .04, 0, 0, 0, 1, 0]) if dead else None; c.drawImageRect(im, skia.Rect.MakeXYWH(40, yy + (rh - iw * .75) / 2, iw, iw * .75), LINEAR, skia.Paint(Alphaf=k, ColorFilter=f) if f else skia.Paint(Alphaf=k)); nx = 60 + iw if not tall() else x0; ny = yy + rh * .5 + 14 if not tall() else yy + rh * .30; text(c, r["name"], nx, ny, 38, "black", grey(.62) if dead else r["col"], a=k)
            bh = rh * (.46 if not tall() else .30); by = yy + (rh - bh) / 2 if not tall() else yy + rh * .42; c.drawRoundRect(skia.Rect.MakeXYWH(x0, by, x1 - x0, bh), bh * .28, bh * .28, paint(skia.Color4f(1, 1, 1, .09 * k)))
            if dead: text(c, f"GONE IN YEAR {round(e / 1000) * 1000:,.0f}", x0 + 22, by + bh * .5 + 13, 36, "black", skia.Color4f(1, .48, .44, 1), a=ramp(y, e, e + (s.b - s.a) * .015))
            else: w = max(8, (x1 - x0) * v / m); c.drawRoundRect(skia.Rect.MakeXYWH(x0, by, w, bh), min(w / 2, bh * .28), bh * .28, paint(skia.Color4f(r["col"].fR, r["col"].fG, r["col"].fB, k))); text(c, count(v), x0 + w + 18, by + bh * .5 + 13, 38, "mono", a=k)


class End:
    """last 20 seconds: a vote on the left, clear space for YouTube's own end-screen tiles on the right"""

    def __init__(s, z, dur, ask, options, biome="savanna", style=None, look="tiger", weather=None): s.z, s.dur, s.ask, s.options, s.biome, s.style, s.look, s.w = z, dur, ask, options, biome, style, look, weather
    def setup(s, W, H): s.W, s.H = W, H; s.g = V.genome_of(s.z, s.look); s.px = min(250, 330 / max(.8, C.height(s.g)))

    def draw(s, c, t):
        W, H = s.W, s.H; l = land(s.biome, 41, s.style, W, H); v = C.ground_speed(s.g, .8) * s.px; l.draw_back(c, t, v * t); C.draw(c, s.g, t, W * .24, l.gy + H * .07, s.px, rate=.8, light=l.light); l.draw_front(c, t, v * t); s.w and air(c, s.w, t); k = ramp(t, .2, .7); pill(c, 60, 60, 820, 128 + 92 * len(s.options), .66 * k, r=26); text(c, s.ask, 100, 140, min(62, 62 * 740 / width(s.ask, 62, "black")), "black", SUN, a=k, shadow=0)
        for i, o in enumerate(s.options): q = ramp(t, .8 + .5 * i, 1.2 + .5 * i); c.drawCircle(130, 212 + 92 * i, 30, paint(skia.Color4f(SUN.fR, SUN.fG, SUN.fB, q))); text(c, "ABCD"[i], 130, 226 + 92 * i, 38, "black", INK, "c", a=q, shadow=0); text(c, o, 180, 226 + 92 * i, 42, "bold", a=q, shadow=0)
        for y, lb in ((70, "WATCH NEXT"), (560, "")): r = skia.Rect.MakeXYWH(1010, y + 50, 820, 420); c.drawRoundRect(r, 18, 18, paint(skia.Color4f(.03, .04, .10, .45 * k))); c.drawRoundRect(r, 18, 18, paint(skia.Color4f(1, 1, 1, .55 * k), stroke=4)); lb and text(c, lb, 1420, y + 32, 44, "black", al="c", a=k)
