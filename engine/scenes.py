"""The shots films are built from. Everything on screen is read from simulation data."""
import functools
import math
import os

import numpy as np
import skia

import creature as C
import evolve as V
import landscape as L
import planet as P
import story as S
from creature import crom, curve, paint, rgb, solid_tube

HERE = os.path.dirname(os.path.abspath(__file__)); T = V.I
WHITE, INK, SUN, SKY, RED, GREEN = skia.Color4f(1, 1, 1, 1), skia.Color4f(.045, .05, .095, 1), rgb(.125, .78, 1), rgb(.535, .62, 1), rgb(.005, .70, 1), rgb(.36, .60, .95)
HUES = {"tiger": (.068, .86, 1.), "wolf": (.60, .52, .92), "goat": (.10, .10, 1.), "rabbit": (.945, .50, 1.), "giraffe": (.135, .80, 1.), "elephant": (.49, .55, .85), "lizard": (.35, .62, .86), "crocodile": (.25, .6, .7)}
fcol = lambda n, v=1., a=1.: rgb(HUES[n][0], HUES[n][1], HUES[n][2] * v, a)
ease = lambda u: (lambda q: q * q * (3 - 2 * q))(min(1., max(0., u)))
ramp = lambda t, a, b: ease((t - a) / max(1e-6, b - a))


FRAME = [1920, 1080]  # set by the renderer; a tall frame gets its own layout
tall = lambda: FRAME[1] > FRAME[0]
panel_y = lambda: 1330 if tall() else FRAME[1] - 212
_CAM = []


def fixed(f):
    """marks things drawn on the glass: they wait until the camera move is undone"""
    @functools.wraps(f)
    def g(*a, **k): _CAM[-1].append((f, a, k)) if _CAM else f(*a, **k)
    return g


# ---------- text ----------
@functools.lru_cache(None)
def face(n): return skia.Typeface.MakeFromFile(f"{HERE}/fonts/{dict(med='Archivo-Medium', bold='Archivo-Bold', black='Archivo-Black', wide='Archivo-ExpandedBlack', mono='JetBrainsMono-Bold')[n]}.ttf")


@functools.lru_cache(400)
def font(n, size): f = skia.Font(face(n), size); f.setEdging(skia.Font.Edging.kAntiAlias); f.setSubpixel(True); return f


def width(s, size, f="bold"): return font(f, size).measureText(s)


def text(c, s, x, y, size, f="bold", col=WHITE, al="l", a=1., shadow=.55, stroke=0, scol=None):
    if a <= .004 or not s: return 0
    F = font(f, size); w = F.measureText(s); x = x - (w / 2 if al == "c" else w if al == "r" else 0); q = lambda k, m=1.: skia.Color4f(k.fR, k.fG, k.fB, k.fA * a * m)
    if shadow: c.drawString(s, x, y + size * .045, F, paint(skia.Color4f(0, 0, 0, shadow * a), blur=size * .09))
    if stroke: c.drawString(s, x, y, F, paint(q(scol or INK), stroke=stroke))
    c.drawString(s, x, y, F, paint(q(col))); return w


def wrap(s, size, f, W):
    out, cur = [], ""
    for w in s.split():
        if cur and width(cur + " " + w, size, f) > W: out.append(cur); cur = w
        else: cur = (cur + " " + w).strip()
    return out + [cur]


def pill(c, x, y, w, h, a=.52, col=None, r=None): k = col or INK; c.drawRoundRect(skia.Rect.MakeXYWH(x, y, w, h), r if r is not None else h / 2, r if r is not None else h / 2, paint(skia.Color4f(k.fR, k.fG, k.fB, a)))


def kilos(m): return f"{m / 1000:,.1f} t" if m >= 1000 else f"{m:,.0f} kg" if m >= 10 else f"{m:.1f} kg" if m >= 1 else f"{m * 1000:,.0f} g"
def count(n): n = float(f"{max(n, 0):.2g}"); return f"{n / 1e6:.1f} million" if n >= 1e6 else f"{n:,.0f}"


@fixed
def hud(c, year, tag="", sub="", a=1.):
    """the permanent counter, top left; the world's name, top right"""
    if a <= 0: return
    y = f"{max(0, year) / 1e6:.2f}"; sz = 92 if tall() else 74; w = width(y, sz, "mono"); W = FRAME[0]; k = sz / 74; x0, y0 = ((W - w - 206 * k) / 2, 190) if tall() else (48, 40)
    pill(c, x0, y0, w + 206 * k, 100 * k, .50 * a, r=18); text(c, y, x0 + 24, y0 + 74 * k, sz, "mono", a=a, shadow=0); [text(c, q, x0 + 40 * k + w, y0 + v * k, 27 * k, "black", SUN, a=a, shadow=0) for q, v in (("MILLION", 44), ("YEARS", 74))]
    if tag:
        z = 40 if tall() else 30; w = width(tag, z, "black"); x1 = (W + w + 44) / 2 if tall() else W - 48; y1 = 336 if tall() else 40; pill(c, x1 - w - 44, y1, w + 44, z * 1.93, .50 * a, r=16); text(c, tag, x1 - 22, y1 + z * 1.33, z, "black", al="r", a=a, shadow=0)


# ---------- real sizes and names ----------
def unit_m(g, mass):
    """metres per drawing unit, from the body's drawn volume and simulated weight"""
    LL, R, hh, hf = C.dims(g); return 1.62 * (10 ** mass / (1250 * math.pi * R * R * LL)) ** (1 / 3)


def person(c, x, y, h, col=WHITE):
    """a simple human figure, for scale"""
    u = h / 7.4; q = paint(col); at = lambda a, b: (x + a * u, y - h + b * u); c.drawCircle(*at(0, .58), u * .56, q)
    c.drawPath(curve([at(-.62, 1.42), at(0, 1.30), at(.62, 1.42), at(.60, 2.4), at(.44, 3.1), at(.52, 3.9), at(0, 4.15), at(-.52, 3.9), at(-.44, 3.1), at(-.60, 2.4)]), q)
    for s in (-1, 1): c.drawPath(solid_tube(crom([at(.27 * s, 3.8), at(.30 * s, 5.5), at(.33 * s, 7.15)], 10), np.linspace(u * .30, u * .17, 10)), q); c.drawPath(solid_tube(crom([at(.60 * s, 1.62), at(.86 * s, 2.7), at(.84 * s, 3.8)], 10), np.linspace(u * .20, u * .13, 10)), q); c.drawOval(skia.Rect.MakeLTRB(*at(.33 * s - .18 + .06 * s, 7.1), *at(.33 * s + .24 + .06 * s, 7.4)), q)


def nickname(z, founder, region=""):
    f = V.traits(V.FOUNDERS[founder]); d = lambda n: float(z[T[n]] - f[T[n]]); v = lambda n: float(z[T[n]]); w = []
    if v("diet") > .62 and f[T["diet"]] < .3: w.append((9, "Killer"))
    if v("diet") < .35 and f[T["diet"]] > .7: w.append((8, "Grazing"))
    if v("swim") > .72 and f[T["swim"]] < .4: w.append((10, "Sea"))
    if v("glow") > .5: w.append((9.5, "Glow"))
    if d("mass") > .75: w.append((5 + 2 * d("mass"), "Giant"))
    elif d("mass") > .32: w.append((3, "Big"))
    if d("mass") < -.75: w.append((5 - 1.6 * d("mass"), "Pygmy"))
    if v("front") < .35 and v("swim") < .6: w.append((7.5, "Two-Legged"))
    if v("fur") > .62 and d("fur") > .3: w.append((6.5, "Woolly"))
    if v("neck") > .72 and d("neck") > .3: w.append((7, "Long-Necked"))
    if v("leg") > .85 and d("leg") > .3: w.append((6, "Long-Legged"))
    if v("leg") < .15 and d("leg") < -.2 and v("swim") < .6: w.append((6.8, "Crawling"))
    if v("bone") > .88 and d("bone") > .35: w.append((5.6, "Tank"))
    if v("ear") > .92 and d("ear") > .4: w.append((4, "Big-Eared"))
    w = [q for _, q in sorted(w, reverse=True)[:2]]; rank = ["Giant", "Pygmy", "Big", "Woolly", "Long-Necked", "Long-Legged", "Two-Legged", "Crawling", "Big-Eared", "Tank", "Glow", "Grazing", "Killer", "Sea"]; return " ".join(sorted(w, key=rank.index) + [founder.capitalize()])


# ---------- cached worlds and scenery (one copy per worker) ----------
CACHE = os.environ.get("SIM_CACHE", "/tmp/sim_cache")


@functools.lru_cache(7)
def land(biome, seed, style, W, H): return L.Landscape(W, H, biome, seed=seed, style=style, ground=.64 if H > W else .80)


@functools.lru_cache(4)
def globe(kind, seed, over=()):
    os.makedirs(CACHE, exist_ok=True); f = f"{CACHE}/planet_{seed}.npz"; p = P.Planet.__new__(P.Planet); k = dict(sea=.62, cold=0., cloud=.50, sun=1., lava=0., stars=1., atm=1., amb=.028, veg=(.13, .34, .10), ocean=(.03, .20, .42), sand=(.66, .55, .30), air=(.25, .55, 1.1)); k.update(P.KINDS[kind]); k.update(dict(over)); p.k = k
    try: d = np.load(f); p.ht, p.cl = d["a"], d["b"]
    except Exception:
        p.ht, p.cl = P.maps(3072, 1536, float(seed)); np.savez(f + f".{os.getpid()}.npz", a=p.ht, b=p.cl); os.replace(f + f".{os.getpid()}.npz", f)
    p.q = np.sort(p.ht[::8, ::8].ravel()); return p


def biome_of(kind, z=None): return "sea" if kind in ("coast", "sea") and z is not None and z[T["swim"]] > .55 else {"dark": "forest"}.get(kind, kind)


def stand(c, g, t, x, l, s, seed=0, lane=.05, biome="", **k):
    """put an animal in a landscape: on the ground, or cruising in mid-water"""
    sea = biome == "sea"; fl = g["flip"]; y = l.gy + l.H * lane
    if sea: y = l.gy - l.H * (.17 + .02 * math.sin(t * .7 + seed)) + s * .10 * fl
    C.draw(c, g, t, x, y, s, seed=seed, light=l.light, dim=.66 if l.b.get("stars") else 1., swim=1. if sea and fl > .35 else 0., shadow=0 if sea else .30, **k)


# ---------- shots ----------
class Walk:
    """one family line keeps walking while its body, its home and the years change"""

    def __init__(s, hist, sid, y0, y1, dur, style=None, tag="", size=1., names=None, panel=True, rate=.95, hold=.8, year=None):
        s.h, s.sid, s.y0, s.y1, s.dur, s.style, s.tag, s.size, s.names, s.panel, s.rate, s.hold, s.fixed = hist, sid, y0, y1, dur, style, tag, size, names or {}, panel, rate, hold, year

    def setup(s, W, H):
        s.W, s.H = W, H; s.line = S.Line(s.h, s.sid); n = int(s.dur * 30) + 3; s.Y = [s.year(i / 30) for i in range(n)]; v = []
        for y in s.Y[::3]: g = s.line.genome(y); v.append((C.ground_speed(g, s.rate) * s.scale(g), s.scale(g)))
        v = np.repeat(np.array(v), 3, 0)[:n]; s.D = np.concatenate([[0], np.cumsum(v[:, 0] / 30)]); s.B = [biome_of(s.h.regions[s.line.region(y)], s.line.traits(y)) for y in s.Y]
        s.cut = [0] + [i for i in range(1, n) if s.B[i] != s.B[i - 1]]

    def year(s, t): return s.y0 + (s.y1 - s.y0) * min(1, max(0, (t - s.hold) / max(.1, s.dur - 2 * s.hold)))
    def scale(s, g): return s.size * min(1., s.W / 1350) * 455 / max(.8, C.height(g)) ** .55 / max(1., (1.1 + g["len"]) / 1.75) ** .6

    def draw(s, c, t):
        i = min(int(t * 30), len(s.Y) - 1); y = s.year(t); g = s.line.genome(y); sc = s.scale(g); X = float(np.interp(t * 30, np.arange(len(s.D)), s.D)); k = [q for q in s.cut if q <= i][-1]; fade = 1. if k == 0 else ease((i - k) / 24); lay = [(s.B[i], 1.)] if fade >= 1 else [(s.B[k - 1], 1.), (s.B[i], fade)]
        for b, a in lay: l = land(b, 3 + len(b), s.style, s.W, s.H); (a < 1) and c.saveLayer(None, skia.Paint(Alphaf=a)); l.draw_back(c, t, X); (a < 1) and c.restore()
        stand(c, g, t, s.W * .47, l, sc, seed=s.sid, biome=s.B[i], rate=s.rate)
        for b, a in lay: l = land(b, 3 + len(b), s.style, s.W, s.H); (a < 1) and c.saveLayer(None, skia.Paint(Alphaf=a)); l.draw_front(c, t, X); (a < 1) and c.restore()
        hud(c, y, s.tag)
        if s.panel: s._panel(c, t, y, g)

    @fixed
    def _panel(s, c, t, y, g):
        z = s.line.traits(y); py = panel_y(); nm = s.names.get(s.line.species(y)) or nickname(z, s.line.look); a = ramp(t, .2, .8); m = 10 ** float(z[0]); pill(c, 48, py, max(560, width(nm, 50, "black") + 70), 164, .55 * a, r=20); text(c, nm, 80, py + 62, 50, "black", a=a, shadow=0); text(c, kilos(m), 80, py + 134, 46, "mono", SUN, a=a, shadow=0); w = width(kilos(m), 46, "mono"); text(c, f"{count(s.line.number(y))} alive", 110 + w, py + 132, 34, "bold", a=.85 * a, shadow=0)
        size_box(c, g, float(z[0]), t, a)


def size_box(c, g, mass, t, a=1., x=None, y=None, w=330, h=230):
    """true size next to a person"""
    x = FRAME[0] - 48 - w if x is None else x; y = panel_y() + 164 - h if y is None else y
    if a <= .01: return
    pill(c, x, y, w, h, .55 * a, r=20); u = unit_m(g, mass); hm = C.height(g) * u * .95; lm = (C.dims(g)[0] + .9) * u; px = min((h - 62) / max(1.9, hm), (w - 100) / max(1.6, lm)); c.saveLayerAlpha(skia.Rect.MakeXYWH(x, y, w, h), int(255 * a)); c.clipRect(skia.Rect.MakeXYWH(x, y, w, h)); base = y + h - 24
    person(c, x + 40 + .3 * px, base, 1.75 * px, skia.Color4f(1, 1, 1, .92)); C.draw(c, g, t, x + 76 + .6 * px + lm * px * .5, base, u * px, seed=1, walk=0., shadow=0); c.drawLine(x + 18, base, x + w - 18, base, paint(skia.Color4f(1, 1, 1, .5), stroke=2)); c.restore()


class Herd:
    """a moment in one region: the animals really living there that year, at compressed true sizes"""

    def __init__(s, hist, region, year, dur, ids=None, n=4, style=None, tag="", names=None, labels=True, pan=26, seed=0, hudyear=True, act=None):
        s.h, s.region, s.y, s.dur, s.ids, s.n, s.style, s.tag, s.names, s.labels, s.pan, s.seed, s.hy, s.act = hist, region, year, dur, ids, n, style, tag, names or {}, labels, pan, seed, hudyear, act or {}

    def setup(s, W, H):
        s.W, s.H = W, H; r = s.h.regions.index(s.region); i = max(0, int(np.searchsorted(s.h.years, s.y, "right")) - 1); l = s.h.w.log[i]; here = [(int(a), float(q), l["Z"][j]) for j, (a, q) in enumerate(zip(l["sp"], l["Q"])) if l["reg"][j] == r]; here.sort(key=lambda q: -q[1])
        if s.ids: here = [next((q for q in here if q[0] == k), (k, 0., s.h.at(k, s.y)[0])) for k in s.ids]
        here = here[:s.n]; wet = [q for q in here if q[2][T["swim"]] > .55]; s.biome = biome_of(s.region, wet[0][2] if len(wet) * 2 > len(here) and wet else None); rng = np.random.default_rng(s.seed + 5); s.a = []
        order = sorted(range(len(here)), key=lambda k: -here[k][2][0]); lanes = [.012, .045, .085, .125]
        for j, k in enumerate(order):
            sid, q, z = here[k]; f = s.h.info(s.h.info(sid)["root"])["name"]; g = V.genome_of(z, V.FOUNDERS[f]["look"]); u = unit_m(g, z[0]); px = 250 * (u / 1.4) ** .50; px = min(px, 500 / max(C.height(g), .8), 760 / (C.dims(g)[0] + .6 + .6 * g["tail"])); x = W * ((j + .5) / len(order)); s.a.append(dict(sid=sid, g=g, s=px, x=x + rng.uniform(-50, 50), lane=lanes[min(3, j)] if len(order) > 1 else .05, f=1 if rng.random() < .62 else -1, r=.75 * (1.2 / max(u, .3)) ** .28, nm=s.names.get(sid) or nickname(z, f), root=f, kg=10 ** z[0]))

    def draw(s, c, t):
        l = land(s.biome, 11 + s.seed, s.style, s.W, s.H); X = s.pan * t; l.draw_back(c, t, X); sea = s.biome == "sea"
        for a in sorted(s.a, key=lambda q: q["lane"]):
            act = s.act.get(a["sid"], "walk"); w = 1. if act == "walk" else 0.; v = C.ground_speed(a["g"], a["r"]) * a["s"] * a["f"] * w * .55; x = a["x"] + (v - s.pan) * (t - s.dur / 2); gz = (.5 + .5 * math.sin(t * .5 + a["sid"])) if act == "graze" else 0.; a["now"] = x
            stand(c, a["g"], t, x, l, a["s"], seed=a["sid"], lane=a["lane"], biome=s.biome, facing=a["f"], rate=a["r"] * (.55 if w else 1), walk=w, graze=gz)
        l.draw_front(c, t, X)
        if s.labels:
            for j, a in enumerate(s.a):
                k = ramp(t, .5 + .35 * j, 1. + .35 * j) * (1 - ramp(t, s.dur - .6, s.dur - .2)); y = (l.gy - l.H * .17 - a["s"] * .72) if sea else l.gy + l.H * a["lane"] - C.height(a["g"]) * a["s"] - 34; y = max(190, y); w = max(width(a["nm"], 33, "black"), 120) + 40; x = min(max(a["now"], w / 2 + 30), s.W - w / 2 - 30); pill(c, x - w / 2, y - 54, w, 78, .60 * k, r=16); text(c, a["nm"], x, y - 20, 33, "black", al="c", a=k, shadow=0); text(c, kilos(a["kg"]), x, y + 12, 25, "mono", SUN, "c", a=k, shadow=0)
        if s.hy: hud(c, s.y, s.tag)


class Chase:
    """a hunt; who is faster and how it usually ends come from the model"""

    def __init__(s, hist, hunter, prey, region, year, dur, style=None, tag="", names=None, caught=None, seed=0): s.h, s.p, s.q, s.region, s.y, s.dur, s.style, s.tag, s.names, s.caught, s.seed = hist, hunter, prey, region, year, dur, style, tag, names or {}, caught, seed

    def setup(s, W, H):
        s.W, s.H = W, H; e = V.make_region(s.region); s.zp, s.zq = s.h.at(s.p, s.y)[0], s.h.at(s.q, s.y)[0]; f = lambda k: s.h.info(s.h.info(k)["root"])["name"]; s.gp, s.gq = V.genome_of(s.zp, V.FOUNDERS[f(s.p)]["look"]), V.genome_of(s.zq, V.FOUNDERS[f(s.q)]["look"]); g = s.h.w.g; bp, bq = V.body(s.zp, e, g), V.body(s.zq, e, g); s.vp, s.vq = bp[0], bq[0]
        s.up, s.uq = unit_m(s.gp, s.zp[0]), unit_m(s.gq, s.zq[0]); k = 300 / max(.6, (s.up * s.uq) ** .5); s.sp, s.sq = min(k * s.up, 470) * min(1., W / 1500), min(k * s.uq, 470) * min(1., W / 1500); s.biome = biome_of(s.region, s.zp); s.np, s.nq = s.names.get(s.p) or nickname(s.zp, f(s.p)), s.names.get(s.q) or nickname(s.zq, f(s.q))
        if s.caught is None: s.caught = s.vp > s.vq * .97

    def draw(s, c, t):
        l = land(s.biome, 23 + s.seed, s.style, s.W, s.H); v = 620.; X = v * t; q_ = min(1., s.W / 1500); c.save(); c.translate(0, 3.5 * math.sin(t * 17)); l.draw_back(c, t, X); u = t / s.dur; gap = 700 * (1 - .82 * ease(u * 1.15)) if s.caught else 620 * (1 - .52 * ease(u * 2.2) + .95 * ease((u - .5) * 2)); gap *= q_; mid = s.W * (.50 + .02 * math.sin(t * .8)); xp, xq = mid - gap * .5, mid + gap * .5; rp, rq = v / (C.ground_speed(s.gp) * s.sp), v / (C.ground_speed(s.gq) * s.sq)
        rp, rq = min(rp, 2.7), min(rq, 2.9); rng = np.random.default_rng(int(t * 30))
        for x in (xp, xq):
            for _ in range(5) if s.biome not in ("sea",) else (): c.drawCircle(x - rng.uniform(40, 240), l.gy + l.H * .05 - rng.uniform(0, 40), rng.uniform(8, 30), paint(skia.Color4f(.9, .85, .75, .16), blur=9))
        stand(c, s.gq, t, xq, l, s.sq, seed=s.q, biome=s.biome, rate=rq); stand(c, s.gp, t + .13, xp, l, s.sp, seed=s.p, biome=s.biome, rate=rp, call=.45); l.draw_front(c, t, X); c.restore(); a = ramp(t, .2, .7)
        py = panel_y() + 62
        for x, nm, vv, col in ((s.W * .27, s.np, s.vp, RED), (s.W * .73, s.nq, s.vq, SKY)): w = width(nm, 36, "black") + 56; pill(c, x - w / 2, py, w, 102, .60 * a, r=18); text(c, nm, x, py + 44, 36, "black", col, "c", a=a, shadow=0); text(c, f"{vv * 11:.0f} km/h", x, py + 86, 34, "mono", al="c", a=a, shadow=0)
        hud(c, s.y, s.tag)


@functools.lru_cache(300)
def sprite(key, w=200, h=150, gray=False):
    """small finished picture of an animal, for trees and lists; key = (founder look, traits as tuple)"""
    look, z = key; g = V.genome_of(np.array(z), look); sf = skia.Surface(w * 2, h * 2); c = sf.getCanvas(); LL = C.dims(g)[0] + .55 + .8 * g["tail"] + .5 * g["neck"]; sc = min(w * 2 * .88 / LL, h * 2 * .82 / max(C.height(g), .55)); swim = g["flip"] > .5; C.draw(c, g, .12, w + (.35 * g["tail"] - .15) * sc * .6, h * 2 * (.93 if not swim else 1.02), sc, seed=1, walk=.6, shadow=0, swim=0.)
    return sf.makeImageSnapshot()


class Tree:
    """the family tree grows as the years pass; dead branches fade"""

    def __init__(s, hist, y0, y1, dur, roots=None, keep=1.5e6, most=44, tag="", title="", names=None, focus=None, shade=None): s.h, s.y0, s.y1, s.dur, s.roots, s.keep, s.most, s.tag, s.title, s.names, s.focus, s.shade = hist, y0, y1, dur, roots, keep, most, tag, title, names or {}, focus, shade

    def setup(s, W, H):
        s.W, s.H = W, H; s.t = S.tree(s.h, s.keep, s.roots, s.most); s.by = {q["id"]: q for q in s.t}; s.x0, s.x1, s.yt, s.yb = 110, W - 330, 200, H - 90; s.hot = set(s.h.chain(s.focus)) if s.focus is not None else None

    def _key(s, q, y): z, *_ = s.h.at(q["id"], y); f = q["founder"]; return (V.FOUNDERS[f]["look"], tuple(np.round(z, 2)))

    def draw(s, c, t):
        c.drawPaint(paint(shader=L.lin(0, s.H, [skia.Color4f(.055, .06, .115, 1), skia.Color4f(.10, .085, .17, 1)]))); u = ease((t - .5) / max(.1, s.dur - 1.8)); y = s.y0 + (s.y1 - s.y0) * u; end = max(y, 2e6); fx = lambda v: s.x0 + (s.x1 - s.x0) * v / end; fy = lambda q: s.yt + (s.yb - s.yt) * q["y"]
        step = next(k for k in (1e6, 2e6, 5e6, 1e7, 2e7, 5e7) if end / k <= 8)
        for v in np.arange(0, end + 1, step): c.drawLine(fx(v), s.yt - 24, fx(v), s.yb + 24, paint(skia.Color4f(1, 1, 1, .08), stroke=2)); text(c, f"{v / 1e6:.0f}M", fx(v), s.yb + 60, 24, "mono", al="c", a=.5, shadow=0)
        live = []
        for q in s.t:
            if q["born"] > y: continue
            e = min(y, q["end"]); dead = q["died"] is not None and q["died"] <= y; hot = s.hot is None or q["id"] in s.hot; a = (.34 if dead else 1.) * (1. if hot else .22); col = fcol(q["founder"], 1., a); w = 7 if hot and s.hot is not None else 5
            if q["parent"] >= 0 and q["parent"] in s.by: p = s.by[q["parent"]]; r = min(26., abs(fy(q) - fy(p))); d = 1 if fy(q) > fy(p) else -1; k = skia.Path(); X = fx(q["born"]); k.moveTo(X, fy(p)); k.lineTo(X, fy(q) - d * r); k.quadTo(X, fy(q), X + r, fy(q)); k.lineTo(max(X + r, fx(e)), fy(q)); c.drawPath(k, paint(col, stroke=w))
            else: c.drawLine(fx(q["born"]), fy(q), fx(e), fy(q), paint(col, stroke=w))
            if dead: X = fx(e); [c.drawLine(X - 7, fy(q) - 7 * m, X + 7, fy(q) + 7 * m, paint(skia.Color4f(1, .45, .40, .75 * (1 if hot else .3)), stroke=4)) for m in (1, -1)]
            else: live.append(q)
        live.sort(key=lambda q: q["y"]); n = len(live); ys = [fy(q) for q in live]; gap = min(74., (s.yb - s.yt + 60) / max(1, n))
        for i in range(1, n): ys[i] = max(ys[i], ys[i - 1] + gap)
        over = max(0, ys[-1] - (s.yb + 20)) if n else 0; ys = [v - over * (i + 1) / n for i, v in enumerate(ys)]
        for q, v in zip(live, ys):
            k = 2 if n > 16 else 1; im = sprite(s._key(q, round(y / 1.5e6) * 1.5e6)); h = min(gap * 1.9, 128); w = h * 4 / 3; X = fx(y) + 16; a = 1. if s.hot is None or q["id"] in s.hot else .25; c.drawLine(fx(y), fy(q), X + 4, v, paint(fcol(q["founder"], 1., .6 * a), stroke=2)); c.drawImageRect(im, skia.Rect.MakeXYWH(X, v - h * .58, w, h), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear), skia.Paint(Alphaf=a))
        hud(c, y, s.tag); w = 380; pill(c, s.W - 48 - w, 116, w, 58, .5, r=16); text(c, f"{len(s.h.living(max(y, s.h.years[0])))} SPECIES ALIVE", s.W - 70, 156, 30, "black", SUN, "r", shadow=0)
        if s.title: text(c, s.title, 480, 108, 46, "black", a=ramp(t, .2, .8))


class Globe:
    """the planet from space, with optional place names and side text"""

    def __init__(s, kind, dur, seed=3.7, over=(), year=None, tag="", spots=(), lines=(), side=1, R=.40, spin=.05, rot0=.5, zoom=0., fx=None): s.kind, s.dur, s.seed, s.over, s.y, s.tag, s.spots, s.lines, s.side, s.R, s.spin, s.rot0, s.zoom, s.fx = kind, dur, seed, tuple(over), year, tag, spots, lines, side, R, spin, rot0, zoom, fx

    def setup(s, W, H): s.W, s.H = W, H; s.p = globe(s.kind, s.seed, s.over)

    def draw(s, c, t):
        W, H = s.W, s.H; cx = W * (.5 if not s.lines else (.70 if s.side > 0 else .30)); cy = H * .52; R = H * s.R * (1 + s.zoom * ease(t / s.dur)); rot = s.rot0 + s.spin * t; sun = (-.62, .38, .69) if s.side > 0 else (.62, .38, .69); k0 = dict(s.p.k)
        if s.fx: s.p.k.update(s.fx(t))
        a = s.p.frame(W, H, rot, cx, cy, R, sun); s.p.k.clear(); s.p.k.update(k0); c.drawImage(skia.Image.fromarray(a, colorType=skia.kRGBA_8888_ColorType, copy=False), 0, 0)
        for j, (nm, la, lo) in enumerate(s.spots):
            x, y, d = P.Planet.spot(la, lo, rot, cx, cy, R); q = ramp(t, .6 + .3 * j, 1.1 + .3 * j) * min(1, max(0, d * 4))
            if q > .01: c.drawCircle(x, y, 11, paint(skia.Color4f(1, 1, 1, q))); c.drawCircle(x, y, 6, paint(skia.Color4f(SUN.fR, SUN.fG, SUN.fB, q))); text(c, nm, x + 24, y + 11, 34, "black", a=q)
        for j, ln in enumerate(s.lines):
            big, small = ln if isinstance(ln, tuple) else (ln, ""); q = ramp(t, .5 + .55 * j, 1.0 + .55 * j); x = W * (.055 if s.side > 0 else .56); y = H * .33 + j * 132 + (1 - q) * 24; text(c, big, x, y, 66, "black", a=q); small and text(c, small, x, y + 44, 34, "med", SUN, a=q)
        if s.y is not None: hud(c, s.y, s.tag)


class Sizes:
    """true-scale line-up; the view pulls back as bigger animals arrive"""

    def __init__(s, hist, items, dur, style=None, tag="", title="", biome="desert"): s.h, s.items, s.dur, s.style, s.tag, s.title, s.biome = hist, items, dur, style, tag, title, biome

    def setup(s, W, H):
        s.W, s.H = W, H; s.a = []
        for it in s.items:
            sid, y, nm = (list(it) + [None])[:3]; z = V.traits(V.FOUNDERS[sid]) if isinstance(sid, str) else s.h.at(sid, y)[0]; f = sid if isinstance(sid, str) else s.h.info(s.h.info(sid)["root"])["name"]; g = V.genome_of(z, V.FOUNDERS[f]["look"]); u = unit_m(g, z[0]); s.a.append(dict(g=g, u=u, z=z, w=(C.dims(g)[0] + .6 + .55 * g["tail"] + .5 * g["neck"]) * u, h=C.height(g) * u, nm=nm or (f.capitalize() if isinstance(sid, str) else nickname(z, f)), kg=10 ** z[0]))
        s.a.sort(key=lambda q: q["kg"]); x = 1.0
        for q in s.a: q["x"] = x + q["w"] * .52; x += q["w"] + .25 + .10 * q["w"]
        s.end = x

    def draw(s, c, t):
        l = land(s.biome, 31, s.style, s.W, s.H); l.draw_back(c, t, 0); n = len(s.a); u = (t - .4) / max(.1, s.dur - 2.4) * n; k = min(n - 1, max(0, int(u))); fr = ease((u - k) * 1.6) if u < n else 1.
        view = lambda j: max(3.2, s.a[j]["x"] + s.a[j]["w"] * .62, s.a[j]["h"] * 2.35) if j >= 0 else 2.6
        Wm = view(k - 1) + (view(k) - view(k - 1)) * fr; px = (s.W - 60) / Wm; base = l.gy + s.H * .06; person(c, 30 + .55 * px, base, 1.75 * px, skia.Color4f(.10, .10, .16, .92))
        for j, q in enumerate(s.a):
            a = ramp(u, j, j + .35)
            if a <= 0: continue
            x = 30 + q["x"] * px; C.draw(c, q["g"], t, x, base + (1 - a) * 30 - (0 if q["g"]["flip"] < .5 else q["u"] * px * .06), q["u"] * px, seed=j, walk=0., light=l.light, dim=.7 if l.b.get("stars") else 1.); sz = min(40, max(24, q["w"] * px * .15)); y = base - q["h"] * px - 34 - (j % 2) * max(0, 74 - q["w"] * px * .2)
            if q["w"] * px > 120 or j == k: text(c, q["nm"], x, y - sz * 1.0, sz, "black", al="c", a=a); text(c, kilos(q["kg"]), x, y + sz * .1, sz * .85, "mono", SUN, "c", a=a)
        l.draw_front(c, t, 0)
        if s.title: text(c, s.title, s.W / 2, 118, 60, "black", al="c", a=ramp(t, .1, .6))
        if s.tag: text(c, s.tag, s.W - 70, 80, 30, "black", al="r")


class Split:
    """two shots side by side"""

    def __init__(s, a, b, la="", lb=""): s.a, s.b, s.la, s.lb, s.dur = a, b, la, lb, min(a.dur, b.dur)
    def setup(s, W, H): s.W, s.H = W, H; s.a.setup(W, H); s.b.setup(W, H)

    def draw(s, c, t):
        for q, x, lb, col in ((s.a, 0, s.la, SKY), (s.b, s.W / 2, s.lb, SUN)):
            c.save(); c.clipRect(skia.Rect.MakeXYWH(x, 0, s.W / 2, s.H)); c.translate(x - s.W * .235, 0); q.draw(c, t); c.restore(); w = width(lb, 46, "black") + 60; pill(c, x + s.W / 4 - w / 2, 46, w, 84, .62, r=20); text(c, lb, x + s.W / 4, 105, 46, "black", col, "c", shadow=0)
        c.drawRect(skia.Rect.MakeXYWH(s.W / 2 - 4, 0, 8, s.H), paint(WHITE))


class Impact:
    """an asteroid strike seen from space, then dust closing over the planet"""

    def __init__(s, kind, dur, seed=3.7, over=(), year=0, tag="", hit=2.6): s.kind, s.dur, s.seed, s.over, s.y, s.tag, s.hit = kind, dur, seed, tuple(over), year, tag, hit
    def setup(s, W, H): s.W, s.H = W, H; s.p = globe(s.kind, s.seed, s.over)

    def draw(s, c, t):
        W, H = s.W, s.H; cx, cy, R = W * .56, H * .52, H * .40; hx, hy = cx - R * .30, cy - R * .22; d = ramp(t, s.hit, s.hit + 5); k0 = dict(s.p.k); s.p.k.update(cloud=k0["cloud"] + 1.3 * d, sun=k0["sun"] * (1 - .62 * d), air=tuple(a * (1 - d) + b * d for a, b in zip(k0["air"], (.75, .40, .20)))); a = s.p.frame(W, H, .4 + .02 * t, cx, cy, R, (-.62, .38, .69)); s.p.k.clear(); s.p.k.update(k0)
        sh = 16 * math.exp(-max(0, t - s.hit) * 1.3) if t > s.hit else 0; c.save(); c.translate(sh * math.sin(t * 51), sh * math.cos(t * 43)); c.drawImage(skia.Image.fromarray(a, colorType=skia.kRGBA_8888_ColorType, copy=False), 0, 0)
        if t < s.hit:
            u = (t / s.hit) ** 1.6; x, y = -200 + (hx + 200) * u, -260 + (hy + 260) * u; r = 26 * (1 - .55 * u); c.drawPath(solid_tube(np.linspace((x - 420 * u, y - 330 * u), (x, y), 14), np.linspace(1, r, 14)), paint(skia.Color4f(1, .62, .25, .55), blur=10)); c.drawPath(curve([(x + r * math.cos(q) * (1 + .18 * math.sin(q * 5)), y + r * math.sin(q) * (1 + .14 * math.cos(q * 4))) for q in np.arange(0, 6.28, .5)]), paint(rgb(.07, .30, .45)))
        else:
            e = t - s.hit; f = math.exp(-e * 1.1); c.drawCircle(hx, hy, 60 + 340 * (1 - math.exp(-e * 1.6)), paint(skia.Color4f(1, .80, .48, .85 * f), blur=60)); c.drawCircle(hx, hy, 26 + 60 * f, paint(skia.Color4f(1, .97, .86, min(1, 1.6 * f)), blur=12)); rr = 90 * e ** .8 * 2.2
            if e < 5: c.save(); c.clipPath(skia.Path().addCircle(cx, cy, R), True); c.drawCircle(hx, hy, rr, paint(skia.Color4f(1, .72, .42, .55 * math.exp(-e * .7)), blur=8, stroke=16)); c.restore()
            if e < .35: c.drawPaint(paint(skia.Color4f(1, 1, 1, .95 * (1 - e / .35))))
        c.restore(); hud(c, s.y, s.tag)


class Lines:
    """how one measurement of several family lines changed"""

    def __init__(s, series, y1, dur, title, unit="", log=False, tag="", lo=None, hi=None): s.series, s.y1, s.dur, s.title, s.unit, s.log, s.tag, s.lo, s.hi = series, y1, dur, title, unit, log, tag, lo, hi
    def setup(s, W, H): s.W, s.H = W, H; v = np.concatenate([np.asarray(q["v"], float) for q in s.series]); f = np.log10 if s.log else (lambda q: q); s.f = f; lo = f(v.min() if s.lo is None else s.lo); hi = f(v.max() if s.hi is None else s.hi); p = .08 * (hi - lo + 1e-9); s.a, s.b = lo - p, hi + p

    def draw(s, c, t):
        c.drawPaint(paint(shader=L.lin(0, s.H, [skia.Color4f(.055, .06, .115, 1), skia.Color4f(.10, .085, .17, 1)]))); x0, x1, y0, y1 = 190, s.W - 420, 230, s.H - 130; u = ease((t - .4) / max(.1, s.dur - 1.8)); X = lambda y: x0 + (x1 - x0) * y / s.y1; Y = lambda v: y1 - (y1 - y0) * (s.f(v) - s.a) / (s.b - s.a)
        text(c, s.title, 110, 130, 60, "black", a=ramp(t, .1, .6)); step = next(k for k in (1e6, 2e6, 5e6, 1e7, 2e7) if s.y1 / k <= 8)
        for v in np.arange(0, s.y1 + 1, step): text(c, f"{v / 1e6:.0f}M", X(v), y1 + 50, 26, "mono", al="c", a=.6, shadow=0)
        tk = [10. ** k for k in range(math.ceil(s.a), math.floor(s.b) + 1)] if s.log else np.linspace(s.a, s.b, 5)[1:-1]
        for v in tk: c.drawLine(x0, Y(v), x1, Y(v), paint(skia.Color4f(1, 1, 1, .10), stroke=2)); text(c, kilos(v) if s.unit == "kg" else f"{v:.2g}{s.unit}", x0 - 18, Y(v) + 9, 26, "mono", al="r", a=.65, shadow=0)
        for q in s.series:
            y, v = np.asarray(q["y"], float), np.asarray(q["v"], float); m = y <= s.y1 * u + 1
            if m.sum() < 2: continue
            c.drawPath(curve([(X(a), Y(b)) for a, b in zip(y[m][::2], v[m][::2])], False), paint(q["col"], stroke=8)); x, z = X(y[m][-1]), Y(v[m][-1]); c.drawCircle(x, z, 11, paint(q["col"])); q.get("img") and c.drawImageRect(q["img"], skia.Rect.MakeXYWH(x + 18, z - 66, 170, 127), skia.SamplingOptions(skia.FilterMode.kLinear, skia.MipmapMode.kLinear)); text(c, q["name"], x + 26, z + 84, 28, "black", q["col"])


class Card:
    """a chapter or rules card over a slow planet"""

    def __init__(s, big, small="", dur=3.2, kind="earth", seed=3.7, col=None): s.big, s.small, s.dur, s.kind, s.seed, s.col = big, small, dur, kind, seed, col
    def setup(s, W, H): s.W, s.H = W, H; s.p = globe(s.kind, s.seed)

    def draw(s, c, t):
        a = s.p.frame(s.W // 2, s.H // 2, 1.2 + .04 * t, s.W * .25, s.H * .74, s.H * .50, (-.5, .75, .45)); c.drawImageRect(skia.Image.fromarray(a, colorType=skia.kRGBA_8888_ColorType, copy=False), skia.Rect.MakeWH(s.W, s.H), skia.SamplingOptions(skia.FilterMode.kLinear)); c.drawPaint(paint(skia.Color4f(.02, .02, .05, .34))); k = ramp(t, .1, .6); sz = min(150, 150 * (s.W - 260) / max(1, width(s.big, 150, "wide"))); text(c, s.big, s.W / 2, s.H * .47 + (1 - k) * 30, sz, "wide", s.col or WHITE, "c", a=k, shadow=.8)
        s.small and text(c, s.small, s.W / 2, s.H * .47 + sz * .75, 50, "bold", SUN, "c", a=ramp(t, .5, 1.0), shadow=.8)


def captions(items):
    """on-screen lines: [(start, end, text)]"""
    items = sorted(items)

    def over(c, t):
        for a, b, s in items:
            if a <= t < b:
                k = ramp(t, a, a + .18) * (1 - ramp(t, b - .15, b)); ls = wrap(s, 46, "bold", 880 if tall() else 1250); h = 62 * len(ls) + 26; w = max(width(q, 46, "bold") for q in ls) + 64; X = FRAME[0] / 2; y = 1490 if tall() else FRAME[1] - 58 - h; pill(c, X - w / 2, y, w, h, .62 * k, r=18); [text(c, q, X, y + 58 + 62 * i, 46, "bold", al="c", a=k, shadow=0) for i, q in enumerate(ls)]
    return over
