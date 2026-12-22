"""Animated creatures drawn entirely from a gene vector.

Every gene is continuous, so any animal can morph smoothly into its descendants. Units: the ground
is y = 0, up is negative, one unit is roughly one body length. `draw` places the creature on screen.
"""
import colorsys
import math

import numpy as np
import skia

GENES = dict(
    size=.5, len=.45, girth=.42, fl=.40, hl=.42, mid=0., lt=.42, posture=0., neck=.2, head=.5, snout=.35, jaw=.4, beak=0.,
    trunk=0., tusk=0., tail=.5, tailth=.35, tailup=.25, fluff=0., ear=.35, earround=.4, horn=0., hcurve=.4, plates=0., sail=0.,
    fur=.1, fin=0., flip=0., fluke=0., wing=0., eye=.45, glow=0., hue=.09, sat=.5, val=.7, belly=.6, stripes=0., spots=0.)

PRESETS = {
    "tiger": dict(size=.62, len=.55, girth=.40, fl=.40, hl=.40, lt=.52, neck=.16, head=.54, snout=.26, jaw=.6, tail=.78, tailth=.34, tailup=.35, ear=.24, earround=1, fur=.16, eye=.34, hue=.072, sat=.80, val=.93, belly=.95, stripes=1),
    "rabbit": dict(size=.18, len=.10, girth=.40, fl=.14, hl=.24, lt=.34, neck=.04, head=.66, snout=.12, jaw=.3, tail=.0, fluff=.7, ear=1, earround=.5, fur=.35, eye=.85, hue=.08, sat=.28, val=.74, belly=.8),
    "elephant": dict(size=1., len=.42, girth=.98, fl=.50, hl=.48, lt=1, neck=.02, head=.86, snout=.05, jaw=.5, trunk=1, tusk=.7, tail=.32, tailth=.08, tailup=0, ear=.8, earround=1, fur=0, eye=.16, hue=.60, sat=.10, val=.62, belly=.25),
    "giraffe": dict(size=.9, len=.28, girth=.34, fl=.98, hl=.86, lt=.22, neck=1, head=.30, snout=.55, jaw=.3, tail=.35, tailth=.08, tailup=0, fluff=.4, ear=.4, earround=.2, horn=.12, hcurve=0, fur=.05, eye=.45, hue=.105, sat=.52, val=.90, belly=.7, spots=1),
    "crocodile": dict(size=.7, len=1, girth=.40, fl=.05, hl=.07, lt=.55, neck=.04, head=.44, snout=1, jaw=.5, tail=1, tailth=.95, tailup=.05, ear=0, plates=.34, fur=0, eye=.26, hue=.27, sat=.42, val=.45, belly=.8),
    "wolf": dict(size=.45, len=.42, girth=.34, fl=.50, hl=.50, lt=.36, neck=.26, head=.46, snout=.58, jaw=.45, tail=.52, tailth=.45, tailup=.1, fluff=.3, ear=.42, earround=.1, fur=.55, eye=.34, hue=.60, sat=.09, val=.60, belly=.7),
    "goat": dict(size=.4, len=.34, girth=.42, fl=.42, hl=.42, lt=.26, neck=.36, head=.42, snout=.46, jaw=.35, tail=.06, tailup=1, ear=.34, earround=.2, horn=.55, hcurve=.9, fur=.35, eye=.42, hue=.10, sat=.18, val=.88, belly=.4),
    "lizard": dict(size=.2, len=.72, girth=.26, fl=.08, hl=.10, lt=.26, neck=.10, head=.40, snout=.48, jaw=.35, tail=1, tailth=.5, tailup=.2, ear=0, plates=.14, fur=0, eye=.6, hue=.36, sat=.58, val=.62, belly=.8, stripes=.35),
}


def genome(base=None, **over):
    g = dict(GENES); g.update(PRESETS.get(base, {}) if isinstance(base, str) else (base or {})); g.update(over); return g


def blend(a, b, k):
    """morph between two genomes; hue takes the short way round"""
    g = {n: a[n] + (b[n] - a[n]) * k for n in GENES}; d = (b["hue"] - a["hue"] + .5) % 1 - .5; g["hue"] = (a["hue"] + d * k) % 1
    return g


def rgb(h, s, v, a=1.0):
    r, g, b = colorsys.hsv_to_rgb(h % 1, min(max(s, 0), 1), min(max(v, 0), 1)); return skia.Color4f(r, g, b, a)


def crom(P, n):
    P = np.asarray(P, float); P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]]); T = np.linspace(0, len(P) - 3 - 1e-6, n)
    i = T.astype(int); u = (T - i)[:, None]; p0, p1, p2, p3 = P[i], P[i + 1], P[i + 2], P[i + 3]
    return .5 * ((2 * p1) + (-p0 + p2) * u + (2 * p0 - 5 * p1 + 4 * p2 - p3) * u * u + (-p0 + 3 * p1 - 3 * p2 + p3) * u ** 3)


def curve(pts, closed=True):
    p = skia.Path(); n = len(pts); m = lambda a, b: ((a[0] + b[0]) / 2, (a[1] + b[1]) / 2)
    if closed:
        p.moveTo(*m(pts[-1], pts[0]))
        for i in range(n): p.quadTo(float(pts[i][0]), float(pts[i][1]), *m(pts[i], pts[(i + 1) % n]))
        p.close()
    else:
        p.moveTo(float(pts[0][0]), float(pts[0][1]))
        for i in range(1, n - 1): p.quadTo(float(pts[i][0]), float(pts[i][1]), *m(pts[i], pts[i + 1]))
        p.lineTo(float(pts[-1][0]), float(pts[-1][1]))
    return p


def frame_of(P):
    d = np.gradient(P, axis=0); d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-9; N = np.stack([d[:, 1], -d[:, 0]], 1)  # N points up for a left-to-right spine
    return d, N


def solid_tube(P, R):
    """fill of circles swept along a line: robust where a spine bends sharply"""
    p = skia.Path(); d, N = frame_of(P); a, b = P + N * R[:, None], P - N * R[:, None]
    for i in range(len(P) - 1):
        q = [a[i], a[i + 1], b[i + 1], b[i]]; ar = sum(q[k][0] * q[(k + 1) % 4][1] - q[(k + 1) % 4][0] * q[k][1] for k in range(4)); q = q if ar > 0 else q[::-1]
        p.moveTo(*map(float, q[0])); [p.lineTo(*map(float, z)) for z in q[1:]]; p.close()
    for i in range(0, len(P), 2 if len(P) > 40 else 1): p.addCircle(float(P[i, 0]), float(P[i, 1]), float(R[i]))
    p.addCircle(float(P[-1, 0]), float(P[-1, 1]), float(R[-1])); return p


def paint(color=None, blur=0, stroke=0, mode=None, shader=None):
    p = skia.Paint(AntiAlias=True)
    if color is not None: p.setColor4f(color)
    if shader is not None: p.setShader(shader)
    if blur: p.setMaskFilter(skia.MaskFilter.MakeBlur(skia.kNormal_BlurStyle, blur))
    if stroke: p.setStyle(skia.Paint.kStroke_Style); p.setStrokeWidth(stroke); p.setStrokeCap(skia.Paint.kRound_Cap); p.setStrokeJoin(skia.Paint.kRound_Join)
    if mode is not None: p.setBlendMode(mode)
    return p


ATOP = skia.BlendMode.kSrcATop


def ik(a, b, l1, l2, bend):
    dx, dy = b[0] - a[0], b[1] - a[1]; D = min(max(math.hypot(dx, dy), abs(l1 - l2) + 1e-3), l1 + l2 - 1e-3)
    an = math.atan2(dy, dx) + bend * math.acos(max(-1, min(1, (l1 * l1 + D * D - l2 * l2) / (2 * l1 * D)))); return a[0] + l1 * math.cos(an), a[1] + l1 * math.sin(an)


STANCE = .62


def dims(g):
    L = .62 + .95 * g["len"]; R = .13 + .29 * g["girth"]; hh = .07 + .92 * g["hl"]; hf = .07 + .92 * g["fl"]; return L, R, hh, hf


def stride(g):
    return .16 + .50 * max(g["hl"], g["fl"] * .9)


def ground_speed(g, rate=1.0):
    """body units per second the ground must scroll so the feet do not slide"""
    return stride(g) / STANCE * rate


def height(g):
    L, R, hh, hf = dims(g); return max(hh, hf) + 2 * R + .62 * g["neck"] + .3 * g["head"]


def draw(c, g, t, x, y, s, facing=1, seed=0, rate=1.0, walk=1.0, graze=0.0, call=0.0, swim=0.0, light=(1., 1., 1.), dim=1.0, shadow=.30):
    """(x, y): ground point under the body; s: pixels per unit; walk 0..1; graze lowers the head; call opens the mouth"""
    rng = np.random.default_rng(seed); L, R, hh, hf = dims(g); H, S, V = g["hue"], g["sat"], g["val"] * dim
    lit = lambda q: skia.Color4f(min(1, q.fR * light[0]), min(1, q.fG * light[1]), min(1, q.fB * light[2]), q.fA)
    k = lambda h=0., s_=1., v=1., a=1.: lit(rgb(H + h, S * s_, V * v, a))
    ph = 2 * math.pi * t * rate; br = .010 * math.sin(2 * math.pi * t * .33 + seed); biped = float(np.clip((g["hl"] - g["fl"] - .18) / .25, 0, 1)) if g["hl"] > .3 else 0.
    legless = 1 - float(np.clip((g["hl"] + g["fl"]) / .10, 0, 1)) if g["flip"] < .5 else 0.
    hip = -(hh + R * .50); sho = -(max(hf, hh * .92 * biped) + R * .50) - biped * (.10 + .42 * g["posture"]) * L
    if legless: hip = hip * (1 - legless) - R * .95 * legless; sho = sho * (1 - legless) - R * .95 * legless
    bob = .014 * math.sin(2 * ph) * walk * (1 - legless); hip += bob; sho += .012 * math.sin(2 * ph + .9) * walk * (1 - legless)
    if swim: hip = sho = -.5
    c.save(); c.translate(x, y); c.scale(s * facing, s)
    if shadow and not swim: c.drawOval(skia.Rect.MakeLTRB(-L * .62 - .3 * g["tail"], -.03, L * .72 + .12, .055), paint(skia.Color4f(0, 0, 0, shadow), blur=.032))

    # ---- spine: tail tip -> hips -> shoulders -> neck -> head ----
    nl = .05 + 1.0 * g["neck"]; na = math.radians(22 + 46 * g["neck"]) * (1 - graze) - math.radians(48) * graze; hs = .115 + .135 * g["head"]
    if graze and nl > .3: na = -math.radians(58) * graze + na * (1 - graze)
    hx = L / 2 + R * .35 + math.cos(na) * (nl + hs * .45); hy = sho - R * .22 - math.sin(na) * (nl + hs * .30) - hs * .25 * (1 - graze) + .008 * math.sin(2 * ph + 1.7) * walk
    if graze: hy = min(hy, -hs * .75)
    tl = .06 + 1.10 * g["tail"]; sw = .05 * math.sin(ph * .8 + .4) * (.4 + .6 * walk) + .02 * math.sin(t * 1.3 + seed); tu = g["tailup"]; und = lambda q: (.05 - .012 * swim) * math.sin(q * 5.2 - ph * 1.1) * max(legless, swim)
    C = [(-L / 2 - tl, hip + .16 * tl - .62 * tl * tu + sw * 1.8 + und(-1.)), (-L / 2 - tl * .52, hip + .02 - .18 * tl * tu + sw * .8 + und(-.6)), (-L / 2 + .02, hip + und(0)), (-L * .05, (hip + sho) / 2 - .035 - .05 * g["len"] * (1 - legless) + br + und(.5)),
         (L / 2 - .03, sho + und(1.)), (L / 2 + R * .3 + math.cos(na) * nl * .52, sho - R * .16 - math.sin(na) * nl * .46 + und(1.4)), (hx - hs * .25 * math.cos(na), hy + hs * .12)]
    n = 80; P = crom(C, n); tb = .022 + .105 * g["tailth"] * (.5 + g["girth"]); nb = (.055 + .115 * g["girth"] + .03 * g["head"]) * (1 - .22 * g["neck"])
    rad = np.interp(np.linspace(0, 6, n), [0, .6, 1.2, 2, 2.9, 4, 4.7, 5.3, 6], [.010 + .010 * g["tailth"], tb * .55, tb, R * .92, R * (.97 + .10 * g["girth"]), R * .96, nb * 1.22, nb, max(hs * .60, nb * .9)])
    D, N = frame_of(P)

    # ---- legs ----
    lt = .032 + .078 * g["lt"]

    def leg(ax, hlen, hind, side, off, arm=0.):
        i = int(np.argmin(np.abs(P[26:58, 0] - ax))) + 26; a = np.array([ax + (.035 if side else -.02), P[i, 1] + rad[i] * .12]); u = (t * rate + off) % 1.0; st = stride(g) * walk; tone = 1.0 if side else .60
        if u < STANCE: fx, fy = st * (.5 - u / STANCE), 0.
        else: w = (u - STANCE) / (1 - STANCE); fx, fy = st * (w - .5), -(.05 + .16 * hlen) * math.sin(math.pi * w) * walk
        foot = np.array([ax + fx + (.02 if side else -.03) + (.0 if hind else .02), fy])
        if arm: rest = a + np.array([.05 + .10 * hlen, .10 + .72 * hlen + .02 * math.sin(ph + side * 2)]); foot = foot * (1 - arm) + rest * arm
        if g["flip"] > .02:
            fp = g["flip"]; fl_ = .24 + .30 * max(hlen, .25); an = .55 + .45 * math.sin(ph * .8 + off * 6.28); tip = a + np.array([-.55 * fl_, fl_ * (.75 + .3 * math.sin(ph * .8 + off * 6.28))]); foot = foot * (1 - fp) + tip * fp
        ank = foot + (np.array([-.36, -.95]) * (.11 + .17 * hlen) if hind else np.array([-.05, -1.]) * (.05 + .06 * hlen)) * (1 - .8 * g["lt"] ** 3)
        T = float(np.hypot(*(ank - a))); l1 = max(T * .54, (hlen + R * .55) * .53); l2 = max(T * .52, (hlen + R * .55) * .47); kn = np.array(ik(a, ank, l1, l2, -1 if hind else 1)); sq = g["lt"] ** 2 * .65; kn = kn * (1 - sq) + (a + ank) / 2 * sq
        q = crom([a, kn, ank, foot + np.array([0, -lt * .62 * (1 - g['flip'])])], 26); r = np.interp(np.linspace(0, 1, 26), [0, .16, .34, .67, .88, 1], [min(lt * 2.7, R * .95), min(lt * 2.45, R * .85), lt * 1.32, lt * .82, lt * .72, lt * .62])
        if g["flip"] > .02: r = r * (1 - g["flip"]) + np.interp(np.linspace(0, 1, 26), [0, .35, .8, 1], [.05, .085, .06, .012]) * g["flip"]
        bb = skia.Rect.MakeLTRB(float(q[:, 0].min() - .4), float(q[:, 1].min() - .4), float(q[:, 0].max() + .4), float(q[:, 1].max() + .4)); c.saveLayer(bb, None); tb_ = solid_tube(q, r); c.drawPath(tb_, paint(k(0, 1, tone * .97)))
        if g["flip"] < .5:
            fw = lt * (1.45 + .35 * (1 - g["lt"])); c.drawPath(curve([(foot[0] - lt * .85, foot[1] + .012), (foot[0] - lt * .8, foot[1] - lt * .9), (foot[0] + fw * .4, foot[1] - lt * 1.05), (foot[0] + fw * 1.15, foot[1] - lt * .35), (foot[0] + fw * 1.1, foot[1] + .012)]), paint(k(0, 1, tone * .97)))
        c.drawPath(curve(q[2:-1] + np.array([-lt * .55, 0]), False), paint(skia.Color4f(0, 0, 0, .26), blur=lt * .45, stroke=lt * .9, mode=ATOP)); c.drawPath(curve(q[4:-1] + np.array([lt * .45, 0]), False), paint(skia.Color4f(1, 1, 1, .16 * tone), blur=lt * .3, stroke=lt * .5, mode=ATOP))
        if g["stripes"] > .05 and side:
            for z in [z for z in range(8, 22, 3) if r[z] < lt * 1.36]: c.drawLine(float(q[z, 0] - r[z] * 1.1), float(q[z, 1] - .01), float(q[z, 0] + r[z] * .5), float(q[z, 1] + .01), paint(k(-.02, .8, .22, .85 * g["stripes"]), stroke=lt * .34, mode=ATOP))
        if g["flip"] < .5: c.drawRect(skia.Rect.MakeLTRB(float(foot[0] - .3), float(foot[1] - lt * .42), float(foot[0] + .4), float(foot[1] + .03)), paint(k(0, .8, tone * .42, .80), blur=lt * .16, mode=ATOP))
        if side:  # fade the thigh into the body so no seam shows
            y0, y1 = float(P[i, 1] - rad[i] * .10), float(P[i, 1] + rad[i] * .80); g0 = skia.GradientShader.MakeLinear([skia.Point(0, y0), skia.Point(0, y1)], [skia.Color4f(0, 0, 0, 1), skia.Color4f(0, 0, 0, .72), skia.Color4f(0, 0, 0, 0)], [0, .45, 1]); c.drawPaint(paint(shader=g0, mode=skia.BlendMode.kDstOut))
        c.restore()
    legs = []
    if g["hl"] > .015 or g["flip"] > .3: legs += [(-L / 2 + .07, hh, True, 0, .50), (-L / 2 + .07, hh, True, 1, .0)]
    if g["mid"] > .05: legs += [(-.02, (hh + hf) / 2 * g["mid"], True, 0, .16), (-.02, (hh + hf) / 2 * g["mid"], True, 1, .66)]
    if g["fl"] > .015 or g["flip"] > .3: legs += [(L / 2 - .07, hf, False, 0, .75, biped), (L / 2 - .07, hf, False, 1, .25, biped)]
    if not legless > .95:
        for q in legs:
            if q[3] == 0: leg(*q)

    # ---- things behind the body ----
    up = P + N * rad[:, None]
    if g["sail"] > .05:
        i = np.arange(26, 57, 3); w = np.sin(np.pi * (i - 24) / 35); top = up[i] + np.stack([-.05 * w, -(.10 + .62 * g["sail"]) * w], 1); c.drawPath(curve(np.vstack([up[24:58:4], top[::-1]])), paint(shader=skia.GradientShader.MakeLinear([skia.Point(0, float(top[:, 1].min())), skia.Point(0, float(up[40, 1]))], [k(.03, 1.3, 1.12, .96), k(.0, 1.1, .62)])))
        for j, z in enumerate(i): c.drawLine(float(up[z, 0]), float(up[z, 1]), float(top[j, 0]), float(top[j, 1]), paint(k(0, 1, .42, .55), stroke=.014))
    if g["plates"] > .04:
        for i in range(12, 62, 4):
            h = (.03 + .25 * g["plates"]) * math.sin(math.pi * (i - 6) / 62) ** .8; p = up[i] - N[i] * .03; w = .030 + .045 * g["plates"]; e = D[i]; tip = p + N[i] * h - e * h * .25
            c.drawPath(curve([p - e * w, p - e * w * .8 + N[i] * h * .55, tip, p + e * w * .7 + N[i] * h * .5, p + e * w]), paint(k(.05, 1.25, .66)))
    if g["fin"] > .05: p = up[42]; h = .10 + .42 * g["fin"]; c.drawPath(curve([p + (.16, .05), p + (.02, -h * .55), p + (-.20, -h), p + (-.17, -h * .45), p + (-.22, .05)]), paint(k(0, 1, .72)))
    if g["fluke"] > .05:
        p = P[0]; h = .10 + .26 * g["fluke"]; c.drawPath(curve([p + (.10, 0), p + (-.04, -h * .7), p + (-.20, -h), p + (-.12, 0), p + (-.20, h), p + (-.04, h * .7)]), paint(k(0, 1, .80)))
    if g["fluff"] > .05:
        p = P[2]; r = .045 + .10 * g["fluff"]
        for _ in range(26): a = rng.uniform(0, 6.28); q = r * rng.uniform(.1, .7); c.drawCircle(float(p[0] - r * .3 + q * math.cos(a)), float(p[1] + q * math.sin(a)), r * .42, paint(k(0, .5, rng.uniform(.95, 1.25))))
    wing = None
    if g["wing"] > .05:
        def wing(side):
            f = math.sin(ph * 1.6 - .3 * side); w = .25 + 1.15 * g["wing"]; a = up[48] + (0, .05); tip = a + np.array([-.35 * w, -w * (.25 + .75 * f)]); el = a + np.array([.12 * w, -w * (.30 + .22 * f)])
            c.drawPath(curve([a + (.05, .02), el, tip, a + np.array([-.42 * w, -w * (.05 + .38 * f)]), a + np.array([-.40 * w, -.02 * w + .02])]), paint(k(.01, .9, .62 if not side else .92)))
            for z in (.35, .65): c.drawLine(float(el[0]), float(el[1]), float(tip[0] * z + (a[0] - .42 * w) * (1 - z)), float(tip[1] * z + (a[1] - w * (.05 + .38 * f)) * (1 - z)), paint(k(0, 1, .45, .6), stroke=.014))
        wing(0)

    # ---- body, neck and head share one layer so there are no seams ----
    sn = hs * (.30 + 2.3 * g["snout"]); tilt = math.radians(4 + 3 * math.sin(2 * ph + .6) * walk - 10 * call) + (.55 * graze if nl > .15 else .3 * graze); ct, st_ = math.cos(tilt), math.sin(tilt); hp = lambda a, b: np.array([hx + a * ct - b * st_, hy + a * st_ + b * ct])
    sr = hs * (.50 - .20 * g["snout"]); jr = hs * (.24 + .26 * g["jaw"]); op = call * .5
    c.saveLayer(skia.Rect.MakeLTRB(-L / 2 - tl - .5, min(hy, hip, sho) - 1.3, hx + sn + .6, .35), None); base = paint(k())
    tube = solid_tube(P, rad); c.drawPath(tube, base)
    jp = [hp(-hs * .25, hs * .32), hp(sn * .45, hs * (.40 + op * .7)), hp(sn * .90 + hs * .30, hs * (.34 + op * 1.6))]
    c.drawPath(solid_tube(crom(jp, 12), np.linspace(jr * 1.25, jr * .52, 12)), base if not call else paint(k(0, 1, .90))); sk = crom([hp(-hs * .12, -hs * .04), hp(hs * .42, -hs * .02), hp(sn + hs * .32, hs * .14)], 18); c.drawPath(solid_tube(sk, np.interp(np.linspace(0, 1, 18), [0, .35, 1], [hs * .92, hs * .76, sr * .78])), base)
    be = g["belly"]; low = P - N * (rad * .62)[:, None]; bl = solid_tube(low[10:76], np.maximum(rad[10:76] * .52, .01)); c.drawPath(bl, paint(k(-.01, 1 - .62 * be, 1 + .34 * be, .92 * min(1, be * 1.3)), blur=R * .26, mode=ATOP))
    if be > .3: c.drawPath(solid_tube(crom([hp(-hs * .1, hs * .62), hp(sn * .6, hs * .50), hp(sn + hs * .2, hs * .46)], 8), np.linspace(hs * .34, sr * .4, 8)), paint(k(-.01, 1 - .62 * be, 1 + .34 * be, .85 * be), blur=hs * .16, mode=ATOP))
    dark = k(-.02, .85, .20, 1.)
    if g["stripes"] > .03:
        for i in range(5, 74, 4):
            a = up[i]; dp = rad[i] * (1.05 + .55 * math.sin(i * 1.7)) * (.55 + .45 * g["stripes"]); w = (.010 + .026 * rad[i] / R) * (.8 + .5 * ((i * 7) % 5) / 5); e = D[i]; m = a - N[i] * dp * .5 + e * .018 * math.sin(i); b = a - N[i] * dp + e * .035 * math.sin(i * 2.1)
            c.drawPath(curve([a + N[i] * .03 - e * w, m - e * w * 1.05, b, m + e * w * .85, a + N[i] * .03 + e * w]), paint(skia.Color4f(dark.fR, dark.fG, dark.fB, .92 * min(1, g["stripes"] * 1.2)), mode=ATOP))
        for z, y0 in ((-.28, -.92), (-.02, -.96), (.22, -.90)): p = hp(hs * z, hs * y0); q = hp(hs * (z + .06), hs * (y0 + .40)); c.drawLine(*map(float, p), *map(float, q), paint(skia.Color4f(dark.fR, dark.fG, dark.fB, .85 * g["stripes"]), stroke=hs * .10, mode=ATOP))
    if g["spots"] > .03:
        for _ in range(int(92 * g["spots"])):
            i = int(rng.integers(12, 74)); o = rng.uniform(-.55, .95); r = max(rad[i], .05) * rng.uniform(.13, .27); p = P[i] + N[i] * rad[i] * o; a0 = rng.uniform(0, 6.28); c.drawPath(curve([(p[0] + r * rng.uniform(.8, 1.2) * math.cos(a0 + z), p[1] + r * rng.uniform(.75, 1.1) * math.sin(a0 + z)) for z in np.arange(0, 6.28, .9)]), paint(k(-.035, 1.15, .52, .88 * min(1, g["spots"] * 1.3)), mode=ATOP))
    hi = P + N * (rad * .52)[:, None]; c.drawPath(curve(hi[14:78:3], False), paint(skia.Color4f(1, 1, 1, .20), blur=R * .22, stroke=R * .42, mode=ATOP)); lo = P - N * (rad * .98)[:, None]; c.drawPath(curve(lo[12:72:3], False), paint(skia.Color4f(.05, .03, .10, .34), blur=R * .20, stroke=R * .46, mode=ATOP))
    p = hp(hs * .02, -hs * .50); c.drawCircle(float(p[0]), float(p[1]), hs * .42, paint(skia.Color4f(1, 1, 1, .17), blur=hs * .28, mode=ATOP))
    if call: q = [hp(hs * .30, hs * .26), hp(sn + hs * .30, hs * (.24)), hp(sn * .9 + hs * .22, hs * (.26 + op * 1.25))]; c.drawPath(curve(q), paint(rgb(.98, .65, .32), mode=ATOP))
    else: c.drawPath(curve([hp(sn + hs * .42, hs * .33), hp(sn * .55 + hs * .2, hs * .46), hp(hs * .16, hs * .36)], False), paint(k(0, 1, .26, .75), stroke=hs * .055, mode=ATOP))
    if g["glow"] > .05:
        for i in range(16, 74, 5): p = P[i] + N[i] * rad[i] * (.25 + .3 * math.sin(i)); f = .65 + .35 * math.sin(t * 2.2 + i * .5); c.drawCircle(float(p[0]), float(p[1]), .055 * g["glow"], paint(rgb(.47, .55, 1, .55 * f * g["glow"]), blur=.035)); c.drawCircle(float(p[0]), float(p[1]), .020 * (.6 + g["glow"]), paint(rgb(.47, .22, 1, f)))
    c.restore()

    if g["fur"] > .08:
        F = g["fur"]; m = int(150 + 420 * F); I = rng.integers(8, 73, m); O = rng.choice([1., -1.], m, p=[.62, .38]) * rng.uniform(.45, 1., m); W = rng.uniform(.6, 1.1, m) * (.028 + .10 * F); B = rng.integers(0, 3, m); A = P[I] + N[I] * (rad[I] * O)[:, None]; E = A + (-D[I] * .85 + N[I] * (O * .5)[:, None] + np.array([0, .30])) * W[:, None]
        for b, v in enumerate((.74, .92, 1.10)):
            q = skia.Path()
            for z in np.nonzero(B == b)[0]: q.moveTo(float(A[z, 0]), float(A[z, 1])); q.lineTo(float(E[z, 0]), float(E[z, 1]))
            c.drawPath(q, paint(k(0, .92, v, .80), stroke=.010 + .009 * F))
    for q in legs:
        if q[3] == 1 and not legless > .95: leg(*q)
    if wing: wing(1)

    # ---- face ----
    def ear(ax, tone):
        e = hs * (.25 + 1.75 * g["ear"]); w = hs * (.20 + .16 * g["ear"] + (.42 * g["ear"] + .10) * g["earround"]); b = hp(ax, -hs * .66); fl_ = .10 * math.sin(t * 1.1 + seed) + .05 * math.sin(2 * ph) * walk; dn = np.array([-.42 - fl_, -.90]); nn = np.array([.90, -.42]); rd = .55 + .35 * g["earround"]
        o = [b - nn * w * .75, b + dn * e * .55 - nn * w * 1.0, b + dn * e - nn * w * rd * .6, b + dn * e * 1.02 + nn * w * rd * .6, b + dn * e * .5 + nn * w * .95, b + nn * w * .7]; c.drawPath(curve(o), paint(k(0, 1, tone))); ce = b + dn * e * .5; c.drawPath(curve([ce + (z - ce) * .60 for z in o]), paint(rgb(.02, .30, .80 * tone, .42)))
    if g["ear"] > .03 and g["trunk"] < .5: ear(-hs * .02, .74); ear(-hs * .34, 1.0)
    if g["horn"] > .03:
        for ax, tn in ((hs * .34, .72), (hs * .14, 1.)):
            h = hs * (.5 + 2.6 * g["horn"]); cu = g["hcurve"]; b = hp(ax, -hs * .72); q = crom([b, b + np.array([(.06 - .10 * cu) * h, -.45 * h]), b + np.array([(.10 - .52 * cu) * h, -(.88 - .16 * cu) * h]), b + np.array([(.16 - 1.05 * cu) * h, -(1.18 - .52 * cu) * h])], 18); c.drawPath(solid_tube(q, np.linspace(hs * .17, hs * .02, 18)), paint(lit(rgb(.10, .28, .84 * tn * dim))))
            for z in range(2, 13, 2): c.drawCircle(float(q[z, 0]), float(q[z, 1]), hs * .15 * (1 - z / 18), paint(skia.Color4f(.25, .18, .10, .22), stroke=hs * .03))
    nose = hp(sn + hs * .32 + sr * .42, hs * .02)
    if g["trunk"] > .05:
        T = g["trunk"]; a = hp(sn * .6 + hs * .55, hs * .10); dl = min(1.0, (-a[1]) * .92) * T; sw2 = .09 * math.sin(ph * .7 + 1); q = crom([a, a + np.array([.16, dl * .30]), a + np.array([.14 + sw2 * .5, dl * .68]), a + np.array([.24 + sw2, dl * .97])], 26); r = np.linspace(hs * .40, hs * .13, 26); c.saveLayer(None, None); c.drawPath(solid_tube(q, r), paint(k())); c.drawPath(curve(q + np.array([-hs * .16, 0]), False), paint(skia.Color4f(0, 0, 0, .24), blur=hs * .10, stroke=hs * .20, mode=ATOP))
        for z in range(3, 25, 2): c.drawLine(float(q[z, 0] - r[z]), float(q[z, 1]), float(q[z, 0] + r[z]), float(q[z, 1] + .012), paint(k(0, 1, .55, .35), stroke=.007, mode=ATOP))
        c.restore()
        if g["ear"] > .03: e = hs * (.6 + 1.2 * g["ear"]); b = hp(-hs * .42, -hs * .42); fl_ = .05 * math.sin(t * 1.7); o = [b + (0, 0), b + (-e * .35 - fl_, -e * .28), b + (-e * .95 - fl_, -e * .05), b + (-e * .92 - fl_, e * .62), b + (-e * .42, e * 1.02), b + (.02, e * .52)]; c.drawPath(curve(o), paint(k(0, 1, .90))); c.drawPath(curve(o), paint(k(0, 1, .55, .55), stroke=.016, blur=.006))
    elif g["beak"] > .05: q = [hp(sn * .55 + hs * .30, -hs * .26), hp(sn + hs * (.55 + .8 * g["beak"]), hs * .06), hp(sn + hs * (.45 + .8 * g["beak"]), hs * .40), hp(sn * .5 + hs * .26, hs * .50)]; c.drawPath(curve(q), paint(lit(rgb(.10, .80, .95 * dim, min(1, g["beak"] * 1.6)))))
    else: c.drawOval(skia.Rect.MakeXYWH(float(nose[0] - hs * .15), float(nose[1] - hs * .10), hs * .24, hs * .19), paint(k(0, .9, .17)))
    if g["tusk"] > .05:
        a = hp(sn * .5 + hs * .5, hs * .44); h = hs * 2.2 * g["tusk"]; c.drawPath(solid_tube(crom([a, a + np.array([h * .45, h * .22]), a + np.array([h * .95, -h * .12])], 12), np.linspace(hs * .12, hs * .025, 12)), paint(lit(rgb(.12, .10, .97 * dim))))
    er = hs * (.115 + .235 * g["eye"]); ec = hp(hs * .30, -hs * .26); blink = .10 if ((t * .31 + seed * .137) % 1) > .965 else 1.; c.save(); c.translate(float(ec[0]), float(ec[1])); c.rotate(math.degrees(tilt)); c.scale(1, blink)
    if g["glow"] > .3: c.drawCircle(0, 0, er * 1.9, paint(rgb(.47, .5, 1, .5 * g["glow"]), blur=er * .7))
    c.drawCircle(0, 0, er * 1.17, paint(k(0, 1, .30))); c.drawCircle(0, 0, er, paint(lit(skia.Color4f(.985 * dim, .975 * dim, .93 * dim, 1)))); c.drawCircle(er * .20, er * .05, er * .70, paint(rgb(H + .47 if S > .2 else .11, .62, .52 * max(dim, .5)))); c.drawCircle(er * .24, er * .05, er * .43, paint(skia.Color4f(.02, .02, .04, 1))); c.drawCircle(er * .02, -er * .28, er * .21, paint(skia.Color4f(1, 1, 1, .96))); c.drawCircle(er * .42, er * .32, er * .09, paint(skia.Color4f(1, 1, 1, .7)))
    c.restore(); c.restore(); at = lambda q: (x + s * facing * float(q[0]), y + s * float(q[1]))
    return dict(head=at((hx, hy)), ear=at((hx - hs * .35, hy - hs * .95)), eye=at((hx + hs * .25, hy - hs * .2)), neck=at(P[64]), back=at(P[42] + N[42] * rad[42]), belly=at(P[42] - N[42] * rad[42]), fur=at(P[34] + N[34] * rad[34] * .6), tail=at(P[8]), hip=at(P[28]), leg=at((L / 2 - .07, -hf * .45)), hind=at((-L / 2 + .07, -hh * .45)), foot=at((L / 2, 0)), side=at((P[46] + P[46] - N[46] * 0) / 2))
