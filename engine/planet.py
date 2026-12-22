"""Ray-shaded procedural planets: fractal continents, climate bands, ice caps, clouds, city-free night side.
Everything is computed from a seed, so each planet is original and can be reproduced."""
import math

import numba as nb
import numpy as np


@nb.njit(fastmath=True, cache=True)
def h3(x, y, z):
    n = (x * 374761393 + y * 668265263 + z * 2147483647) & 0xffffffff; n = ((n ^ (n >> 13)) * 1274126177) & 0xffffffff
    return ((n ^ (n >> 16)) & 0xffffff) / 16777215.0


@nb.njit(fastmath=True, cache=True)
def vn(x, y, z):
    xi = int(np.floor(x)); yi = int(np.floor(y)); zi = int(np.floor(z)); xf = x - xi; yf = y - yi; zf = z - zi
    u = xf * xf * xf * (xf * (xf * 6 - 15) + 10); v = yf * yf * yf * (yf * (yf * 6 - 15) + 10); w = zf * zf * zf * (zf * (zf * 6 - 15) + 10)
    def l(a, b, t): return a + (b - a) * t
    a = l(l(h3(xi, yi, zi), h3(xi + 1, yi, zi), u), l(h3(xi, yi + 1, zi), h3(xi + 1, yi + 1, zi), u), v)
    b = l(l(h3(xi, yi, zi + 1), h3(xi + 1, yi, zi + 1), u), l(h3(xi, yi + 1, zi + 1), h3(xi + 1, yi + 1, zi + 1), u), v); return l(a, b, w)


@nb.njit(fastmath=True, cache=True)
def fbm(x, y, z, o):
    s = 0.0; a = 0.5
    for _ in range(o): s += a * vn(x, y, z); x = x * 2.03 + 17.1; y = y * 2.03 + 31.7; z = z * 2.03 + 11.3; a *= 0.5
    return s


@nb.njit(parallel=True, fastmath=True, cache=True)
def maps(W, H, seed):
    ht = np.empty((H, W), np.float32); cl = np.empty((H, W), np.float32)
    for j in nb.prange(H):
        th = np.pi * (j + .5) / H; st = np.sin(th); ct = np.cos(th)
        for i in range(W):
            ph = 2 * np.pi * (i + .5) / W; x = st * np.cos(ph); y = ct; z = st * np.sin(ph); q = fbm(x * 1.7 + seed, y * 1.7, z * 1.7, 4)
            ht[j, i] = fbm(x * 2.1 + seed + q * 1.6, y * 2.1 + q * 1.2, z * 2.1, 9); r = fbm(x * 3 + 9 + seed, y * 6, z * 3, 4); cl[j, i] = fbm(x * 4 + r * 3, y * 7 + r * 2, z * 4 + seed, 7)
    return ht, cl


@nb.njit(parallel=True, fastmath=True, cache=True)
def shade(W, H, ht, cl, rot, crot, sea, cx, cy, R, sun, p, veg, ocean, sand, air, out):
    """p = [cold, cloud, sun strength, lava, stars, atmosphere, ambient]"""
    TH, TW = ht.shape; cold, cloud, power, lava, stars, atm, amb = p[0], p[1], p[2], p[3], p[4], p[5], p[6]
    for j in nb.prange(H):
        for i in range(W):
            dx = (i - cx) / R; dy = (j - cy) / R; r2 = dx * dx + dy * dy; r = 0.003; g = 0.004; b = 0.010
            if stars > 0 and r2 > 1:
                s = h3(i // 2, j // 2, 7)
                if s > 0.9988: k = (s - 0.9988) / 0.0012 * stars * (.6 if (i + j) & 1 else 1.); r += k * .8; g += k * .82; b += k * .95
            if r2 < 1.0:
                nz = np.sqrt(1 - r2); nx = dx; ny = -dy; lon = np.arctan2(nx, nz) + rot; lat = np.arcsin(min(1., max(-1., ny))); u = (lon / (2 * np.pi)) % 1.0 * TW; v = (0.5 - lat / np.pi) * TH
                ui = int(u) % TW; vi = min(max(int(v), 1), TH - 2); fu = u - int(u); fv = min(1., max(0., v - vi)); u1 = (ui + 1) % TW
                e = (ht[vi, ui] * (1 - fu) + ht[vi, u1] * fu) * (1 - fv) + (ht[vi + 1, ui] * (1 - fu) + ht[vi + 1, u1] * fu) * fv
                gx = (ht[vi, u1] - ht[vi, ui - 1]) * TW / 900.0; gy = (ht[vi + 1, ui] - ht[vi - 1, ui]) * TH / 450.0; land = e > sea; a = abs(lat) / 1.57; ice = 0.80 - cold; hot = 0.; edge = ice + .05 + (cl[vi, (ui * 2) % TW] - .5) * .42 + (e - sea) * .25
                if land:
                    t = (e - sea) * 5.5
                    if a > ice - t * 0.25: cr, cg, cb = .90, .94, .98
                    elif t > 1.05: cr, cg, cb = .52, .47, .42
                    else:
                        d = 0.5 + 0.5 * np.cos(a * 7.0); d = min(1., max(0., d + (e * 40. % 1. - .5) * .10)); w = 1 - t * .25; cr = (veg[0] * (1 - d) + sand[0] * d) * w + .08 * t; cg = (veg[1] * (1 - d) + sand[1] * d) * w + .06 * t; cb = (veg[2] * (1 - d) + sand[2] * d) * w + .05 * t
                        if t < .05: cr = cr * .6 + sand[0] * .4; cg = cg * .6 + sand[1] * .4; cb = cb * .6 + sand[2] * .4
                    bx = nx - gx * 1.4 * nz; by = ny + gy * 1.4; bz = nz + gx * 1.4 * nx
                else:
                    t = min((sea - e) * 7, 1.0); cr = ocean[0] * (1 - .3 * t); cg = ocean[1] * (1.15 - .75 * t); cb = ocean[2] * (1.15 - .55 * t); bx, by, bz = nx, ny, nz
                    if a > edge: q = min(1., (a - edge) * 14.); cr = cr * (1 - q) + .82 * q; cg = cg * (1 - q) + .89 * q; cb = cb * (1 - q) + .95 * q
                if lava > 0: q = abs((e - sea) * 26. % 1. - .5); hot = lava * max(0., 1 - q * 9.) * (1. if land else .25)
                il = 1 / np.sqrt(bx * bx + by * by + bz * bz); dif = max(0.0, (bx * sun[0] + by * sun[1] + bz * sun[2]) * il); geo = nx * sun[0] + ny * sun[1] + nz * sun[2]; day = min(max(geo * 5 + .35, 0.0), 1.0)
                cu = (ui + crot * TW) % TW; c0 = int(cu); cf = cu - c0; c1 = (c0 + 1) % TW; c = cl[vi, c0] * (1 - cf) + cl[vi, c1] * cf; c = min(max((c - .62 + .24 * cloud) * 5.0, 0.0), 1.0) * .90 * min(1., cloud * 3)
                L = amb + 1.18 * dif * day * power; r = cr * L; g = cg * L; b = cb * L
                if not land and a <= edge: hx = sun[0]; hy = sun[1]; hz = sun[2] + 1; hl = 1 / np.sqrt(hx * hx + hy * hy + hz * hz); sp = max(0.0, (nx * hx + ny * hy + nz * hz) * hl) ** 90 * power; r += sp * .8 * day; g += sp * .75 * day; b += sp * .6 * day
                Lc = amb + 1.1 * max(0.0, geo) * power; r = r * (1 - c) + c * Lc; g = g * (1 - c) + c * Lc; b = b * (1 - c) + c * Lc; r += hot * 1.5 * (1 - c * .7); g += hot * .42 * (1 - c * .7); b += hot * .06
                f = (1 - nz) ** 2.6 * (day * power + amb * .8) * atm; r += air[0] * f; g += air[1] * f; b += air[2] * f; ed = min(1.0, (1 - np.sqrt(r2)) * R); r = r * ed + .003 * (1 - ed); g = g * ed + .004 * (1 - ed); b = b * ed + .010 * (1 - ed)
            else: d = np.sqrt(r2) - 1; day = min(max((dx * sun[0] - dy * sun[1]) * 1.2 + .55, 0.0), 1.0); f = np.exp(-d * 22) * (day * power + amb * .5) * .75 * atm; r += air[0] * f; g += air[1] * f; b += air[2] * f
            for k, vv in ((0, r), (1, g), (2, b)): vv = vv / (1 + vv * .25) * 1.18; out[j, i, k] = np.uint8(min(max(vv, 0.0), 1.0) ** (1 / 2.2) * 255)
            out[j, i, 3] = 255


KINDS = {
    "earth": dict(),
    "heavy": dict(veg=(.34, .30, .08), sand=(.62, .36, .16), ocean=(.05, .16, .24), air=(.95, .50, .22), cloud=.72, sea=.48),
    "light": dict(veg=(.22, .46, .34), sand=(.72, .62, .50), ocean=(.10, .26, .48), air=(.42, .55, 1.1), cloud=.30, sea=.55),
    "dark": dict(veg=(.10, .14, .20), sand=(.16, .16, .22), ocean=(.02, .06, .14), air=(.16, .20, .55), sun=.10, amb=.045, cloud=.35, cold=.20),
    "ice": dict(cold=.62, veg=(.40, .46, .44), sand=(.60, .62, .62), ocean=(.05, .24, .42), air=(.42, .72, 1.15), cloud=.45, sea=.50),
    "ocean": dict(sea=.955, ocean=(.02, .20, .46), cloud=.62),
    "desert": dict(sea=.20, veg=(.50, .30, .12), sand=(.80, .50, .24), ocean=(.10, .22, .30), air=(.95, .62, .40), cloud=.16, cold=-.25),
    "volcanic": dict(veg=(.10, .07, .06), sand=(.18, .10, .08), ocean=(.10, .04, .03), air=(1.0, .30, .12), lava=1., cloud=.34, cold=-.4, sun=.75),
    "alien": dict(veg=(.42, .12, .36), sand=(.86, .52, .56), ocean=(.10, .30, .40), air=(.80, .45, 1.0), cloud=.40),
}


class Planet:
    def __init__(self, kind="earth", seed=3.7, size=4096, **over):
        k = dict(sea=.62, cold=0., cloud=.50, sun=1., lava=0., stars=1., atm=1., amb=.028, veg=(.13, .34, .10), ocean=(.03, .20, .42), sand=(.66, .55, .30), air=(.25, .55, 1.1)); k.update(KINDS[kind]); k.update(over); self.k = k
        self.ht, self.cl = maps(size, size // 2, float(seed)); self.q = np.sort(self.ht[:: 8, :: 8].ravel())

    def set(self, **k):
        self.k.update(k)

    def frame(self, W, H, rot, cx, cy, R, sun=(-.62, .38, .69), crot=None):
        k = self.k; s = np.array(sun, float); s /= np.linalg.norm(s); out = np.empty((H, W, 4), np.uint8); sea = float(self.q[int(min(.9999, max(0., k["sea"])) * (len(self.q) - 1))])
        shade(W, H, self.ht, self.cl, rot, (rot * .012 if crot is None else crot), sea, cx, cy, R, s, np.array([k["cold"], k["cloud"], k["sun"], k["lava"], k["stars"], k["atm"], k["amb"]], float), np.array(k["veg"], float), np.array(k["ocean"], float), np.array(k["sand"], float), np.array(k["air"], float), out); return out

    @staticmethod
    def spot(lat, lon, rot, cx, cy, R):
        """screen position of a place on the globe; third value is 1 facing us, 0 at the rim, negative behind"""
        la, lo = math.radians(lat), math.radians(lon) - rot; return cx + R * math.cos(la) * math.sin(lo), cy - R * math.sin(la), math.cos(la) * math.cos(lo)
