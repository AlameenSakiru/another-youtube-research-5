"""Reads a finished simulation as a story: who descended from whom, what changed, who died when."""
import math

import numpy as np

import evolve as V
from creature import blend

T = V.I


def smooth(a, n):
    if n < 3 or len(a) < 3: return a
    n = min(n | 1, (len(a) - 1) | 1); k = np.hanning(n + 2)[1:-1]; k /= k.sum(); p = n // 2; b = np.pad(a, [(p, p)] + [(0, 0)] * (a.ndim - 1), mode="edge")
    return np.apply_along_axis(lambda v: np.convolve(v, k, "valid"), 0, b)


class History:
    """index of a World's log: per species, the biggest population's traits, place and numbers through time"""

    def __init__(self, w, regions=None):
        self.w, self.regions = w, regions; self.years = np.array([l["year"] for l in w.log]); self.sp = {}; tot = {}
        for i, l in enumerate(w.log):
            for s in np.unique(l["sp"]):
                d = np.nonzero(l["sp"] == s)[0]; b = d[np.argmax(l["Q"][d])]; self.sp.setdefault(int(s), []).append((i, l["Z"][b], int(l["reg"][b]), float(l["n"][d].sum()), float(l["Q"][d].sum()), tuple(int(r) for r in l["reg"][d])))
        self.alive = np.array([len(np.unique(l["sp"])) for l in w.log])

    def info(self, s): return self.w.species[s]

    def chain(self, s):
        c = [s]
        while self.w.species[c[-1]]["parent"] >= 0: c.append(self.w.species[c[-1]]["parent"])
        return c[::-1]

    def living(self, year=None):
        i = len(self.years) - 1 if year is None else int(np.searchsorted(self.years, year, "right")) - 1; l = self.w.log[max(0, i)]; q = {}
        for s, v in zip(l["sp"], l["Q"]): q[int(s)] = q.get(int(s), 0.) + float(v)
        return sorted(q, key=lambda s: -q[s])

    def at(self, s, year):
        """(traits, main region, animals alive, all regions) of a species, nearest logged moment"""
        r = self.sp[s]; i = int(np.searchsorted(self.years, year)); k = min(range(len(r)), key=lambda j: abs(r[j][0] - i)); return r[k][1], r[k][2], r[k][3], r[k][5]

    def lifetime(self, s):
        q = self.w.species[s]; return q["born"], (q["died"] if q["died"] is not None else self.w.year)

    def describe(self, s, year=None):
        """plain numbers for writing the script"""
        b, d = self.lifetime(s); z, r, n, rs = self.at(s, d if year is None else year); q = self.w.species[s]
        return dict(id=s, founder=self.w.species[q["root"]]["name"], parent=q["parent"], born=round(b / 1e6, 2), died=None if q["died"] is None else round(q["died"] / 1e6, 2), kg=float(f"{10 ** z[0]:.3g}"), region=self.regions[r] if self.regions else r, regions=[self.regions[x] if self.regions else x for x in rs], number=int(float(f"{n:.3g}")), **{t: round(float(z[T[t]]), 2) for t in ("leg", "bone", "neck", "fur", "ear", "diet", "swim", "eye", "tail", "glow", "front", "stripes")})


class Line:
    """one family line from a founder to a chosen descendant, as smooth functions of time"""

    def __init__(self, h, s, years=1.2e6):
        self.h, self.s = h, s; self.chain = h.chain(s); rows = []; born = [h.w.species[c]["born"] for c in self.chain] + [1e99]
        for k, c in enumerate(self.chain):
            for i, z, r, n, q, rs in h.sp.get(c, []):
                if born[k] <= h.years[i] < born[k + 1]: rows.append((h.years[i], z, r, n, c))
        self.y = np.array([r[0] for r in rows]); self.Z = np.array([r[1] for r in rows]); self.r = np.array([r[2] for r in rows]); self.n = np.array([r[3] for r in rows]); self.c = np.array([r[4] for r in rows])
        step = (self.y[-1] - self.y[0]) / max(1, len(self.y) - 1); self.S = smooth(self.Z, int(years / max(step, 1))); self.look = h.w.species[h.w.species[s]["root"]]["name"]; self.look = V.FOUNDERS.get(self.look, {}).get("look", self.look); self.cache = {}
        r = self.r.copy()  # ignore very short stays, so the scenery does not flicker
        i = 0
        while i < len(r):
            j = i
            while j < len(r) and r[j] == r[i]: j += 1
            if i and (self.y[min(j, len(r) - 1)] - self.y[i]) < years * .9: r[i:j] = r[i - 1]
            i = j
        self.place = r

    def traits(self, year):
        x = np.interp(year, self.y, np.arange(len(self.y))); i = min(int(x), len(self.y) - 2) if len(self.y) > 1 else 0; k = x - i; return self.S[i] * (1 - k) + self.S[min(i + 1, len(self.S) - 1)] * k

    def genome(self, year):
        x = float(np.interp(year, self.y, np.arange(len(self.y)))); s = max(1, len(self.y) // 400); a = int(x // s) * s; b = min(a + s, len(self.y) - 1)
        for i in (a, b):
            if i not in self.cache: self.cache[i] = V.genome_of(self.S[i], self.look)
        return blend(self.cache[a], self.cache[b], 0 if a == b else (x - a) / (b - a))

    def kg(self, year): return 10 ** float(self.traits(year)[0])
    def region(self, year): return int(self.place[min(len(self.y) - 1, int(np.searchsorted(self.y, year)))])
    def species(self, year): return int(self.c[min(len(self.y) - 1, int(np.searchsorted(self.y, year, "right")) - 1)])
    def number(self, year): return float(np.interp(year, self.y, self.n))


def tree(h, keep_years=1.5e6, roots=None, max_species=60):
    """tidy family tree: list of dicts with parent, born, died and a vertical slot 0..1"""
    w = h.w; ok = {}
    for q in w.species:
        b, d = h.lifetime(q["id"]); ok[q["id"]] = (d - b, q)
    alive = {q["id"] for q in w.species if q["died"] is None}; need = set()
    cand = sorted([s for s in ok if (roots is None or w.species[w.species[s]["root"]]["name"] in roots) and (ok[s][0] >= keep_years or s in alive)], key=lambda s: (-(s in alive), -ok[s][0] * (w.species[s]["peak"] + .02)))
    for s in cand:
        c = h.chain(s)
        if len(need | set(c)) <= max_species: need |= set(c)
    kids = {s: sorted([k for k in need if w.species[k]["parent"] == s], key=lambda k: -w.species[k]["born"]) for s in need}; order = []

    def walk(s):
        ks = kids[s]; half = [k for i, k in enumerate(ks) if i % 2 == 0]; rest = [k for i, k in enumerate(ks) if i % 2]
        for k in half: walk(k)
        order.append(s)
        for k in reversed(rest): walk(k)
    for s in [s for s in need if w.species[s]["parent"] < 0]: walk(s)
    n = max(1, len(order) - 1); return [dict(id=s, parent=w.species[s]["parent"], born=h.lifetime(s)[0], died=w.species[s]["died"], end=h.lifetime(s)[1], y=i / n, founder=w.species[w.species[s]["root"]]["name"]) for i, s in enumerate(order)]
