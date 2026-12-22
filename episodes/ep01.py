"""Episode 1: tigers evolve on five planets, then one champion from each is brought to Earth."""
import functools
import os
import sys

import numpy as np

import planets as P
from planets import V

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
import story as S

MY = 40.
RUNS = dict(earth=1, light=82, heavy=32, dark=15, ice=8, ocean=70)  # the filmed run of each planet, out of 100
ORDER = ["light", "heavy", "dark", "ice", "ocean"]
PL = ["earth"] + ORDER
for _n in PL + [q + "*" for q in ORDER]: V.FOUNDERS[_n] = dict(V.FOUNDERS["tiger"], look="tiger")


@functools.lru_cache(8)
def hist(planet):
    w = P.world(planet, RUNS[planet]); w.run(MY * 1e6, every=1); return S.History(w, w.region_names)


def family(h, s): return h.info(h.info(s)["root"])["name"]


def tigers(h, year=None): return [s for s in h.living(year) if family(h, s) == "tiger"]


def champion(planet):
    """the heaviest tiger species with at least 150 animals at the end; hunters first, except where plant-eating won"""
    h = hist(planet); y = h.years[-1]; c = [(s, *h.at(s, y)) for s in tigers(h)]; c = [q for q in c if q[3] >= 150] or c; veg = planet == "light"; c = [q for q in c if (q[1][V.I["diet"]] < .3) == veg] or c; return max(c, key=lambda q: q[1][0])


HOME = dict(light="savanna", heavy="savanna", dark="forest", ice="tundra", ocean="coast")  # where each visitor is set down on Earth


def host(planet, seed, yps=2000, extra=()):
    """a planet as it stands after 40 million years, ready for visitors; its own tigers are called by the planet's name"""
    h = hist(planet); w0 = h.w; reg = dict(P.PLANETS[planet]["regions"])
    for r in extra: reg.setdefault(r, V.make_region(r))
    names = list(reg); links = {(names.index(a), names.index(b)): r for (a, b), r in P.LINKS.items() if a in reg and b in reg}
    w = V.World(list(reg.values()), links, [], gravity=P.PLANETS[planet]["gravity"], seed=seed, years_per_step=yps); w.region_names = names; l = w0.log[-1]; made = {}
    for sp, r, z, q in zip(l["sp"], l["reg"], l["Z"], l["Q"]):
        f = w0.species[w0.species[int(sp)]["root"]]["name"]; f = planet if f == "tiger" else f; k = int(sp)
        if k not in made: made[k] = w._new(f, -1)
        w._deme(made[k], names.index(w0.region_names[int(r)]), z.copy(), float(q), np.zeros(5))
    w.reseed(seed); return w


def arrive(w, planet, n=None, region=None, q=.05):
    """set one planet's champion down; `n` animals if given, else enough to use the share q of the region's food"""
    s, z, r, num, rs = champion(planet); R = region or HOME[planet]; R = R if R in w.region_names else w.region_names[0]; k = w.region_names.index(R); q = q if n is None else n * 10 ** (.75 * z[0]) / (w.env[k, 13] * 1.2e6); return w.settle(planet + "*", z, k, q)


def reunion(seed, my=3., every=5, yps=2000, extra=("coast", "sea"), q=.05, n=1000, natives=True):
    """1,000 of each champion on Earth; natives=False takes Earth's own tigers away first"""
    w = host("earth", seed, yps, extra)
    if not natives: w.alive &= np.array([w.species[s]["name"] != "earth" for s in w.sp])
    for p in ORDER: arrive(w, p, n, q=q)
    w.reseed(seed); w.snap(); w.run(my * 1e6, every=every); return w


def result(w):
    al = np.nonzero(w.alive)[0]; Q, last = {}, {}
    for d in al: f = w.species[w.species[w.sp[d]]["root"]]["name"]; Q[f] = Q.get(f, 0.) + float(w.Q[d])
    for q in w.species:
        f = w.species[q["root"]]["name"]
        if f.endswith("*") or f in PL: last[f] = max(last.get(f, 0.), (w.year if q["died"] is None else q["died"]) / 1e6)
    return dict(Q={k: round(v, 3) for k, v in Q.items() if k.endswith("*") or k in PL}, last={k: round(v, 3) for k, v in last.items()})
