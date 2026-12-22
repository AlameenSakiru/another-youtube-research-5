"""The homecoming, many times over: the champions of five planets meet Earth's own tigers.

Each repeat draws a different finished run of every planet, so the result does not hang on one lucky animal.
Usage: python homecoming.py [sets]
"""
import collections
import functools
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import planets as P
from planets import V

HERE = os.path.dirname(os.path.abspath(__file__)); T = V.I
ORDER = ["light", "heavy", "dark", "ice", "ocean"]
HOME = dict(light="savanna", heavy="savanna", dark="forest", ice="tundra", ocean="coast")  # where each visitor is set down
for _n in ["earth"] + ORDER + [q + "*" for q in ORDER]: V.FOUNDERS.setdefault(_n, dict(V.FOUNDERS["tiger"], look="tiger"))


@functools.lru_cache(400)
def state(planet, seed, my=40.):
    """what is alive on a planet at the end of one run"""
    w = P.world(planet, seed); w.run(my * 1e6, every=10 ** 9); d = np.nonzero(w.alive)[0]
    return dict(planet=planet, seed=seed, regions=w.region_names, fam=[w.species[w.species[s]["root"]]["name"] for s in w.sp[d]], sp=w.sp[d].copy(), reg=w.reg[d].copy(), Z=w.Z[d].copy(), Q=w.Q[d].copy(), n=w.number()[d])


def champion(st, least=150):
    """the heaviest tiger species that still has at least 150 animals: (traits, animals, species) or None"""
    by = collections.defaultdict(list)
    for i, f in enumerate(st["fam"]):
        if f == "tiger": by[int(st["sp"][i])].append(i)
    c = [(st["Z"][max(q, key=lambda i: st["Q"][i])], float(st["n"][q].sum()), s) for s, q in by.items()]; c = [q for q in c if q[1] >= least] or c
    return max(c, key=lambda q: q[0][0]) if c else None


def meet(earth, champs, seed, natives=True, my=3., yps=5000, n=1000, every=10 ** 9):
    """Earth as run `earth` left it, with its coast opened, plus n animals of each champion"""
    reg = dict(P.PLANETS["earth"]["regions"]); [reg.setdefault(r, V.make_region(r)) for r in ("coast", "sea")]; names = list(reg)
    links = {(names.index(a), names.index(b)): r for (a, b), r in P.LINKS.items() if a in reg and b in reg}; w = V.World(list(reg.values()), links, [], gravity=1., seed=seed, years_per_step=yps); w.region_names = names; made = {}
    for i, f in enumerate(earth["fam"]):
        if f == "tiger" and not natives: continue
        s = int(earth["sp"][i])
        if s not in made: made[s] = w._new("earth" if f == "tiger" else f, -1)
        w._deme(made[s], names.index(earth["regions"][earth["reg"][i]]), earth["Z"][i].copy(), float(earth["Q"][i]), np.zeros(5))
    for p, z in champs.items(): r = names.index(HOME[p]); w.settle(p + "*", z, r, n * 10 ** (.75 * z[0]) / (w.env[r, 13] * 1.2e6))
    w.reseed(seed); w.snap(); w.run(my * 1e6, every=every); return w


def outcome(w):
    fam = lambda s: w.species[w.species[s]["root"]]["name"]; share, last = {}, {}
    for d in np.nonzero(w.alive)[0]: f = fam(w.sp[d]); share[f] = share.get(f, 0.) + float(w.Q[d])
    for q in w.species: f = fam(q["id"]); last[f] = max(last.get(f, 0.), w.year if q["died"] is None else q["died"])
    keep = lambda f: f == "earth" or f.endswith("*"); return dict(share={k: round(v, 3) for k, v in share.items() if keep(k)}, last={k: int(v) for k, v in last.items() if keep(k)})


def one(k):
    rng = np.random.default_rng(1000 + k); ch, seeds = {}, {}
    for p in ORDER:
        while p not in ch:
            s = int(rng.integers(1, 101)); c = champion(state(p, s))
            if c is not None: ch[p], seeds[p] = c[0], s
    e = int(rng.integers(1, 101))
    while champion(state("earth", e)) is None: e = int(rng.integers(1, 101))
    seeds["earth"] = e; r = dict(seeds=seeds, kg={p: round(10 ** float(z[0]), 1) for p, z in ch.items()}); r["with"] = outcome(meet(state("earth", e), ch, k, my=10.)); r["without"] = outcome(meet(state("earth", e), ch, k, natives=False, my=10.)); return r


def table(R, key, end):
    print(f"--- Earth's tigers {'there' if key == 'with' else 'taken away'}: {len(R)} repeats, {end / 1e6:.0f} million years")
    for p in ORDER: a = [r[key]["last"].get(p + "*", 0) for r in R]; print(f"   {p:6s} alive at the end {sum(p + '*' in r[key]['share'] for r in R):3d}   last year, median {np.median(a):12,.0f}")
    print("   alive after 1 / 3 / 5 / 10 million years:", {p: tuple(sum(r[key]["last"].get(p + "*", 0) >= y for r in R) for y in (1e6, 3e6, 5e6, 9.99e6)) for p in ORDER})
    print("   visitors left:", dict(sorted(collections.Counter(sum(f.endswith('*') for f in r[key]["share"]) for r in R).items())), " biggest share:", collections.Counter(max(r[key]["share"], key=r[key]["share"].get) if r[key]["share"] else "none" for r in R).most_common())
    if key == "with": print("   first to go:", collections.Counter(min(ORDER, key=lambda p: r[key]["last"].get(p + "*", 0)) for r in R).most_common())


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 100; t = time.time()
    with ProcessPoolExecutor(4) as ex: R = list(ex.map(one, range(1, n + 1)))
    os.makedirs(f"{HERE}/data", exist_ok=True); json.dump(R, open(f"{HERE}/data/homecoming_{n}sets.json", "w"), separators=(",", ":")); table(R, "with", 10e6); table(R, "without", 10e6); print(f"{time.time() - t:.0f}s")
