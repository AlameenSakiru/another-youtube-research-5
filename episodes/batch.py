"""Runs every planet many times and records what became of one family. Usage: python batch.py [runs] [million years] [family]"""
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

import planets as P
from planets import V

HERE = os.path.dirname(os.path.abspath(__file__)); I = V.I


def summary(w, fam):
    """facts about one family in a finished run (needs w.log)"""
    roots = {q["id"]: w.species[q["root"]]["name"] for q in w.species}; al = np.nonzero(w.alive)[0]; Q = {}; n = w.number()
    for d in al:
        if roots[w.sp[d]] == fam: Q[int(w.sp[d])] = Q.get(int(w.sp[d]), 0.) + float(w.Q[d])
    sp = []
    for s in sorted(Q, key=lambda s: -Q[s]):
        d = max([d for d in al if w.sp[d] == s], key=lambda d: w.Q[d]); z = w.Z[d]; sp.append(dict(id=s, kg=round(10 ** float(z[0]), 3), region=w.region_names[w.reg[d]], number=int(n[[d for d in al if w.sp[d] == s]].sum()), share=round(Q[s], 3), **{k: round(float(z[I[k]]), 2) for k in ("leg", "bone", "neck", "fur", "ear", "diet", "swim", "eye", "glow", "front", "armor", "tail")}))
    pop = []; big = (0, 0, 0); 
    for l in w.log:
        m = np.array([roots[int(s)] == fam for s in l["sp"]]); pop.append((float(l["n"][m].sum()) if m.any() else 0., l["year"]))
        if m.any(): k = np.argmax(np.where(m, l["Z"][:, 0], -9)); big = max(big, (float(10 ** l["Z"][k, 0]), l["year"] / 1e6, int(l["sp"][k])))
    lo = min([p for p in pop if p[0] > 0] or [(0, 0)]); died = None if sp else max(q["died"] for q in w.species if roots[q["id"]] == fam) / 1e6
    return dict(alive=len(sp), ever=sum(r == fam for r in roots.values()), died=died, species=sp, low=(int(lo[0]), round(lo[1] / 1e6, 2)), biggest=(round(big[0], 1), round(big[1], 2), big[2]), others={f: len({int(w.sp[d]) for d in al if roots[w.sp[d]] == f}) for f in set(roots.values())})


def one(a):
    name, seed, my, fam, cast = a; w = P.world(name, seed, cast); w.run(my * 1e6, every=4); return name, seed, summary(w, fam)


def batch(names, runs, my=40., fam="tiger", cast=P.CAST, workers=4):
    one((names[0], 0, .2, fam, cast))
    with ProcessPoolExecutor(workers) as ex: r = list(ex.map(one, [(n, s, my, fam, cast) for n in names for s in range(1, runs + 1)], chunksize=5))
    return {n: {s: o for m, s, o in r if m == n} for n in names}


if __name__ == "__main__":
    runs = int(sys.argv[1]) if len(sys.argv) > 1 else 100; my = float(sys.argv[2]) if len(sys.argv) > 2 else 40.; fam = sys.argv[3] if len(sys.argv) > 3 else "tiger"; t = time.time(); R = batch(list(P.PLANETS), runs, my, fam)
    os.makedirs(f"{HERE}/data", exist_ok=True); json.dump(R, open(f"{HERE}/data/{fam}_{int(my)}my_{runs}runs.json", "w"), separators=(",", ":")); print(f"{runs} runs per planet, {time.time() - t:.0f}s")
    for n, r in R.items():
        ok = [o for o in r.values() if o["alive"]]; veg = [s for s, o in r.items() if any(q["diet"] < .3 for q in o["species"])]; kg = [q["kg"] for o in ok for q in o["species"][:1]]; dead = [o["died"] for o in r.values() if o["died"]]
        print(f"{n:6s} survive {len(ok):3d}/{runs}  species alive {np.mean([o['alive'] for o in ok]):.1f} ever {np.mean([o['ever'] for o in r.values()]):.0f}  turned plant-eater in {len(veg)} runs  median top weight {np.median(kg):.1f} kg  extinctions median {np.median(dead) if dead else 0:.1f} My  biggest ever {max(o['biggest'] for o in r.values())}")
