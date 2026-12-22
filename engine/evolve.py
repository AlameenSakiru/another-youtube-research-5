"""A real, if simplified, evolution model. Nothing in it is scripted.

A world is a set of regions joined by migration routes. Each region holds local populations
("demes"), and every deme has heritable body traits. Traits change only through natural selection
(the measured fitness gradient) plus random drift. A new species appears when a population has been
cut off long enough to drift apart, or when a small group takes up an unused way of living.

Fitness is an energy budget: food gained, minus upkeep, minus the physical cost of the body in that
place (gravity, heat, cold, carrying armour), minus being eaten. It is a teaching model, not a
forecast: rates are compressed and only the traits below exist.
"""
import math

import numba as nb
import numpy as np

T_NAMES = ["mass", "leg", "bone", "neck", "fur", "ear", "diet", "swim", "eye", "light", "chx", "chy", "armor", "tail", "glow", "front", "stripes", "spots"]
K = len(T_NAMES); I = {n: i for i, n in enumerate(T_NAMES)}
E_NAMES = ["temp", "sun", "water", "grass", "browse", "treeh", "small", "fish", "light", "chx", "chy", "cover", "dapple", "area"]
NE = len(E_NAMES); E = {n: i for i, n in enumerate(E_NAMES)}
LO = np.array([-1.5] + [0.] * 9 + [-1., -1.] + [0.] * 6); HI = np.array([5.6] + [1.] * 17)
VAR = np.array([1.6, 1, 1, 1, 1, 1, .7, .8, 1, 1.2, 1.4, 1.4, .8, .9, .7, .7, .22, .22])


def chroma(h, s):
    return s * math.cos(2 * math.pi * h), s * math.sin(2 * math.pi * h)


def region(temp=22, sun=1., water=0., grass=1., browse=.5, treeh=2.5, small=.3, fish=0., hue=.11, sat=.45, light=.70, cover=.5, dapple=.3, area=1.):
    x, y = chroma(hue, sat); return np.array([temp, sun, water, grass, browse, treeh, small, fish, light, x, y, cover, dapple, area], float)


REGIONS = {
    "savanna": dict(temp=25, grass=1.3, browse=.45, treeh=3.2, hue=.095, sat=.62, light=.80, cover=.75, dapple=.35),
    "forest": dict(temp=22, sun=.62, grass=.35, browse=1.3, treeh=4.5, small=.5, hue=.29, sat=.52, light=.42, cover=.55, dapple=.75),
    "ice": dict(temp=-22, grass=.32, browse=.05, treeh=.6, small=.16, fish=.35, water=.2, hue=.58, sat=.06, light=.97, cover=.05, dapple=.05),
    "desert": dict(temp=37, grass=.26, browse=.16, treeh=1.6, small=.26, hue=.085, sat=.42, light=.90, cover=.05, dapple=.1),
    "tundra": dict(temp=-6, grass=.8, browse=.12, treeh=.8, small=.28, hue=.12, sat=.22, light=.66, cover=.2, dapple=.2),
    "sea": dict(temp=16, sun=.75, water=1., grass=.05, browse=0., treeh=.5, small=0., fish=1.5, hue=.56, sat=.55, light=.52, cover=.35, dapple=.3, area=1.5),
    "coast": dict(temp=19, water=.55, grass=.6, browse=.2, fish=.9, hue=.12, sat=.30, light=.78, cover=.2, dapple=.2),
    "dark": dict(temp=4, sun=.03, grass=.55, browse=.35, treeh=2., small=.45, hue=.70, sat=.45, light=.16, cover=.3, dapple=.3),
}


def make_region(kind, **k):
    return region(**{**REGIONS[kind], **k})


SPREAD, SUPPLY = 1.05, .95  # how similar in size two animals must be to compete fully; overall richness of the land
SURPLUS, HALF, TOLL = .30, .0040, .42  # share of a prey population its hunters can live on, hunting half-saturation, cost to the prey

# ---------- physics of one body in one place ----------
@nb.njit(cache=True, fastmath=True)
def body(z, e, g):
    """returns speed on land, extra upkeep caused by the body, how well it hides (0 hidden .. 1 obvious), vision"""
    m, leg, bone, neck, fur, ear, diet, swim, eye, li, cx, cy, arm, tail, glow, front, st, sp = z
    w3 = 10 ** (m / 3); L = w3 * .12 * (.35 + 1.5 * leg); temp, sun, water = e[0], e[1], e[2]; buoy = 1 - .92 * swim * water
    stress = g * buoy * w3 * (.45 + leg) / (30. * (.22 + bone) ** 1.7); cost = .55 * max(0., stress - .55) ** 2 + .10 * stress
    cost += .11 * bone + .055 * leg * leg * g ** 1.45 * buoy + .10 * neck ** 2 * g ** 1.3 * (.25 + w3 / 8) * buoy
    loss = (37. - temp) * (1 - .80 * fur) * (1 + .55 * ear + .22 * leg * (1 - swim) + .20 * neck) * w3 ** -.55 * .030 * (1 + .8 * water * swim * (1 - .5 * min(1., w3 / 7)))
    cost += .85 * max(0., loss - .55) + 1.15 * max(0., .16 - loss) * (1 + .25 * w3 / 6) + .035 * fur
    cost += .16 * arm * (.6 + .4 * g) + .055 * eye + .07 * glow + .035 * tail * tail * g * buoy + .045 * ear + .05 * (1 - front) * (1 - diet) * (.4 + w3 / 5) + .03 * (1 - front) * max(0., g - 1)
    cost += 1.3 * max(0., water - .35) * max(0., .85 - swim) + .55 * swim * max(0., .45 - water)
    v = math.sqrt(L * 9.8) * (1 - .62 * swim * (1 - water)) * (1 - .30 * arm) * (.88 + .24 * tail - .10 * tail * tail) * (1 + .15 * (1 - front) * tail * (1.9 * e[3] / (e[3] + e[4] + .25) - .95) * (1 if m < 3. else .3) - .22 * (1 - front) * (1 - tail)) / (1 + .55 * max(0., stress - .25)); v = v * (1 - water) + water * w3 ** .4 * (.7 + 2.1 * swim + .5 * tail) * 1.1
    d = math.sqrt((cx - e[9]) ** 2 + (cy - e[10]) ** 2 + 1.4 * (li - e[8]) ** 2 + .12 * (st - e[11]) ** 2 + .12 * (sp - e[12]) ** 2 + .30 * glow * max(0., .3 - sun)); seen = 1 - math.exp(-(d / .42) ** 2)
    lum = sun + .10; vis = min(.85, min(1., lum * 1.6) * (.22 + .95 * eye)) + .75 * glow * max(0., .35 - sun) * (.4 + 1.2 * eye) + .26 * ear * (1 - .8 * water) * (.12 + .88 * max(0., 1 - 2.2 * sun)) + .05 * math.sqrt(ear); return v, cost, seen * min(1., .35 + sun * 1.2), min(1., vis)


@nb.njit(cache=True, fastmath=True)
def eats(z, e, out):
    """how well this body reaches each base food: grass, tall browse, small prey, fish"""
    m, leg, neck, diet, swim = z[0], z[1], z[3], z[6], z[7]; w3 = 10 ** (m / 3); pl = max(0., 1 - diet) ** 1.35; me = diet ** 1.2; dom = 1 + .13 * (m - 1.5)
    reach = w3 * (.12 * (.35 + 1.5 * leg) + .11 * (.35 + 2.4 * neck)); land = 1 - .75 * swim * (1 - .6 * e[2])
    out[0] = pl * land * dom * (1 - .45 * max(0., leg - neck - .35)) * (1 - .30 * neck); out[1] = pl * land * dom / (1 + math.exp(-(reach - e[5]) / (.22 * e[5]))); out[2] = land * dom * (.30 + .70 * me) * math.exp(-((m - .3) / 1.25) ** 2); out[3] = dom * swim ** 1.1 * (.18 + .82 * me) + .05 * me * e[2]


@nb.njit(cache=True, fastmath=True)
def catch(mp, vp, seen_p, vis, dietp, mq, vq, seen_q, armq, watp):
    x = (mp + .10 - mq) / .78; return dietp ** 1.4 * math.exp(-x * x) / (1 + math.exp(-3.2 * (vp / (vq + .05) - .92))) * (1 - .62 * armq) * (.30 + .70 * seen_q) * (1 - .38 * seen_p) * (.25 + .75 * vis)


@nb.njit(cache=True, fastmath=True)
def fitness(z, e, g, EA, n, js, self_, Z, V, SEEN, VIS, Q, A, H, tmp):
    v, cost, seen, vis = body(z, e, g); eats(z, e, tmp); x = 0.; d0 = d1 = d2 = d3 = 0.
    for a in range(n):
        j = js[a]; u = (z[0] - Z[j, 0]) / SPREAD; w = math.exp(-u * u) * Q[j]; d0 += w * EA[j, 0]; d1 += w * EA[j, 1]; d2 += w * EA[j, 2]; d3 += w * EA[j, 3]
    u = (z[0] - 1.7) / 2.9; av = SUPPLY * math.exp(-u * u); x = av * (tmp[0] * e[3] / (.14 + d0) + tmp[1] * e[4] / (.14 + d1) + tmp[2] * e[6] / (.14 + d2) + tmp[3] * e[7] / (.14 + d3))
    diet = z[6]; risk = 0.
    for a in range(n):
        j = js[a]
        if j == self_: continue
        if diet > .12: x += catch(z[0], v, seen, vis, diet, Z[j, 0], V[j], SEEN[j], Z[j, 12], e[2]) * SURPLUS * Q[j] / (HALF + A[j])
        if Z[j, 6] > .12: risk += catch(Z[j, 0], V[j], SEEN[j], VIS[j], Z[j, 6], z[0], v, seen, z[12], e[2]) * Q[j]
    x *= (.50 + .50 * v / (v + 1.6)) * (.62 + .38 * vis); gain = 2.5 * x / (x + 1.1); return gain - 1. - cost - TOLL * risk / (HALF + A[self_])


@nb.njit(cache=True, fastmath=True)
def step(alive, sp, reg, Q, Z, env, g, dt, pace):
    """one tick: feeding, births and deaths, selection, drift"""
    ND, NR = len(alive), len(env); dW = np.zeros((ND, K)); W = np.zeros(ND); V = np.zeros(ND); SE = np.zeros(ND); VI = np.zeros(ND); A = np.zeros(ND); tmp = np.zeros(4); H = 1.1; js = np.zeros(ND, np.int64); EA = np.zeros((ND, 4))
    for r in range(NR):
        n = 0
        for d in range(ND):
            if alive[d] and reg[d] == r: js[n] = d; n += 1
        if n == 0: continue
        e = env[r]
        for a in range(n): d = js[a]; V[d], _, SE[d], VI[d] = body(Z[d], e, g); eats(Z[d], e, tmp); EA[d] = tmp
        for a in range(n):
            q = js[a]; A[q] = 0.
            for b in range(n):
                p = js[b]
                if p != q and Z[p, 6] > .12: A[q] += catch(Z[p, 0], V[p], SE[p], VI[p], Z[p, 6], Z[q, 0], V[q], SE[q], Z[q, 12], e[2]) * Q[p]
        for a in range(n):
            d = js[a]; W[d] = fitness(Z[d], e, g, EA, n, js, d, Z, V, SE, VI, Q, A, H, tmp); z = Z[d].copy()
            for k in range(K):
                h = .025; o = z[k]; z[k] = min(HI[k], o + h); u = z[k]; f1 = fitness(z, e, g, EA, n, js, d, Z, V, SE, VI, Q, A, H, tmp); z[k] = max(LO[k], o - h); l = z[k]; f0 = fitness(z, e, g, EA, n, js, d, Z, V, SE, VI, Q, A, H, tmp); z[k] = o; dW[d, k] = (f1 - f0) / max(1e-9, u - l)
    for d in range(ND):
        if not alive[d]: continue
        Q[d] *= math.exp(min(.30, max(-.55, .8 * W[d])) * dt); num = Q[d] * env[reg[d], 13] * 1.2e6 / 10 ** (.75 * Z[d, 0]); sd = .0026 * min(6., (4000. / (num + 30.)) ** .25)
        for k in range(K):
            s = pace * VAR[k] * dW[d, k]; s = .013 * math.tanh(s / .013) * (1.5 if k == 0 else 1.); Z[d, k] = min(HI[k], max(LO[k], Z[d, k] + s * dt + sd * math.sqrt(dt) * np.random.normal()))
        if num < 60. * math.exp(.7 * np.random.normal()) and (dt >= 1. or num < 25. or np.random.random() < dt): alive[d] = False
    return W


@nb.njit(cache=True)
def seed_rng(s):
    np.random.seed(s)


class World:
    """regions: list of env vectors; links: {(a, b): rate}; founders: list of (name, trait dict, regions)"""

    def __init__(self, regions, links, founders, gravity=1., seed=0, years_per_step=50000, pace=.045, max_demes=220, split_years=1.6e6, niche_rate=.012):
        self.env = np.array(regions, float); self.g = gravity; self.yps = years_per_step; self.pace = pace; self.rng = np.random.default_rng(seed); seed_rng(seed); self.seed = seed; self.split = split_years; self.niche = niche_rate
        self.links = dict(links); n = max_demes; self.alive = np.zeros(n, bool); self.sp = np.zeros(n, np.int64); self.reg = np.zeros(n, np.int64); self.Q = np.zeros(n); self.Z = np.zeros((n, K)); self.gen = np.zeros((n, 5)); self.iso = np.zeros(n); self.year = 0.; self.species = []; self.events = []; self.log = []
        for name, tr, regs in founders:
            s = self._new(name, -1, tr)
            for r in regs: self._deme(s, r, traits(tr), .05 if tr['diet'] > .5 else .40, np.zeros(5))

    def _new(self, name, parent, tr=None):
        s = len(self.species); root = s if parent < 0 else self.species[parent]["root"]; self.species.append(dict(id=s, name=name, parent=parent, born=self.year, died=None, root=root, peak=0.)); return s

    def _deme(self, s, r, z, q, gen):
        f = np.nonzero(~self.alive)[0]
        if len(f) == 0: return None
        d = f[0]; self.alive[d] = True; self.sp[d] = s; self.reg[d] = r; self.Q[d] = q; self.Z[d] = z; self.gen[d] = gen; self.iso[d] = 0.; return d

    def settle(self, name, z, region, q=.05):
        """add an outside species with a finished body to a running world"""
        s = self._new(name, -1); self._deme(s, region, np.array(z, float), q, np.zeros(5)); return s

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed); seed_rng(seed); self.seed = seed

    def number(self, d=None):
        n = self.Q * self.env[self.reg, 13] * 1.2e6 / 10 ** (.75 * self.Z[:, 0]) * self.alive; return n if d is None else n[d]

    def tick(self):
        before = {s: 1 for s in self.sp[self.alive]}; f = self.yps / 50000; step(self.alive, self.sp, self.reg, self.Q, self.Z, self.env, self.g, f, self.pace); self.year += self.yps; dt = self.yps; live = np.nonzero(self.alive)[0]
        self.gen[live] += self.rng.normal(size=(len(live), 5)) * math.sqrt(dt / 1e6) * .55; self.iso[live] += dt; at = {(self.sp[d], self.reg[d]): d for d in live}
        for (a, b), rate in self.links.items():  # migration: gene flow between relatives, colonisation of empty ground
            if rate <= 0: continue
            for s in {self.sp[d] for d in live if self.reg[d] in (a, b)}:
                p, q = at.get((s, a)), at.get((s, b))
                if p is not None and q is not None:
                    gap = np.linalg.norm(self.gen[p] - self.gen[q]) + .8 * np.linalg.norm((self.Z[p] - self.Z[q])[1:]); m = min(.5, rate) * math.exp(-(gap / .95) ** 2) * f; wp, wq = self.Q[p], self.Q[q]; mz = (self.Z[p] * wp + self.Z[q] * wq) / (wp + wq); mg = (self.gen[p] * wp + self.gen[q] * wq) / (wp + wq)
                    for x in (p, q): self.Z[x] += (mz - self.Z[x]) * m * .35; self.gen[x] += (mg - self.gen[x]) * m; self.iso[x] *= m < .012 * f
                elif (p is None) != (q is None) and self.rng.random() < rate * 1.5 * f:
                    o, r = (p, b) if p is not None else (q, a)
                    if self.Q[o] > .05: n = self._deme(s, r, self.Z[o].copy(), .012, self.gen[o].copy()); self.Q[o] *= .98; self.events.append((self.year, "reach", int(s), int(r)))
        for s in set(self.sp[self.alive]):  # isolated relatives that have drifted apart become species
            ds = [d for d in np.nonzero(self.alive)[0] if self.sp[d] == s]
            if len(ds) < 2: continue
            ds.sort(key=lambda d: -self.Q[d]); a = ds[0]
            for d in ds[1:]:
                if self.iso[d] > self.split and np.linalg.norm(self.gen[a] - self.gen[d]) + .8 * np.linalg.norm((self.Z[a] - self.Z[d])[1:]) > 1.15:
                    n = self._new(None, int(s)); self.sp[d] = n; self.events.append((self.year, "split", int(s), n, int(self.reg[d]))); break
        if self.rng.random() < self.niche * f * len(set(self.sp[self.alive])) ** .5 and self.alive.sum() < len(self.alive) - 5:  # a small group tries another way of living
            d = self.rng.choice(np.nonzero(self.alive)[0]); z = self.Z[d].copy(); j = self.rng.choice([I["diet"], I["swim"], I["neck"], I["mass"], I["leg"]], 2, replace=False); z[j] += self.rng.choice([-1, 1], 2) * self.rng.uniform(.18, .42, 2) * np.where(j == 0, 2.4, 1.); z = np.clip(z, LO, HI)
            if self.Q[d] > .04: n = self._new(None, int(self.sp[d])); k = self._deme(n, int(self.reg[d]), z, .010, self.gen[d] + self.rng.normal(size=5) * .3); self.species[n]["try"] = True; self.events.append((self.year, "branch", int(self.sp[d]), n, int(self.reg[d])))
        now = set(self.sp[self.alive]); tot = {}
        for d in np.nonzero(self.alive)[0]: tot[self.sp[d]] = tot.get(self.sp[d], 0.) + self.Q[d]
        for s, q in tot.items(): self.species[s]["peak"] = max(self.species[s]["peak"], q)
        for sp in self.species:
            if sp["died"] is None and sp["id"] not in now: sp["died"] = self.year; self.events.append((self.year, "extinct", sp["id"]))

    def snap(self):
        d = np.nonzero(self.alive)[0]; self.log.append(dict(year=self.year, sp=self.sp[d].copy(), reg=self.reg[d].copy(), Q=self.Q[d].copy(), n=self.number()[d], Z=self.Z[d].copy(), env=self.env.copy()))

    def run(self, years, every=1, change=None):
        for i in range(int(years / self.yps)):
            if change: change(self, self.year)
            self.tick()
            if i % every == 0: self.snap()
            if not self.alive.any(): break
        return self


# ---------- founders and the bridge to the drawing code ----------
def traits(t):
    z = np.array([1., .4, .4, .2, .15, .3, .1, 0., .4, .7, 0., 0., .1, .5, 0., 1., 0., 0.])
    for k, v in t.items():
        if k in I: z[I[k]] = v
    if "hue" in t: z[I["chx"]], z[I["chy"]] = chroma(t["hue"], t.get("sat", .4))
    return z


FOUNDERS = {
    "tiger": dict(mass=2.25, leg=.42, bone=.50, neck=.16, fur=.20, ear=.24, diet=.95, swim=.06, eye=.40, light=.80, hue=.078, sat=.74, armor=0, tail=.78, stripes=.95, look="tiger"),
    "wolf": dict(mass=1.6, leg=.55, bone=.34, neck=.26, fur=.50, ear=.40, diet=.88, eye=.38, light=.58, hue=.60, sat=.10, tail=.52, look="wolf"),
    "rabbit": dict(mass=.25, leg=.26, bone=.30, neck=.04, fur=.32, ear=.95, diet=.0, eye=.80, light=.72, hue=.08, sat=.28, tail=.02, front=.65, look="rabbit"),
    "goat": dict(mass=1.75, leg=.46, bone=.28, neck=.36, fur=.35, ear=.34, diet=.0, eye=.42, light=.85, hue=.10, sat=.18, armor=.25, tail=.08, look="goat"),
    "giraffe": dict(mass=2.95, leg=.90, bone=.42, neck=.95, fur=.05, ear=.38, diet=.0, eye=.45, light=.85, hue=.105, sat=.50, tail=.35, spots=1., look="giraffe"),
    "elephant": dict(mass=3.65, leg=.46, bone=.95, neck=.02, fur=.0, ear=.80, diet=.0, eye=.16, light=.60, hue=.60, sat=.10, armor=.30, tail=.30, look="elephant"),
    "lizard": dict(mass=-.6, leg=.10, bone=.24, neck=.10, fur=.0, ear=.0, diet=.42, eye=.60, light=.58, hue=.34, sat=.55, tail=.95, stripes=.3, look="lizard"),
    "crocodile": dict(mass=2.5, leg=.06, bone=.52, neck=.04, fur=.0, ear=.0, diet=.90, swim=.55, eye=.26, light=.42, hue=.27, sat=.40, armor=.40, tail=1., look="crocodile"),
}


FAMILY = {"tiger": (.068, .84, .96), "wolf": (.60, .34, .66), "goat": (.095, .10, .97), "rabbit": (.945, .34, .93), "giraffe": (.125, .72, .96), "elephant": (.49, .34, .66), "lizard": (.33, .64, .70), "crocodile": (.25, .55, .50)}


def genome_of(z, look="tiger", camo=.30):
    """body traits -> drawing genes; features the model does not simulate stay as in the ancestor.
    Colour mostly marks the family (so viewers can follow it); `camo` is how much evolved camouflage shows."""
    from creature import PRESETS, genome
    z = {n: float(z[i]) for i, n in enumerate(T_NAMES)}; b = genome(look); f = FOUNDERS[look]; w = z["mass"]; dm = w - f["mass"]; mv = lambda gene, tr, lo=0., hi=1.: float(np.clip(b[gene] + (z[tr] - traits(f)[I[tr]]), lo, hi)); sw = z["swim"]; fl = max(0., (sw - .35) / .45); fl = min(1., fl)
    leg = float(np.clip(b["hl"] + (z["leg"] - traits(f)[I["leg"]]) * 1.05, .03, 1)); fr = float(np.clip(b["fl"] / max(b["hl"], .05) * (z["front"] / f.get("front", 1.)), .12, 1.25)); g = dict(b)
    g.update(size=float(np.clip((w + 1.5) / 6, 0, 1)), girth=float(np.clip(b["girth"] + .13 * dm + .22 * (z["bone"] - traits(f)[I["bone"]]) + .12 * (z["fur"] - f.get("fur", .15)), .14, 1.)), len=float(np.clip(b["len"] + .10 * sw - .06 * (1 - z["front"]), .05, 1)), hl=leg * (1 - .45 * fl), fl=leg * fr * (1 - .3 * fl), lt=mv("lt", "bone", .06), neck=mv("neck", "neck"), fur=mv("fur", "fur") * (1 - .75 * fl), ear=mv("ear", "ear") * (1 - .85 * fl), tail=mv("tail", "tail"), tailth=float(np.clip(b["tailth"] + .45 * fl + .25 * (1 - z["front"]), 0, 1)), flip=fl, fluke=fl * .9, fin=fl * .55, posture=(1 - z["front"]) * .7, eye=mv("eye", "eye", .06), glow=z["glow"], plates=float(np.clip(b["plates"] + (z["armor"] - f.get("armor", .1)) * .9, 0, 1)), head=float(np.clip(b["head"] - .07 * dm, .22, 1)), snout=float(np.clip(b["snout"] + .25 * fl, 0, 1)), stripes=max(z["stripes"], .55 if look == "tiger" else 0.) if look == "tiger" else z["stripes"] * .55, spots=max(z["spots"], .6) if look == "giraffe" else z["spots"] * .45)
    fh, fs, fv = FAMILY[look]; ax, ay = chroma(fh, max(fs, .05)); x, y = ax * (1 - camo) + z["chx"] * camo, ay * (1 - camo) + z["chy"] * camo; g.update(hue=(math.atan2(y, x) / (2 * math.pi)) % 1, sat=min(1., math.hypot(x, y)), val=float(np.clip(fv * (1 - camo) + z["light"] * camo, .2, .98)))
    return genome(g)
