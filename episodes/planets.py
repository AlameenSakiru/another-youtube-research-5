"""The planets used in the series. One rule changes per planet; the founding animals never do."""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "engine"))
import evolve as V

R = V.make_region
CAST = ("tiger", "goat", "rabbit")

PLANETS = {  # inland test continents, so only the ocean planet has open water
    "earth": dict(gravity=1.0, style=None, globe="earth", seed=3.7, regions={
        "savanna": R("savanna"), "forest": R("forest"), "desert": R("desert"), "tundra": R("tundra")}),
    "light": dict(gravity=0.3, style="light", globe="light", seed=8.8, regions={  # weak gravity: plants grow very tall
        "savanna": R("savanna", treeh=6.5, browse=.75, hue=.85, sat=.35), "forest": R("forest", treeh=10., browse=1.5, hue=.42), "desert": R("desert", treeh=3.6)}),
    "heavy": dict(gravity=3.0, style="heavy", globe="heavy", seed=5.4, regions={  # triple gravity: thick air, low plants
        "savanna": R("savanna", treeh=1.2, temp=29, hue=.08), "forest": R("forest", treeh=1.7, temp=27), "desert": R("desert", treeh=.7, temp=40)}),
    "dark": dict(gravity=1.0, style="dark", globe="dark", seed=12.1, regions={  # no sun: life runs on glowing plants
        "savanna": R("dark", temp=2, grass=.75, small=.5), "forest": R("dark", temp=6, grass=.45, browse=.9, treeh=3.5, small=.6), "tundra": R("dark", temp=-14, grass=.4, browse=.05)}),
    "ice": dict(gravity=1.0, style=None, globe="ice", seed=9.7, regions={  # permanent deep freeze
        "tundra": R("tundra", temp=-16, grass=.7, light=.86, hue=.58, sat=.10), "ice": R("ice", temp=-34, fish=0., water=0., grass=.42)}),
    "ocean": dict(gravity=1.0, style=None, globe="ocean", seed=15.5, regions={  # almost no land
        "savanna": R("savanna", area=.30), "coast": R("coast", fish=1.1, area=1.2), "sea": R("sea")}),
}
LINKS = {("savanna", "forest"): .08, ("savanna", "desert"): .05, ("savanna", "coast"): .06, ("forest", "tundra"): .04, ("tundra", "ice"): .06, ("coast", "sea"): .06, ("savanna", "tundra"): .04}


def world(name, seed, cast=CAST, extra=None, **k):
    """a fresh copy of one planet; every animal family starts in the first region"""
    p = PLANETS[name]; reg = list(p["regions"]); links = {(reg.index(a), reg.index(b)): r for (a, b), r in LINKS.items() if a in reg and b in reg}
    f = [(n, V.FOUNDERS[n], [0]) for n in cast] + list(extra or []); w = V.World(list(p["regions"].values()), links, f, gravity=p["gravity"], seed=seed, **k); w.region_names = reg; return w
