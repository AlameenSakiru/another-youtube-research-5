"""Original music and sound effects, synthesised from scratch (no samples, no third-party audio).

Everything returns float32 stereo arrays shaped (n, 2) at SR. Scores are generated from a seed, so
each video gets its own music and any track can be reproduced exactly.
"""
import numpy as np
from scipy.signal import fftconvolve, butter, sosfilt
import soundfile as sf

SR = 48000


def _t(dur):
    return np.arange(int(dur * SR)) / SR


def _env(n, a, r, curve=1.6):
    e = np.ones(n)
    a, r = min(int(a * SR), n // 2), min(int(r * SR), n // 2)
    if a: e[:a] = np.linspace(0, 1, a) ** curve
    if r: e[-r:] *= np.linspace(1, 0, r) ** curve
    return e


def _filt(x, kind, f, order=2):
    return sosfilt(butter(order, np.clip(np.atleast_1d(f) / (SR / 2), 1e-4, .99).tolist() if kind == "bandpass"
                          else float(np.clip(f / (SR / 2), 1e-4, .99)), kind, output="sos"), x, axis=0)


def shelf(x, f=2300, gain_db=7.5):
    """lift everything above f, so small speakers still carry the melody"""
    return x + _filt(x, "highpass", f, 1) * (10 ** (gain_db / 20) - 1)


def hz(midi):
    return 440.0 * 2 ** ((midi - 69) / 12)


def stereo(x, pan=0.0):
    a = (pan + 1) * np.pi / 4
    return np.stack([x * np.cos(a), x * np.sin(a)], 1) * 1.2


_IR = {}


def reverb(x, rt=2.8, wet=.3, bright=9000):
    key = (rt, bright)
    if key not in _IR:
        rng = np.random.default_rng(11); t = _t(rt * 1.1)
        ir = rng.normal(size=(len(t), 2)) * np.exp(-6.9 * t / rt)[:, None]
        ir[:int(.012 * SR)] = 0
        ir = _filt(_filt(ir, "lowpass", bright), "highpass", 180)
        _IR[key] = ir / np.sqrt((ir ** 2).sum(0))
    ir = _IR[key]
    w = np.stack([fftconvolve(x[:, c], ir[:, c]) for c in (0, 1)], 1)
    out = w * wet; out[:len(x)] += x * (1 - wet * .5)
    return out


# ---------- instruments ----------
def pad(midi, dur, rng, bright=1100, voices=5):
    t = _t(dur); x = np.zeros((len(t), 2)); f = hz(midi)
    for v in range(voices):
        d = f * 2 ** (rng.uniform(-9, 9) / 1200); p = rng.uniform(0, 2 * np.pi)
        lfo = 1 + .0016 * np.sin(2 * np.pi * rng.uniform(.08, .22) * t + p)
        ph = 2 * np.pi * np.cumsum(d * lfo) / SR + p
        w = sum(np.sin(k * ph) / k ** 1.7 for k in range(1, 7) if d * k < 9000)
        x += stereo(w, rng.uniform(-.8, .8))
    x = _filt(x, "lowpass", bright) * (1 + .12 * np.sin(2 * np.pi * .07 * t + rng.uniform(0, 6)))[:, None]
    return x * _env(len(t), min(2.2, dur * .35), min(2.8, dur * .4))[:, None] / voices * .8


def keys(midi, dur, vel=.7, rng=None):
    """soft felt-piano / music-box tone from decaying partials"""
    t = _t(max(dur, 2.6)); f = hz(midi); x = np.zeros(len(t))
    for k in range(1, 9):
        fk = f * k * np.sqrt(1 + .00035 * k * k)
        if fk > 12000: break
        x += np.sin(2 * np.pi * fk * t) * np.exp(-t * (1.1 + .75 * k + f / 900)) * vel ** (.4 * k) / k ** 1.25
    r = rng or np.random.default_rng(int(midi * 7))
    x += _filt(r.normal(size=len(t)), "bandpass", [900, 3200]) * np.exp(-t * 90) * .05 * vel
    x[:96] *= np.linspace(0, 1, 96)
    return x * _env(len(t), 0, .5) * vel * .55


def bass(midi, dur):
    t = _t(dur); f = hz(midi)
    return (np.sin(2 * np.pi * f * t) + .28 * np.sin(4 * np.pi * f * t)) * _env(len(t), .06, .5) * .42


def strings(midi, dur, rng, bright=2400):
    t = _t(dur); f = hz(midi); x = np.zeros((len(t), 2))
    for v in range(6):
        d = f * 2 ** (rng.uniform(-12, 12) / 1200); vib = 1 + .0035 * np.sin(2 * np.pi * rng.uniform(4.6, 5.8) * t + rng.uniform(0, 6)) * np.clip(t / 1.2, 0, 1)
        ph = 2 * np.pi * np.cumsum(d * vib) / SR + rng.uniform(0, 6)
        x += stereo(sum(np.sin(k * ph) / k for k in range(1, 10) if d * k < 11000), rng.uniform(-.9, .9))
    return _filt(x, "lowpass", bright) * _env(len(t), min(.9, dur * .3), min(1.2, dur * .35))[:, None] / 6 * .55


def drum(kind, rng, vel=1.0):
    if kind == "deep":
        t = _t(1.5); x = np.sin(2 * np.pi * np.cumsum(46 + 70 * np.exp(-t * 26)) / SR) * np.exp(-t * 3.6)
        x += _filt(rng.normal(size=len(t)), "lowpass", 420) * np.exp(-t * 24) * .35
    elif kind == "tick":
        t = _t(.09); x = _filt(rng.normal(size=len(t)), "highpass", 6200) * np.exp(-t * 85) * .30
    else:  # soft tom
        t = _t(.8); x = np.sin(2 * np.pi * np.cumsum(92 + 60 * np.exp(-t * 30)) / SR) * np.exp(-t * 6.5) * .7
    return x * vel


# ---------- score ----------
MOODS = {  # root, chords as semitone stacks over the root, seconds per chord, layers
    "wonder":  (50, [(0, 7, 14, 16), (9, 16, 21, 24), (5, 12, 16, 21), (7, 14, 19, 23)], 5.2, dict(keys=.9, pad=1, bass=.8)),
    "calm":    (48, [(0, 7, 16, 23), (5, 12, 19, 21), (9, 16, 19, 24), (5, 12, 16, 23)], 6.4, dict(keys=.55, pad=1, bass=.6)),
    "tension": (45, [(0, 7, 12, 15), (0, 8, 12, 15), (1, 8, 13, 17), (0, 6, 12, 15)], 4.4, dict(pad=.9, bass=1, strings=.6, pulse=.8)),
    "loss":    (45, [(0, 7, 15, 19), (8, 15, 20, 24), (3, 10, 15, 22), (10, 17, 22, 26)], 6.0, dict(keys=.7, pad=.8, strings=.55, bass=.6)),
    "drive":   (50, [(0, 7, 12, 15), (8, 15, 20, 24), (3, 10, 15, 19), (10, 17, 22, 26)], 3.6, dict(keys=.7, pad=.7, bass=1, strings=.5, pulse=1)),
    "triumph": (48, [(5, 12, 16, 21), (7, 14, 19, 23), (9, 16, 21, 24), (0, 7, 16, 24)], 4.0, dict(keys=.8, pad=.9, strings=.9, bass=1, pulse=.8)),
}


def score(mood, dur, seed=0):
    """generate `dur` seconds of music in one of MOODS"""
    root, prog, bar, lay = MOODS[mood]; rng = np.random.default_rng([seed, sum(map(ord, mood))])
    out = np.zeros((int((dur + 6) * SR), 2)); dry = np.zeros_like(out)

    def add(buf, x, at, g=1.0, pan=0.0):
        x = x if x.ndim == 2 else stereo(x, pan); i = int(at * SR); j = min(i + len(x), len(buf))
        if i < len(buf): buf[i:j] += x[:j - i] * g
    n = int(np.ceil(dur / bar)); motif = rng.permutation(4)
    for b in range(n):
        ch = prog[b % len(prog)]; t0 = b * bar; section = (b // 4) % 4; rise = min(1, .45 + .18 * b)
        for m in ch[:3 if section == 0 else 4]: add(out, pad(root + m, bar + 2.4, rng, 850 + 550 * rise), t0, .17 * lay.get("pad", 0))
        if lay.get("bass"): add(dry, bass(root + ch[0] - 12 if root + ch[0] > 50 else root + ch[0], bar * .96), t0, .42 * lay["bass"] * rise)
        if lay.get("strings") and b >= 2:
            for m in ch[1:3]: add(out, strings(root + m + 12, bar + .8, rng), t0, .16 * lay["strings"] * rise)
        if lay.get("keys") and section != 3:
            steps = 8; 
            for s in range(steps):
                if rng.random() < (.92 if s in (0, 3) else .55 if section else .38):
                    m = ch[motif[s % 4] % len(ch)] + (12 if (s + b) % 3 else 24)
                    add(out, keys(root + m, 2.4, rng.uniform(.45, .8), rng), t0 + s * bar / steps + rng.uniform(0, .012), .34 * lay["keys"], rng.uniform(-.45, .45))
        if lay.get("pulse") and b >= 1:
            for s in range(8):
                if s in (0, 5) or (section >= 2 and s == 3): add(dry, drum("deep" if s == 0 else "tom", rng), t0 + s * bar / 8, .42 * lay["pulse"] * rise)
                if section >= 1: add(dry, drum("tick", rng, rng.uniform(.4, 1)), t0 + s * bar / 8, .30 * lay["pulse"], .3 if s % 2 else -.3)
    x = reverb(out, 3.4, .42)[:len(out)] + reverb(dry, 1.6, .16)[:len(out)]
    x = shelf(x[:int(dur * SR)]); return (x * _env(len(x), .8, min(3.5, dur * .25))[:, None]).astype(np.float32)


# ---------- effects ----------
def sfx(name, seed=0, dur=None, **k):
    rng = np.random.default_rng([seed, sum(map(ord, name))])
    if name == "whoosh":
        d = dur or .9; t = _t(d); x = rng.normal(size=(len(t), 2)); f = np.sin(np.pi * t / d) ** 2
        lo, hi = _filt(x, "lowpass", 500), _filt(x, "bandpass", [500, 3800]); y = (lo * .8 * f[:, None] + hi * (f ** 2)[:, None] * .6)
    elif name == "impact":
        d = dur or 3.5; t = _t(d); b = np.sin(2 * np.pi * np.cumsum(32 + 85 * np.exp(-t * 9)) / SR) * np.exp(-t * 1.7)
        y = stereo(b) + _filt(rng.normal(size=(len(t), 2)), "lowpass", 900) * np.exp(-t * 3.2)[:, None] * .7; y = np.tanh(y * 1.5)
    elif name == "rumble":
        d = dur or 6; t = _t(d); y = _filt(rng.normal(size=(len(t), 2)), "lowpass", 95, 4) * 3.2 * (.7 + .3 * np.sin(2 * np.pi * .9 * t))[:, None] * _env(len(t), 1.2, 1.8)[:, None]
    elif name == "chime":
        t = _t(dur or 2.4); y = sum(stereo(np.sin(2 * np.pi * hz(m) * t) * np.exp(-t * (2.2 + i)) * .35, p) for i, (m, p) in enumerate(((84, -.3), (88, .2), (91, .4))))
    elif name == "tick":
        t = _t(.05); y = stereo(np.sin(2 * np.pi * k.get("f", 1900) * t) * np.exp(-t * 120) * .5)
    elif name == "pop":
        t = _t(.16); y = stereo(np.sin(2 * np.pi * np.cumsum(k.get("f", 420) * (1 + 1.6 * t / .16)) / SR) * np.exp(-t * 26) * .7)
    elif name == "drop":  # something is lost
        t = _t(dur or 1.6); y = stereo(np.sin(2 * np.pi * np.cumsum(330 * np.exp(-t * 1.1)) / SR) * np.exp(-t * 2.4) * .6); y = reverb(y, 2.2, .4)
    elif name == "wind":
        d = dur or 8; t = _t(d); n = rng.normal(size=(len(t), 2)); g = (.55 + .45 * np.sin(2 * np.pi * .11 * t + 1) * np.sin(2 * np.pi * .043 * t))[:, None]; y = _filt(n, "bandpass", [180, 900]) * g * _env(len(t), 1.5, 1.5)[:, None] * .8
    elif name == "sea":
        d = dur or 8; t = _t(d); n = rng.normal(size=(len(t), 2)); g = (np.clip(np.sin(2 * np.pi * t / 6.5), 0, 1) ** 1.5 * .8 + .2)[:, None]; y = _filt(n, "bandpass", [240, 2600]) * g * _env(len(t), 1.2, 1.2)[:, None] * .55
    elif name == "call":  # invented animal call: gliding, breathy, size sets pitch
        size = k.get("size", .5); d = dur or (.35 + .9 * size); t = _t(d); f0 = 1500 * (1 - size) ** 2 + 110
        gl = 1 + .35 * np.sin(np.pi * t / d * rng.integers(1, 4) + rng.uniform(0, 3)) ; ph = 2 * np.pi * np.cumsum(f0 * gl) / SR
        x = sum(np.sin(h * ph) * a for h, a in ((1, 1), (2, .5), (3, .32), (4, .15))) + _filt(rng.normal(size=len(t)), "bandpass", [f0, min(9000, f0 * 5)]) * .35
        y = reverb(stereo(x * np.sin(np.pi * t / d) ** .7 * .3, rng.uniform(-.4, .4)), 1.8, .35)
    else:
        raise KeyError(name)
    return np.asarray(y, np.float32)


# ---------- mixing ----------
class Mix:
    def __init__(self, dur):
        self.n = int(dur * SR); self.music = np.zeros((self.n, 2), np.float32); self.fx = np.zeros_like(self.music); self.voice = np.zeros_like(self.music)

    def add(self, bus, x, at, gain=1.0):
        buf = getattr(self, bus); x = x if x.ndim == 2 else np.stack([x, x], 1); i = max(0, int(at * SR)); j = min(self.n, i + len(x))
        if j > i: buf[i:j] += (x[:j - i] * gain).astype(np.float32)

    def render(self, duck=.42, music=1.0, fx=1.0):
        v = np.abs(self.voice).max(1); hop = SR // 50; m = v[:len(v) // hop * hop].reshape(-1, hop).max(1) > .02
        e = np.convolve(m.astype(float), np.ones(24) / 24, "same"); g = 1 - (1 - duck) * np.clip(e * 1.8, 0, 1)
        g = np.interp(np.arange(self.n), np.arange(len(g)) * hop, g) if len(g) else np.ones(self.n)
        x = self.music * music * g[:, None] + self.fx * fx * (.55 + .45 * g)[:, None] + self.voice
        return np.tanh(x * .95).astype(np.float32)

    def save(self, path, **k):
        sf.write(path, self.render(**k), SR, subtype="PCM_16")
