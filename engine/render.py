"""Turns a list of shots into a finished video using every core.

A shot is any object with `dur` (seconds), an optional `setup(W, H)` that runs once per worker, and
`draw(c, t)` that paints one moment on a skia canvas. Shots overlap by `fade` seconds and dissolve.
"""
import math
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ProcessPoolExecutor

os.environ.setdefault("NUMBA_NUM_THREADS", "1")
import numpy as np
import skia

SHOTS, CFG = None, {}


def load(factory, args):
    """import `module:function` in the worker, so shots are rebuilt there instead of being pickled"""
    m, f = factory.split(":"); return getattr(__import__(m), f)(*args)


def starts(shots, fade):
    s, out = 0., []
    for q in shots: out.append(s); s += q.dur - getattr(q, "fade", fade)
    return out, s + getattr(shots[-1], "fade", fade)


class Film:
    """paints the film at any time; keeps only the shots it needs in memory"""

    def __init__(self, shots, W, H, fade=.45, overlay=None):
        m = sys.modules.get("scenes"); m and m.FRAME.__setitem__(slice(None), [W, H]); self.shots, self.W, self.H, self.fade, self.overlay = shots, W, H, fade, overlay; self.at, self.total = starts(shots, fade); self.ready = {}

    def _get(self, i):
        if i not in self.ready:
            for j in [j for j in self.ready if j < i - 1]: self.shots[j].__dict__.clear() if getattr(self.shots[j], "heavy", False) else None; self.ready.pop(j)
            if hasattr(self.shots[i], "setup"): self.shots[i].setup(self.W, self.H)
            self.ready[i] = True
        return self.shots[i]

    def draw(self, c, t):
        live = [i for i, s in enumerate(self.at) if s <= t < s + self.shots[i].dur] or [len(self.shots) - 1]
        for n, i in enumerate(live):
            u = min(t - self.at[i], self.shots[i].dur - 1e-4); s = self._get(i)
            if n == 0: s.draw(c, u)
            else: k = min(1., u / max(1e-6, getattr(self.shots[i - 1], "fade", self.fade))); k = k * k * (3 - 2 * k); c.saveLayer(None, skia.Paint(Alphaf=k)); s.draw(c, u); c.restore()
        if self.overlay: self.overlay(c, t)


def _part(a):
    factory, args, path, k, f0, f1, W, H, fps, fade, crf, preset = a; shots = load(factory, args); shots, over = shots if isinstance(shots, tuple) else (shots, None); film = Film(shots, W, H, fade, over)
    ff = subprocess.Popen(["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgba", "-s", f"{W}x{H}", "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", preset, "-crf", str(crf), "-pix_fmt", "yuv420p", "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", "-vf", "scale=out_color_matrix=bt709:out_range=tv", "-threads", "1", "-g", str(fps * 2), path], stdin=subprocess.PIPE)
    buf = np.zeros((H, W, 4), np.uint8); sf = skia.Surface(buf, colorType=skia.kRGBA_8888_ColorType); c = sf.getCanvas()
    for f in range(f0, f1): c.save(); film.draw(c, f / fps); c.restore(); sf.flushAndSubmit(); ff.stdin.write(buf.data)
    ff.stdin.close(); r = ff.wait(); assert r == 0, f"ffmpeg failed on part {k}"; return k, path


def render(factory, args, out, audio=None, W=1920, H=1080, fps=30, fade=.45, crf=17, preset="veryfast", workers=4, span=None, chunk=6.):
    """factory: 'module:function' returning the shots (or (shots, overlay)); span=(t0, t1) renders only a part"""
    shots = load(factory, args); shots = shots[0] if isinstance(shots, tuple) else shots; _, total = starts(shots, fade); t0, t1 = span or (0., total); F0, F1 = round(t0 * fps), round(t1 * fps); n = max(1, math.ceil((F1 - F0) / (chunk * fps))); e = np.linspace(F0, F1, n + 1).astype(int); T = time.time()
    with tempfile.TemporaryDirectory(dir=os.path.dirname(os.path.abspath(out))) as d:
        jobs = [(factory, args, f"{d}/{k:05d}.mp4", k, int(e[k]), int(e[k + 1]), W, H, fps, fade, crf, preset) for k in range(n)]; parts = [None] * n
        with ProcessPoolExecutor(workers) as ex:
            for z, (k, p) in enumerate(ex.map(_part, jobs)): parts[k] = p; (z % 10 == 9 or z == n - 1) and print(f"  {z + 1}/{n} parts, {time.time() - T:.0f}s", flush=True)
        open(f"{d}/l.txt", "w").write("".join(f"file '{p}'\n" for p in parts)); cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", f"{d}/l.txt"]
        if audio: cmd += ["-ss", f"{t0}", "-t", f"{t1 - t0}", "-i", audio, "-map", "0:v", "-map", "1:a", "-c:a", "aac", "-b:a", "256k"]
        subprocess.run(cmd + ["-c:v", "copy", "-movflags", "+faststart", out], check=True)
    print(f"{out}: {(F1 - F0) / fps:.1f}s of video in {time.time() - T:.0f}s"); return out


def still(factory, args, t, out, W=1920, H=1080, fade=.45):
    shots = load(factory, args); shots, over = shots if isinstance(shots, tuple) else (shots, None); f = Film(shots, W, H, fade, over); sf = skia.Surface(W, H); f.draw(sf.getCanvas(), t); sf.makeImageSnapshot().save(out, skia.kPNG); return out
