"""Has the edit damaged the photo? Measured against the same photo with no edit. It never says whether it looks good.

Each line names what went wrong, how much, the limit, and the slider that causes most of it. The limits come from the
slider ladder in docs/specs/2026-12-26-darkroom-design.md: each is set where the damage starts to show at normal viewing size.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from wonhee.darkroom import engine as E
from wonhee.darkroom import raw
from wonhee.darkroom.recipe import DEFAULTS, SLIDERS, Recipe

SIDE = 1000
F = np.float32
# what each measure may add over the unedited photo, and which sliders can cause it
LIMITS: dict[str, tuple[float, str, tuple[str, ...]]] = {
    "blown": (1.5, "% of the frame newly pure white", ("exposure", "whites", "contrast", "highlights", "curve", "curve_highlights", "curve_lights", "bloom", "mist", "dehaze")),
    "crushed": (6.0, "% of the frame newly pure black", ("blacks", "dehaze", "contrast", "shadows", "exposure", "curve", "curve_shadows", "curve_darks", "vignette")),
    "colour": (1.5, "% of the frame where a colour hit its limit and lost its shading", ("saturation", "vibrance", "mixer", "grade", "dehaze", "exposure", "whites", "contrast", "temp", "tint", "curve", "curve_highlights", "curve_lights", "vignette")),
    "halo": (0.16, "stops of false glow or dark rim along edges", ("clarity", "highlights", "shadows", "dehaze", "texture", "sharpen")),
    "noise": (2.2, "levels of grain-like noise added in the smooth parts, at 1:1", ("shadows", "exposure", "blacks", "texture", "clarity", "sharpen", "dehaze", "contrast", "curve", "curve_shadows", "curve_darks", "vignette")),
    "plastic": (42.0, "% of the fine detail smoothed away, at 1:1", ("nr_luma", "texture", "mist", "bloom", "split")),
    "cast": (14.0, "Lab units the greys moved", ("temp", "tint", "grade", "curve_r", "curve_g", "curve_b")),
}


@dataclass
class Finding:
    what: str
    value: float
    limit: float
    text: str
    pull: str = ""  # the setting to pull back

    def line(self) -> str:
        return f"{self.what}: {self.value:.3g} {self.text} (limit {self.limit:g})" + (f"; pull back {self.pull}" if self.pull else "")


def _lab(s: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(s.astype(F) / 255, cv2.COLOR_RGB2LAB)


def _tiles(session: E.Session) -> list[tuple[int, int, int, int]]:
    """1:1 windows to judge grain and detail: two of the smoothest areas and two of the most detailed."""
    key = ("check", "tiles")
    if key in session._masks:
        return session._masks[key]
    a = session._pyramid("clean", session.fit(600))
    y = raw.linear_to_srgb(np.clip(E.luma(a) * 2 ** (session.photo.ev + (E.K["base_ev"] if session.photo.scene else 0)), 0, 1)).astype(F)
    W, H = session.photo.size
    k = W / y.shape[1]
    n = max(4, round(256 / k))
    sd = np.sqrt(np.maximum(cv2.blur(y * y, (n, n)) - cv2.blur(y, (n, n)) ** 2, 0))
    m = cv2.blur(y, (n, n))
    pad = n // 2 + 1
    ok = np.zeros(y.shape, bool)
    ok[pad:-pad, pad:-pad] = True
    out = []
    for score in (np.where(ok & (m > 0.06) & (m < 0.7), sd, 9), np.where(ok & (m > 0.15) & (m < 0.85), -sd, 9)):
        score = score.copy()
        for _ in range(2):
            i, j = np.unravel_index(np.argmin(score), score.shape)
            if score[i, j] >= 9:
                i, j = y.shape[0] // 2, y.shape[1] // 2
            x0, y0 = int(np.clip(j * k - 128, 0, max(0, W - 256))), int(np.clip(i * k - 128, 0, max(0, H - 256)))
            out.append((x0, y0, min(W, x0 + 256), min(H, y0 + 256)))
            score[max(0, i - 2 * n):i + 2 * n, max(0, j - 2 * n):j + 2 * n] = 9
    session._masks[key] = out
    return out


def _fine(s: np.ndarray) -> tuple[float, float]:
    """Spread of the finest detail, and of the detail one step coarser."""
    L = _lab(s)[..., 0]
    a, b = (cv2.GaussianBlur(L, (0, 0), k) for k in (1.6, 6.0))
    return float(np.std(L - a)), float(np.std(a - b))


def measure(session: E.Session, r: Recipe, fine: bool = True) -> dict:
    g = session.guides(r)
    s = session.render(r, SIDE, guides=g)
    p, q = s.max(2), s.min(2)
    m = {"_white": q >= 253, "_black": p <= 2, "_flat": (p >= 254) & (q < 200)}  # a pale sky with one channel full still shades
    lab = _lab(s)
    m["_L"] = lab[..., 0]
    m["_ab"] = lab[..., 1:]
    if fine:
        t = [_fine(session.render(r, box=b, guides=g)) for b in _tiles(session)]
        m["smooth"], m["detail"] = min(t[:2])[0], max(t[2:])
    return m


def _halo(L0: np.ndarray, L1: np.ndarray) -> float:
    """What is left of the edit beside strong edges once its overall tone change is taken out: light side lighter,
    dark side darker. A global curve gives 0."""
    a, b = (np.log2(np.maximum(((L + 16) / 116) ** 3, 1e-3)) for L in (L0, L1))
    n = 40  # the overall change: median move at each brightness
    idx = np.clip(((L0 / 100) * n).astype(int), 0, n - 1)
    d = b - a
    med = np.array([np.median(d[idx == i]) if (idx == i).sum() > 50 else 0 for i in range(n)], F)
    d = d - med[idx]
    s = max(L0.shape) / 70
    far = a - cv2.GaussianBlur(a, (0, 0), s)
    band = (np.abs(far) > 0.7) & (L0 > 4) & (L1 > 4)
    if band.sum() < 300:
        return 0.0
    return float(np.mean((d - cv2.GaussianBlur(d, (0, 0), s * 2)) [band] * np.sign(far[band])))


def _score(m0: dict, m1: dict) -> dict[str, float]:
    L0 = m0["_L"]  # only what could be seen before counts: near-black going black is not a loss
    out = {"blown": 100 * float((m1["_white"] & (L0 < 95)).mean()), "crushed": 100 * float((m1["_black"] & (L0 > 5)).mean()),
           "colour": 100 * float((m1["_flat"] & ~m0["_flat"] & (L0 < 95)).mean()),
           "halo": _halo(m0["_L"], m1["_L"])}
    grey = (np.hypot(m0["_ab"][..., 0], m0["_ab"][..., 1]) < 6) & (m0["_L"] > 20) & (m1["_L"] > 20)
    out["cast"] = float(np.hypot(*np.median(m1["_ab"][grey], 0))) if grey.mean() > 0.02 else 0.0
    if "smooth" in m1 and "smooth" in m0:
        out["noise"] = m1["smooth"] - m0["smooth"]
        # a darker or flatter picture loses fine and coarse detail alike; smoothing takes only the fine
        (f0, c0), (f1, c1) = m0["detail"], m1["detail"]
        out["plastic"] = 100 * (1 - f1 / max(f0, 0.3) / min(1.0, max(c1 / max(c0, 0.3), 0.05)))
    return out


def _without(r: Recipe, key: str) -> Recipe | None:
    """The edit with one cause taken out, or None when it is not in use."""
    d = r.model_dump()
    if key in SLIDERS:
        used = key in d["sliders"] or any(key in m["adj"] for m in d["masks"])
        d["sliders"].pop(key, None)
        for m in d["masks"]:
            m["adj"].pop(key, None)
    else:
        used = bool(d.get(key))
        d[key] = type(d[key])()
    return Recipe(**d) if used else None


def check(session: E.Session, r: Recipe, blame: bool = True) -> tuple[list[Finding], dict[str, float]]:
    """(what is over its limit, every measure). Film grain the edit asks for is not counted as noise."""
    plain = Recipe(lens=r.lens, sliders={k: r.get(k) for k in ("angle", "vertical", "horizontal")})
    key = ("check", tuple(plain.sliders.items()))
    if key not in session._masks:
        session._masks[key] = measure(session, plain)
    m0 = session._masks[key]
    quiet = r.model_copy(update={"sliders": {k: v for k, v in r.sliders.items() if k != "grain"}})
    sc = _score(m0, measure(session, quiet))
    if "vignette" in quiet.sliders:  # it is meant to darken towards the corners: that is no halo
        sc["halo"] = _halo(m0["_L"], measure(session, _without(quiet, "vignette"), fine=False)["_L"])
    out = []
    for k, v in sc.items():
        lim, text, causes = LIMITS[k]
        if v <= lim:
            continue
        f = Finding(k, v, lim, text)
        if blame:
            best = v
            for c in causes:
                t = _without(quiet, c)
                if t is not None:
                    w = _score(m0, measure(session, t, fine=k in ("noise", "plastic")))[k]
                    if w < best - 0.05 * abs(v):
                        best, f.pull = w, c
        out.append(f)
    return out, {k: round(v, 3) for k, v in sc.items()}


def beyond(r: Recipe) -> list[str]:
    """Sliders outside the range a restrained edit uses. Not damage, only a nudge to look twice."""
    out = []
    for k, v in r.sliders.items():
        lo, hi = SLIDERS[k].usual
        if v != DEFAULTS[k] and not lo - 1e-6 <= v <= hi + 1e-6:
            out.append(f"{k} {v:g} (usual {lo:g} to {hi:g})")
    return out
