"""Turn the sliders into pixels. One path for the live preview, the 1:1 view and the full-size prime.

Everything local (regional tone, clarity, haze, glows, masks) is worked out on a small copy of the whole frame and then
applied to whichever pixels are asked for. So a preview, a 1:1 crop and the prime agree, and the prime can be rendered
in strips without holding 24 megapixels of temporaries.

Tone works in stops around middle grey, as gains on linear light, so highlights and shadows move without greying the
colours. `K`, `CURVE` and `LOOKS` were fitted so that Lightroom's settings give Lightroom's picture, on 11 of Muk's exports
(numbers and what is still off: docs/production/darkroom.md). They set how strong a slider is, not taste. Clarity and
texture are not in that fit: he hardly uses them in those photos.
"""
from __future__ import annotations

import functools
import json
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import cv2
import numpy as np

from wonhee.darkroom import raw
from wonhee.darkroom.recipe import COLOURS, Mask, Recipe

PROXY = 1024  # long side of the small copy
GREY = 0.18
STRIP = 1.6e6  # pixels per strip
WORKERS = 4  # strips at once: more is no faster here (memory bandwidth) and each costs about 0.25 GB
F = np.float32

K: dict[str, float] = {
    "base_ev": 1.1,  # stops the standard rendering adds, so middle grey lands on middle grey
    "hl_c": 1.6, "hl_w": 1.2, "hl_k": 1.2, "hl_x": 1.0,  # highlights: centre (stops over grey), softness, stops at 100, and the pull per stop past white
    "sh_c": -3.5, "sh_w": 1.92, "sh_k": 3.29,
    "wh_k": 0.35, "wh_p": 1.3, "bl_k": 0.303, "bl_p": 2.75,  # whites, blacks: display move at 100, and how local it is
    "con_k": 0.7, "con_m": 0.55, "clar_k": 0.7, "tex_k": 0.8, "haze_k": 0.42, "haze_c": 0.222,
    "sat_k": 0.7, "vib_k": 0.514, "curve_k": 0.182, "base_sat": 1.05,
}
# scene stops from grey -> display value, read off two of his exports that have almost no slider moved
CURVE = np.array([[-6.4, 0], [-5.15, .002], [-4.65, .009], [-4.15, .021], [-3.65, .044], [-3.15, .070], [-2.65, .101],
                  [-2.15, .147], [-1.65, .202], [-1.15, .270], [-.65, .342], [-.15, .433], [.35, .524], [.85, .633],
                  [1.35, .728], [1.85, .813], [2.35, .877], [2.85, .916], [3.35, .945], [3.85, .982], [4.4, 1.0]])
# the colour part of that rendering, per mixer colour: hue turn in degrees, colour gain, brightness gain
LOOKS = {
    "adobe": np.array([[-0.623, 0.034, -0.15], [-1.968, 0.129, 0.032], [-1.004, -0.028, -0.02], [-0.164, 0.013, -0.019],
                       [-0.056, -0.021, -0.039], [-6.138, 0.042, -0.003], [-7.0, -0.15, 0.019], [7.0, -0.083, -0.15]]),
    "phone": np.array([[h, 0, 0] for h in (-0.185, 1.397, -0.364, -4.622, -2.508, -2.337, -0.957, 1.056)]),
}

# Oklab from linear Rec.2020 and back
_M1 = np.array([[0.8189330101, 0.3618667424, -0.1288597137], [0.0329845436, 0.9293118715, 0.0361456387],
                [0.0482003018, 0.2643662691, 0.6338517070]]) @ raw.XYZ_FROM_2020
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                [0.0259040371, 0.7827717662, -0.8086757660]])
M1, M2, M1I, M2I = (m.astype(F) for m in (_M1, _M2, np.linalg.inv(_M1), np.linalg.inv(_M2)))
LUMA = raw.XYZ_FROM_2020[1].astype(F)
TO_SRGB = raw.M_SRGB_FROM_2020.astype(F)
# hue centres of the mixer colours in Oklab degrees
HUES = dict(zip(COLOURS, (25.0, 55.0, 105.0, 142.0, 195.0, 255.0, 300.0, 345.0)))


def luma(x: np.ndarray) -> np.ndarray:
    return cv2.transform(x, LUMA[None])


def oklab(x: np.ndarray) -> np.ndarray:
    return cv2.transform(np.cbrt(np.maximum(cv2.transform(x, M1), 0)), M2)


def from_oklab(lab: np.ndarray) -> np.ndarray:
    v = cv2.transform(lab, M2I)
    return cv2.transform(v * v * v, M1I)


def stops(y: np.ndarray) -> np.ndarray:
    return np.log2(np.maximum(y, 2e-5) / GREY)


def _sig(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(np.clip(-x, -40, 40)))


def _box(x: np.ndarray, r: int) -> np.ndarray:
    return cv2.blur(x, (2 * r + 1, 2 * r + 1), borderType=cv2.BORDER_REFLECT)


def guide_fit(g: np.ndarray, p: np.ndarray, r: int, eps: float) -> np.ndarray:
    """He's guided filter as its two smooth coefficient maps, so they can be upsampled and applied to any pixels."""
    r = max(1, r)
    mg, mp = _box(g, r), _box(p, r)
    a = (_box(g * p, r) - mg * mp) / (_box(g * g, r) - mg * mg + eps)
    return np.dstack([_box(a, r), _box(mp - a * mg, r)])


# --- white balance --------------------------------------------------------------------------------------------------

def wb_matrix(temp: float, tint: float) -> np.ndarray:
    """Rec.2020 matrix for a warm/cool and magenta/green move. 100 is about 90 mired, near Lightroom's own 100."""
    if not temp and not tint:
        return np.eye(3, dtype=F)
    mired = 1e6 / 6504 - 0.9 * temp  # the light we pretend it was shot under: bluer light = warmer picture

    def white(m: float, duv: float) -> np.ndarray:
        t = 1e6 / m
        u = (0.860117757 + 1.54118254e-4 * t + 1.28641212e-7 * t * t) / (1 + 8.42420235e-4 * t + 7.08145163e-7 * t * t)
        v = (0.317398726 + 4.22806245e-5 * t + 4.20481691e-8 * t * t) / (1 - 2.89741816e-5 * t + 1.61456053e-7 * t * t)
        v += duv
        x, y = 3 * u / (2 * u - 8 * v + 4), 2 * v / (2 * u - 8 * v + 4)
        return np.array([x / y, 1.0, (1 - x - y) / y])
    src, dst = white(max(mired, 40), 0.00025 * tint), white(1e6 / 6504, 0)
    b = raw.BRADFORD
    cat = np.linalg.inv(b) @ np.diag((b @ dst) / (b @ src)) @ b
    m = np.linalg.inv(raw.XYZ_FROM_2020) @ cat @ raw.XYZ_FROM_2020
    return (m / (LUMA @ m @ np.ones(3))).astype(F)  # a white balance move does not change brightness


# --- curves ---------------------------------------------------------------------------------------------------------

def _pchip(xs, ys, x):
    from wonhee.edit.filters import _pchip as pchip
    xs, ys = np.asarray(xs, float), np.asarray(ys, float)
    if len(xs) == 2:
        return np.interp(x, xs, ys)
    return np.where(x <= xs[0], ys[0], np.where(x >= xs[-1], ys[-1], pchip(xs, ys, np.clip(x, xs[0], xs[-1]))))


LUT_N, LUT_LO, LUT_HI = 8192, -13.0, 6.0  # tone LUT: input in stops from grey


def base_curve(ev: np.ndarray) -> np.ndarray:
    """Scene stops from grey -> display value 0..1 (gamma encoded): Lightroom's "Adobe Color" rendering, as measured."""
    return _pchip(CURVE[:, 0], CURVE[:, 1], ev)


def tone_lut(r: Recipe, scene: bool) -> np.ndarray:
    """Every global curve in one table: base curve, blacks and whites, contrast, quarter sliders, point curve, fade."""
    ev = np.linspace(LUT_LO, LUT_HI, LUT_N)
    y = base_curve(ev) if scene else raw.linear_to_srgb(np.minimum(GREY * 2 ** ev, 1.0))
    w, b = r.get("whites") / 100, r.get("blacks") / 100
    if w or b:
        kw, kb = K["wh_k"] * w, K["bl_k"] * b
        y = y + kw * np.clip(y, 0, 1) ** K["wh_p"] + kb * np.clip(1 - y, 0, 1) ** K["bl_p"] * np.clip(y / 0.06, 0, 1)
    c = r.get("contrast") / 100 * K["con_k"]
    if c:
        t = np.clip(y, 0, 1)
        y = y + c * 4 * t * (1 - t) * (t - K["con_m"])
    q = [r.get(f"curve_{n}") / 100 for n in ("shadows", "darks", "lights", "highlights")]
    if any(q):
        y = y + sum(K["curve_k"] * v * np.exp(-(((y - m) / 0.14) ** 2)) for v, m in zip(q, (0.14, 0.36, 0.62, 0.85)))
        y = np.maximum.accumulate(y)  # quarters can fight each other; brightness must never reverse
    y = np.clip(y, 0, 1)
    if r.curve:
        y = _pchip(*zip(*r.curve), y)
    f = r.get("fade") / 100
    if f:
        y = 0.16 * f + y * (1 - 0.16 * f - 0.03 * f)
    return raw.srgb_to_linear(np.clip(y, 0, 1)).astype(F)


def apply_tone(x: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """The curve on the brightest and darkest channel, the middle one placed between them, so hues do not twist."""
    mx, mn = x.max(2), x.min(2)

    def look(v):
        i = (np.log2(np.maximum(v, 1e-6) / GREY) - LUT_LO) * ((LUT_N - 1) / (LUT_HI - LUT_LO))
        i = np.clip(i, 0, LUT_N - 1.001)
        j = i.astype(np.int32)
        return lut[j] + (lut[j + 1] - lut[j]) * (i - j.astype(F))
    a, b = look(mx), look(mn)
    k = (a - b) / np.maximum(mx - mn, 1e-6)
    return b[..., None] + (x - mn[..., None]) * k[..., None]


# --- the small copy: everything that needs to see the whole frame ---------------------------------------------------

@dataclass
class Guides:
    """The whole-frame maps at one small size. `base` and `lin` are always there; the maps only some sliders read
    (clarity, texture, haze, glow) are made the first time a render needs them, then kept, so moving one of those
    sliders for the first time costs one map, not a rebuild of everything."""
    lin: np.ndarray  # small copy after noise mix and white balance
    base: np.ndarray  # coefficients: regional brightness from pixel brightness (stops)
    ls: np.ndarray  # that brightness in stops, kept so the other maps can be made later
    mean: float  # overall brightness: how bright a haze added on purpose may be
    masks: dict[str, np.ndarray] = field(default_factory=dict)  # name -> 0..1 at guide size
    soft: np.ndarray | None = None  # the small copy before white balance, for blurred masks
    _more: dict = field(default_factory=dict)

    @property
    def side(self) -> int:
        return max(self.lin.shape[:2])

    def _get(self, key, make):
        if key not in self._more:
            self._more[key] = make()
        return self._more[key]

    @property
    def mid(self) -> np.ndarray:
        return self._get("mid", lambda: guide_fit(self.ls, self.ls, self.side // 24, 2.0))

    @property
    def fine(self) -> np.ndarray:
        return self._get("fine", lambda: guide_fit(self.ls, self.ls, max(2, self.side // 256), 0.15))

    @property
    def haze(self) -> tuple[np.ndarray, float]:
        return self._get("haze", lambda: _haze(self.lin))

    def glow(self, k: dict[str, float]) -> np.ndarray | None:
        """The light that bleeds from bright areas, for these three amounts (None when all are zero). Each kind is made
        once at full strength and scaled here, so moving its slider never makes it again."""
        if not any(k.values()):
            return None
        out = np.zeros_like(self.lin)
        for name, gain in (("halation", 0.55), ("bloom", 0.7), ("mist", 0.36)):
            if k[name]:
                out += self._get(("glow", name), lambda: _glow(self.lin, name)) * F(gain * k[name])
        return out

    def prepare(self, cl: bool, tx: bool, hz: bool) -> None:
        """Make what a render will read now, before its strips ask for it from several threads at once."""
        if cl:
            self.mid
        if tx:
            self.fine
        if hz:
            self.haze


def _resize(a: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    w, h = size
    down = w < a.shape[1]
    return cv2.resize(a, (w, h), interpolation=cv2.INTER_AREA if down else cv2.INTER_LINEAR)


PICTURE = {"sharpen": 0.0, "nr_color": 0.0}  # a phone JPEG starts without these: it has had both already


def developed(r: Recipe, photo: raw.Photo) -> Recipe:
    if photo.scene or all(k in r.sliders for k in PICTURE):
        return r
    return r.model_copy(update={"sliders": PICTURE | r.sliders})


class Session:
    """One open photo. Keeps the resized copies, masks and depth between renders, so moving a slider is quick."""

    def __init__(self, photo: raw.Photo):
        self.photo = photo
        self._geo: dict = {}
        self._masks: dict = {}
        self.between = None  # called before each render: lets a waiting slider move go first (server.Desk._low)
        self._guides: OrderedDict = OrderedDict()  # recent guides, so a slider that does not feed them costs nothing here

    # geometry -------------------------------------------------------------------------------------------------------
    def matrix(self, r: Recipe, w: int, h: int) -> np.ndarray | None:
        ang, v, hz = r.get("angle"), r.get("vertical") / 100, r.get("horizontal") / 100
        if not (ang or v or hz):
            return None
        t = np.deg2rad(ang)
        c, s = np.cos(t), np.sin(t)
        rot = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        per = np.array([[1, 0, 0], [0, 1, 0], [0.35 * hz, 0.35 * v, 1]])
        m = per @ rot
        # units: centred, long side = 1. Zoom in just enough that no corner shows outside the photo
        L = max(w, h)
        cx, cy = w / L / 2, h / L / 2
        inv = np.linalg.inv(m)
        lo, hi = 1.0, 3.0
        cor = np.array([[x, y, 1] for x in np.linspace(-cx, cx, 9) for y in np.linspace(-cy, cy, 9)
                        if abs(x) == cx or abs(y) == cy]).T

        def fits(z):
            p = inv @ (cor * np.array([[1 / z], [1 / z], [1]]))
            return bool((p[2] > 0).all() and (abs(p[0] / p[2]) <= cx + 1e-9).all() and (abs(p[1] / p[2]) <= cy + 1e-9).all())
        for _ in range(24):
            z = (lo + hi) / 2
            lo, hi = (lo, z) if fits(z) else (z, hi)
        px = np.array([[L, 0, w / 2], [0, L, h / 2], [0, 0, 1]])
        return px @ np.diag([hi, hi, 1]) @ m @ np.linalg.inv(px)

    def layer(self, r: Recipe, which: str, size: tuple[int, int]) -> np.ndarray:
        """`plain` or `clean` at `size`, straightened, with the red/blue split applied. Cached per geometry."""
        g = tuple(r.get(k) for k in ("angle", "vertical", "horizontal", "split"))
        key = (which, size, g)
        if key in self._geo:
            return self._geo[key]
        full = getattr(self.photo, which)
        fw, fh = self.photo.size
        if size == (fw, fh):
            a = full
            if any(g):
                a = np.asarray(full, F)
        else:
            a = self._pyramid(which, size)
        if any(g):
            w, h = size
            m = self.matrix(r, w, h)
            if m is not None:
                a = cv2.warpPerspective(a, m, (w, h), flags=cv2.INTER_CUBIC if size == (fw, fh) else cv2.INTER_LINEAR,
                                        borderMode=cv2.BORDER_REFLECT)
            sp = r.get("split") / 100 * 0.012
            if sp:
                a = a.copy() if m is None else a
                for ch, s in ((0, 1 + sp), (2, 1 - sp)):
                    mm = np.array([[s, 0, w / 2 * (1 - s)], [0, s, h / 2 * (1 - s)]])
                    a[..., ch] = cv2.warpAffine(a[..., ch].copy(), mm, (w, h), flags=cv2.INTER_LINEAR,
                                                borderMode=cv2.BORDER_REFLECT)
            a = np.maximum(a, 0)
        for k in [k for k in self._geo if k[2] != g or (k[1] == (fw, fh) and size == (fw, fh) and k[0] == which)]:
            del self._geo[k]  # one geometry at a time: full-size copies are 290 MB each
        self._geo[key] = a
        return a

    def _pyramid(self, which: str, size: tuple[int, int]) -> np.ndarray:
        key = ("pyr", which, size)
        if key not in self._masks:
            full = getattr(self.photo, which)
            fh = full.shape[0]
            n = max(1, int(np.ceil(full.size / 40e6)))
            if n == 1:
                self._masks[key] = _resize(np.asarray(full, F), size)
            else:  # halve in strips first: a 24 megapixel float copy is 290 MB. The half is kept: every size starts from it
                hk = ("half", which)
                if hk not in self._masks:
                    fh = full.shape[0]
                    step = -(-fh // n) + (-(-fh // n)) % 2
                    self._masks[hk] = np.vstack([_resize(np.asarray(full[y:y + step], F),
                                                         (full.shape[1] // 2, max(1, min(step, fh - y) // 2))) for y in range(0, fh, step)])
                self._masks[key] = _resize(self._masks[hk], size)
        return self._masks[key]

    def fit(self, long_side: int) -> tuple[int, int]:
        w, h = self.photo.size
        s = min(1.0, long_side / max(w, h))
        return max(1, round(w * s)), max(1, round(h * s))

    # shared first steps ---------------------------------------------------------------------------------------------
    def _mixed(self, r: Recipe, size, rows: slice, cols: slice) -> np.ndarray:
        """Noise mix, white balance, exposure: linear light ready for tone."""
        a = np.asarray(self.layer(r, "plain", size)[rows, cols], F)
        nl, nc = r.get("nr_luma") / 100, r.get("nr_color") / 100
        if nl or nc:
            c = np.asarray(self.layer(r, "clean", size)[rows, cols], F)
            ya, yc = luma(a), luma(c)
            y = ya + (yc - ya) * nl
            # colour noise lives in the ratios to brightness; take those from the clean copy and keep our brightness
            ra = a - ya[..., None]
            a = y[..., None] + ra + (c - yc[..., None] - ra) * nc
            a = np.maximum(a, 0)
        return a

    def _ev(self, r: Recipe) -> float:
        return r.get("exposure") + self.photo.ev + (K["base_ev"] if self.photo.scene else 0.0)

    # what the guides are made from: everything else (contrast, colour, sharpen, curves, clarity, dehaze, glow...) leaves
    # them as they are. The maps only some sliders read are made lazily inside the Guides.
    GUIDE_SLIDERS = ("angle", "vertical", "horizontal", "split", "nr_luma", "nr_color", "temp", "tint", "exposure")
    GUIDE_KEPT = 6  # at most about 25 MB each (1024 px), 6 MB at the 512 px drag size
    SIDES = (512, 768, PROXY)  # guide sizes: a drag-size render gets guides of its own size, anything bigger the full one

    def guide_side(self, long_side: int | None) -> int:
        """Guides are made at the picture's own size when it is a small drag copy, so none of them is ever resized."""
        if long_side is None:
            return PROXY
        return next((s for s in self.SIDES if long_side <= s), PROXY)

    def _guide_key(self, r: Recipe, side: int) -> str:
        d = {k: r.get(k) for k in self.GUIDE_SLIDERS}
        d["masks"] = [m.model_dump() for m in r.masks]
        d["lens"] = r.lens
        d["side"] = side
        return json.dumps(d, sort_keys=True, default=str)

    def guides(self, r: Recipe, side: int = PROXY) -> Guides:
        r = developed(r, self.photo)
        key = self._guide_key(r, side)
        if key in self._guides:
            self._guides.move_to_end(key)
            return self._guides[key]
        g = self._make_guides(r, side)
        self._guides[key] = g
        while len(self._guides) > self.GUIDE_KEPT:
            self._guides.popitem(last=False)
        return g

    def _make_guides(self, r: Recipe, side: int = PROXY) -> Guides:
        from wonhee.darkroom import masks as mk
        size = self.fit(side)
        a = self._mixed(r, size, slice(None), slice(None))
        soft = a if any(m.on and m.adj.get("blur") for m in r.masks) else None
        a = np.maximum(cv2.transform(a, wb_matrix(r.get("temp"), r.get("tint"))), 0) * F(2 ** self._ev(r))
        L = max(size)
        ls = stops(luma(a))
        base = guide_fit(ls, ls, L // 40, 0.6)
        g = Guides(a, base, ls, float(np.clip(np.exp2(ls).mean() * GREY, 0.01, 0.6)))
        g.soft = soft
        if r.masks:
            g.masks = mk.build(self, r, g)
        return g

    def warm(self, r: Recipe, sides=SIDES) -> None:
        """Make everything a slider could ask of the guides, for this edit, at each size: the drag sizes first."""
        r = developed(r, self.photo)
        for side in sides:
            self.layer(r, "plain", self.fit(side))
            if r.get("nr_luma") or r.get("nr_color"):
                self.layer(r, "clean", self.fit(side))
            g = self.guides(r, self.guide_side(side))
            g.prepare(True, True, True)
            g.glow({"halation": 1, "bloom": 1, "mist": 1})

    @staticmethod
    def _any(r: Recipe, key: str) -> bool:
        return bool(r.get(key)) or any(m.on and m.adj.get(key) for m in r.masks)

    # render ---------------------------------------------------------------------------------------------------------
    def render(self, r: Recipe, long_side: int | None = None, box: tuple[int, int, int, int] | None = None,
               bits: int = 8, guides: Guides | None = None) -> np.ndarray:
        """sRGB picture, HxWx3 RGB. `long_side` None = full size. `box` (x0, y0, x1, y1) in the pixels of that size
        renders only that part, exactly as it is in the whole."""
        if self.between:
            self.between()
        r = developed(r, self.photo)
        size = self.photo.size if long_side is None else self.fit(long_side)
        w, h = size
        x0, y0, x1, y1 = box or (0, 0, w, h)
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 <= x0 or y1 <= y0:
            raise ValueError("empty box")
        g = guides or self.guides(r, self.guide_side(long_side))
        g.prepare(self._any(r, "clarity"), self._any(r, "texture"), self._any(r, "dehaze"))
        glow = g.glow({k: r.get(k) / 100 for k in ("halation", "bloom", "mist")})
        lut = tone_lut(r, self.photo.scene)
        cube = _filter_lut(r.filter) if r.filter else None
        out = np.empty((y1 - y0, x1 - x0, 3), np.uint16 if bits == 16 else np.uint8)
        pad = 8  # the sharpening blur reaches this far
        step = max(64, min(-(-(y1 - y0) // WORKERS), int(STRIP / (x1 - x0))))

        def strip(y: int) -> None:
            ye = min(y1, y + step)
            ya, yb, xa, xb = max(0, y - pad), min(h, ye + pad), max(0, x0 - pad), min(w, x1 + pad)
            p = self._part(r, g, lut, cube, size, xa, ya, xb, yb, glow)
            p = p[y - ya:y - ya + ye - y, x0 - xa:x0 - xa + x1 - x0]
            if bits == 16:
                out[y - y0:ye - y0] = np.clip(p * 65535 + 0.5, 0, 65535).astype(np.uint16)
            else:
                out[y - y0:ye - y0] = np.clip(p * 255 + 0.5, 0, 255).astype(np.uint8)
        self.layer(r, "plain", size)  # made once, before the strips ask for it together
        if r.get("nr_luma") or r.get("nr_color"):
            self.layer(r, "clean", size)
        with ThreadPoolExecutor(WORKERS) as pool:
            list(pool.map(strip, range(y0, y1, step)))
        return out

    def _part(self, r, g, lut, cube, size, xa, ya, xb, yb, glow=None) -> np.ndarray:
        W, H = size
        n = (yb - ya, xb - xa)
        up = functools.partial(_window, W=W, H=H, xa=xa, ya=ya, w=n[1], h=n[0])
        on = [(m, up(g.masks[m.name])) for m in r.masks if m.on and m.adj and m.name in g.masks]
        x = self._mixed(r, size, slice(ya, yb), slice(xa, xb))
        bl = [(m, a) for m, a in on if m.adj.get("blur")]
        if bl:  # softened areas come from blurred copies of the whole frame
            for m, a in bl:
                small = g.soft
                s = 0.012 * g.side * _amt(m, "blur") / 100
                x += (up(cv2.GaussianBlur(small, (0, 0), max(0.3, s))) - x) * np.minimum(a * 2, 1)[..., None]
        x = cv2.transform(x, wb_matrix(r.get("temp"), r.get("tint")))
        for m, a in on:
            if m.adj.get("temp") or m.adj.get("tint"):
                y = cv2.transform(x, wb_matrix(_amt(m, "temp"), _amt(m, "tint")))
                x += (y - x) * a[..., None]
        x = np.maximum(x, 0) * F(2 ** self._ev(r))

        def total(key: str):  # the slider plus every mask's share of it
            v = r.get(key)
            for m, a in on:
                if m.adj.get(key):
                    v = v + a * _amt(m, key)
            return v
        L = stops(luma(x))
        co = up(g.base)
        base = co[..., 0] * L + co[..., 1]
        gain = np.zeros(n, F)
        hl, sh = total("highlights"), total("shadows")
        if np.any(hl):
            gain += hl / 100 * K["hl_k"] * _sig((base - K["hl_c"]) / K["hl_w"])
            gain += np.minimum(hl, 0) / 100 * K["hl_x"] * np.maximum(base - 2, 0)  # what is past white has further to come
        if np.any(sh):
            gain += sh / 100 * K["sh_k"] * _sig((K["sh_c"] - base) / K["sh_w"]) * _sig((base + 9) / 0.8)
        for m, a in on:  # these three are curves globally; inside a mask they become gains by brightness
            d = m.adj
            if d.get("exposure"):
                gain += a * _amt(m, "exposure")
            if d.get("whites"):
                gain += a * _amt(m, "whites") / 100 * 0.9 * _sig((L - 1.2) / 0.5)
            if d.get("blacks"):
                gain += a * _amt(m, "blacks") / 100 * 1.5 * _sig((-2.8 - L) / 0.7)
            if d.get("contrast"):
                gain += a * _amt(m, "contrast") / 100 * 0.9 * np.tanh(L / 2)
        cl, tx = total("clarity"), total("texture")
        if np.any(cl):
            c = up(g.mid)
            d = L - (c[..., 0] * L + c[..., 1])
            gain += cl / 100 * K["clar_k"] * np.tanh(d / 0.8) * 0.8 * np.exp(-((base + 0.4) / 3.2) ** 2)
        if np.any(tx):
            c = up(g.fine)
            d = L - (c[..., 0] * L + c[..., 1])
            gain += tx / 100 * K["tex_k"] * np.tanh(d / 0.6) * 0.6
        x *= np.exp2(gain)[..., None]
        hz = total("dehaze")
        if np.any(hz):
            veil, air = g.haze
            x = _dehaze(x, up(veil) * np.exp2(gain), air, g.mean, np.asarray(hz, F) / 100 * K["haze_k"])
        if glow is not None:
            m = r.get("mist") / 100
            x = x * (1 - 0.3 * m) + up(glow)
        x = apply_tone(x, lut)
        for i, pts in enumerate((r.curve_r, r.curve_g, r.curve_b)):
            if pts:
                t = np.linspace(0, 1, 4096)
                tab = raw.srgb_to_linear(_pchip(*zip(*pts), t)).astype(F)
                enc = raw.linear_to_srgb(np.clip(x[..., i], 0, 1))
                x[..., i] = tab[(enc * 4095 + 0.5).astype(np.int32)]
        x = self._colour(x, r, on, total)
        x = _sharpen(x, r, W / self.photo.size[0])
        x = _finish(x, r, size, xa, ya, self.photo.size)
        s = _to_srgb(x)
        if cube is not None:
            k = r.get("lut_amount") / 100
            s += (_apply_cube(s, cube) - s) * k
        return s

    def _colour(self, x, r: Recipe, on, total) -> np.ndarray:
        sat, vib = total("saturation"), total("vibrance")
        hue = [(m, a) for m, a in on if m.adj.get("hue")]
        mix = {k: v for k, v in r.mixer.items() if v.hue or v.sat or v.lum}
        wheels = {k: v for k, v in r.grade.items() if v.sat or v.lum}
        look = LOOKS.get(self.photo.look)
        if not (np.any(sat) or np.any(vib) or hue or mix or wheels or r.mono or look is not None or self.photo.scene):
            return x
        lab = oklab(np.maximum(x, 0))
        L, a, b = lab[..., 0], lab[..., 1], lab[..., 2]
        gain = np.full(L.shape, F(K["base_sat"] if self.photo.scene else 1.0), F)
        c = np.hypot(a, b)
        ang = np.degrees(np.arctan2(b, a)) if (mix or look is not None or np.any(vib)) else None
        if np.any(vib):
            v = np.asarray(vib, F) / 100 * K["vib_k"]
            skin = np.exp(-(((ang - 55 + 180) % 360 - 180) / 28) ** 2)
            gain *= 1 + v * np.clip(1 - c / 0.22, 0, 1) * (1 - 0.55 * skin * (v > 0))
        if np.any(sat):
            v = np.asarray(sat, F) / 100
            gain *= np.where(v < 0, 1 + v, 1 + v * K["sat_k"])
        rot = np.zeros(L.shape, F)
        if mix or look is not None:
            tab = _hue_table(mix, look)
            t = (ang % 360) * (len(tab) - 1) / 360
            i = t.astype(np.int32)
            v = tab[i] + (tab[np.minimum(i + 1, len(tab) - 1)] - tab[i]) * (t - i)[..., None]
            rot += v[..., 0]
            gain *= v[..., 1]
            L = L * (1 + v[..., 2] * np.clip(c / 0.04, 0, 1))  # greys have no hue worth moving
        for m, al in hue:
            rot += al * _amt(m, "hue") * 1.8
        a, b = a * gain, b * gain
        if rot.any():
            t = np.deg2rad(rot)
            ct, st = np.cos(t), np.sin(t)
            a, b = a * ct - b * st, a * st + b * ct
        if r.mono:
            a, b = np.zeros_like(a), np.zeros_like(b)
        if wheels:
            piv = 0.5 - 0.002 * r.get("balance")
            zones = {"shadows": _sig((piv - 0.12 - L) / 0.07), "highlights": _sig((L - piv - 0.12) / 0.07), "global": 1.0}
            zones["midtones"] = np.exp(-(((L - piv) / 0.2) ** 2))
            for name, wh in wheels.items():
                z = zones[name]
                t = np.deg2rad(wh.hue + 27)  # the wheel's 0 is red, which sits near 27 degrees in Oklab
                k = 0.11 * wh.sat / 100 * z * np.clip(L / 0.45, 0, 1) * np.clip((1.02 - L) / 0.12, 0, 1)
                a, b = a + k * F(np.cos(t)), b + k * F(np.sin(t))
                L = L * (1 + 0.25 * wh.lum / 100 * z)
        return np.maximum(from_oklab(np.dstack([L, a, b]).astype(F)), 0)


def _amt(m: Mask, key: str) -> float:
    return m.adj.get(key, 0.0) * m.amount / 100


def _bands(ang: np.ndarray) -> np.ndarray:
    """Smooth weights of the eight mixer colours at these hues; they add up to 1 everywhere."""
    cs = np.array([HUES[c] for c in COLOURS])
    out = []
    for i in range(8):
        up, dn = (cs[(i + 1) % 8] - cs[i]) % 360, (cs[i] - cs[i - 1]) % 360
        d = (ang - cs[i] + 180) % 360 - 180
        t = np.clip(np.where(d >= 0, d / up, -d / dn), 0, 1)
        out.append(0.5 + 0.5 * np.cos(np.pi * t))
    return np.array(out)


def _hue_table(mix: dict, look: np.ndarray | None) -> np.ndarray:
    """Per hue (every half degree): turn in degrees, colour gain, brightness move. The look and the mixer in one."""
    w = _bands(np.linspace(0, 360, 721)).T
    v = np.array([[mix[c].hue * 0.3, mix[c].sat / 100, mix[c].lum / 100 * 0.28] if c in mix else [0, 0, 0] for c in COLOURS])
    m = w @ v
    base = w @ look if look is not None else np.zeros_like(m)
    return np.stack([m[:, 0] + base[:, 0], (1 + m[:, 1]) * (1 + base[:, 1]), (1 + m[:, 2]) * (1 + base[:, 2]) - 1], 1).astype(F)


def _window(a: np.ndarray, W: int, H: int, xa: int, ya: int, w: int, h: int) -> np.ndarray:
    """The part of a small whole-frame map that covers (xa, ya, w, h) of the WxH picture, enlarged smoothly."""
    sx, sy = a.shape[1] / W, a.shape[0] / H
    if (w, h) == (W, H) and a.shape[:2] == (H, W):
        return a
    m = np.array([[sx, 0, (xa + 0.5) * sx - 0.5], [0, sy, (ya + 0.5) * sy - 0.5]])
    return cv2.warpAffine(a, m, (w, h), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP, borderMode=cv2.BORDER_REPLICATE)


# --- haze, glow, sharpening, corners, grain -------------------------------------------------------------------------

def _haze(a: np.ndarray) -> tuple[np.ndarray, float]:
    """How much grey light lies over each area (dark channel), smoothed along edges, and the brightness of the haze."""
    n = max(3, max(a.shape[:2]) // 70) | 1
    dark = cv2.erode(a.min(2), np.ones((n, n), np.uint8))
    y = luma(a)
    g = np.sqrt(np.minimum(y, 4))
    c = guide_fit(g, dark, n * 2, 1e-3)
    veil = np.clip(c[..., 0] * g + c[..., 1], 0, y)
    air = float(np.clip(np.percentile(veil, 99.5), 0.05, 4))
    return veil.astype(F), air


def _dehaze(x, veil, air, mean, k) -> np.ndarray:
    v = np.minimum(veil / air, 0.95)
    if np.any(k > 0):
        t = np.maximum(1 - np.maximum(k, 0) * 1.5 * v, 0.15)
        x = np.maximum((x - ((1 - t) * air)[..., None] * F(0.92)) / t[..., None], 0)
        # clearing haze also deepens: a little contrast around grey and richer colour, as the eye expects
        y = luma(x)
        kk = np.maximum(k, 0) / K["haze_k"] * K["haze_c"]
        x = x * np.exp2(kk * np.tanh(stops(y) / 2.5))[..., None]
        x = np.maximum(y[..., None] + (x - y[..., None]) * (1 + kk * 0.5)[..., None] if np.ndim(kk) else
                       y[..., None] + (x - y[..., None]) * (1 + kk * 0.5), 0)
    if np.any(k < 0):
        t = np.asarray(np.minimum(k, 0) * -0.5, F)
        t = t[..., None] if t.ndim else t
        x = x * (1 - t) + F(min(air, mean)) * t
    return x


def _glow(a: np.ndarray, kind: str) -> np.ndarray:
    """One kind of glow at full strength: the amount slider scales it."""
    L = max(a.shape[:2])
    if kind == "halation":
        hot = np.minimum(np.maximum(a - 0.9, 0), 6)  # only what is brighter than white paper
        e = luma(hot)
        h = cv2.GaussianBlur(e, (0, 0), L / 260) * 0.6 + cv2.GaussianBlur(e, (0, 0), L / 90) * 0.4
        return h[..., None] * np.array([1.0, 0.22, 0.03], F)
    if kind == "bloom":
        hot = np.minimum(np.maximum(a - 0.9, 0), 6)
        return cv2.GaussianBlur(hot, (0, 0), L / 110) * 0.5 + cv2.GaussianBlur(hot, (0, 0), L / 32) * 0.5
    return cv2.GaussianBlur(np.minimum(a, 6), (0, 0), L / 60)


def _sharpen(x: np.ndarray, r: Recipe, scale: float) -> np.ndarray:
    k = r.get("sharpen") / 100
    rad = r.get("sharpen_radius") * scale
    if not k or rad < 0.25:  # smaller than a preview pixel: invisible there, so not faked
        return x
    y = np.cbrt(np.maximum(luma(x), 1e-6))
    d = y - cv2.GaussianBlur(y, (0, 0), rad)
    m = r.get("sharpen_mask") / 100
    if m:
        gx, gy = cv2.Sobel(y, cv2.CV_32F, 1, 0), cv2.Sobel(y, cv2.CV_32F, 0, 1)
        e = cv2.GaussianBlur(np.hypot(gx, gy), (0, 0), 1.2)
        d = d * np.clip(e / (0.02 + 0.22 * m), 0, 1) ** (1 + m)
    d = 0.05 * np.tanh(d / 0.05)  # soft limit: no white outlines
    return x * ((np.maximum(y + 1.6 * k * d, 0) / y) ** 3)[..., None]


@functools.lru_cache(maxsize=4)
def _grain_tile(size: float, rough: float) -> np.ndarray:
    n = 1024
    g = np.random.default_rng(7).standard_normal((n, n)).astype(F)
    s = 0.45 + 2.2 * size
    wrap = cv2.copyMakeBorder(g, 32, 32, 32, 32, cv2.BORDER_WRAP)
    a = cv2.GaussianBlur(wrap, (0, 0), s)
    b = cv2.GaussianBlur(wrap, (0, 0), s * 2.6)
    a, b = a[32:-32, 32:-32], b[32:-32, 32:-32]
    t = a / a.std() * (1 - 0.6 * rough) + b / b.std() * 0.6 * rough
    return t / t.std()


def _grain(shape, x0: int, y0: int, scale: float, size: float, rough: float) -> np.ndarray:
    """The grain covering these pixels. It is laid out in full-size pixels, so a preview shows the real, finer grain."""
    t = _grain_tile(size, rough)
    n = t.shape[0]
    h, w = shape
    if scale >= 0.999:
        return t[np.ix_(np.arange(y0, y0 + h) % n, np.arange(x0, x0 + w) % n)]
    m = max(8, round(n * scale))
    s = cv2.resize(t, (m, m), interpolation=cv2.INTER_AREA)
    return s[np.ix_(np.arange(y0, y0 + h) % m, np.arange(x0, x0 + w) % m)]


def _finish(x, r: Recipe, size, xa, ya, full) -> np.ndarray:
    W, H = size
    h, w = x.shape[:2]
    v = r.get("vignette") / 100
    if v:
        yy = ((np.arange(ya, ya + h, dtype=F) + 0.5) / H * 2 - 1)[:, None]
        xx = ((np.arange(xa, xa + w, dtype=F) + 0.5) / W * 2 - 1)[None]
        d = np.sqrt((xx * xx + yy * yy) / 2)
        m = 0.15 + 0.75 * r.get("vignette_mid") / 100
        t = np.clip((d - m + 0.35) / 0.7, 0, 1)
        t = t * t * (3 - 2 * t)
        y = luma(x)
        keep = 1 - 0.5 * np.clip((y - 0.5) / 0.5, 0, 1) if v < 0 else 1  # lights in a dark corner stay lit
        x = x * np.exp2(2.2 * v * t * keep)[..., None]
    k = r.get("leak") / 100
    if k:
        xx = ((np.arange(xa, xa + w, dtype=F) + 0.5) / W)[None]
        yy = ((np.arange(ya, ya + h, dtype=F) + 0.5) / H)[:, None]
        t = np.clip((xx - 0.55 - 0.12 * np.sin(yy * 3.1 + 0.6)) / 0.45, 0, 1) ** 2
        x = 1 - (1 - np.minimum(x, 1)) * (1 - (t * k)[..., None] * np.array([0.75, 0.2, 0.03], F))
    g = r.get("grain") / 100
    if g:
        n = _grain((h, w), xa, ya, W / full[0], r.get("grain_size") / 100, r.get("grain_rough") / 100)
        y = np.maximum(luma(x), 1e-6)
        e = np.cbrt(y)
        amp = 0.075 * g * np.clip(1.25 - e, 0.15, 1) * np.clip(e / 0.25, 0.25, 1)  # like film: strongest in the mids
        x = x * ((np.maximum(e + n * amp, 0) / e) ** 3)[..., None]
    return x


def _to_srgb(x: np.ndarray) -> np.ndarray:
    """Linear Rec.2020 to sRGB values. Colours sRGB cannot hold are pulled toward their own brightness, not clipped,
    so a neon sign keeps its shape."""
    y = np.clip(luma(x), 0, 1)[..., None]
    s = cv2.transform(x, TO_SRGB)
    d = s - y
    hi, lo = d.max(2, keepdims=True), d.min(2, keepdims=True)
    k = np.minimum(np.where(hi > 1e-6, (1 - y) / np.maximum(hi, 1e-6), 9), np.where(lo < -1e-6, y / np.maximum(-lo, 1e-6), 9))
    # full colour up to 90% of the room, then ease into the edge
    q = 1 / np.maximum(k, 1e-6)
    c = np.where(q > 0.9, 0.9 + 0.1 * (1 - np.exp(-(q - 0.9) / 0.1)), q) / np.maximum(q, 1e-6)
    return raw.linear_to_srgb(np.clip(y + d * c, 0, 1)).astype(F)


# --- filters --------------------------------------------------------------------------------------------------------

@functools.lru_cache(maxsize=8)
def _filter_lut(name: str) -> np.ndarray:
    """33^3 RGB table from a .cube file or one of wonhee's saved filters (their colour part)."""
    from pathlib import Path

    from wonhee.edit import filters
    if name.lower().endswith(".cube"):
        text = Path(name).expanduser().read_text(encoding="utf-8", errors="replace")
    elif name in filters.PACK:
        text = filters.cube(filters.PACK[name][1])
    else:
        raise ValueError(f"no filter called {name!r}; use a .cube file or one of {', '.join(filters.PACK)}")
    n, rows = 0, []
    for line in text.splitlines():
        p = line.split()
        if not p or p[0].startswith("#"):
            continue
        if p[0] == "LUT_3D_SIZE":
            n = int(p[1])
        elif p[0][0].isdigit() or p[0][0] in "-.":
            rows.append([float(v) for v in p[:3]])
    if n < 2 or len(rows) != n ** 3:
        raise ValueError(f"{name}: not a 3D .cube file")
    return np.array(rows, F).reshape(n, n, n, 3)  # [b][g][r]


def _apply_cube(s: np.ndarray, cube: np.ndarray) -> np.ndarray:
    n = cube.shape[0]
    p = np.clip(s, 0, 1) * (n - 1)
    i = np.minimum(p.astype(np.int32), n - 2)
    f = p - i
    out = np.zeros_like(s)
    for c in range(8):
        o = [(c >> k) & 1 for k in range(3)]
        w = np.prod([f[..., k] if o[k] else 1 - f[..., k] for k in range(3)], axis=0)
        out += w[..., None] * cube[i[..., 2] + o[2], i[..., 1] + o[1], i[..., 0] + o[0]]
    return out
