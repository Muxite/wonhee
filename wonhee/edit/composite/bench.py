"""The photobash benchmark: reproducible, public-safe numbers for "does the pipeline beat a naive paste".

Test set: 60 CC0 photos (StockSnap via Openverse; manifest `benchset.json` with URL and sha256), downloaded on
demand into `<home>/photobash/benchset`, never committed. Two parts:

1. Ground-truth harmonization (`gt`), the iHarmony4 construction (Cong et al. 2020): cut the subject out of a real
   photo, change only the subject's light (exposure, white balance, saturation, contrast; seeded), then ask the
   harmonizer to undo it with the untouched rest of the photo as the plate. The untouched photo is the answer, so the
   error is exact: foreground MSE (0..255 scale, the iHarmony fMSE) and mean OKLab distance x100 in the subject.
   Grain and blur are left out here (they are random or not perturbed); the estimators are tested separately.
2. Scenes (`scenes`): fixed element/plate pairs rendered naive and full; the measured checks (check.py) per scene,
   plus wall time per stage.

The judge is fixed: a change to the harmonizer is kept only if the gt fMSE median drops and the scene checks do not
regress. Results go to `<out>/results.json`, sheets to `<out>/*.jpg`; `wonhee photobash bench` logs the trial
(autoresearch loop `wonhee-photobash`).
"""
from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import httpx
import numpy as np

from wonhee.edit import mask as mk
from wonhee.edit.composite import color as C, harmonize as Hm, matte as Mt

MANIFEST = Path(__file__).with_name("benchset.json")
# the scenes: (element, plate, placement, shadow azimuth). Picked by eye from the set: varied light (desert noon,
# golden hour, indoor window, overcast city), people, an animal, objects.
SCENES = [
    ("woman-standing-1", "desert-0", {"at": [0.38, 0.9], "horizon": 0.42, "real_height_m": 1.7}, -160),
    ("woman-standing-1", "street-1", {"at": [0.6, 0.95], "horizon": 0.38, "real_height_m": 1.7}, 120),
    ("vase-1", "kitchen-table-2", {"at": [0.3, 0.8], "height": 0.38}, -150),
    ("dog-0", "meadow-0", {"at": [0.6, 0.96], "height": 0.3}, 150),
    ("chair-2", "living-room-0", {"at": [0.22, 0.95], "height": 0.45}, 160),
    ("dog-2", "wooden-floor-2", {"at": [0.5, 0.96], "height": 0.16}, 135),
]


def images(dest: Path) -> dict[str, Path]:
    """The bench photos by stem, downloading any that are missing (sha256 checked)."""
    man = json.loads(MANIFEST.read_text())
    dest.mkdir(parents=True, exist_ok=True)
    out = {}
    with httpx.Client(timeout=60, follow_redirects=True, headers={"User-Agent": "Mozilla/5.0"}) as cl:
        for e in man["images"]:
            p = dest / e["file"]
            if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest() != e["sha256"]:
                b = cl.get(e["url"]).content
                if hashlib.sha256(b).hexdigest() != e["sha256"]:
                    continue  # the source changed the file: skip it rather than bench on something else
                p.write_bytes(b)
            out[p.stem] = p
    return out


# ---------------------------------------------------------------- ground truth

def perturb(im: np.ndarray, alpha: np.ndarray, seed: int) -> tuple[np.ndarray, dict]:
    """Relight the subject only: exposure +-0.7 stop, a white-balance tilt, saturation x0.6..1.5, contrast
    gamma 0.75..1.33. Returns the composite (float BGR) and the draw."""
    rng = np.random.default_rng(seed)
    ev = float(rng.uniform(-0.7, 0.7))
    temp = float(rng.uniform(-0.35, 0.35))
    tint = float(rng.uniform(-0.15, 0.15))
    sat = float(np.exp(rng.uniform(np.log(0.6), np.log(1.5))))
    gam = float(np.exp(rng.uniform(np.log(0.75), np.log(1.33))))
    gain = np.array([np.exp(-temp), np.exp(tint), np.exp(temp)], np.float32) * 2 ** ev  # BGR
    f = C.lin(im) * gain
    f = C.srgb(f)
    lab = C.lab(np.clip(f, 0, 1))
    lab[..., 0] = np.clip(lab[..., 0], 0, 1) ** gam
    lab[..., 1:] *= sat
    f = C.bgr(lab)
    a = alpha[..., None]
    return f * a + im * (1 - a), {"ev": round(ev, 3), "temp": round(temp, 3), "tint": round(tint, 3),
                                  "sat": round(sat, 3), "gamma": round(gam, 3)}


def errors(out: np.ndarray, truth: np.ndarray, alpha: np.ndarray) -> dict:
    m = alpha > 0.5
    d = (out - truth)[m] * 255
    de = np.linalg.norm(C.lab(out)[m] - C.lab(truth)[m], axis=-1) * 100
    return {"fmse": round(float((d ** 2).mean()), 2), "de": round(float(de.mean()), 3)}


def reinhard(fg: np.ndarray, alpha: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """The classic global baseline: OKLab mean/std of the element set to the plate's (Reinhard et al. 2001)."""
    ew = (alpha > 0.5).astype(np.float32)
    pw = 1 - (alpha > 0.02).astype(np.float32)
    le, lp = C.lab(fg), C.lab(plate)
    (me, se), (mp, sp) = C.wstats(le, ew), C.wstats(lp, pw)
    return C.bgr((le - me) * (sp / np.maximum(se, 1e-4)) + mp)


def gt_one(args) -> dict | None:
    stem, path, alpha_path, seed, variants = args
    im = C.to_float(cv2.imread(str(path)))
    alpha = cv2.imread(str(alpha_path), cv2.IMREAD_UNCHANGED).astype(np.float32) / 65535
    cov = float((alpha > 0.5).mean())
    if not 0.03 <= cov <= 0.7:
        return None
    comp, draw = perturb(im, alpha, seed)
    row = {"image": stem, "seed": seed, "draw": draw, "coverage": round(cov, 3),
           "before": errors(comp, im, alpha)}
    a3 = alpha[..., None]
    r = reinhard(comp, alpha, im)
    row["reinhard"] = errors(r * a3 + im * (1 - a3), im, alpha)
    for name, h in variants.items():
        hh = Hm.Harmony.model_validate({**h, "grain": 0, "blur": 0})
        f, a, _ = Hm.harmonize(comp, alpha, im, hh)
        row[name] = errors(f * a3 + im * (1 - a3), im, alpha)
    return row


# The ladder that set the defaults (2026-12-17, n=98, see docs/production/photobash.md "Measured"): white balance
# alone helps; every "pull the element's lightness / chroma toward its surroundings" transfer hurts, Reinhard most.
VARIANTS = {
    "default": {},
    "wb_edge": {"illum": "edge"},
    "wb_full": {"wb": 1.0},
    "wb_light": {"wb": 0.3},
    "tone_mean": {"tone": 0.5},
    "tone_edge_lo": {"tone_mode": "edge", "tone": 0.25},
    "sat_lo": {"saturation": 0.25},
}


def run_gt(stems: dict[str, Path], models_dir: Path, cache_dir: Path, *, seeds: int = 2,
           variants: dict | None = None, workers: int = 6, progress=None) -> dict:
    variants = variants or VARIANTS
    jobs = []
    for stem, p in sorted(stems.items()):
        im = cv2.imread(str(p))
        Mt.cutout(im, models_dir, model="birefnet-lite", cache_dir=cache_dir, decontam=False)  # fills the cache
        ap = cache_dir / f"{Mt._key(np.ascontiguousarray(im), 'birefnet-lite', True)}.png"
        for s in range(seeds):
            jobs.append((stem, p, ap, 1000 * s + sum(map(ord, stem)), variants))
        if progress:
            progress(f"bench: matte {stem}")
    mk._release_sessions()  # the ONNX session is not needed any more: give its arena back before the grading
    # threads, not processes: the work is numpy/cv2 (they release the GIL) and a forked 9 GB parent is a bad idea
    with ThreadPoolExecutor(max_workers=workers) as ex:
        rows = [r for r in ex.map(gt_one, jobs) if r]
    keys = ["before", "reinhard", *variants]
    agg = {k: {"fmse_median": round(float(np.median([r[k]["fmse"] for r in rows])), 2),
               "fmse_mean": round(float(np.mean([r[k]["fmse"] for r in rows])), 2),
               "de_mean": round(float(np.mean([r[k]["de"] for r in rows])), 3),
               "better_than_before": round(float(np.mean([r[k]["fmse"] < r["before"]["fmse"] for r in rows])), 3)}
           for k in keys}
    return {"n": len(rows), "summary": agg, "rows": rows}


# ---------------------------------------------------------------- scenes

def scene_specs(stems: dict[str, Path]) -> list[tuple[str, dict]]:
    out = []
    for el, pl, place, az in SCENES:
        if el in stems and pl in stems:
            out.append((f"{el}__{pl}", {"plate": str(stems[pl]), "max_side": 1600, "layers": [
                {"image": str(stems[el]), "place": place, "shadow": {"azimuth": az}}]}))
    return out


def run_scenes(stems: dict[str, Path], env, out_dir: Path, progress=None) -> list[dict]:
    from wonhee.edit.composite import scene as S, sheet
    rows = []
    for name, raw in scene_specs(stems):
        sc = S.Scene.model_validate(raw)
        res = {}
        for label, s in (("naive", S.naive(sc)), ("full", sc)):
            t0 = time.perf_counter()
            r = S.render(s, out_dir, env)
            res[label] = {"image": r.image, "check": r.layers[0]["check"], "timings": r.timings,
                          "wall_s": round(time.perf_counter() - t0, 2), "report": r.layers[0]}
        sheet.before_after(res["naive"]["image"], res["full"]["image"], res["naive"]["check"],
                           res["full"]["check"], out_dir / f"{name}.jpg", title=name.replace("__", " on "),
                           zoom_box=sheet.zoom_for(res["full"]["report"], aspect=1.0 / 0.75))
        rows.append({"scene": name, **{k: {kk: vv for kk, vv in v.items() if kk not in ("image", "report")}
                                       for k, v in res.items()}})
        if progress:
            progress(f"bench: scene {name}")
    return rows
