"""Darkroom: how far the small copy shown while a slider moves is from the sharp picture shown after it.

    ~/projects/automax/scripts/capped 8 -- uv run python scripts/darkroom_proxy_diff.py ~/drive/content/photo-taste/pairs OUTDIR

For every raw under the folder (one at a time): the edit "natural" (the page's own starting point) and a heavy edit that leans
on everything that depends on scale (clarity, texture, dehaze, glow, grain, vignette, sharpening). Each is rendered as the
drag copy (512 and 768 px, with guides of that size) and as the sharp picture (1400 px, guides of 1024 px), and the sharp one is
shrunk to the copy's size and compared pixel by pixel in CIE Lab (delta E 76: about 2.3 is the least a person can see).
Also compares the page's old drag copy (900 px with the 1024 px guides) for control. Prints JSON, and writes the worst
photo's drag copy, sharp picture and difference map into OUTDIR. Reads the photos, never writes beside them.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

HEAVY = {"clarity": 40, "texture": 40, "dehaze": 30, "vibrance": 30, "halation": 30, "grain": 30, "vignette": -30,
         "sharpen": 100, "sharpen_radius": 2.0, "contrast": 20}


def lab(a: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(a.astype(np.float32) / 255, cv2.COLOR_RGB2LAB)


def diff(small: np.ndarray, sharp: np.ndarray) -> np.ndarray:
    h, w = small.shape[:2]
    ref = cv2.resize(sharp, (w, h), interpolation=cv2.INTER_AREA)
    return np.linalg.norm(lab(small) - lab(ref), axis=2)


def main(folder: Path, out: Path) -> dict:
    sys.path.insert(0, os.environ.get("DARKROOM_REPO") or str(Path(__file__).resolve().parent.parent))
    work = Path(tempfile.mkdtemp(prefix="darkroom-diff-"))
    os.environ.setdefault("WONHEE_DARKROOM_CACHE", str(Path("~/.cache/wonhee/darkroom").expanduser()))
    from wonhee.darkroom import auto, engine, raw
    from wonhee.darkroom.recipe import put
    res: dict = {}
    worst = (0.0, "", None)
    try:
        for p in sorted(folder.expanduser().rglob("*.ARW")):
            tmp = work / p.name
            shutil.copy(p, tmp)
            s = engine.Session(raw.open_photo(tmp))
            nat, _ = auto.make(s, "natural", None, safe=False)
            for rname, r in (("natural", nat), ("heavy", put(nat, HEAVY, force=True))):
                sharp = s.render(r, 1400)
                for label, long in (("512", 512), ("768", 768), ("old 900", 900)):
                    if label == "old 900":
                        small = s.render(r, long, guides=s.guides(r))
                    else:
                        small = s.render(r, long)
                    d = diff(small, sharp)
                    res.setdefault(p.stem, {})[f"{rname} {label}"] = {"mean": round(float(d.mean()), 2), "p99": round(float(np.percentile(d, 99)), 2)}
                    if label == "768" and rname == "heavy" and d.mean() > worst[0]:
                        worst = (float(d.mean()), p.stem, (small, cv2.resize(sharp, (small.shape[1], small.shape[0]), interpolation=cv2.INTER_AREA), d))
            tmp.unlink()
            del s
        if worst[2] is not None:
            out.mkdir(parents=True, exist_ok=True)
            small, ref, d = worst[2]
            heat = cv2.applyColorMap(np.clip(d * 255 / 12, 0, 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
            both = np.hstack([small, ref, heat[..., ::-1]])
            cv2.imwrite(str(out / f"worst-{worst[1]}-proxy-sharp-diff.jpg"), both[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
    finally:
        shutil.rmtree(work, ignore_errors=True)
    keys = next(iter(res.values())).keys() if res else []
    return {"photos": res, "all photos": {k: {"mean of means": round(float(np.mean([v[k]["mean"] for v in res.values()])), 2),
                                              "worst mean": max(v[k]["mean"] for v in res.values()),
                                              "worst p99": max(v[k]["p99"] for v in res.values())} for k in keys},
            "worst photo (heavy, 768)": worst[1]}


if __name__ == "__main__":
    print(json.dumps(main(Path(sys.argv[1]), Path(sys.argv[2])), indent=1))
