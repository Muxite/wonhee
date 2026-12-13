"""OCR every frame of a reel (tesseract, word boxes) and collapse it into caption spans.

Usage: python scripts/frame_ocr.py VIDEO OUT_DIR [--workers N]

Writes OUT_DIR/ocr_words.csv (frame, word, conf, x, y, w, h, in source px) and OUT_DIR/captions.csv: one row per
run of frames whose recognised line set stays the same, with first/last frame, so a caption's in and out points
are frame-accurate rather than guessed from samples.

Needs opencv-python-headless, pytesseract + the tesseract binary; slow (~0.5 s/frame/worker) (not wonhee dependencies yet: run from a scratch venv with python -I).
"""
from __future__ import annotations

import csv
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import pytesseract


def ocr(args):
    i, img = args
    # text on reels is usually white with a shadow or dark with an outline: OCR the frame and its inverse, keep both
    out = []
    for variant, src in (("pos", img), ("neg", 255 - img)):
        d = pytesseract.image_to_data(src, config="--psm 11", output_type=pytesseract.Output.DICT)
        for k, word in enumerate(d["text"]):
            word = word.strip()
            if len(word) >= 2 and float(d["conf"][k]) >= 70 and any(c.isalnum() for c in word):
                out.append((i, variant, word, float(d["conf"][k]), d["left"][k], d["top"][k], d["width"][k],
                            d["height"][k]))
    return out


def main(video: str, out_dir: str, workers: int = 12) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(video)
    fps = cap.get(cv2.CAP_PROP_FPS)
    frames = []
    while True:
        ok, bgr = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        if g.shape[1] > 1080:
            g = cv2.resize(g, (1080, int(1080 * g.shape[0] / g.shape[1])), interpolation=cv2.INTER_AREA)
        frames.append((len(frames), g))
    with ProcessPoolExecutor(workers) as ex:
        results = list(ex.map(ocr, frames, chunksize=4))
    words = [w for r in results for w in r]
    with open(out / "ocr_words.csv", "w", newline="") as fh:
        wr = csv.writer(fh)
        wr.writerow(["frame", "variant", "word", "conf", "x", "y", "w", "h"])
        wr.writerows(words)
    per = [" ".join(sorted({w[2].lower() for w in r})) for r in results]
    spans, start = [], 0
    for i in range(1, len(per) + 1):
        if i == len(per) or per[i] != per[start]:
            if per[start]:
                spans.append({"first_f": start, "last_f": i - 1, "t_in": round(start / fps, 3),
                              "t_out": round(i / fps, 3), "frames": i - start, "words": per[start]})
            start = i
    with open(out / "captions.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=["first_f", "last_f", "t_in", "t_out", "frames", "words"])
        wr.writeheader()
        wr.writerows(spans)
    print(video, len(frames), "frames,", len(spans), "text spans")


if __name__ == "__main__":
    w = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else 12
    main(sys.argv[1], sys.argv[2], w)
