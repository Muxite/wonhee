"""Score `wonhee shots moments` against moments a person picked, and refit its weights.

    python scripts/moments_eval.py FOLDER GT.json --cache DIR --models DIR [--fit]

GT.json is [[clip stem, in, out], ...]. Clips are split before tuning by sorted name: even positions are the tune
half, odd positions the hold-out half. Each part is ranked on its own clips with top = TOTAL x its share of the
picked moments (so the whole folder gets TOTAL), and compared with evenly spaced picks of the same count. A pick
matches a person's moment when they overlap by `--overlap` seconds (default 0.5). `--fit` first fits the weights on
the tune half only (logistic regression, needs scikit-learn) and prints them as COEF for analyze/moments.py."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wonhee.analyze import footage, moments  # noqa: E402


def hits(picks, gt, overlap=0.5):
    n = 0
    for stem, a, b in gt:
        if any(Path(p["src"]).stem == stem and min(p["out"], b) - max(p["in"], a) >= min(overlap, b - a) - 1e-9
               for p in picks):
            n += 1
    return n


def even_picks(series, k, span=moments.SPAN):
    """k spans of `span` seconds evenly spaced over the clips laid end to end."""
    order = list(series)
    total = sum(series[p]["dur"] for p in order)
    out = []
    for i in range(k):
        t = (i + 0.5) * total / k
        for p in order:
            d = series[p]["dur"]
            if t < d:
                a = max(0.0, min(t - span / 2, d - span))
                out.append({"src": p, "in": a, "out": a + span})
                break
            t -= d
    return out


def fit(series, gt, tune, text, label_w, C=0.3):
    from sklearn.linear_model import LogisticRegression
    X, y = [], []
    for p, s in series.items():
        if Path(p).stem not in tune or len(s["t"]) < 2:
            continue
        r = np.stack([moments._rk(c) for c in moments.raw_features(s, text, label_w).T], 1)
        lab = np.zeros(len(s["t"]))
        for st, a, b in gt:
            if st == Path(p).stem:
                lab[(s["t"] >= a - 0.3) & (s["t"] <= b + 1.0)] = 1  # the interval ending at t holds the moment
        X.append(r), y.append(lab)
    m = LogisticRegression(C=C, max_iter=3000, class_weight="balanced").fit(np.concatenate(X), np.concatenate(y))
    return m.coef_[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folder"); ap.add_argument("gt"); ap.add_argument("--cache", required=True)
    ap.add_argument("--models", required=True); ap.add_argument("--total", type=int, default=120)
    ap.add_argument("--overlap", type=float, default=0.5); ap.add_argument("--fit", action="store_true")
    ap.add_argument("--labels"); ap.add_argument("--result", help="score this moments.json from the real command too")
    a = ap.parse_args()
    gt = json.loads(Path(a.gt).read_text())
    clips = [p for p in footage.walk(Path(a.folder)) if p.suffix.lower() in footage.VIDEO]
    series = moments.extract(clips, Path(a.cache), Path(a.models), progress=lambda m: print(m, file=sys.stderr))
    labels = moments.read_labels(a.labels)
    text = moments._Clip().text([x[0] for x in labels])
    stems = sorted(Path(p).stem for p in series)
    parts = {"tune": stems[0::2], "hold": stems[1::2], "all": stems}
    if a.fit:
        moments.COEF = fit(series, gt, set(parts["tune"]), text, np.array([x[1] for x in labels], np.float32))
        print("COEF =", np.array2string(moments.COEF, precision=2, separator=", ", max_line_width=110))
    if a.result:
        got = json.loads(Path(a.result).read_text())["moments"]
        print(f"result file: {len(got)} moments, {hits(got, gt, a.overlap)} of {len(gt)} picked moments hit "
              f"(overlap >= {a.overlap} s); even-spaced {hits(even_picks(series, len(got)), gt, a.overlap)}")
    print(f"{'part':5} {'clips':>5} {'GT':>4} {'top':>4} {'tool':>5} {'even':>5} {'gain':>5}")
    for name, st in parts.items():
        g = [x for x in gt if x[0] in st]
        k = round(a.total * len(g) / len(gt))
        sub = {p: s for p, s in series.items() if Path(p).stem in st}
        got = hits(moments.rank(sub, labels, text, top=k), g, a.overlap)
        base = hits(even_picks(sub, k), g, a.overlap)
        print(f"{name:5} {len(st):5} {len(g):4} {k:4} {got:5} {base:5} {got - base:5}")


if __name__ == "__main__":
    main()
