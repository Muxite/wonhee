"""Cull one day of raws down to the few worth editing.

Why this exists: a photographer works a scene by shooting it again and again while the screens, traffic or people
change. Look-alike grouping (hashes, embeddings) splits those frames apart because the screens differ, or lumps every
crop of a place together. Here frames are grouped by the parts that do NOT change (building edges matched with SIFT),
and only frames with nearly the same crop compete. Code groups and measures; an agent or the owner decides; code files.

    python -m wonhee.photo_cull prep  DAY WORK              # full-frame previews, sharpness, groups, one sheet per group
    python -m wonhee.photo_cull check DAY WORK/decisions.json
    python -m wonhee.photo_cull apply DAY WORK/decisions.json --go
    python -m wonhee.photo_cull undo  DAY --go

decisions.json: {"DSC08073": {"tier": "top|gem|keep|cut", "why": "one line"}, ...}
How to decide: docs/playbooks/photo-cull.md. `prep` needs rawpy (`uv run --with rawpy ...`)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
from collections import Counter
from pathlib import Path

RAWS = (".arw", ".dng")
TIERS = ("top", "gem", "keep", "cut")
SAME_FRAMING = 0.70   # frame overlap; 0.70 reproduced the by-eye groups on 2026-12-20 (0.60 mixed tall and level shots)
MIN_INLIERS = 25      # matched fixed points needed to call two frames the same place
LOG = "_cull.tsv"


def raws(day: Path) -> list[Path]:
    return sorted(p for p in day.iterdir() if p.is_file() and p.suffix.lower() in RAWS)


def develop(raw: Path, dest: Path, side: int = 1600) -> dict:
    """The full sensor frame (the camera JPG can be a 16:9 crop of it) plus an edge-sharpness number."""
    import cv2
    import numpy as np
    import rawpy
    with rawpy.imread(str(raw)) as r:
        rgb = r.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=8, bright=1.6)
    im = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    k = side / max(im.shape[:2])
    if not cv2.imwrite(str(dest), cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)):
        raise OSError(f"could not write {dest}")
    return {"width": im.shape[1], "height": im.shape[0], "sharp": sharpness(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY))}


def sharpness(gray) -> float | None:
    """Fine-edge over coarse-edge strength, median over textured tiles. Compare within a group only: it follows the
    lens and the subject, and it cannot tell a shaken background from the blur of a good pan. None = no edges."""
    import cv2
    import numpy as np
    g = gray.astype(np.float32)

    def edges(sigma):
        b = cv2.GaussianBlur(g, (0, 0), sigma)
        return np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    fine, coarse, t, out = edges(1.2), edges(4), 300, []
    for y in range(0, g.shape[0] - t + 1, t):
        for x in range(0, g.shape[1] - t + 1, t):
            c = np.percentile(coarse[y:y + t, x:x + t], 99)
            if c > 25:
                out.append(np.percentile(fine[y:y + t, x:x + t], 99) / c)
    return round(float(np.median(out)), 2) if out else None


def overlap(fa, fb) -> float:
    """How much of the frame two pictures share, from matched fixed structure. 0 = not the same place."""
    import cv2
    import numpy as np
    (ka, da, sa), (kb, db, sb) = fa, fb
    if da is None or db is None or min(len(ka), len(kb)) < MIN_INLIERS:
        return 0.0
    pairs = cv2.FlannBasedMatcher({"algorithm": 1, "trees": 4}, {"checks": 48}).knnMatch(da, db, k=2)
    good = [p[0] for p in pairs if len(p) == 2 and p[0].distance < 0.72 * p[1].distance]
    if len(good) < MIN_INLIERS:
        return 0.0
    m, mask = cv2.estimateAffinePartial2D(np.float32([ka[g.queryIdx].pt for g in good]),
                                          np.float32([kb[g.trainIdx].pt for g in good]), ransacReprojThreshold=5)
    if m is None or int(mask.sum()) < MIN_INLIERS:
        return 0.0
    h, w = sa
    quad = np.float32(np.float32([[0, 0], [w, 0], [w, h], [0, h]]) @ m[:, :2].T + m[:, 2])
    box = np.float32([[0, 0], [sb[1], 0], [sb[1], sb[0]], [0, sb[0]]])
    inter = cv2.intersectConvexConvex(quad, box)[0]
    return float(inter / max(cv2.contourArea(quad), sb[0] * sb[1]))


def group(previews: dict[str, Path], same: float = SAME_FRAMING) -> list[list[str]]:
    import cv2
    sift, clahe, feats = cv2.SIFT_create(4000, contrastThreshold=0.02), cv2.createCLAHE(3, (8, 8)), {}
    for s, p in previews.items():
        g = cv2.imread(str(p), 0)
        k = 1200 / max(g.shape)
        g = clahe.apply(cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        feats[s] = (*sift.detectAndCompute(g, None), g.shape)
    names, parent = sorted(previews), {s: s for s in previews}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            if root(a) != root(b) and overlap(feats[a], feats[b]) >= same:
                parent[root(b)] = root(a)
    out: dict[str, list[str]] = {}
    for s in names:
        out.setdefault(root(s), []).append(s)
    return sorted(out.values())


def sheet(stems: list[str], work: Path, info: dict, dest: Path, tile: int = 640) -> None:
    from PIL import Image, ImageDraw
    cols = min(3, len(stems))
    im = Image.new("RGB", (cols * (tile + 8), -(-len(stems) // cols) * (tile + 26)), "#111")
    d = ImageDraw.Draw(im)
    for i, s in enumerate(stems):
        p = Image.open(work / f"{s}.jpg").point(lambda v: int(255 * (v / 255) ** 0.72))
        p.thumbnail((tile, tile))
        x, y = i % cols * (tile + 8), i // cols * (tile + 26)
        im.paste(p, (x, y + 22))
        d.text((x + 4, y + 5), f"{s}   sharp {info[s]['sharp']}", fill="white")
    im.save(dest, quality=88)


def prep(day: Path, work: Path) -> list[list[str]]:
    work.mkdir(parents=True, exist_ok=True)
    info = {p.stem: develop(p, work / f"{p.stem}.jpg") for p in raws(day)}
    groups = group({s: work / f"{s}.jpg" for s in info})
    for i, g in enumerate(groups, 1):
        sheet(g, work, info, work / f"group-{i:02d}.jpg")
    (work / "groups.json").write_text(json.dumps({"groups": groups, "frames": info}, indent=1), encoding="utf-8")
    return groups


def load(day: Path, path: Path) -> dict[str, dict]:
    """Decisions, refused unless every raw in the day has exactly one valid tier and a reason."""
    dec = json.loads(path.read_text(encoding="utf-8"))
    have = {p.stem for p in raws(day)}
    bad = [f"{s}: no decision" for s in sorted(have - dec.keys())]
    bad += [f"{s}: no raw in {day.name}" for s in sorted(dec.keys() - have)]
    bad += [f"{s}: tier must be one of {TIERS}" for s, d in dec.items() if d.get("tier") not in TIERS]
    bad += [f"{s}: say why" for s, d in dec.items() if not d.get("why")]
    if bad:
        raise ValueError("\n".join(bad))
    return dec


def plan(day: Path, dec: dict[str, dict]) -> list[tuple[str, Path, Path]]:
    """cut: every file of the picture moves to pruned/. gem: copies in gem/. top: copies in gem/ and top/."""
    files: dict[str, list[Path]] = {}
    for p in sorted(day.iterdir()):
        if p.is_file() and p.stem in dec:
            files.setdefault(p.stem, []).append(p)
    ops = []
    for s, d in sorted(dec.items()):
        for f in files[s]:
            if d["tier"] == "cut":
                ops.append(("move", f, day / "pruned" / f.name))
            if d["tier"] in ("gem", "top"):
                ops.append(("copy", f, day / "gem" / f.name))
            if d["tier"] == "top":
                ops.append(("copy", f, day / "top" / f.name))
    return ops


def _digest(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as fh:
        for b in iter(lambda: fh.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def apply(day: Path, dec: dict[str, dict]) -> int:
    if (day / LOG).exists():
        raise FileExistsError(f"{day / LOG} exists: this day is already culled, run undo first")
    ops = plan(day, dec)
    clash = [str(d) for _, _, d in ops if d.exists()]
    if clash:
        raise FileExistsError(f"would overwrite {clash[:3]}")
    with (day / LOG).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["op", "file", "to", "tier", "why"])
        for op, a, b in ops:
            b.parent.mkdir(exist_ok=True)
            # logged before the file moves, so a crash half way can still be undone
            w.writerow([op, a.name, b.relative_to(day).as_posix(), dec[a.stem]["tier"], dec[a.stem]["why"]])
            fh.flush()
            if op == "move":
                a.rename(b)
            else:
                shutil.copy2(a, b)
                if _digest(a) != _digest(b):
                    raise OSError(f"copy differs: {b}")
        for s, d in sorted(dec.items()):
            if d["tier"] == "keep":
                w.writerow(["stay", s, "", "keep", d["why"]])
    return len(ops)


def undo(day: Path) -> int:
    """Put cut files back and drop the gem/top copies, but only copies that still match their original."""
    n = 0
    with (day / LOG).open(encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh, delimiter="\t"))
    for r in rows:
        a, b = day / r["file"], day / r["to"]
        if r["op"] == "move" and b.is_file():
            if a.exists():
                raise FileExistsError(a)
            b.rename(a)
            n += 1
        elif r["op"] == "copy" and b.is_file() and a.is_file() and _digest(a) == _digest(b):
            b.unlink()
            n += 1
    (day / LOG).unlink()
    return n


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="wonhee.photo_cull")
    ap.add_argument("cmd", choices=["prep", "check", "apply", "undo"])
    ap.add_argument("day", type=Path)
    ap.add_argument("arg", type=Path, nargs="?", help="work folder (prep) or decisions.json (check, apply)")
    ap.add_argument("--go", action="store_true", help="really move and copy; without it only the plan is printed")
    a = ap.parse_args(argv)
    if a.cmd != "undo" and a.arg is None:
        ap.error(f"{a.cmd} needs a second path")
    if a.cmd == "prep":
        for i, g in enumerate(prep(a.day, a.arg), 1):
            print(f"group {i:02d}: {' '.join(g)}")
    elif a.cmd == "undo":
        print(f"put back {undo(a.day)} files" if a.go else f"would undo {a.day / LOG}; add --go")
    else:
        dec = load(a.day, a.arg)
        print(dict(Counter(d["tier"] for d in dec.values())))
        if a.cmd == "apply":
            print(f"done: {apply(a.day, dec)} file operations" if a.go
                  else f"would do {len(plan(a.day, dec))} file operations; add --go")


if __name__ == "__main__":
    main()
