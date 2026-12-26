"""Cull one day of photos (camera and phone) down to the few worth editing.

Why this exists: a photographer works a scene by shooting it again and again while the screens, traffic or people
change. Look-alike grouping (hashes, embeddings) splits those frames apart because the screens differ, or lumps every
crop of a place together. Here frames are grouped by the parts that do NOT change (building edges matched with SIFT):

    scene = the same place, any lens, phone and camera together      set = the same framing, so only one can win

Code groups and measures, an agent proposes, the owner decides on a side-by-side page, code files. A vision model is
only allowed to say "this is a receipt" or "this is one person": its taste did not match the owner's.

    python -m wonhee.photo_cull prep   DAY WORK            # previews, sharpness, phone/camera clock, scenes and sets
    python -m wonhee.photo_cull screen WORK                # junk / one-person flags from the claude and codex plans
    python -m wonhee.photo_cull page   WORK decisions.json # WORK/page: the side-by-side review page
    python -m wonhee.photo_cull merge  DAY decisions.json picks.json   # the owner's picks win; also logs them as labels
    python -m wonhee.photo_cull labels WORK decisions.json out.jsonl   # one line per photo, for other tools
    python -m wonhee.photo_cull check  DAY decisions.json
    python -m wonhee.photo_cull apply  DAY decisions.json --go         # run it again after changes: it re-files
    python -m wonhee.photo_cull undo   DAY --go

decisions.json: {"DSC08073": {"tier": "top|gem|keep|cut", "why": "one line"}, ...}
How to decide: docs/playbooks/photo-cull.md. `prep` needs rawpy (`uv run --with rawpy ...`)."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from itertools import combinations
from pathlib import Path

RAWS = (".arw", ".dng")
JPGS = (".jpg", ".jpeg")
TIERS = ("top", "gem", "keep", "cut")
SAME_FRAMING = 0.70   # frame overlap; 0.70 reproduced the by-eye groups on 2026-12-20 (0.60 mixed tall and level shots)
SAME_PLACE = 0.15     # overlap that makes one scene; joined phone and camera shots of a place on both test days
MIN_INLIERS = 25      # matched fixed points needed to call two frames the same place
MAX_ZOOM = 3.4        # a match that needs more zoom than this is a few points collapsing into a dot, not a place
LOG = "_cull.tsv"
LABELS = "_picks.jsonl"   # every choice the owner made, with what it was compared against: training data for later
QUICK_HITS = 5
BATCH = 3             # full-size photos held in memory at once (peak ~1 GB)
FLAGS = ("ok", "junk", "one_person")
OUTCOME = {"top": "edit candidate", "gem": "edit candidate", "keep": "documentary", "cut": "reject"}


# ---------------------------------------------------------------- files

def files_of(day: Path) -> dict[str, list[Path]]:
    """stem -> its files in the day folder (raw, jpg, sidecar). A stem counts as a photo if it has a raw or a jpg."""
    out: dict[str, list[Path]] = {}
    for p in sorted(day.iterdir()):
        if p.is_file() and not p.name.startswith(("_", ".")):
            out.setdefault(p.stem, []).append(p)
    return {s: fs for s, fs in out.items() if any(f.suffix.lower() in RAWS + JPGS for f in fs)}


def _one(files: list[Path], kinds: tuple) -> Path | None:
    return next((f for f in files if f.suffix.lower() in kinds), None)


# ---------------------------------------------------------------- previews and measurements

def _develop(raw: Path, half: bool):
    import cv2
    import rawpy
    with rawpy.imread(str(raw)) as r:   # half size skips demosaicing: about 5x faster and a quarter of the memory
        try:
            return cv2.cvtColor(r.postprocess(use_camera_wb=True, no_auto_bright=True, output_bps=8, bright=1.6,
                                              half_size=half), cv2.COLOR_RGB2BGR)
        except rawpy.LibRawError:   # a phone DNG with newer compression: LibRaw reads its header but not its pixels
            pass
    with rawpy.imread(str(raw)) as r:   # opened again: after a failed decode LibRaw no longer hands out the JPEG
        return _embedded(r)


def _embedded(r):
    """The full-size JPEG a phone puts inside its raw, turned the way the raw says."""
    import cv2
    import numpy as np
    import rawpy
    try:
        im = cv2.imdecode(np.frombuffer(r.extract_thumb().data, np.uint8), cv2.IMREAD_COLOR)
    except (rawpy.LibRawError, cv2.error, ValueError):
        im = None
    if im is None:
        raise ValueError("unreadable photo: raw pixels cannot be decoded and there is no JPEG inside")
    turn = {5: cv2.ROTATE_90_COUNTERCLOCKWISE, 6: cv2.ROTATE_90_CLOCKWISE}.get(r.sizes.flip)
    return cv2.rotate(im, turn) if turn is not None and im.shape[1] > im.shape[0] else im


def _raw_shape(raw: Path) -> tuple[int, int] | None:
    """None = no raw data inside. Phone transfers can leave a plain JPEG behind under a .dng name."""
    import rawpy
    try:
        with rawpy.imread(str(raw)) as r:
            h, w = r.sizes.height, r.sizes.width
            return (w, h) if r.sizes.flip in (5, 6) else (h, w)
    except rawpy.LibRawError:
        return None


def _tones(full, jpg):
    """Give the full raw frame the camera JPG's tones, so the preview looks like the photo, not like a flat raw."""
    import cv2
    import numpy as np
    out = np.empty_like(full)
    for c in range(3):
        a, b = (np.cumsum(np.bincount(x[..., c].ravel(), minlength=256)) / x[..., c].size for x in (full, jpg))
        lut = cv2.GaussianBlur(np.interp(a, b, np.arange(256)).reshape(1, -1), (9, 1), 0).ravel()
        out[..., c] = np.clip(np.maximum.accumulate(lut), 0, 255).astype(np.uint8)[full[..., c]]
    return out


def _resize(im, side: int):
    import cv2
    k = side / max(im.shape[:2])
    return cv2.resize(im, None, fx=k, fy=k, interpolation=cv2.INTER_AREA) if k < 1 else im


def preview(files: list[Path], dest: Path, side: int = 1600) -> dict:
    """The whole sensor frame. A camera that saves a raw and a JPG took one photo: the raw is what gets reviewed, never the
    JPG, which can also be a 16:9 crop. A phone's JPG is a finished merge of many frames, so it stays unless it is a crop."""
    import cv2
    raw, jpg = _one(files, RAWS), _one(files, JPGS)
    full = _raw_shape(raw) if raw else None
    im = cv2.imread(str(jpg)) if jpg else None
    if im is None and raw and not full:
        im = cv2.imread(str(raw))
    if im is None and not full:
        raise ValueError(f"unreadable photo: {jpg or raw}")
    size = im.shape[:2] if im is not None else None
    crop = False
    if full:
        crop = size is not None and abs((full[1] / full[0]) / (size[1] / size[0]) - 1) > 0.02
        size = full if crop or size is None else size
    if im is None:
        im = _develop(raw, half=False)
        small = _resize(im, side)
    else:
        small = _resize(im, side)
        if full and (crop or raw.suffix.lower() == ".arw"):   # a camera's raw is the photo; its JPG only lends the tones
            small = _tones(_resize(_develop(raw, half=True), side), small)
    if not cv2.imwrite(str(dest), small, [cv2.IMWRITE_JPEG_QUALITY, 86]):
        raise OSError(f"could not write {dest}")
    return {"file": (raw or jpg).name, "width": size[1], "height": size[0], "sharp": sharpness(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)),
            "raw": bool(full), "fake_raw": bool(raw and not full), "jpg_is_crop": crop, **_exif(jpg or raw)}


def _exif(p: Path) -> dict:
    """Capture time (seconds, camera's own clock) and device. A raw without a readable EXIF block gives neither."""
    from PIL import Image
    try:
        with Image.open(p) as im:
            ex = im.getexif()
            t = ex.get_ifd(0x8769).get(0x9003) or ex.get(0x0132)
            t = datetime.strptime(str(t)[:19], "%Y:%m:%d %H:%M:%S").timestamp() if t else None
            return {"time": t, "device": str(ex.get(0x0110) or "").strip() or None}
    except (OSError, ValueError, SyntaxError):
        return {"time": None, "device": None}


def sharpness(gray) -> float | None:
    """Fine-edge over coarse-edge strength, median over textured tiles. Compare within a set only: it follows the
    lens and the subject, and it cannot tell a shaken background from the blur of a good pan. None = no edges."""
    import cv2
    import numpy as np
    t, pad, out = 300, 24, []

    def edges(g, sigma):
        b = cv2.GaussianBlur(g, (0, 0), sigma)
        return np.hypot(cv2.Sobel(b, cv2.CV_32F, 1, 0), cv2.Sobel(b, cv2.CV_32F, 0, 1))
    for y in range(0, gray.shape[0] - t + 1, t):   # one strip at a time: a whole 24 MP frame here needs ~600 MB
        top = min(pad, y)
        g = gray[y - top:y + t + pad].astype(np.float32)
        fine, coarse = (edges(g, k)[top:top + t] for k in (1.2, 4))
        for x in range(0, gray.shape[1] - t + 1, t):
            c = np.percentile(coarse[:, x:x + t], 99)
            if c > 25:
                out.append(np.percentile(fine[:, x:x + t], 99) / c)
    return round(float(np.median(out)), 2) if out else None


# ---------------------------------------------------------------- the same place, the same framing

def match(fa, fb) -> dict | None:
    """How frame a lies over frame b, from matched fixed structure. None = not the same place."""
    import cv2
    import numpy as np
    (ka, da, sa), (kb, db, sb) = (f["full"] for f in (fa, fb))
    ia, ib = _pairs(da, db)
    if len(ia) < MIN_INLIERS:
        return None
    m, mask = cv2.estimateAffinePartial2D(ka[ia], kb[ib], ransacReprojThreshold=5)
    if m is None or int(mask.sum()) < MIN_INLIERS or not 1 / MAX_ZOOM < np.hypot(m[0, 0], m[1, 0]) < MAX_ZOOM:
        return None
    h, w = sa
    quad = np.float32(np.float32([[0, 0], [w, 0], [w, h], [0, h]]) @ m[:, :2].T + m[:, 2])
    box = np.float32([[0, 0], [sb[1], 0], [sb[1], sb[0]], [0, sb[0]]])
    inter = cv2.intersectConvexConvex(quad, box)[0]
    # the move from a's pixels to b's, in units of a frame width, so a page can lay one over the other at any size
    return {"overlap": round(float(inter / max(cv2.contourArea(quad), sb[0] * sb[1])), 3), "points": int(mask.sum()),
            "move": [round(float(v), 5) for v in (m[0, 0] * w / sb[1], m[1, 0] * w / sb[1], m[0, 2] / sb[1], m[1, 2] / sb[1])]}


def _pairs(da, db):
    """Exact nearest neighbours that are clearly better than the runner-up. FLANN is quicker per call but random: it
    put one photo in a different scene from run to run."""
    import numpy as np
    if min(len(da), len(db)) < 3:
        return np.zeros(0, int), np.zeros(0, int)

    def unit(d):   # RootSIFT
        d = d.astype(np.float32)
        return np.sqrt(d / np.maximum(d.sum(1, keepdims=True), 1e-6))
    like = unit(da) @ unit(db).T
    two = np.argpartition(like, -2, axis=1)[:, -2:]
    v = np.take_along_axis(like, two, 1)
    best, rows = v.argmax(1), np.arange(len(v))
    ok = np.flatnonzero((1 - v[rows, best]) < 0.72 ** 2 * (1 - v[rows, 1 - best]))
    return ok, two[ok, best[ok]]


def _features(p: Path) -> dict:
    """Two looks at each photo: a small one to throw out hopeless pairs, a full one for the real comparison."""
    import cv2
    import numpy as np
    g0, out = cv2.imread(str(p), 0), {}
    for name, side, n in (("quick", 600, 1000), ("full", 1200, 4000)):
        k = side / max(g0.shape)
        g = cv2.createCLAHE(3, (8, 8)).apply(cv2.resize(g0, None, fx=k, fy=k, interpolation=cv2.INTER_AREA))
        kp, d = cv2.SIFT_create(n, contrastThreshold=0.02).detectAndCompute(g, None)
        out[name] = (np.float32([q.pt for q in kp]).reshape(-1, 2),
                     d.astype(np.uint8) if d is not None else np.zeros((0, 128), np.uint8), g.shape)
    return out


def matches(previews: dict[str, Path], workers: int = 8) -> dict[tuple[str, str], dict]:
    names = sorted(previews)
    with ThreadPoolExecutor(workers) as ex:   # OpenCV and numpy release the GIL
        feats = dict(zip(names, ex.map(lambda s: _features(previews[s]), names)))

        def pair(ab):
            a, b = feats[ab[0]], feats[ab[1]]
            # 5 quick hits dropped 85 to 88% of the pairs of a 144-photo day and no true one
            return ab, match(a, b) if len(_pairs(a["quick"][1], b["quick"][1])[0]) >= QUICK_HITS else None
        return {ab: m for ab, m in ex.map(pair, combinations(names, 2)) if m}


def cluster(names, links) -> list[list[str]]:
    parent = {s: s for s in names}

    def root(x):
        while parent[x] != x:
            x = parent[x]
        return x
    for a, b in links:
        parent[root(a)] = root(b)
    out: dict[str, list[str]] = {}
    for s in sorted(names):
        out.setdefault(root(s), []).append(s)
    return sorted(out.values())


def group(previews: dict[str, Path], same: float = SAME_FRAMING) -> list[list[str]]:
    return cluster(previews, [ab for ab, m in matches(previews).items() if m["overlap"] >= same])


def clock_offsets(info: dict, found: dict) -> dict[str, float]:
    """Seconds to add to each device's clock so its shots line up with the busiest device. A camera clock is often an
    hour off a phone's. Shots of one place vote for an offset; the offset most pairs agree on (within 3 min) wins."""
    dev = Counter(i["device"] for i in info.values() if i["time"] and i["device"])
    out = {d: 0.0 for d in dev}
    if not dev:
        return out
    main = dev.most_common(1)[0][0]
    for d in dev:
        gaps = []
        for a, b in found if d != main else ():
            pair = {info[x]["device"]: info[x]["time"] for x in (a, b)}
            if pair.get(d) and pair.get(main):
                gaps.append(pair[main] - pair[d])
        if len(gaps) >= 3:
            near = max(([g for g in gaps if abs(g - c) <= 180] for c in gaps), key=len)
            out[d] = sorted(near)[len(near) // 2]
    return out


def arrange(info: dict, found: dict) -> list[dict]:
    """Scenes in time order, each holding its sets (biggest first) with a reference frame the others line up to."""
    off = clock_offsets(info, found)
    when = {s: (i["time"] + off.get(i["device"], 0)) if i["time"] else float("inf") for s, i in info.items()}
    scenes = []
    for sc in cluster(info, [ab for ab, m in found.items() if m["overlap"] >= SAME_PLACE]):
        near = {ab: m for ab, m in found.items() if m["overlap"] >= SAME_FRAMING and ab[0] in sc and ab[1] in sc}
        sets = []
        for st in cluster(sc, near):
            links = Counter(x for ab in near for x in ab if ab[0] in st)
            ref = max(st, key=lambda s: (links[s], s))
            move = {}
            for s in st:
                m = near.get((s, ref))
                if m:
                    move[s] = m["move"]
                elif (ref, s) in near:
                    move[s] = _inverse(near[(ref, s)]["move"], info[ref], info[s])
            sets.append({"frames": sorted(st, key=lambda s: (when[s], s)), "ref": ref, "move": move})
        sets.sort(key=lambda g: (-len(g["frames"]), when[g["frames"][0]]))
        scenes.append({"sets": sets, "time": min(when[s] for s in sc)})
    scenes.sort(key=lambda s: s["time"])
    for n, sc in enumerate(scenes, 1):
        sc["id"], sc["time"] = f"s{n:02d}", None if sc["time"] == float("inf") else sc["time"]
        for k, st in enumerate(sc["sets"], 1):
            st["id"] = f"{sc['id']}-{k}"
    return scenes


def _inverse(mv, a: dict, b: dict) -> list[float]:
    """Turn 'a over b' into 'b over a'. Units: each frame's own width."""
    c, s, tx, ty = mv
    d = c * c + s * s
    return [round(v, 5) for v in (c / d, -s / d, -(c * tx + s * ty) / d, (s * tx - c * ty) / d)]


def prep(day: Path, work: Path) -> list[dict]:
    work.mkdir(parents=True, exist_ok=True)
    photos = files_of(day)
    if not photos:
        raise FileNotFoundError(f"no photos in {day}")
    seen = work / "frames.json"
    info = json.loads(seen.read_text(encoding="utf-8")) if seen.exists() else {}
    info = {s: i for s, i in info.items() if s in photos and (work / f"{s}.jpg").exists()}
    todo = [s for s in photos if s not in info]
    unreadable = {}

    def one(s):
        try:
            return preview(photos[s], work / f"{s}.jpg")
        except ValueError as e:   # one broken file must not stop a day of 300; it is named at the end
            unreadable[s] = str(e)
    with ThreadPoolExecutor(BATCH) as ex:   # full-size frames: only BATCH of them are ever in memory
        for k in range(0, len(todo), BATCH):
            part = todo[k:k + BATCH]
            info.update({s: i for s, i in zip(part, ex.map(one, part)) if i})
            seen.write_text(json.dumps(info), encoding="utf-8")   # a stopped run carries on from here
    info = {s: info[s] for s in photos if s in info}
    found = matches({s: work / f"{s}.jpg" for s in info})
    scenes = arrange(info, found)
    (work / "groups.json").write_text(json.dumps({"day": day.name, "scenes": scenes, "frames": info,
                                                  "clock": clock_offsets(info, found), "unreadable": unreadable}, indent=1), encoding="utf-8")
    return scenes


# ---------------------------------------------------------------- the narrow question a vision model may answer

ASK = """The attached contact sheet has {n} photos, each with its number in the top left corner. Label EVERY photo:
- "junk": it was not taken to be a picture. A receipt, menu, ticket, document, label, price tag, parcel, whiteboard,
  screen capture, a note-to-self, or an accidental shot (pocket, floor, finger over the lens).
- "one_person": exactly one person is clearly the main subject (a selfie, a portrait, a posed or full-body shot, or one
  person seen from behind who dominates the frame).
- "ok": everything else.
Do NOT judge whether a photo is good, sharp or interesting. Blurry, dark, tilted, abstract, empty-sky and empty-street
photos are "ok". Billboards showing a face, statues, small people in a street and groups are "ok". If unsure, "ok".
Answer with JSON only, no other text: {{"1":"ok","2":"junk",...}} with all {n} numbers. Run no commands."""


def number_sheet(paths: list[Path], dest: Path, cols: int = 4, tile: int = 440) -> None:
    from PIL import Image, ImageDraw, ImageFont
    im = Image.new("RGB", (cols * tile, -(-len(paths) // cols) * tile), "#141414")
    d = ImageDraw.Draw(im)
    for i, p in enumerate(paths):
        with Image.open(p) as t:
            t = t.convert("RGB")
            t.thumbnail((tile - 8, tile - 8))
            x, y = i % cols * tile, i // cols * tile
            im.paste(t, (x + 4, y + 4))
        d.rectangle((x, y, x + 64, y + 50), fill="black")
        d.text((x + 8, y + 2), str(i + 1), font=ImageFont.load_default(40), fill="yellow")
    im.save(dest, quality=88)


def ask_plan(tool: str, sheet: Path, n: int, model: str | None = None) -> dict[str, str]:
    """One sheet to a CLI signed in to a plan the owner already pays for. No API key, no per-call cost."""
    exe = shutil.which(tool)
    if not exe:
        raise FileNotFoundError(f"{tool} is not installed")
    q = ASK.format(n=n)
    if tool == "codex":
        cmd = [exe, "exec", "--skip-git-repo-check", "--ephemeral", "-s", "read-only", *(["-m", model] if model else []),
               "-i", str(sheet.resolve()), "-"]
    else:
        q = f"Read the image {sheet.resolve()}\n{q}"
        cmd = [exe, "-p", "--model", model or "sonnet", "--allowedTools", "Read"]
    r = subprocess.run(cmd, input=q, capture_output=True, text=True, encoding="utf-8", timeout=400, cwd=sheet.parent,
                       check=False)   # a failed call has no JSON in it, and parse_flags says so
    return parse_flags(r.stdout, n, r.stderr)


def parse_flags(text: str, n: int, err: str = "") -> dict[str, str]:
    blocks = re.findall(r"\{[^{}]*\}", text or "")
    if not blocks:
        raise ValueError(f"no answer: {(text + err)[-300:]}")
    d = json.loads(blocks[-1])
    if set(d) != {str(i + 1) for i in range(n)} or not set(d.values()) <= set(FLAGS):
        raise ValueError(f"incomplete or unknown labels: {d}")
    return d


def agree(votes: dict[str, dict[str, str]], stems: list[str]) -> dict[str, dict]:
    """A flag counts only when every model that answered says the same and at least two did. One voice = 'look'."""
    out = {}
    for s in stems:
        v = {t: a[s] for t, a in votes.items() if s in a}
        said = set(v.values()) - {"ok"}
        if said:
            out[s] = {"flag": said.pop() if len(set(v.values())) == 1 and len(v) >= 2 else "look", "votes": v}
    return out


def screen(work: Path, tools: list[str], ask=ask_plan, per: int = 12) -> dict[str, dict]:
    stems = sorted(json.loads((work / "groups.json").read_text(encoding="utf-8"))["frames"])
    parts = [stems[i:i + per] for i in range(0, len(stems), per)]
    votes: dict[str, dict[str, str]] = {}
    for spec in tools:
        tool, _, model = spec.partition(":")
        got = votes.setdefault(tool, {})

        def run(k, tool=tool, model=model):
            sheet = work / f"screen-{k:02d}.jpg"
            if not sheet.exists():
                number_sheet([work / f"{s}.jpg" for s in parts[k]], sheet)
            for last in (False, True):   # one retry: a model sometimes skips a number
                try:
                    return ask(tool, sheet, len(parts[k]), model or None)
                except (ValueError, subprocess.TimeoutExpired) as e:
                    if last:
                        print(f"{tool} sheet {k + 1}: {str(e)[:200]}")
            return {}
        with ThreadPoolExecutor(3) as ex:
            for part, a in zip(parts, ex.map(run, range(len(parts)))):
                got.update({s: a[str(i + 1)] for i, s in enumerate(part) if a})
        print(f"{tool}: {len(got)} of {len(stems)} photos answered")
    out = agree(votes, stems)
    (work / "screen.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    return out


# ---------------------------------------------------------------- the owner's page and picks

def page(work: Path, dec: dict[str, dict], title: str | None = None) -> Path:
    """WORK/page/index.html plus its pictures. Opens from disk, or publish the folder as a private artifact."""
    g = json.loads((work / "groups.json").read_text(encoding="utf-8"))
    missing = sorted(g["frames"].keys() - dec.keys())
    if missing:
        raise ValueError(f"no proposal for {missing[:5]}")
    flags = json.loads((work / "screen.json").read_text(encoding="utf-8")) if (work / "screen.json").exists() else {}
    out = work / "page"
    (out / "img").mkdir(parents=True, exist_ok=True)
    frames = {}
    for s, i in g["frames"].items():
        shutil.copyfile(work / f"{s}.jpg", out / "img" / f"{s}.jpg")
        frames[s] = {"w": i["width"], "h": i["height"], "sharp": i["sharp"], "raw": i["raw"], "tier": dec[s]["tier"],
                     "why": dec[s]["why"], "phone": "galaxy" in (i["device"] or "").lower() or bool(re.match(r"20\d{6}_", s)),
                     **({"flag": flags[s]["flag"]} if s in flags else {})}
    data = json.dumps({"day": g["day"], "scenes": pages(g["scenes"], dec), "frames": frames}).replace("<", "\\u003c")
    html = Path(__file__).with_name("photo_cull_page.html").read_text(encoding="utf-8")
    name = (title or g["day"]).replace("&", "&amp;").replace("<", "&lt;")
    (out / "index.html").write_text(html.replace("__TITLE__", name).replace("__DATA__", data), encoding="utf-8")
    return out / "index.html"


def pages(scenes: list[dict], dec: dict[str, dict], per: int = 12) -> list[dict]:
    """What the owner steps through: every scene with rivals, then the lone photos a dozen at a time. Inside a set the
    suggested winners come first."""
    many = [s for s in scenes if sum(len(t["frames"]) for t in s["sets"]) > 1]
    lone = [t for s in scenes if s not in many for t in s["sets"]]
    out = many + [{"id": f"single-{k // per + 1}", "single": True, "sets": lone[k:k + per]} for k in range(0, len(lone), per)]
    return [{**s, "sets": [{**t, "frames": sorted(t["frames"], key=lambda f: TIERS.index(dec[f]["tier"]))}
                           for t in s["sets"]]} for s in out]


def merge(day: Path, dec: dict[str, dict], picks: dict[str, dict], groups: dict | None = None) -> dict[str, dict]:
    """The owner's picks over the proposals. Each pick is also appended to _picks.jsonl with its rivals."""
    unknown = sorted(picks.keys() - dec.keys())
    bad = sorted(s for s, p in picks.items() if p.get("tier") not in TIERS)
    if unknown or bad:
        raise ValueError(f"not in this day: {unknown[:5]}; bad tier: {bad[:5]}")
    rivals = {s: [x for x in st["frames"] if x != s]
              for sc in (groups or {}).get("scenes", []) for st in sc["sets"] for s in st["frames"]}
    out = {s: dict(d) for s, d in dec.items()}
    old = set()
    if (day / LABELS).exists():
        old = {(r["photo"], r["at"]) for r in map(json.loads, (day / LABELS).read_text(encoding="utf-8").splitlines())}
    with (day / LABELS).open("a", encoding="utf-8") as fh:
        for s, p in sorted(picks.items()):
            note = " ".join(str(p.get("note") or "").split())
            at = str(p.get("at") or datetime.now().isoformat(timespec="seconds"))
            if (s, at) not in old:
                fh.write(json.dumps({"photo": s, "day": day.name, "tier": p["tier"], "note": note, "at": at,
                                     "proposed": dec[s]["tier"], "against": rivals.get(s, [])}, ensure_ascii=False) + "\n")
            out[s] = {"tier": p["tier"], "why": note or ("owner's pick" if p["tier"] != dec[s]["tier"] else dec[s]["why"]),
                      "by": "owner", "proposed": dec[s].get("proposed", dec[s]["tier"])}
    return out


def answers(export: dict) -> dict[str, dict]:
    """The page's "Copy my picks" text as picks. A photo in a group the owner marked "Looks right" counts as picked."""
    if not isinstance(export, dict) or "picks" not in export:
        return export
    out = {s: {"tier": t, "at": r["at"], "note": ""} for r in export.get("checked", {}).values() for s, t in r["tiers"].items()}
    for s, p in export["picks"].items():   # changed after the group was confirmed, or it has a note: the pick is the truth
        if s not in out or p["at"] >= out[s]["at"] or p["tier"] == out[s]["tier"]:
            out[s] = p
    return out


def labels(root: str, groups: dict, dec: dict[str, dict]) -> list[dict]:
    """One row per photo for other tools. `by` is "owner" only for a photo the owner picked or confirmed."""
    out = []
    for sc in groups["scenes"]:
        for st in sc["sets"]:
            for s in st["frames"]:
                d, i = dec[s], groups["frames"][s]
                out.append({"path": f"{root}/{i['file']}", "group": st["id"], "scene": sc["id"],
                            "outcome": OUTCOME[d["tier"]], "tier": d["tier"], "reason": d["why"],
                            "by": d.get("by", "model"), **({"proposed": d["proposed"]} if "proposed" in d else {})})
    return out


# ---------------------------------------------------------------- filing

def load(day: Path, path: Path) -> dict[str, dict]:
    """Decisions, refused unless every photo in the day has exactly one valid tier and a reason."""
    dec = json.loads(path.read_text(encoding="utf-8"))
    have = set(files_of(day))
    if (day / LOG).exists():   # already filed once: cut photos sit in pruned/
        have |= set(files_of(day / "pruned")) if (day / "pruned").is_dir() else set()
    bad = [f"{s}: no decision" for s in sorted(have - dec.keys())]
    bad += [f"{s}: no photo in {day.name}" for s in sorted(dec.keys() - have)]
    bad += [f"{s}: tier must be one of {TIERS}" for s, d in dec.items() if d.get("tier") not in TIERS]
    bad += [f"{s}: say why" for s, d in dec.items() if not d.get("why")]
    if bad:
        raise ValueError("\n".join(bad))
    return dec


def plan(day: Path, dec: dict[str, dict]) -> list[tuple[str, Path, Path]]:
    """cut: every file of the picture moves to pruned/. gem: copies in gem/. top: copies in gem/ and top/."""
    files = files_of(day)
    ops = []
    for s, d in sorted(dec.items()):
        for f in files.get(s, []):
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
        undo(day)
    ops = plan(day, dec)
    # a gem copy the owner has edited survives undo: leave it where it is. Anything else in the way stops the run.
    clash = [b for op, a, b in ops if b.exists() and op == "move"]
    if clash:
        raise FileExistsError(f"would overwrite {[str(c) for c in clash[:3]]}")
    with (day / LOG).open("w", encoding="utf-8", newline="") as fh:
        w = csv.writer(fh, delimiter="\t", lineterminator="\n")
        w.writerow(["op", "file", "to", "tier", "why"])
        for op, a, b in ops:
            b.parent.mkdir(exist_ok=True)
            row = [a.name, b.relative_to(day).as_posix(), dec[a.stem]["tier"], dec[a.stem]["why"]]
            if b.exists():
                w.writerow(["kept", *row])
                continue
            # logged before the file moves, so a crash half way can still be undone
            w.writerow([op, *row])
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
    ap.add_argument("cmd", choices=["prep", "screen", "page", "merge", "labels", "check", "apply", "undo"])
    ap.add_argument("paths", type=Path, nargs="+", help="see the examples at the top of wonhee/photo_cull.py")
    ap.add_argument("--go", action="store_true", help="really move and copy; without it only the plan is printed")
    ap.add_argument("--with", dest="tools", default="claude,codex", help="screen: plans to ask, tool or tool:model")
    ap.add_argument("--title", help="page: its heading")
    a = ap.parse_args(argv)
    need = {"prep": 2, "screen": 1, "page": 2, "merge": 3, "labels": 3, "check": 2, "apply": 2, "undo": 1}[a.cmd]
    if len(a.paths) != need:
        ap.error(f"{a.cmd} needs {need} path(s)")
    p = a.paths
    if a.cmd == "prep":
        for sc in prep(*p):
            print(sc["id"], " | ".join(" ".join(st["frames"]) for st in sc["sets"]))
        g = json.loads((p[1] / "groups.json").read_text(encoding="utf-8"))
        for s, why in g["unreadable"].items():
            print(f"left out {s}: {why}")
        fake = [i["file"] for i in g["frames"].values() if i.get("fake_raw")]
        if fake:
            print(f"{len(fake)} raw files hold no raw data, only a JPEG: {' '.join(fake)}")
    elif a.cmd == "screen":
        for s, f in screen(p[0], a.tools.split(",")).items():
            print(f"{s}: {f['flag']}  {f['votes']}")
    elif a.cmd == "page":
        print(page(p[0], json.loads(p[1].read_text(encoding="utf-8")), a.title))
    elif a.cmd == "undo":
        print(f"put back {undo(p[0])} files" if a.go else f"would undo {p[0] / LOG}; add --go")
    elif a.cmd == "merge":
        g = p[1].with_name("groups.json")   # decisions.json lives in WORK, next to it
        out = merge(p[0], load(p[0], p[1]), answers(json.loads(p[2].read_text(encoding="utf-8"))),
                    json.loads(g.read_text(encoding="utf-8")) if g.exists() else None)
        p[1].write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf-8")
        print(dict(Counter(d["tier"] for d in out.values())))
    elif a.cmd == "labels":
        g = json.loads((p[0] / "groups.json").read_text(encoding="utf-8"))
        rows = labels(g["day"], g, json.loads(p[1].read_text(encoding="utf-8")))
        p[2].write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
        print(f"{len(rows)} rows in {p[2]}")
    else:
        dec = load(*p)
        print(dict(Counter(d["tier"] for d in dec.values())))
        if a.cmd == "apply":
            print(f"done: {apply(p[0], dec)} file operations" if a.go
                  else f"would do {len(plan(p[0], dec))} file operations; add --go")


if __name__ == "__main__":
    main()
