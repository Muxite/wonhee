"""Good moments in a folder of raw footage: a ranked list of short spans worth putting in a reel.

Why it exists: the PM day-in-the-life reel searched 70 minutes of phone clips with three one-off scripts (motion,
sound, contact sheets) and a person then picked 87 moments by eye. This module does the search once, for any folder,
so the person looks at a ranked list and 20-moment contact sheets instead of 70 minutes of video. It extends the
footage scan (`footage.walk`, `footage.probe`, `footage.peaks`); it is not a second index.

Two stages, so scoring can be tuned without decoding again:

1. `extract` decodes each clip once at 4 fps (small, grey for motion; larger colour for faces and the CLIP labels at
   1 fps) and reads the audio. It stores per-clip series in `<cache>/<stem>-<key>.npz`. Originals are only read.
2. `rank` turns the series into a score per quarter second, picks the peaks (at least `GAP` seconds apart), names the
   signals behind each, and returns moments `{src, in, out, still, energy, why, score}`. `src/in/out` are the keys
   a `cut` shot uses, so the list loads as shots.

Signals (each rank-normalised across the folder, so nothing is tuned to one day's light or noise): motion (a jump
over the clip's own baseline), faces (one lost or gained, one that grows or moves fast), sound (a sharp transient
over the local floor), look (the frame stops resembling its neighbours; a CLIP label from the label list shows up
that the clip rarely shows, weighted by the label's weight).
"""
from __future__ import annotations

import hashlib
import json
import math
import subprocess
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

FEATURES_VERSION = 4
FPS = 4                    # motion / face-series rate
LOOK_FPS = 1               # CLIP rate
DECODE_LONG = 384          # long side of the colour frames faces and CLIP see
MOTION_SIDE = 64           # long side of the grey frames motion is measured on
GAP = 4.0                  # seconds between two moments of the same clip
SHORT = 12.0               # clips up to this long are decoded in full at FPS
SPAN = 4.0                 # default length of a moment
CLIP_NAME = "openai/clip-vit-base-patch32"
SAMPLE_RATE = 16000
HOP = 0.02                 # audio energy hop, seconds

# Replaced by `--labels FILE`. Generic things a clip can show (what makes a moment, not which day it was): a label
# with weight 1 lifts the frames that show it, a negative weight lowers dull frames. A label the clip shows all the
# time counts for little (the term is scaled by how rare the label is in that clip).
DEFAULT_LABELS: list[tuple[str, float]] = [
    ("a person laughing", 1.0), ("a surprised face", 1.0), ("a person covering their face with their hands", 1.0),
    ("a funny face", 1.0), ("a person grimacing in disgust", 1.0), ("a person with mouth wide open", 1.0),
    ("a person leaning close to the camera", 1.0), ("a person waving their arms", 1.0),
    ("a person holding up an object to the camera", 1.0), ("a person with a hand on their forehead", 1.0),
    ("a blurry photo with motion blur", 0.0), ("a person sitting still", -1.0), ("a screen with text", -1.0),
]


def read_labels(path: Path | str | None) -> list[tuple[str, float]]:
    """`--labels FILE`: one label per line, optionally `label | weight` (default 0; negative marks dull frames).
    A `.json` file is a list of strings or of [label, weight]."""
    if not path:
        return list(DEFAULT_LABELS)
    p = Path(path)
    text = p.read_text(encoding="utf-8")
    out: list[tuple[str, float]] = []
    if p.suffix == ".json":
        for it in json.loads(text):
            out.append((it, 0.0) if isinstance(it, str) else (str(it[0]), float(it[1])))
    else:
        for line in text.splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            lab, _, w = line.partition("|")
            out.append((lab.strip(), float(w) if w.strip() else 0.0))
    if len(out) < 2:
        raise ValueError(f"{p}: need at least two labels")
    return out


# --- stage 1: per-clip series -------------------------------------------------------------------------------------

def _key(p: Path) -> str:
    st = p.stat()
    return hashlib.sha1(f"{p.name}:{st.st_size}:{int(st.st_mtime)}:{FEATURES_VERSION}".encode()).hexdigest()[:10]


def _shown_size(info: dict) -> tuple[int, int]:
    w, h = info["w"], info["h"]
    return (h, w) if abs(info.get("rotation") or 0) % 180 == 90 else (w, h)


def _even(x: float) -> int:
    return max(2, int(round(x / 2)) * 2)


def audio_series(p: Path) -> dict:
    """Audio per `HOP`: level in dB and how far it jumps over the local floor (a transient is a hit, a clap, a
    gasp, a slam). Empty when the clip has no sound."""
    from scipy.ndimage import median_filter
    r = subprocess.run(["ffmpeg", "-v", "error", "-i", str(p), "-vn", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "f32le",
                        "-"], capture_output=True)
    a = np.frombuffer(r.stdout[: len(r.stdout) // 4 * 4], np.float32)
    n = len(a) // int(HOP * SAMPLE_RATE)
    if n < 10:
        return {"db": np.zeros(0, np.float32), "jump": np.zeros(0, np.float32)}
    seg = a[: n * int(HOP * SAMPLE_RATE)].reshape(n, -1)
    db = 20 * np.log10(np.sqrt((seg ** 2).mean(1)) + 1e-6)
    floor = median_filter(db, size=int(2.0 / HOP) | 1, mode="nearest")
    return {"db": db.astype(np.float32), "jump": (db - floor).astype(np.float32)}


def extract_clip(p: Path, info: dict, models: Path) -> dict:
    """Decode `p` once at FPS and measure it: motion, faces (YuNet, every other sample) and 224 px frames for CLIP.
    CLIP itself runs in `extract`, in one thread."""
    import cv2

    from wonhee.analyze import faces
    w, h = _shown_size(info)
    k = DECODE_LONG / max(w, h)
    m = MOTION_SIDE / max(w, h)
    return _measure(p, _even(w * k), _even(h * k), _even(w * m), _even(h * m), info["duration"] or 0.0, models, faces, cv2)


def _frames(cmd: list[str], size: int):
    """Yield raw frames of `size` bytes from an ffmpeg command writing rawvideo to stdout."""
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, bufsize=size * 8)
    try:
        while True:
            b = proc.stdout.read(size)
            if len(b) < size:
                break
            yield b
    finally:
        proc.stdout.close()
        proc.kill()
        proc.wait()


def keyframe_times(p: Path) -> list[float]:
    """Presentation times of the keyframes, read from the packets (no decoding). Phones write one about every second."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "packet=pts_time,flags",
                        "-of", "csv=p=0", str(p)], capture_output=True, text=True)
    out = []
    for line in r.stdout.splitlines():
        t, _, fl = line.partition(",")
        if "K" in fl and t not in ("", "N/A"):
            out.append(float(t))
    return sorted(out)


def plan_samples(p: Path, dur: float) -> tuple[list[str], list[float] | None, float]:
    """How to read a clip cheaply: (ffmpeg input flags, the time of each frame or None for a fixed rate, that rate).
    A clip of up to SHORT seconds is decoded in full at FPS. A longer one is read at its keyframes only (a 4K hour
    costs 4x less than a full decode); with keyframes more than 2 s apart it is decoded in full at 1 fps instead."""
    if dur <= SHORT:
        return [], None, float(FPS)
    kf = keyframe_times(p)
    if len(kf) >= dur / 2:
        return ["-skip_frame", "nokey"], kf, 0.0
    return [], None, 1.0


def _measure(p, cw, ch, gw, gh, dur, models, faces, cv2) -> dict:
    flags, times, rate = plan_samples(p, dur)
    cmd = ["ffmpeg", "-v", "error", "-threads", "3", *flags, "-i", str(p), "-an", "-fps_mode", "passthrough",
           "-vf", (f"fps={rate:g}," if rate else "") + f"scale={cw}:{ch},format=bgr24", "-f", "rawvideo", "-"]
    det = cv2.FaceDetectorYN.create(str(faces.model_path(models)), "", (cw, ch), 0.3)
    prev = None
    motion, change, nface, fsize, fx, fy, looks, pose, fscore = [], [], [], [], [], [], [], [], []
    for i, b in enumerate(_frames(cmd, cw * ch * 3)):
        im = np.frombuffer(b, np.uint8).reshape(ch, cw, 3)
        g = cv2.GaussianBlur(cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), (gw, gh), interpolation=cv2.INTER_AREA),
                             (3, 3), 0).astype(np.float32)
        if prev is None:
            motion.append(0.0), change.append(0.0)
        else:
            d = np.abs(g - prev)
            motion.append(float(d.mean())), change.append(float((d > 25).mean()))
        prev = g
        r = det.detect(im)[1]
        if r is None or len(r) == 0:
            nface.append(0), fsize.append(0.0), fx.append(0.5), fy.append(0.5), fscore.append(0.0)
            pose.append([0.0, 0.0, 0.0, 0.0])
        else:
            j = int(np.argmax(r[:, 2] * r[:, 3]))
            bx, by, bw, bh = r[j, :4]
            nface.append(int((r[:, 14] >= 0.7).sum())), fsize.append(float(bw * bh) / (cw * ch))
            fx.append(float(bx + bw / 2) / cw), fy.append(float(by + bh / 2) / ch), fscore.append(float(r[j, 14]))
            re, le, nose, ml, mr = r[j, 4:14].reshape(5, 2)  # YuNet: right eye, left eye, nose, mouth corners
            eye = le - re
            roll = math.atan2(eye[1], eye[0])
            yaw = (nose[0] - (re[0] + le[0]) / 2) / max(bw, 1.0)
            mouth_w = float(np.hypot(*(mr - ml))) / max(bw, 1.0)
            mouth_h = float((ml[1] + mr[1]) / 2 - (re[1] + le[1]) / 2) / max(bh, 1.0)
            pose.append([roll, yaw, mouth_w, mouth_h])
        looks.append(cv2.resize(im, (224, 224), interpolation=cv2.INTER_AREA)[..., ::-1].copy())
    n = len(motion)
    t = np.array(times[:n] if times is not None else [i / rate for i in range(n)], np.float32)
    n = min(n, len(t))
    return {"t": t[:n], "motion": np.array(motion[:n], np.float32), "change": np.array(change[:n], np.float32),
            "nface": np.array(nface[:n], np.int8), "fsize": np.array(fsize[:n], np.float32),
            "fx": np.array(fx[:n], np.float32), "fy": np.array(fy[:n], np.float32),
            "fscore": np.array(fscore[:n], np.float32), "pose": np.array(pose[:n], np.float32), "looks": looks[:n]}


class _Clip:
    """CLIP image vectors, batched on the CPU. Loaded once per run; the text side is encoded per label list."""

    def __init__(self) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor
        torch.set_num_threads(8)
        self.torch = torch
        try:
            self.model = CLIPModel.from_pretrained(CLIP_NAME, local_files_only=True).eval()
            self.proc = CLIPProcessor.from_pretrained(CLIP_NAME, local_files_only=True)
        except OSError:  # not cached yet: fetch once
            self.model = CLIPModel.from_pretrained(CLIP_NAME).eval()
            self.proc = CLIPProcessor.from_pretrained(CLIP_NAME)

    @staticmethod
    def _unit(x):
        x = getattr(x, "pooler_output", x)
        return (x / x.norm(dim=-1, keepdim=True)).numpy()

    def images(self, ims: list[np.ndarray]) -> np.ndarray:
        out = []
        with self.torch.no_grad():
            for k in range(0, len(ims), 32):
                out.append(self._unit(self.model.get_image_features(**self.proc(images=ims[k:k + 32], return_tensors="pt"))))
        return np.concatenate(out).astype(np.float16) if out else np.zeros((0, 512), np.float16)

    def text(self, labels: list[str]) -> np.ndarray:
        with self.torch.no_grad():
            return self._unit(self.model.get_text_features(**self.proc(text=labels, return_tensors="pt", padding=True)))


def extract(clips: list[Path], cache: Path, models: Path, progress=print, workers: int = 3) -> dict[str, dict]:
    """Series for every clip, from `cache` when present. Decoding runs `workers` clips at a time (ffmpeg and OpenCV
    release the GIL); CLIP vectors are computed in the calling thread. Returns {path: series}."""
    from wonhee.analyze import footage
    cache.mkdir(parents=True, exist_ok=True)
    infos = {str(p): footage.probe(p) for p in clips}
    out: dict[str, dict] = {}
    todo = []
    for p in clips:
        f = cache / f"{p.stem}-{_key(p)}.npz"
        if f.is_file():
            with np.load(f) as z:
                out[str(p)] = {k: z[k] for k in z.files}
                out[str(p)]["dur"] = float(infos[str(p)]["duration"] or 0)
        else:
            todo.append((p, f))
    if not todo:
        return out
    clipper = _Clip()
    lock = threading.Lock()  # one thread at a time on CLIP: it already uses every core

    def work(item):
        p, f = item
        s = extract_clip(p, infos[str(p)], models)
        s.update(audio_series(p))
        looks = s.pop("looks")
        with lock:
            s["vec"] = clipper.images(looks)
        np.savez_compressed(f, **s)
        s["dur"] = float(infos[str(p)]["duration"] or 0)
        return p, s

    with ThreadPoolExecutor(max_workers=workers) as ex:
        for p, s in ex.map(work, todo):
            out[str(p)] = s
            progress(f"{p.name}: {s['dur']:.0f} s measured")
    return out


# --- stage 2: scoring ----------------------------------------------------------------------------------------------

GRID = 0.25                # seconds per score cell

# One row per measurement per sample (a keyframe, or a 4 fps frame in a short clip). Each is turned into its rank inside
# its own clip (0..1), so a handheld clip and a tripod clip compete on what is unusual in each, then weighted by COEF.
# GROUP names what a feature is for in the "why" column.
FEATURES = [
    ("pose roll change", "face"), ("pose yaw change", "face"), ("mouth width change", "face"), ("mouth height change", "face"),
    ("pose roll off", "face"), ("pose yaw off", "face"), ("mouth width off", "face"), ("mouth height off", "face"),
    ("face score", "face"), ("face score change", "face"), ("motion", "motion"), ("changed area", "motion"),
    ("picture step", "look"), ("unlike the clip", "look"), ("face size change", "face"), ("face count change", "face"),
    ("sound jump", "sound"), ("face size", "face"), ("motion vs neighbours", "motion"), ("area vs neighbours", "motion"),
    ("step vs neighbours", "look"), ("label", "label"),
]
# Fitted on the tune half of the PM day-in-the-life clips (`scripts/moments_eval.py --fit`, C=0.2; see
# docs/production/footage.md › Good moments for the fitting command and the top-120 result on both halves).
COEF = np.array([-0.0410, -0.3845, -0.0305, 0.1439, -0.1117, 0.0711, -0.0055, 0.5165, -0.2241, 0.3329, 1.4024,
                 0.8226, 1.2688, 0.7741, 0.0903, 0.7788, -0.1154, -0.1074, -0.2602, -0.7167, -0.2958, 0.4847])
DIMINISH = 2.5             # a clip's j-th moment is worth its score minus DIMINISH * ln(j): one busy clip cannot fill the list
MAX_PER_CLIP = 40


def _rk(x: np.ndarray) -> np.ndarray:
    """Rank of each value among its own clip, 0..1, equal values getting the same (average) rank — so a signal
    that never moves in a clip (no face all clip, no audio) scores flat 0.5 instead of a spurious ramp from
    plain argsort's left-to-right tie order."""
    order = np.argsort(x, kind="stable")
    plain = np.empty(len(x))
    plain[order] = np.arange(len(x), dtype=np.float64)
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    sums = np.zeros(len(counts))
    np.add.at(sums, inv, plain)
    return (sums[inv] / counts[inv]) / max(1, len(x) - 1)


def _locrel(x: np.ndarray, half: int = 6) -> np.ndarray:
    from scipy.ndimage import median_filter
    return x / (median_filter(x, size=2 * half + 1, mode="nearest") + 1e-3)


def label_signal(vec: np.ndarray, text: np.ndarray, label_w: np.ndarray) -> np.ndarray:
    """Per frame: the weighted label mass, counting only what the clip does not show all the time."""
    logits = 100 * (vec @ text.T)
    prob = np.exp(logits - logits.max(1, keepdims=True))  # shift before exp: same softmax, no overflow
    prob /= prob.sum(1, keepdims=True)
    share = prob.mean(0)
    return (prob * label_w[None, :] * (1 - share[None, :])).sum(1)


def raw_features(s: dict, text: np.ndarray, label_w: np.ndarray) -> np.ndarray:
    """(samples, len(FEATURES)) raw values for one clip."""
    t = s["t"].astype(np.float64)
    n = len(t)
    v = s["vec"].astype(np.float32)
    dt = np.maximum(np.diff(t, prepend=t[0] - 1), GRID)  # per second, so 4 fps and keyframe clips agree
    mot, chg = s["motion"] / dt, s["change"] / dt
    step = 1 - np.concatenate([[1.0], (v[1:] * v[:-1]).sum(1)])
    med = np.median(v, 0)
    med /= np.linalg.norm(med) + 1e-9
    pz = s["pose"]
    dpz = np.abs(np.diff(pz, axis=0, prepend=pz[:1]))
    dev = np.abs(pz - np.median(pz, 0))
    fs = np.log(s["fsize"] + 0.002)
    j = s["jump"]
    sj = np.array([j[max(0, int((x - 1) / HOP)):int(x / HOP) + 1].max() if len(j) else 0.0 for x in t])
    cols = [dpz[:, 0], dpz[:, 1], dpz[:, 2], dpz[:, 3], dev[:, 0], dev[:, 1], dev[:, 2], dev[:, 3], s["fscore"],
            np.abs(np.diff(s["fscore"], prepend=s["fscore"][0])), mot, chg, step, 1 - v @ med,
            np.abs(np.diff(fs, prepend=fs[0])), np.abs(np.diff(s["nface"].astype(float), prepend=0)), sj, s["fsize"],
            _locrel(mot), _locrel(chg), _locrel(step), label_signal(v, text, label_w)]
    return np.stack(cols, 1)


def clip_scores(s: dict, text: np.ndarray, label_w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(score per sample, the per-feature ranks (samples x features), the sample times)."""
    ranks = np.stack([_rk(c) for c in raw_features(s, text, label_w).T], 1)
    return ranks @ COEF, ranks, s["t"].astype(np.float64)


def _interval(t: np.ndarray, v: np.ndarray, grid: np.ndarray) -> np.ndarray:
    """A value measured between sample i-1 and i holds on that whole interval (the change happened somewhere in it)."""
    return v[np.clip(np.searchsorted(t, grid, side="left"), 0, len(t) - 1)]


def _smooth(x: np.ndarray, win: int) -> np.ndarray:
    return np.convolve(x, np.ones(win) / win, mode="same") if win > 1 else x


def rank(series: dict[str, dict], labels: list[tuple[str, float]], text: np.ndarray, top: int = 40,
         span: float = SPAN, gap: float = GAP, diminish: float = DIMINISH) -> list[dict]:
    """The best `top` moments over every clip in `series` ({path: series}), best first. Per clip the peaks of the
    score are taken at least `gap` s apart; the j-th of a clip is discounted by `diminish * ln(j)`; the best `top`
    after the discount win."""
    label_w = np.array([x[1] for x in labels], np.float32)
    cands = []
    for p, s in series.items():
        if len(s["t"]) < 1:
            continue
        sc, ranks, t = clip_scores(s, text, label_w)
        grid = np.arange(0, max(s["dur"], GRID), GRID)
        tot = _smooth(_interval(t, sc, grid), 3)
        used = np.zeros(len(tot), bool)
        j = 0
        for i in np.argsort(-tot):
            if used[i]:
                continue
            j += 1
            if j > MAX_PER_CLIP:
                break
            rk = ranks[min(len(t) - 1, int(np.searchsorted(t, i * GRID)))]
            cands.append((float(tot[i]) - diminish * math.log(j), float(tot[i]), p, int(i), rk))
            used[max(0, i - int(gap / GRID)): i + int(gap / GRID) + 1] = True
    cands.sort(key=lambda c: -c[0])
    picked = cands[:top]
    if not picked:
        return []
    hi, lo = picked[0][0], picked[-1][0]
    out = []
    for value, raw, p, i, rk in picked:
        dur = series[p]["dur"]
        centre = i * GRID
        b = min(dur, max(0.0, centre - span * 0.4) + span)
        a = max(0.0, b - span)
        out.append({"src": p, "in": round(a, 2), "out": round(b, 2), "still": round(centre, 2), "score": round(value, 3),
                    "energy": 1 + min(4, int(5 * (value - lo) / (hi - lo + 1e-9))), "why": _why(rk)})
    return out


_PHRASE = {"motion": "big motion", "face": "face or pose changes", "sound": "sound peak", "look": "picture changes",
           "label": "label match"}


def _why(rk: np.ndarray) -> str:
    """The two groups that add most to this moment's score, in words (`rk` are the feature ranks at the peak)."""
    sums: dict[str, float] = {}
    for (_, g), r, c in zip(FEATURES, rk, COEF):
        sums[g] = sums.get(g, 0.0) + float(r * c)
    best = [g for g, v in sorted(sums.items(), key=lambda kv: -kv[1]) if v > 0][:2]
    return ", ".join(_PHRASE[g] for g in best) or "steady"


def contact_sheets(moments: list[dict], out: Path, per: int = 20, cols: int = 5, cell: int = 220) -> list[Path]:
    """One JPEG per `per` moments: the best still of each, labelled with its rank, clip and time. Stills come from
    a seek into the original (read only)."""
    import cv2
    out.mkdir(parents=True, exist_ok=True)
    sheets = []
    for s0 in range(0, len(moments), per):
        tiles = []
        for k, m in enumerate(moments[s0:s0 + per], start=s0 + 1):
            th = cell * 16 // 9
            r = subprocess.run(["ffmpeg", "-v", "error", "-ss", f"{m['still']:.2f}", "-i", m["src"], "-frames:v", "1",
                                "-vf", f"scale={cell}:{th}:force_original_aspect_ratio=increase,crop={cell}:{th}",
                                "-f", "image2pipe", "-c:v", "mjpeg", "-"], capture_output=True)
            im = cv2.imdecode(np.frombuffer(r.stdout, np.uint8), cv2.IMREAD_COLOR) if r.stdout else None
            if im is None:
                im = np.zeros((cell * 16 // 9, cell, 3), np.uint8)
            tag = f"#{k} {Path(m['src']).stem[-6:]} {m['still']:.1f}s e{m['energy']}"
            cv2.rectangle(im, (0, 0), (cell, 18), (0, 0, 0), -1)
            cv2.putText(im, tag, (3, 13), cv2.FONT_HERSHEY_SIMPLEX, 0.42, (255, 255, 255), 1, cv2.LINE_AA)
            tiles.append(im)
        rows = []
        for r0 in range(0, len(tiles), cols):
            row = tiles[r0:r0 + cols]
            row += [np.zeros_like(tiles[0])] * (cols - len(row))
            rows.append(np.hstack(row))
        f = out / f"sheet-{s0 // per + 1:02d}.jpg"
        cv2.imwrite(str(f), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 80])
        sheets.append(f)
    return sheets


def find(folder: Path, out: Path, models: Path, top: int = 40, labels_file: str | None = None, progress=print,
         cache: Path | None = None, sheets: bool = True, span: float = SPAN) -> dict:
    """Everything `shots moments` does. Writes into `out` (which must not exist yet, so a new version never overwrites
    an older one): moments.json, shots.json (the list as `cut` shots), moments.md and sheet-NN.jpg."""
    from wonhee.analyze import footage
    folder = Path(folder)
    clips = [p for p in footage.walk(folder) if p.suffix.lower() in footage.VIDEO]
    if not clips:
        raise ValueError(f"no video files under {folder}")
    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"{out} already has files: give each version a new output folder")
    labels = read_labels(labels_file)
    series = extract(clips, cache or out / "features", models, progress=progress)
    clipper = _Clip()
    text = clipper.text([x[0] for x in labels])
    moments = rank(series, labels, text, top=top, span=span)
    out.mkdir(parents=True, exist_ok=True)
    (out / "moments.json").write_text(json.dumps({"folder": str(folder), "labels": [x[0] for x in labels],
                                                  "moments": moments}, indent=1) + "\n", encoding="utf-8")
    (out / "shots.json").write_text(json.dumps([{"src": m["src"], "in": m["in"], "out": m["out"]} for m in moments],
                                               indent=1) + "\n", encoding="utf-8")
    (out / "moments.md").write_text(table(moments), encoding="utf-8")
    made = contact_sheets(moments, out) if sheets else []
    return {"moments": moments, "sheets": made, "out": out}


def table(moments: list[dict]) -> str:
    rows = ["| # | clip | in | out | still | energy | why |", "|---|---|---|---|---|---|---|"]
    for k, m in enumerate(moments, 1):
        rows.append(f"| {k} | {Path(m['src']).name} | {m['in']:.2f} | {m['out']:.2f} | {m['still']:.2f} | {m['energy']} | "
                    f"{m['why']} |")
    return "\n".join(rows) + "\n"
