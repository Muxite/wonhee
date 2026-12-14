"""Keyword-timed photo pops (insta gap 5; DESIGN › Keyword-timed photo pops).

The talking-head move measured on the Dgsxtg3 reference (2026-12-13 two-pass study): while he talks, a cluster of
small photos pops onto his chest on a keyword, one after another, and the cluster clears in one frame at the end of
the clause, often on a jump cut. Measured there: the first photo lands 2 frames before the word, the next ones 4
frames apart, each about a quarter of the frame wide at about 63% down, slightly overlapping.

`plan` turns cues + word timings into frame windows (pure, testable); `render` burns them in one ffmpeg pass with an
optional quiet click per pop. Frames, not seconds, are the unit: the whole point is landing on exact frames."""
from __future__ import annotations

import re
import subprocess
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

ORDERS = {"lcr": (-1, 0, 1), "lrc": (-1, 1, 0), "clr": (0, -1, 1), "crl": (0, 1, -1), "rcl": (1, 0, -1),
          "rlc": (1, -1, 0)}


@dataclass(frozen=True)
class SpokenWord:
    start_ms: int
    end_ms: int
    text: str


@dataclass
class Cue:
    word: str                      # the keyword, matched case- and punctuation-insensitively
    images: list[int]              # indexes into the image list, in pop order (1-3)
    occurrence: int = 1            # which time the word is said (1 = first)
    order: str = "lcr"             # slot order of the pops: left / centre / right


@dataclass
class Pop:
    image: int
    slot: int                      # -1 left, 0 centre, 1 right
    frame_in: int                  # first frame shown
    frame_out: int                 # last frame shown (all pops of a cluster share it)
    cue: int


@dataclass
class Plan:
    pops: list[Pop] = field(default_factory=list)
    missing: list[str] = field(default_factory=list)   # cues whose keyword was not found
    snapped: list[str] = field(default_factory=list)   # what moved onto a cut, for the report


def _norm(s: str) -> str:
    return re.sub(r"[^\w']+", "", s.lower())


def _find(words: list[SpokenWord], word: str, occurrence: int) -> int | None:
    target, seen = _norm(word), 0
    for i, w in enumerate(words):
        if _norm(w.text) == target:
            seen += 1
            if seen == occurrence:
                return i
    return None


def clause_end_ms(words: list[SpokenWord], i: int, min_pause_ms: int = 250, line_end_ms: int | None = None) -> int:
    """The end of the clause the word at i starts: the end of the last word before the first pause of at least
    min_pause_ms, or the line's end (or the last word's end) when there is none."""
    for k in range(i, len(words) - 1):
        if words[k + 1].start_ms - words[k].end_ms >= min_pause_ms:
            return words[k].end_ms
    return line_end_ms if line_end_ms is not None else words[-1].end_ms


def plan(words: list[SpokenWord], cues: list[Cue], fps: float, n_frames: int, *, lead: int = 2, stagger: int = 4,
         min_pause_ms: int = 250, cuts: list[int] | None = None, snap: int = 6, min_hold_s: float = 0.4,
         max_hold_s: float = 1.35, line_ends: dict[int, int] | None = None) -> Plan:
    """Frame windows for every pop.

    A cluster clears, all at once, at the earliest of: the clause end (the first pause of min_pause_ms after the
    keyword, or the line's end from line_ends), the first jump cut at least min_hold frames after its last pop,
    max_hold frames after its last pop, and the next cluster's first pop (the next one replaces it). On Dgsxtg3 the
    creator cut out every breath pause, so the jump cut is what ends a clause there; his clusters stay 0.7-1.6 s
    after the last pop (mean about 1.2 s), hence max_hold_s 1.35. A first pop within lead + 2
    frames before the word moves onto a cut, so the pop hides the jump."""
    out = Plan()
    cuts = sorted(cuts or [])
    min_hold, max_hold = round(min_hold_s * fps), round(max_hold_s * fps)
    clusters: list[tuple[int, int, list[Pop]]] = []        # (first, clear, pops)
    for ci, cue in enumerate(cues):
        if not 1 <= len(cue.images) <= 3:
            raise ValueError(f"cue {ci} ({cue.word!r}): give 1-3 images, not {len(cue.images)}")
        if cue.order not in ORDERS:
            raise ValueError(f"cue {ci}: order must be one of {sorted(ORDERS)}")
        i = _find(words, cue.word, cue.occurrence)
        if i is None:
            out.missing.append(f"{cue.word!r} (occurrence {cue.occurrence})")
            continue
        word_f = round(words[i].start_ms / 1000 * fps)
        first = max(0, word_f - lead)
        near = [c for c in cuts if word_f - lead - 2 <= c <= word_f]
        if near:
            c = min(near, key=lambda c: abs(c - first))
            if c != first:
                out.snapped.append(f"{cue.word!r}: first pop f{first} -> cut f{c}")
            first = c
        last_in = first + stagger * (len(cue.images) - 1)
        clear = round(clause_end_ms(words, i, min_pause_ms, (line_ends or {}).get(i)) / 1000 * fps)
        after = [c for c in cuts if c >= last_in + min_hold]
        if after and after[0] < clear + snap:
            if after[0] != clear:
                out.snapped.append(f"{cue.word!r}: clear f{clear} -> cut f{after[0]}")
            clear = after[0]
        clear = max(last_in + 1, min(clear, last_in + max_hold, n_frames))
        slots = ORDERS[cue.order]
        if len(cue.images) == 1:
            slots = (0,)
        elif len(cue.images) == 2:
            slots = tuple(s for s in slots if s != 0)[:2]
        clusters.append((first, clear, [Pop(img, slots[k], first + k * stagger, clear - 1, ci)
                                        for k, img in enumerate(cue.images)]))
    clusters.sort(key=lambda c: c[0])
    for k, (first, clear, pops) in enumerate(clusters):
        if k + 1 < len(clusters) and clusters[k + 1][0] < clear:   # the next cluster replaces this one
            clear = max(pops[-1].frame_in + 1, clusters[k + 1][0])
        for p in pops:
            p.frame_out = clear - 1
        out.pops += pops
    return out


def _card(path: Path, w: int, border: int, rotate: float) -> Image.Image:
    with Image.open(path) as im:
        im = ImageOps.exif_transpose(im).convert("RGBA")
    im = im.resize((w, max(1, round(im.height * w / im.width))), Image.LANCZOS)
    if border:
        im = ImageOps.expand(im, border=border, fill=(255, 255, 255, 255))
    if rotate:
        im = im.rotate(rotate, resample=Image.BICUBIC, expand=True)
    return im


def fps_of(video: Path) -> float:
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=r_frame_rate",
                        "-of", "csv=p=0", str(video)], capture_output=True, text=True).stdout.strip().split(",")[0]
    a, _, b = r.partition("/")
    return float(a) / float(b or 1)


def frame_count(video: Path) -> int:
    return _frames(video)


def _frames(video: Path) -> int:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-count_packets", "-show_entries",
                          "stream=nb_read_packets", "-of", "csv=p=0", str(video)], capture_output=True, text=True)
    return int(out.stdout.strip().split(",")[0])


def render(video: Path, images: list[Path], p: Plan, out: Path, *, fps: float, size: tuple[int, int],
           width: float = 0.26, y: float = 0.63, overlap: float = 0.08, rotate: float = 0.0, border: int = 0,
           seed: int = 0, click: bool = False, click_db: float = -16.0, crf: int = 18) -> Path:
    """Burn the plan into the video in one ffmpeg pass. Slot centres sit (1 - overlap) card widths apart around the
    middle; rotate is the largest tilt in degrees (each pop gets a seeded tilt in +/- rotate)."""
    W, H = size
    cw = round(width * W)
    rng = np.random.default_rng(seed)
    with tempfile.TemporaryDirectory(prefix="wonhee-pops-") as tmp:
        tmpd = Path(tmp)
        args = ["ffmpeg", "-v", "error", "-y", "-i", str(video)]
        chain, last = [], "[0:v]"
        for k, pop in enumerate(p.pops):
            card = _card(images[pop.image], cw, border, float(rng.uniform(-rotate, rotate)) if rotate else 0.0)
            f = tmpd / f"pop{k}.png"
            card.save(f)
            args += ["-i", str(f)]
            cx = W / 2 + pop.slot * cw * (1 - overlap)
            x, yy = round(cx - card.width / 2), round(y * H - card.height / 2)
            chain.append(f"{last}[{k + 1}:v]overlay={x}:{yy}:enable='between(n,{pop.frame_in},{pop.frame_out})'"
                         f"[v{k}]")
            last = f"[v{k}]"
        vmap = last if chain else "0:v"
        amap = ["-map", "0:a?"]
        if click and p.pops:
            from wonhee.edit.sfx import sounds
            wav = tmpd / "click.wav"
            s = sounds.render("pop", seed=seed, dur=0.2)
            sounds.write_wav(wav, s * (10 ** (click_db / 20)), sounds.SR)
            n0 = len(p.pops) + 1
            args += ["-i", str(wav)]
            parts = [f"[{n0}:a]asplit={len(p.pops)}" + "".join(f"[c{k}]" for k in range(len(p.pops)))]
            for k, pop in enumerate(p.pops):
                ms = round(pop.frame_in / fps * 1000)
                parts.append(f"[c{k}]adelay={ms}|{ms}[d{k}]")
            mix = "".join(f"[d{k}]" for k in range(len(p.pops)))
            has_audio = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                                        "stream=index", "-of", "csv=p=0", str(video)],
                                       capture_output=True, text=True).stdout.strip() != ""
            if has_audio:
                parts.append(f"[0:a]{mix}amix=inputs={len(p.pops) + 1}:normalize=0:duration=first[aout]")
            else:
                parts.append(f"{mix}amix=inputs={len(p.pops)}:normalize=0[aout]")
            chain += parts
            amap = ["-map", "[aout]"]
        if chain:
            args += ["-filter_complex", ";".join(chain)]
        args += ["-map", vmap] + amap + ["-c:v", "libx264", "-crf", str(crf), "-pix_fmt", "yuv420p", "-c:a", "aac",
                                          "-frames:v", str(_frames(video)), str(out)]
        subprocess.run(args, check=True)
    return out
