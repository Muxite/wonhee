"""CPU lane: turn a post into text a text-only model can read. Download, 1 fps frames, OCR every frame, transcript.

The intern has no eyes, so the eyes are tesseract (on-screen text per second, which is where most hooks live in
this niche) and faster-whisper on the CPU (int8; the GPU belongs to the intern). Frames become one contact sheet
per post (kept, ~200 KB) and the video is deleted after prep: a top-decile post can be fetched again by URL."""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from wonhee.corpus import store

WHISPER_MODEL = os.environ.get("WONHEE_CORPUS_WHISPER", "small")
MAX_VIDEO_S = 240             # longer posts are skipped: not the short-form niche
_WORD = re.compile(r"[A-Za-z]{2,}")
_transcriber = None


def _whisper():
    global _transcriber
    if _transcriber is None:
        from wonhee.analyze.speech import WhisperTranscriber
        _transcriber = WhisperTranscriber(WHISPER_MODEL, "cpu", "int8")
    return _transcriber


def ocr(image: Path) -> str:
    """Sparse-text OCR, then keep only lines that look like words (tesseract reads noise as glyph soup)."""
    p = subprocess.run(["tesseract", str(image), "stdout", "--psm", "11", "-l", "eng"], capture_output=True,
                       text=True, timeout=60)
    keep = []
    for line in (p.stdout or "").splitlines():
        line = " ".join(line.split())
        words = _WORD.findall(line)
        if len(words) >= 2 or (len(words) == 1 and len(words[0]) >= 4 and len(line) <= 20):
            keep.append(line)
    return " / ".join(keep)


def frames_text(video: Path, workdir: Path, fps: float = 1.0) -> tuple[list[dict], list[Path]]:
    fdir = workdir / "f"
    fdir.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-vf", f"fps={fps},scale=720:-2", "-q:v", "3",
                    str(fdir / "f%05d.jpg")], check=True, timeout=600)
    frames = sorted(fdir.glob("f*.jpg"))
    out, last = [], None
    for i, f in enumerate(frames):
        t = ocr(f)
        if t and t != last:
            out.append({"t": round(i / fps, 1), "text": t[:300]})
        last = t
    return out, frames


def prep(home: Path, c, code: str, *, downloader=None) -> str:
    row = c.execute("SELECT * FROM post WHERE code=?", (code,)).fetchone()
    if row is None:
        raise ValueError(f"no post {code}")
    d = store.root(home) / "posts" / code
    d.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    raw = json.loads(row["raw"] or "{}")
    text: list[dict] = []
    transcript, lang, nframes = "", None, 0
    with tempfile.TemporaryDirectory(dir=d) as tmp:
        tmp = Path(tmp)
        if row["post_type"] == "Video":
            if downloader is None:
                from wonhee.sources.fetch import LiveDownloader
                downloader = LiveDownloader()
            vid = tmp / "v.mp4"
            downloader.download(row["video_url"], row["url"], vid)
            from wonhee.sponge import probe, sheets
            pr = probe(vid)
            if pr["duration"] > MAX_VIDEO_S:
                raise ValueError(f"{pr['duration']:.0f} s video: over {MAX_VIDEO_S} s")
            if not row["duration_s"]:
                c.execute("UPDATE post SET duration_s=? WHERE code=?", (round(pr["duration"], 2), code))
            text, frames = frames_text(vid, tmp)
            nframes = len(frames)
            sheets(vid, d, fps=1.0)
            if pr["audio"]:
                tr = _whisper().transcribe(vid)
                lang = tr.language
                transcript = " ".join(f"[{s.start_ms / 1000:.1f}] {s.text.strip()}" for s in tr.segments
                                      if s.text.strip())
        else:
            kids = raw.get("children") or []
            if downloader is None:
                from wonhee.sources.fetch import LiveDownloader
                downloader = LiveDownloader()
            for i, (kind, url) in enumerate(kids[:12]):
                if kind != "image":
                    continue
                f = tmp / f"s{i:02d}.jpg"
                downloader.fetch(url, f)
                t = ocr(f)
                if t:
                    text.append({"t": float(i), "text": t[:400], "slide": i + 1})
                if i < 3:
                    shutil.copy(f, d / f"slide-{i + 1:02d}.jpg")
            nframes = len(kids)
    secs = time.time() - t0
    c.execute("INSERT OR REPLACE INTO prep VALUES (?,?,?,?,?,?,?,?)",
              (code, str(d), nframes, store.j(text), transcript[:12000], lang, round(secs, 2), store.now()))
    return f"{nframes} frames, {len(text)} text changes, {len(transcript)} transcript chars"
