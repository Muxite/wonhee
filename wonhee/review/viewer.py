"""A cheap vision model watches a draft the way a scrolling stranger would, before the owner does.

Why: 71 agent messages in Nov 2026 admitted a reel was sent without anyone watching it, and the owner caught misread
jokes, unreadable captions and dead stretches by eye. A flash-lite pass costs about half a cent and answers fixed
questions. Trust it for what and why, never for when: its timestamps drift between runs (docs/TOOLS.md), so anything it
says about timing is a pointer to check on a contact sheet, not a measurement.
"""
from __future__ import annotations

import base64
import json
import os
import re
import subprocess
import tempfile
import urllib.request
from pathlib import Path

from wonhee.procenv import clean_env

MODEL = "google/gemini-3.5-flash-lite"
URL = "https://openrouter.ai/api/v1/chat/completions"

# The "cold" viewer knows nothing about the intent; the intended joke is only revealed after it has answered what it
# got, so a match means the reel says it on its own.
COLD = {
    "what_you_see": "one line: what is on screen, top to bottom",
    "on_screen_text": "every piece of text added on top of the video, verbatim, and whether it is readable at phone size",
    "joke": "one line: what the joke or point is, as a stranger would put it; 'none' if you do not get one",
    "got_it_by_s": "seconds into the video when the point is clear (rough)",
    "eye_goes_to": "where the eye goes first in the opening frame",
    "dead_stretch": "a stretch where nothing new happens, as [start_s, end_s], or null",
    "ending": "what the last second shows, and whether the restart (it loops) feels seamless",
    "rewatch": "would a scrolling viewer watch it twice? yes/no and why, one line",
    "confusing": "anything unclear or distracting, or null",
    "one_fix": "the single change that would most improve it",
}


def small_copy(src: Path, out: Path, width: int = 360) -> Path:
    """A ~360 px copy small enough to send inline (a 12 s reel is about 1 MB)."""
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-vf", f"scale={width}:-2", "-c:v", "libx264",
                    "-crf", "30", "-preset", "veryfast", "-c:a", "aac", "-b:a", "64k", str(out)],
                   check=True, env=clean_env())
    return out


def ask(src: Path, questions: dict[str, str], *, context: str = "", intended: str | None = None,
        model: str = MODEL, api_key: str | None = None, timeout: int = 300) -> dict:
    """Send the video with a fixed question list; returns {"answers": {...}, "usage": {...}, "model": ...}."""
    key = api_key or os.environ.get("OPENROUTER_API_KEY")
    if not key:
        raise RuntimeError("OPENROUTER_API_KEY is not set (wonhee reads it from the repo .env)")
    with tempfile.TemporaryDirectory() as td:
        clip = small_copy(Path(src), Path(td) / "small.mp4")
        data = base64.b64encode(clip.read_bytes()).decode()
    keys = dict(questions)
    if intended:
        keys["matches_intent"] = (f"the creator intended: {intended!r}. Does the video deliver that? yes/partly/no, "
                                  "and what gets in the way, one line")
    prompt = ("You are a first-time viewer scrolling Instagram Reels on a phone. Watch the whole video with sound. "
              + (context + " " if context else "")
              + "Answer ONLY with one JSON object with exactly these keys:\n"
              + "\n".join(f"{k}: {v}" for k, v in keys.items()))
    body = {"model": model, "temperature": 0.2, "max_tokens": 3000,
            "messages": [{"role": "user", "content": [
                {"type": "text", "text": prompt},
                {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + data}}]}]}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Authorization": "Bearer " + key, "Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=timeout))
    text = r["choices"][0]["message"]["content"] or ""
    return {"answers": parse_json(text), "usage": r.get("usage", {}), "model": model}


def parse_json(text: str) -> dict:
    """The first JSON object in a reply (models wrap it in fences or prose); {"raw": text} if there is none."""
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            pass
    return {"raw": text}
