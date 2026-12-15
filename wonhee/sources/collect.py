"""Collect visuals for an edit: image search, page screenshots, a ranked pick, provenance kept.

The "proof insert" reels (study: docs/references/studies/sponge-hero-aresluna.md) show a picture of every named
thing the moment it is said: a logo, a product shot, the web page itself. The hard part of making those is not
the overlay, it is collecting a good picture per noun fast. This module does that, with no paid API:

- `search` asks a SearXNG instance (images category; bing, ddg, openverse, wikimedia, flickr behind it) and,
  when that is down and a key is set, Brave's image endpoint.
- `fetch` downloads candidates, drops broken, tiny, watermark-sized and duplicate pictures (average hash), and
  writes `provenance.json` beside them (source page, engine, size): third-party pictures stay traceable.
- `rank` orders candidates by SigLIP2 text-image similarity to the cue (free, local) and by size.
- `screenshot` renders a web page (or a crop of it) with Playwright, the "show the actual site" insert.

Nothing here posts anything. Pictures land in a folder the caller names (usually the project's `collect/`)."""
from __future__ import annotations

import hashlib
import io
import json
import os
import re
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import httpx
from PIL import Image, ImageOps

SEARX_URL = os.environ.get("WONHEE_SEARX_URL", "http://172.30.0.2:8080")
UA = "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/140.0 Safari/537.36"
# engines whose results are real pictures of the thing more often than not (measured by eye on 12 queries, 12-15)
ENGINE_TRUST = {"wikimedia": 1.0, "wikicommons.images": 1.0, "openverse": 0.9, "bing images": 0.8,
                "duckduckgo images": 0.75, "google images": 0.8, "flickr": 0.6, "brave": 0.75,
                "unsplash": 0.4, "pinterest": 0.5, "artic": 0.2}
MAX_BYTES = 25 * 1024 * 1024
CHEAP_LOOK = "flat vector clip art illustration of cartoon people, stock graphic"


class CollectError(RuntimeError):
    pass


@dataclass
class Candidate:
    url: str
    page: str = ""
    title: str = ""
    engine: str = ""
    width: int | None = None
    height: int | None = None
    path: str | None = None          # local file once fetched
    ahash: str | None = None
    score: float | None = None       # rank score once ranked (higher is better)
    notes: list[str] = field(default_factory=list)


def _slug(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", s.lower()).strip("-")[:60] or "query"


def _res(s: str | None) -> tuple[int | None, int | None]:
    m = re.match(r"\s*(\d+)\s*[x×]\s*(\d+)", s or "")
    return (int(m[1]), int(m[2])) if m else (None, None)


def search(query: str, n: int = 12, *, kind: str = "photo", client: httpx.Client | None = None) -> list[Candidate]:
    """Image search. kind: photo (default), logo (adds 'logo png', keeps svg-free transparent marks), screenshot
    (adds 'screenshot', for UIs and sites). Returns up to n candidates, best-trusted engines first."""
    q = {"logo": f"{query} logo png", "screenshot": f"{query} screenshot"}.get(kind, query)
    c = client or httpx.Client(timeout=20, headers={"User-Agent": UA})
    out: list[Candidate] = []
    try:
        r = c.get(f"{SEARX_URL.rstrip('/')}/search", params={"q": q, "categories": "images", "format": "json"})
        r.raise_for_status()
        for x in r.json().get("results", []):
            src = x.get("img_src") or ""
            if src.startswith("//"):
                src = "https:" + src
            if not src.startswith("http") or src.lower().split("?")[0].endswith(".svg"):
                continue
            w, h = _res(x.get("resolution"))
            out.append(Candidate(src, x.get("url", ""), x.get("title", ""), x.get("engine", ""), w, h))
    except (httpx.HTTPError, ValueError) as e:
        out = []
        err = f"searxng: {type(e).__name__}"
        key = os.environ.get("BRAVE_API_KEY")
        if not key:
            raise CollectError(f"{err}; no BRAVE_API_KEY for the fallback (set WONHEE_SEARX_URL)") from e
        r = c.get("https://api.search.brave.com/res/v1/images/search", params={"q": q, "count": 20},
                  headers={"X-Subscription-Token": key, "Accept": "application/json"})
        r.raise_for_status()
        for x in r.json().get("results", []):
            p = x.get("properties") or {}
            if p.get("url"):
                out.append(Candidate(p["url"], x.get("url", ""), x.get("title", ""), "brave",
                                     p.get("width"), p.get("height")))
    seen, uniq = set(), []
    for cd in out:
        k = re.sub(r"^https?://(www\.)?", "", cd.url.split("?")[0])
        if k not in seen:
            seen.add(k)
            uniq.append(cd)
    uniq.sort(key=lambda cd: -(ENGINE_TRUST.get(cd.engine, 0.5) + min((cd.width or 600) * (cd.height or 600),
                                                                      2_000_000) / 4_000_000))
    return uniq[:n]


def ahash(im: Image.Image, n: int = 8) -> str:
    g = ImageOps.grayscale(im).resize((n, n), Image.Resampling.BILINEAR)
    import numpy as np
    px = np.asarray(g, dtype=np.float32).ravel()
    avg = px.mean()
    return f"{int(''.join('1' if p > avg else '0' for p in px), 2):016x}"


def _ham(a: str, b: str) -> int:
    return bin(int(a, 16) ^ int(b, 16)).count("1")


def fetch(cands: list[Candidate], dest: Path, *, keep: int = 6, min_side: int = 360,
          client: httpx.Client | None = None) -> list[Candidate]:
    """Download until `keep` good pictures are in dest. Good: opens, short side >= min_side, not a near-duplicate
    (average-hash distance <= 5) of one already kept. Saved as JPEG (PNG when it has transparency)."""
    from concurrent.futures import ThreadPoolExecutor

    dest.mkdir(parents=True, exist_ok=True)
    c = client or httpx.Client(timeout=httpx.Timeout(8, connect=4), follow_redirects=True,
                               headers={"User-Agent": UA})

    def get(cd: Candidate):
        try:
            r = c.get(cd.url, headers={"Referer": cd.page or cd.url})
            if r.status_code != 200 or len(r.content) > MAX_BYTES:
                return None
            im = Image.open(io.BytesIO(r.content))
            im.load()
            return im
        except Exception:  # noqa: BLE001 - any broken candidate is skipped, the next one tried
            return None

    # downloads run 6 at a time (one slow host no longer stalls the rest); keeping stays in rank order
    with ThreadPoolExecutor(6) as ex:
        images = list(ex.map(get, cands))
    kept: list[Candidate] = []
    for cd, im in zip(cands, images):
        if len(kept) >= keep:
            break
        if im is None:
            continue
        im = ImageOps.exif_transpose(im)
        if min(im.size) < min_side:
            continue
        h = ahash(im)
        if any(_ham(h, k.ahash) <= 5 for k in kept if k.ahash):
            continue
        alpha = im.mode in ("RGBA", "LA") or (im.mode == "P" and "transparency" in im.info)
        name = hashlib.sha1(cd.url.encode()).hexdigest()[:12]
        if alpha:
            p = dest / f"{name}.png"
            im.convert("RGBA").save(p)
        else:
            p = dest / f"{name}.jpg"
            im.convert("RGB").save(p, quality=92)
        cd.path, cd.ahash, cd.width, cd.height = str(p), h, im.width, im.height
        kept.append(cd)
    return kept


def rank(query: str, cands: list[Candidate]) -> list[Candidate]:
    """SigLIP2 similarity of each picture to the query, plus a small bonus for size; falls back to size alone when
    the model is not installed. Highest score first."""
    if not cands:
        return cands
    size = [min((cd.width or 0) * (cd.height or 0), 2_000_000) / 2_000_000 for cd in cands]
    sims = [0.0] * len(cands)
    try:
        from wonhee.analyze import embed
        if embed.available():
            import cv2
            ims = [cv2.imread(cd.path, cv2.IMREAD_COLOR) for cd in cands]
            iv = embed.image_vecs(ims).astype("float32")
            tv = embed.text_vecs([f"a photo of {query}", CHEAP_LOOK]).astype("float32")
            # stock clip-art and vector people read cheap in a reel (first illustrate test, 12-15): a picture that
            # matches "clip art" better than the subject loses to a real photo of it
            sims = [float(a) - 0.5 * max(0.0, float(b) - float(a)) for a, b in zip(iv @ tv[0], iv @ tv[1])]
    except Exception as e:  # noqa: BLE001 - ranking is a nicety; never lose the pictures over it
        for cd in cands:
            cd.notes.append(f"rank: siglip unavailable ({type(e).__name__})")
    for cd, s, z in zip(cands, sims, size):
        cd.score = round(s * 10 + 0.3 * z + 0.2 * ENGINE_TRUST.get(cd.engine, 0.5), 4)
    return sorted(cands, key=lambda cd: -(cd.score or 0))


def screenshot(url: str, dest: Path, *, width: int = 1280, height: int = 800, full: bool = False,
               dark: bool = False, wait_ms: int = 1500, selector: str | None = None) -> Path:
    """A PNG of a page as a visitor sees it (the "here is the actual site" insert). selector: shoot only that
    element. Needs the viz extra (playwright) and its chromium."""
    try:
        from playwright.sync_api import sync_playwright
    except ImportError as e:
        raise CollectError("screenshots need playwright: uv sync --extra viz && uv run playwright install "
                           "chromium-headless-shell") from e
    if not re.match(r"^https?://", url):
        raise CollectError(f"not a web address: {url}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        b = p.chromium.launch()
        try:
            pg = b.new_page(viewport={"width": width, "height": height}, device_scale_factor=2,
                            color_scheme="dark" if dark else "light", user_agent=UA)
            pg.goto(url, wait_until="domcontentloaded", timeout=30000)
            pg.wait_for_timeout(wait_ms)
            if selector:
                pg.locator(selector).first.screenshot(path=str(dest))
            else:
                pg.screenshot(path=str(dest), full_page=full)
        finally:
            b.close()
    return dest


def collect(query: str, dest: Path, *, n: int = 4, kind: str = "photo", min_side: int = 360,
            do_rank: bool = True) -> dict:
    """search -> fetch -> rank, written as dest/<slug>/ with provenance.json. Returns the provenance record."""
    t0 = time.time()
    folder = dest / _slug(query)
    got, cands, tried = [], [], []
    # SearXNG's upstream engines rate-limit bursts (bing/brave answer "too many requests" for a few seconds), and
    # long queries over-specify: retry once after a pause, then with the first three words.
    short = " ".join(query.split()[:3])
    for q, wait in ((query, 0), (query, 6), (short, 3)):
        if got or (q in tried and wait == 3):
            break
        time.sleep(wait)
        tried.append(q)
        cands = search(q, n=max(12, 3 * n), kind=kind)
        got = fetch(cands, folder, keep=n, min_side=min_side)
    if do_rank:
        got = rank(query, got)
    rec = {"query": query, "kind": kind, "folder": str(folder), "searched": len(cands), "kept": len(got),
           "seconds": round(time.time() - t0, 1), "pictures": [asdict(cd) for cd in got]}
    (folder / "provenance.json").write_text(json.dumps(rec, indent=1), encoding="utf-8")
    return rec
