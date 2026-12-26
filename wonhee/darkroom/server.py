"""The slider page: a folder of photos, live previews, the same edit files agents use.

Memory is bounded on purpose: two photos open at most, one being developed at a time, one render at a time, previews at
screen size. Full size is only touched for the 1:1 view (a window of it) and for export.
"""
from __future__ import annotations

import contextlib
import hashlib
import ipaddress
import json
import threading
import time
from collections import OrderedDict
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np

from wonhee.darkroom import auto, book, check, engine, export, masks, raw, xmp
from wonhee.darkroom.recipe import COLOURS, LOCAL, SLIDERS, Recipe, scaled

PAGE = Path(__file__).with_name("page.html")
OPEN = 2  # photos kept open
SKIP = {"edits", "primes", "crops", "log"}
MAX_BODY = 4_000_000


class Bad(ValueError):
    pass


class Stale(Exception):
    """A render nobody wants any more: a newer position of the same slider arrived while it waited its turn."""


def thumb(photo: Path) -> bytes:
    """A small picture for the strip, from the preview inside the file, so listing a shoot develops nothing."""
    st = photo.stat()
    f = raw.cache_dir() / "thumbs" / (hashlib.sha256(f"{photo}|{st.st_size}|{st.st_mtime_ns}".encode()).hexdigest()[:24] + ".jpg")
    if f.exists():
        return f.read_bytes()
    a = None
    if photo.suffix.lower() in raw.RAW_EXT:
        a = raw.embedded(photo)
    if a is None:
        from PIL import Image, ImageOps
        with Image.open(photo) as im:
            im.draft("RGB", (640, 640))
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((320, 320))
            a = np.asarray(im)
    k = 220 / max(a.shape[:2])
    a = cv2.resize(a, (max(1, round(a.shape[1] * k)), max(1, round(a.shape[0] * k))), interpolation=cv2.INTER_AREA)
    f.parent.mkdir(parents=True, exist_ok=True)
    data = jpeg(a, 82)
    tmp = f.with_suffix(f".{threading.get_ident()}")
    tmp.write_bytes(data)
    tmp.replace(f)
    return data


def jpeg(a: np.ndarray, q: int = 90) -> bytes:
    return cv2.imencode(".jpg", a[..., ::-1] if a.ndim == 3 else a, [cv2.IMWRITE_JPEG_QUALITY, q, cv2.IMWRITE_JPEG_SAMPLING_FACTOR,
                                                                      cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()


class Desk:
    """What the page can do. Plain methods, so tests call them without a socket."""

    def __init__(self, folder: Path):
        self.folder = Path(folder).expanduser().resolve()
        if not self.folder.is_dir():
            raise NotADirectoryError(f"{folder} is not a folder")
        self._open: OrderedDict[tuple, engine.Session] = OrderedDict()
        self._gate = threading.Lock()  # opening
        self._busy = threading.Lock()  # rendering: one at a time, so memory does not multiply with open tabs
        self._newest: OrderedDict[str, int] = OrderedDict()  # per page: the newest render asked for, so older ones are dropped
        self._hot = 0  # renders waiting or running: background work lets them go first
        self._warming = 0  # which warm-up is current: a newer one stops an older one between its steps

    # finding files ---------------------------------------------------------------------------------------------------
    def photo(self, rel: str) -> Path:
        p = (self.folder / rel).resolve()
        if not p.is_relative_to(self.folder) or not p.is_file() or p.suffix.lower() not in raw.RAW_EXT | raw.IMG_EXT:
            raise Bad(f"{rel} is not a photo in this folder")
        return p

    def photos(self) -> list[dict]:
        out = []
        have: dict[Path, list[str]] = {}
        for p in sorted(self.folder.rglob("*")):
            parts = p.relative_to(self.folder).parts
            if any(x.lower() in SKIP or x.startswith(".") for x in parts[:-1]) or p.name.startswith("."):
                continue
            if p.suffix.lower() in raw.RAW_EXT | raw.IMG_EXT and p.is_file():
                shoot = book.shoot_of(p)
                if shoot not in have:
                    have[shoot] = [f.name for f in (shoot / "edits").glob("*.json")] if (shoot / "edits").is_dir() else []
                pre = book.path_of(p, "x", shoot).name[:-len("x.json")]
                out.append({"file": p.relative_to(self.folder).as_posix(), "raw": p.suffix.lower() in raw.RAW_EXT,
                            "edits": sorted(n[len(pre):-5] for n in have[shoot] if n.startswith(pre))})
        raws = {str(Path(o["file"]).with_suffix("")) for o in out if o["raw"]}
        for o in out:  # the camera's JPEG of a raw: shown as such, not as another original
            o["twin"] = not o["raw"] and str(Path(o["file"]).with_suffix("")) in raws
        return out

    def session(self, photo: Path, lens: bool) -> engine.Session:
        key = (photo, photo.stat().st_mtime_ns, lens)
        with self._gate:
            if key not in self._open:
                while len(self._open) >= OPEN:
                    self._open.popitem(last=False)
                self._open[key] = engine.Session(raw.open_photo(photo, lens))
            self._open.move_to_end(key)
            return self._open[key]

    def _r(self, q: dict) -> tuple[Path, Recipe, engine.Session]:
        p, r = self.photo(q["photo"]), Recipe(**q.get("recipe") or {})
        return p, r, self.session(p, r.lens)

    # actions ---------------------------------------------------------------------------------------------------------
    def open(self, q: dict) -> dict:
        p = self.photo(q["photo"])
        name = book.clean_name(q.get("name") or "main")
        f = book.path_of(p, name)
        e = book.read(f) if f.exists() else None
        s = self.session(p, (e.recipe if e else Recipe()).lens)
        side = xmp.sidecar(p)
        return {"photo": q["photo"], "name": name, "edit": e.model_dump() if e else None, "size": s.photo.size,
                "defaults": {} if s.photo.scene else engine.PICTURE, "meta": s.photo.meta,
                "names": [x.stem.rsplit("--", 1)[1] for x in book.edits(p)], "history": [{k: h[k] for k in ("rev", "at", "by", "why")} for h in book.history(f)],
                "stale": export.stale(e) if e else [], "lightroom": side.name if side else "", "has_raw": (t := book.sibling_raw(p)) and t.name}

    def rev(self, q: dict) -> dict:
        f = book.path_of(self.photo(q["photo"]), q.get("name") or "main")
        return {"rev": book.read(f).rev if f.exists() else 0}

    @contextlib.contextmanager
    def _low(self, session: engine.Session | None = None):
        """The render lock for work nobody is waiting on (warm-up, starting-point thumbnails, check): it goes only when
        no render is waiting, and gives the lock back between its own renders when one arrives, so a slider never
        queues behind more than the one render already running."""
        while True:
            while self._hot:
                time.sleep(0.01)
            self._busy.acquire()
            if not self._hot:
                break
            self._busy.release()
        me = threading.get_ident()

        def breathe():
            if threading.get_ident() != me or not self._hot:
                return
            self._busy.release()
            try:
                while self._hot:
                    time.sleep(0.005)
            finally:
                self._busy.acquire()
        if session is not None:
            session.between = breathe
        try:
            yield
        finally:
            if session is not None:
                session.between = None
            self._busy.release()

    @contextlib.contextmanager
    def _urgent(self):
        with self._gate:
            self._hot += 1
        try:
            with self._busy:
                yield
        finally:
            with self._gate:
                self._hot -= 1

    def _want(self, q: dict) -> tuple[str, int] | None:
        """Note that this page has asked for render number `seq`. Anything it asked for earlier is now stale."""
        tab, seq = q.get("tab"), q.get("seq")
        if not isinstance(tab, str) or not isinstance(seq, int):
            return None
        with self._gate:
            self._newest[tab] = max(self._newest.get(tab, 0), seq)
            self._newest.move_to_end(tab)
            while len(self._newest) > 64:
                self._newest.popitem(last=False)
        return tab, seq

    def _stale(self, mine: tuple[str, int] | None) -> bool:
        return mine is not None and self._newest.get(mine[0], 0) > mine[1]

    def warm(self, q: dict) -> dict:
        """Make the small guides for this edit now, drag sizes first, one step at a time between renders, so no slider
        meets a cold guide. Returns at once; a newer warm-up (after a reset) takes over."""
        _, r, s = self._r(q)
        with self._gate:
            self._warming += 1
            me = self._warming
        long = int(np.clip(int(q.get("long") or 0), 0, 2400))

        def run():
            for side in (*engine.Session.SIDES, 700, 300, long):
                if not side:
                    continue
                with self._low():
                    if me != self._warming:
                        return
                    try:
                        s.warm(r, (side,))
                    except Exception:  # a warm-up is a courtesy: the render that needs it will say what is wrong
                        return
        threading.Thread(target=run, daemon=True, name="darkroom-warm").start()
        return {"warming": [*engine.Session.SIDES, 700, 300, long]}

    def render(self, q: dict) -> bytes:
        _, r, s = self._r(q)
        box = q.get("box")
        mine = self._want(q)
        with self._urgent():
            if self._stale(mine):
                raise Stale()
            if box:  # a 1:1 window, never more than about a screen of it
                x0, y0 = int(box[0]), int(box[1])
                return jpeg(s.render(r, box=(x0, y0, x0 + min(int(box[2]), 2600), y0 + min(int(box[3]), 1800))), 93)
            long = int(np.clip(int(q.get("long", 1400)), 64, 2400))
            return jpeg(s.render(r, long), 80 if long <= engine.Session.SIDES[1] else 91)  # a drag copy is thrown away soon

    def mask(self, q: dict) -> bytes:
        _, r, s = self._r(q)
        with self._busy:
            g = s.guides(r)
        if q["mask"] not in g.masks:
            raise Bad(f"no mask called {q['mask']!r}, or it is off")
        return cv2.imencode(".png", (g.masks[q["mask"]] * 255).astype(np.uint8))[1].tobytes()

    def things(self, q: dict) -> dict:
        _, _, s = self._r(q)
        with self._busy:
            return {"things": masks.things(s)}

    def styles(self, q: dict) -> dict:
        return {"styles": {k: v[0] for k, v in auto.STYLES.items()}}

    def style_thumb(self, q: dict) -> bytes:
        _, old, s = self._r(q)
        with self._low(s):
            r, _ = auto.make(s, q["style"], old, safe=False)
            return jpeg(s.render(r, 300), 85)

    def auto(self, q: dict) -> dict:
        _, old, s = self._r(q)
        with self._busy:
            r, said = auto.make(s, q.get("style") or "natural", old)
        return {"recipe": r.model_dump(), "said": said}

    def scaled(self, q: dict) -> dict:
        return {"recipe": scaled(Recipe(**q["recipe"]), float(np.clip(float(q["k"]), 0, 2))).model_dump()}

    def check(self, q: dict) -> dict:
        _, r, s = self._r(q)
        with self._low(s):
            found, m = check.check(s, r, blame=bool(q.get("blame", True)))
        return {"found": [f.line() for f in found], "beyond": check.beyond(r), "measures": m}

    def save(self, q: dict) -> dict:
        p = self.photo(q["photo"])
        f = book.path_of(p, q.get("name") or "main")
        r = Recipe(**q["recipe"])
        crops = {book.clean_name(k): book.Crop(box=v["box"]) for k, v in (q.get("crops") or {}).items()}
        if not f.exists():
            if not (r != Recipe() or crops):
                return {"rev": 0}
            book.start(p, q.get("name") or "main", recipe=r, by="person", why=str(q.get("why") or "")[:2000])
            q = {**q, "base": 1}
        e = book.read(f)
        e = book.save(f, e.model_copy(update={"recipe": r, "crops": crops}), "person", int(q.get("base") or 0), str(q.get("why") or "")[:2000])
        return {"rev": e.rev, "stale": export.stale(e)}

    def undo(self, q: dict) -> dict:
        f = book.path_of(self.photo(q["photo"]), q.get("name") or "main")
        return book.undo(f, q.get("to"), "person").model_dump()

    def branch(self, q: dict) -> dict:
        p = self.photo(q["photo"])
        f = book.path_of(p, q.get("name") or "main")
        new = book.clean_name(q["new"])
        if f.exists():
            book.branch(f, new, "person")
        else:
            book.start(p, new, by="person")
        return {"name": new}

    def crop(self, q: dict) -> dict:
        _, _, s = self._r(q)
        return book.ratio_box(s.photo.size, q["ratio"], tuple(q.get("at") or (0.5, 0.5)), float(q.get("zoom") or 1)).model_dump()

    def lightroom(self, q: dict) -> dict:
        p = self.photo(q["photo"])
        f = xmp.sidecar(p)
        if f is None:
            raise Bad(f"no Lightroom file beside {p.name}")
        r, crop, missed = xmp.read(f, raw.as_shot(p))
        return {"recipe": r.model_dump(), "crop": crop and list(crop["box"]), "missed": missed}

    def export(self, q: dict) -> dict:
        p = self.photo(q["photo"])
        f = book.path_of(p, q.get("name") or "main")
        if not f.exists():
            book.start(p, q.get("name") or "main", by="person")
        s = self.session(p, book.read(f).recipe.lens)
        with self._busy:
            if q["what"] == "crops":
                o = export.crops(s, f, q.get("names"), q.get("long"))
            else:
                o = [export.prime(s, f, tif=q["what"] == "tif")]
        return {"files": [x.file for x in o], "folder": str(f.parent.parent)}

    def info(self, q: dict) -> dict:
        return {"folder": self.folder.name, "colours": COLOURS, "local": LOCAL, "sliders": [vars(s) for s in SLIDERS.values()],
                "ratios": list(book.RATIOS), "filters": _filters(), "words": list(masks.WORDS), "photos": self.photos()}


def _filters() -> list[str]:
    from wonhee.edit import filters
    return list(filters.PACK)


POST = {"open", "rev", "render", "warm", "mask", "things", "style_thumb", "auto", "scaled", "check", "save", "undo", "branch", "crop", "lightroom", "export"}
GET = {"info", "styles"}


def _host_ok(host: str) -> bool:
    """Only names that cannot be a web page tricking the browser into talking to this machine."""
    h = host.rsplit(":", 1)[0].strip("[]").lower()
    if h == "localhost" or h.endswith(".ts.net") or "." not in h and ":" not in h and h:
        return True
    try:
        ipaddress.ip_address(h)
        return True
    except ValueError:
        return False


def handler(desk: Desk):
    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, *a):
            pass

        def _send(self, code: int, body: bytes, kind: str, cache: str = "no-store"):
            self.send_response(code)
            for k, v in (("Content-Type", kind), ("Content-Length", str(len(body))), ("Cache-Control", cache),
                         ("X-Content-Type-Options", "nosniff"), ("X-Frame-Options", "DENY")):
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, o, code: int = 200):
            self._send(code, json.dumps(o, default=str).encode(), "application/json")

        def _run(self, fn):
            try:
                if not _host_ok(self.headers.get("Host", "")):
                    return self._json({"error": "open this page by its address"}, 403)
                out = fn()
                if isinstance(out, bytes):
                    self._send(200, out, "image/png" if out[:4] == b"\x89PNG" else "image/jpeg")
                else:
                    self._json(out)
            except Stale:
                self.send_response(204)
                for k, v in (("Cache-Control", "no-store"), ("Content-Length", "0")):
                    self.send_header(k, v)
                self.end_headers()
            except book.Conflict as e:
                self._json({"error": str(e), "conflict": True}, 409)
            except (ValueError, OSError, RuntimeError, PermissionError, KeyError, TypeError) as e:
                if isinstance(e, (BrokenPipeError, ConnectionResetError)):
                    return
                self._json({"error": str(e) or type(e).__name__}, 400)

        def do_GET(self):
            u = urlparse(self.path)
            if u.path == "/":
                return self._send(200, PAGE.read_bytes(), "text/html; charset=utf-8")
            if u.path == "/thumb":
                return self._run(lambda: thumb(desk.photo(parse_qs(u.query)["photo"][0])))
            name = u.path.removeprefix("/api/")
            if name in GET:
                return self._run(lambda: getattr(desk, name)({}))
            self._json({"error": "not found"}, 404)

        def do_POST(self):
            name = urlparse(self.path).path.removeprefix("/api/")
            n = int(self.headers.get("Content-Length") or 0)
            # a page on another site cannot send this content type without asking first, and it never gets a yes
            if name not in POST or n > MAX_BODY or self.headers.get("Content-Type") != "application/json":
                self.close_connection = True
                return self._json({"error": "not found"}, 404)
            body = self.rfile.read(n)
            self._run(lambda: getattr(desk, name)(json.loads(body)))
    return H


def serve(folder: Path, host: str = "127.0.0.1", port: int = 8791) -> ThreadingHTTPServer:
    s = ThreadingHTTPServer((host, port), handler(Desk(folder)))
    s.daemon_threads = True
    return s
