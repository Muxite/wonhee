"""Edits on disk: many edits per photo, many crops per edit, and where every output came from.

    <shoot>/edits/<photo>--<edit>.json     the sliders, crops, source hash, and what has been exported
    <shoot>/edits/log/<photo>--<edit>.jsonl  every saved version, for undo
    <shoot>/primes/<photo>--<edit>.jpg     the full frame
    <shoot>/crops/<photo>--<edit>--<crop>.jpg

An output also carries its origin inside itself (XMP), so it can be traced after it has been moved or renamed. The
photo itself is only ever read.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal

from pydantic import Field, field_validator

from wonhee.darkroom import raw
from wonhee.darkroom.recipe import Recipe, Strict

WHO = Literal["agent", "person", "auto", "import"]
SAFE = re.compile(r"[^A-Za-z0-9._+-]+")
NS = "https://github.com/Muxite/wonhee/ns/darkroom/1.0/"
RATIOS = {"1x1": 1.0, "4x5": 4 / 5, "3x4": 3 / 4, "2x3": 2 / 3, "9x16": 9 / 16, "5x4": 5 / 4, "4x3": 4 / 3, "3x2": 3 / 2,
          "16x9": 16 / 9, "21x9": 21 / 9}


class Conflict(RuntimeError):
    """Someone else saved this edit in the meantime."""


class Source(Strict):
    file: str  # as seen from the shoot folder
    sha256: str
    bytes: int
    size: tuple[int, int] = (0, 0)
    raw: bool  # False: the picture handed in was already developed, so there may be an older original somewhere
    meta: dict[str, Any] = {}


class Crop(Strict):
    box: tuple[float, float, float, float]  # left, top, right, bottom, 0..1 of the prime

    @field_validator("box")
    @classmethod
    def _box(cls, b):
        if not (0 <= b[0] < b[2] <= 1 and 0 <= b[1] < b[3] <= 1):
            raise ValueError("a crop box is left, top, right, bottom, each 0..1")
        return b


class Output(Strict):
    kind: Literal["prime", "crop"]
    file: str
    sha256: str
    size: tuple[int, int]
    crop: str = ""
    rev: int  # the version of the edit it was made from
    look: str  # hash of the sliders, so a later save that changed nothing visible does not make it stale
    at: str


class Edit(Strict):
    version: Literal[1] = 1
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    photo: str  # stem of the source
    name: str = "main"
    rev: int = 0
    by: WHO = "agent"
    at: str = ""
    parent: str = ""  # "<edit id>@<rev>" when it was branched off another edit
    source: Source
    recipe: Recipe = Field(default_factory=Recipe)
    crops: dict[str, Crop] = {}
    outputs: list[Output] = []
    why: str = ""  # what the person or agent said about this version


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def sha256(p: Path) -> str:
    with p.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def look(r: Recipe, crop: Crop | None = None) -> str:
    """Hash of what decides the pixels."""
    d = r.model_dump(exclude={"locked", "note", "source"})
    d["masks"] = [m for m in d["masks"] if m["on"] and m["adj"]]
    return hashlib.sha256(json.dumps([raw.VERSION, d, crop and crop.box], sort_keys=True, default=str).encode()).hexdigest()[:16]


def clean_name(s: str) -> str:
    s = SAFE.sub("-", s.strip()).strip("-.")
    if not s or "--" in s:
        raise ValueError(f"{s!r}: a name is letters, digits, dots and single dashes")
    return s[:48]


def shoot_of(photo: Path) -> Path:
    """The folder that holds edits/, primes/ and crops/: the photo's own, or its parent when it sits in a pick folder."""
    d = photo.parent
    return d.parent if d.name.lower() in ("gem", "top", "raw", "raws", "originals", "pruned") else d


def path_of(photo: Path, name: str = "main", shoot: Path | None = None) -> Path:
    # the extension is part of it: DSC1.ARW and DSC1.JPG are two originals
    return (shoot or shoot_of(photo)) / "edits" / f"{SAFE.sub('-', photo.name).replace('--', '-')}--{clean_name(name)}.json"


def read(p: Path) -> Edit:
    return Edit(**json.loads(p.read_text(encoding="utf-8")))


def edits(photo: Path, shoot: Path | None = None) -> list[Path]:
    d = (shoot or shoot_of(photo)) / "edits"
    return sorted(d.glob(f"{SAFE.sub('-', photo.name).replace('--', '-')}--*.json")) if d.is_dir() else []


def _rel(p: Path, base: Path) -> str:
    try:
        return p.resolve().relative_to(base.resolve()).as_posix()
    except ValueError:
        return p.resolve().as_posix()


def source_of(photo: Path, shoot: Path) -> Source:
    ext = photo.suffix.lower()
    meta = {k: v for k, v in raw.exif(photo).items()}
    return Source(file=_rel(photo, shoot), sha256=sha256(photo), bytes=photo.stat().st_size, raw=ext in raw.RAW_EXT, meta=meta)


def sibling_raw(photo: Path) -> Path | None:
    """The raw of the same name beside a JPEG, which is the better thing to edit."""
    if photo.suffix.lower() in raw.RAW_EXT:
        return None
    dirs = {photo.parent, shoot_of(photo)}
    return next((p for d in dirs for p in sorted(d.iterdir()) if p.stem == photo.stem and p.suffix.lower() in raw.RAW_EXT), None)


def find_source(e: Edit, edit_path: Path, search: list[Path] | None = None) -> Path:
    """The original of an edit. If it moved, look for the same bytes (name first, then size) under `search`."""
    shoot = edit_path.parent.parent
    p = Path(e.source.file)
    p = p if p.is_absolute() else shoot / p
    if p.is_file() and p.stat().st_size == e.source.bytes:
        return p
    for root in [shoot, *(search or [])]:
        same = [q for q in root.rglob("*") if q.is_file() and q.suffix.lower() == p.suffix.lower()
                and q.stat().st_size == e.source.bytes]
        for q in sorted(same, key=lambda q: q.name != p.name):
            if sha256(q) == e.source.sha256:
                return q
    raise FileNotFoundError(f"the original of this edit, {e.source.file}, is not where it was and not under {shoot}. "
                            "Give the folder to search")


@contextlib.contextmanager
def _locked(p: Path):
    p.parent.mkdir(parents=True, exist_ok=True)
    lock = p.parent / "log" / f"{p.stem}.lock"
    lock.parent.mkdir(exist_ok=True)
    with lock.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX)
        except OSError:
            pass  # a network drive without locks: the version check below still catches a clash
        yield


def _log(p: Path) -> Path:
    return p.parent / "log" / f"{p.stem}.jsonl"


def _write(p: Path, e: Edit) -> None:
    tmp = p.with_name(f".{p.name}.{uuid.uuid4().hex[:6]}")
    try:
        tmp.write_text(json.dumps(e.model_dump(exclude_defaults=True) | {"version": 1, "id": e.id}, indent=1) + "\n", encoding="utf-8")
        tmp.replace(p)
    except BaseException:
        tmp.unlink(missing_ok=True)  # a full disk leaves a stub, which would look like somebody's file
        raise


def save(p: Path, e: Edit, by: WHO, base: int | None = None, why: str = "", new: bool = False) -> Edit:
    """Write the next version. `base` is the version you started from; if the file has moved on, this refuses.
    `new`: the edit must not exist yet (checked under the lock, so two at once cannot both make it)."""
    with _locked(p):
        cur = read(p) if p.exists() else None
        if new and cur is not None:
            raise FileExistsError(f"{e.photo} already has an edit called {e.name!r}")
        if cur is not None and base is not None and cur.rev != base:
            raise Conflict(f"{p.stem} is at version {cur.rev}, you started from {base}. Load it again")
        if cur is not None and cur.recipe == e.recipe and cur.crops == e.crops:
            return cur  # nothing changed: no empty versions
        e = e.model_copy(update={"rev": (cur.rev if cur else 0) + 1, "by": by, "at": now(), "why": why,
                                 "outputs": cur.outputs if cur else e.outputs})
        log = _log(p)
        mark = log.stat().st_size if log.exists() else 0
        try:
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"rev": e.rev, "at": e.at, "by": by, "why": why, "recipe": e.recipe.model_dump(exclude_defaults=True),
                                    "crops": {k: c.box for k, c in e.crops.items()}}) + "\n")
            _write(p, e)
        except BaseException:
            if log.exists():  # the log must never hold a version the edit did not get
                with log.open("r+b") as f:
                    f.truncate(mark)
            raise
    return e


def add_output(p: Path, o: Output) -> None:
    with _locked(p):
        e = read(p)
        _write(p, e.model_copy(update={"outputs": [x for x in e.outputs if x.file != o.file] + [o]}))


def history(p: Path) -> list[dict]:
    f = _log(p)
    return [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()] if f.exists() else []


def undo(p: Path, to: int | None = None, by: WHO = "agent") -> Edit:
    """Go back to version `to` (default: the one before). Saved as a new version, so an undo can be undone."""
    e, h = read(p), {x["rev"]: x for x in history(p)}
    to = e.rev - 1 if to is None else to
    if to not in h:
        raise ValueError(f"no version {to}; have {min(h, default=0)}..{max(h, default=0)}")
    x = h[to]
    return save(p, e.model_copy(update={"recipe": Recipe(**x["recipe"]), "crops": {k: Crop(box=b) for k, b in x["crops"].items()}}),
                by, e.rev, f"back to version {to}")


def start(photo: Path, name: str = "main", shoot: Path | None = None, recipe: Recipe | None = None, by: WHO = "agent",
          why: str = "", parent: str = "") -> Path:
    """A new edit of `photo`. Refuses to replace one that exists."""
    photo = photo.expanduser().resolve()
    shoot = (shoot or shoot_of(photo)).expanduser().resolve()
    p = path_of(photo, name, shoot)
    if p.exists():
        raise FileExistsError(f"{photo.name} already has an edit called {name!r}")
    save(p, Edit(photo=photo.name, name=clean_name(name), source=source_of(photo, shoot), recipe=recipe or Recipe(),
                 parent=parent), by, None, why, new=True)
    return p


def branch(p: Path, name: str, by: WHO = "agent") -> Path:
    """Another edit of the same photo, starting from this one."""
    e = read(p)
    q = p.with_name(f"{p.stem.rsplit('--', 1)[0]}--{clean_name(name)}.json")
    if q.exists():
        raise FileExistsError(f"{e.photo} already has an edit called {name!r}")
    save(q, Edit(photo=e.photo, name=clean_name(name), source=e.source, recipe=e.recipe, crops=e.crops,
                 parent=f"{e.id}@{e.rev}"), by, None, f"from {e.name}", new=True)
    return q


def ratio_box(size: tuple[int, int], ratio: str, at: tuple[float, float] = (0.5, 0.5), zoom: float = 1.0) -> Crop:
    """The largest `ratio` box in the frame, placed at `at` (0,0 = top left, 0.5,0.5 = centre). It is placed, not aimed:
    many good frames have no single subject, so nothing here guesses one."""
    r = RATIOS.get(ratio.replace(":", "x"))
    if r is None:
        try:
            a, b = ratio.replace(":", "x").split("x")
            r = float(a) / float(b)
        except (ValueError, ZeroDivisionError):
            raise ValueError(f"{ratio!r}: use one of {', '.join(RATIOS)} or any WxH") from None
    if not zoom >= 1:
        raise ValueError("zoom is 1 (the largest box) or more")
    W, H = size
    w = min(1.0, H * r / W) / zoom
    h = min(1.0, W / r / H) / zoom
    x, y = (min(max(v, 0), 1) for v in at)
    left, top = (1 - w) * x, (1 - h) * y
    return Crop(box=(left, top, min(1.0, left + w), min(1.0, top + h)))


# --- origin inside the output ---------------------------------------------------------------------------------------

def origin_xmp(e: Edit, kind: str, crop: str = "") -> bytes:
    """Where a picture came from. File names and hashes only: no folders, no location."""
    from xml.sax.saxutils import quoteattr
    at = {"kind": kind, "source": Path(e.source.file).name, "sourceSha256": e.source.sha256,
          "sourceRaw": str(e.source.raw).lower(), "edit": e.id, "editName": e.name, "rev": str(e.rev), "look": look(e.recipe, e.crops.get(crop))}
    if crop:
        at |= {"crop": crop, "cropBox": ",".join(f"{v:.6f}" for v in e.crops[crop].box)}
    attrs = "".join(f" dr:{k}={quoteattr(v)}" for k, v in at.items())
    return (f'<?xpacket begin="\ufeff" id="W5M0MpCehiHzreSzNTczkc9d"?><x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF '
            f'xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description rdf:about="" xmlns:dr="{NS}"{attrs}/>'
            f'</rdf:RDF></x:xmpmeta><?xpacket end="w"?>').encode()


def origin(p: Path) -> dict[str, str]:
    """Read it back from a prime or crop, wherever the file is now. {} when it has none."""
    from html import unescape
    data = p.read_bytes()
    a = data.find(b"<x:xmpmeta")
    b = data.find(b"</x:xmpmeta>", a)
    text = data[a:b].decode("utf-8", "replace") if 0 <= a < b else ""
    return {k: unescape(v) for k, v in re.findall(r'dr:(\w+)="([^"]*)"', text)}
