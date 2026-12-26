"""Write primes and crops, with their origin inside, and never over a file somebody else changed."""
from __future__ import annotations

import io
from pathlib import Path

import numpy as np

from wonhee.darkroom import book
from wonhee.darkroom.engine import Session


def _exif(meta: dict) -> bytes:
    """Camera and time only. No location: primes get posted."""
    from PIL import Image
    e = Image.Exif()
    if meta.get("camera"):
        e[272] = str(meta["camera"])
    if meta.get("taken"):
        e[306] = str(meta["taken"])
        e.get_ifd(34665)[36867] = str(meta["taken"])
    e[305] = "wonhee darkroom"
    return e.tobytes()


def _encode(a: np.ndarray, ext: str, meta: dict, xmp: bytes) -> bytes:
    from PIL import Image, ImageCms
    icc = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes()
    buf = io.BytesIO()
    if ext == ".jpg":
        Image.fromarray(a).save(buf, "JPEG", quality=96, subsampling=0, icc_profile=icc, exif=_exif(meta), xmp=xmp)
    else:
        import tifffile
        tifffile.imwrite(buf, a, photometric="rgb", compression="zlib", predictor=True, iccprofile=icc, software="wonhee darkroom",
                         rowsperstrip=256, extratags=[(700, 7, len(xmp), xmp, True)])
    return buf.getvalue()


def _place(edit_path: Path, e: book.Edit, f: Path, data: bytes, **kw) -> book.Output:
    """Replace a file only when it is still exactly the one we wrote."""
    import hashlib
    shoot = edit_path.parent.parent
    rel = f.relative_to(shoot).as_posix()
    if f.exists():
        ours = next((o for o in e.outputs if o.file == rel), None)
        if ours is None or book.sha256(f) != ours.sha256:
            raise FileExistsError(f"{rel} was changed or made by someone else, so it stays. Rename it, or export under another edit name")
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f".{f.name}.part")
    try:
        tmp.write_bytes(data)
        tmp.replace(f)
    except BaseException:
        tmp.unlink(missing_ok=True)  # the earlier file stays whole; no half-written one is left beside it
        raise
    o = book.Output(file=rel, sha256=hashlib.sha256(data).hexdigest(), rev=e.rev, at=book.now(), **kw)
    book.add_output(edit_path, o)
    return o


def _base(edit_path: Path, e: book.Edit) -> str:
    """DSC1--main. The extension joins in only when two originals share a stem (DSC1.ARW and DSC1.JPG)."""
    stem = Path(e.photo).stem.replace("--", "-")
    other = [p for p in edit_path.parent.glob(f"{stem}.*--*.json") if not p.name.startswith(edit_path.stem.rsplit("--", 1)[0] + "--")]
    return f"{Path(e.photo).name.replace('.', '_') if other else stem}--{e.name}"


def prime(session: Session, edit_path: Path, tif: bool = False) -> book.Output:
    e = book.read(edit_path)
    a = session.render(e.recipe, bits=16 if tif else 8)
    ext = ".tif" if tif else ".jpg"
    f = edit_path.parent.parent / "primes" / (_base(edit_path, e) + ext)
    data = _encode(a, ext, e.source.meta, book.origin_xmp(e, "prime"))
    return _place(edit_path, e, f, data, kind="prime", size=(a.shape[1], a.shape[0]), look=book.look(e.recipe))


def crops(session: Session, edit_path: Path, names: list[str] | None = None, long_side: int | None = None) -> list[book.Output]:
    """The saved crops at full resolution, or no larger than `long_side`. Never enlarged."""
    import cv2
    e = book.read(edit_path)
    W, H = session.photo.size
    if bad := [n for n in names or [] if n not in e.crops]:
        raise ValueError(f"no crop called {', '.join(bad)}; have {', '.join(e.crops) or 'none'}")
    g = session.guides(e.recipe)
    out = []
    for n in names or e.crops:
        x0, y0, x1, y1 = e.crops[n].box
        a = session.render(e.recipe, box=(round(x0 * W), round(y0 * H), round(x1 * W), round(y1 * H)), guides=g)
        if long_side and max(a.shape[:2]) > long_side:
            k = long_side / max(a.shape[:2])
            a = cv2.resize(a, (round(a.shape[1] * k), round(a.shape[0] * k)), interpolation=cv2.INTER_AREA)
        f = edit_path.parent.parent / "crops" / f"{_base(edit_path, e)}--{book.clean_name(n)}.jpg"
        data = _encode(a, ".jpg", e.source.meta, book.origin_xmp(e, "crop", n))
        out.append(_place(edit_path, e, f, data, kind="crop", crop=n, size=(a.shape[1], a.shape[0]), look=book.look(e.recipe, e.crops[n])))
        e = book.read(edit_path)
    return out


def stale(e: book.Edit) -> list[str]:
    """Outputs that no longer match the edit."""
    return [o.file for o in e.outputs if (o.kind == "crop" and o.crop not in e.crops)
            or o.look != book.look(e.recipe, e.crops.get(o.crop) if o.kind == "crop" else None)]
