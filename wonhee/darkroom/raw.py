"""Open a photo as linear light: float RGB in Rec.2020 primaries, 1.0 = the brightest the file can hold.

- Camera raws (ARW, DNG, ...): darktable as a separate program, twice: plain, and with its measured noise profile for
  that camera and ISO. The noise sliders mix the two, so they move live instead of redeveloping.
- Expert RAW (Samsung): JPEG XL inside a DNG, which no raw tool we tried opens. Decoded here.
- Phone photos (JPEG, PNG, HEIC if Pillow can): already developed, so only undone back to linear light.

Developed photos are cached as half-float arrays (about 290 MB a photo) under ~/.cache/wonhee/darkroom, oldest out first.
"""
from __future__ import annotations

import contextlib
import fcntl
import hashlib
import json
import os
import shutil
import struct
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

VERSION = 3  # bump when the developed pixels change: it is part of the cache key
CACHE_GB = 20.0
RAW_EXT = {".arw", ".dng", ".nef", ".cr2", ".cr3", ".raf", ".rw2", ".orf", ".pef", ".srw"}
IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".tif", ".tiff"}
DT_VERSION = "5.8.0"
DT_URL = (f"https://github.com/darktable-org/darktable/releases/download/release-{DT_VERSION}/"
          f"Darktable-{DT_VERSION}-x86_64.AppImage")
DT_SHA256 = "62dd003880061ca3840ec5087bfbf0a3873afffde55fedbd992a3a91d9607346"

# linear RGB <-> XYZ (D65)
XYZ_FROM_2020 = np.array([[0.6369580, 0.1446169, 0.1688810], [0.2627002, 0.6779981, 0.0593017],
                          [0.0000000, 0.0280727, 1.0609851]])
XYZ_FROM_SRGB = np.array([[0.4123908, 0.3575843, 0.1804808], [0.2126390, 0.7151687, 0.0721923],
                          [0.0193308, 0.1191948, 0.9505322]])
M_2020_FROM_SRGB = np.linalg.inv(XYZ_FROM_2020) @ XYZ_FROM_SRGB
M_SRGB_FROM_2020 = np.linalg.inv(XYZ_FROM_SRGB) @ XYZ_FROM_2020
BRADFORD = np.array([[0.8951, 0.2664, -0.1614], [-0.7502, 1.7135, 0.0367], [0.0389, -0.0685, 1.0296]])
D65 = np.array([0.95047, 1.0, 1.08883])
D50 = np.array([0.96422, 1.0, 0.82521])


@dataclass
class Photo:
    path: Path
    plain: np.ndarray  # HxWx3 float16, linear Rec.2020, upright
    clean: np.ndarray  # the same with noise reduced
    scene: bool  # True: straight off the sensor, needs a tone curve. False: already developed (phone JPEG)
    ev: float = 0.0  # exposure the file asks for (Expert RAW baseline)
    iso: float = 0.0
    look: str = ""  # which standard rendering to match: "adobe" (camera raws), "phone" (Expert RAW), "" (already developed)
    meta: dict = field(default_factory=dict)

    @property
    def size(self) -> tuple[int, int]:
        return self.plain.shape[1], self.plain.shape[0]


def cache_dir() -> Path:
    return Path(os.environ.get("WONHEE_DARKROOM_CACHE", "~/.cache/wonhee/darkroom")).expanduser()


# --- darktable -----------------------------------------------------------------------------------------------------

def dt_root() -> Path:
    return Path(os.environ.get("WONHEE_DARKTABLE", f"~/.local/share/wonhee/darktable-{DT_VERSION}")).expanduser()


def setup() -> str:
    """Download darktable (GPL-3, run as its own program), check its hash, unpack it. No root needed."""
    import tempfile

    import httpx
    root = dt_root()
    if (root / "usr/bin/darktable-mcp").exists():
        return f"darktable {DT_VERSION} is ready in {root}"
    root.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root.parent) as tmp:
        app = Path(tmp) / "darktable.AppImage"
        h = hashlib.sha256()
        with httpx.stream("GET", DT_URL, follow_redirects=True, timeout=300) as r, app.open("wb") as f:
            r.raise_for_status()
            for chunk in r.iter_bytes(1 << 20):
                h.update(chunk)
                f.write(chunk)
        if h.hexdigest() != DT_SHA256:
            raise RuntimeError(f"darktable download has the wrong hash: {h.hexdigest()}")
        app.chmod(0o755)
        subprocess.run([str(app), "--appimage-extract"], cwd=tmp, check=True, stdout=subprocess.DEVNULL, timeout=300)
        (Path(tmp) / "squashfs-root").rename(root)
    return f"darktable {DT_VERSION} installed in {root}"


class Darktable:
    """One headless darktable, spoken to over its own agent interface (JSON lines on stdin and stdout). The library
    is in memory and sidecars are off, so nothing is written beside the photo."""

    def __init__(self) -> None:
        root = dt_root()
        exe = root / "usr/bin/darktable-mcp"
        if not exe.exists():
            raise RuntimeError("darktable is not installed; run `wonhee darkroom setup`")
        cfg = cache_dir() / "dtconfig"
        cfg.mkdir(parents=True, exist_ok=True)
        self.log = (cfg / "log.txt").open("w")
        conf = {"plugins/darkroom/workflow": "none", "plugins/imageio/format/tiff/bpp": 32,
                "plugins/lighttable/export/icctype": 4, "write_sidecar_files": "never"}  # 4 = linear Rec.2020
        args = [str(exe), "--core", "--configdir", str(cfg), "--cachedir", str(cfg / "cache"), "--library", ":memory:",
                "--disable-opencl"]
        for k, v in conf.items():
            args += ["--conf", f"{k}={v}"]
        env = {**os.environ, "LD_LIBRARY_PATH": str(root / "usr/lib")}
        self.p = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, text=True, env=env)
        self.n = 0
        self._rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {},
                                 "clientInfo": {"name": "wonhee", "version": "1"}})
        self._send({"jsonrpc": "2.0", "method": "notifications/initialized"})

    def _send(self, o: dict) -> None:
        self.p.stdin.write(json.dumps(o) + "\n")
        self.p.stdin.flush()

    def _rpc(self, method: str, params: dict) -> dict:
        self.n += 1
        self._send({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params})
        while True:
            line = self.p.stdout.readline()
            if not line:
                raise RuntimeError(f"darktable stopped; see {self.log.name}")
            try:
                o = json.loads(line)
            except ValueError:
                continue
            if o.get("id") == self.n:
                if "error" in o:
                    raise RuntimeError(f"darktable: {o['error']}")
                return o["result"]

    def call(self, tool: str, **args) -> dict:
        r = self._rpc("tools/call", {"name": tool, "arguments": args})
        text = next((c["text"] for c in r.get("content", []) if c["type"] == "text"), "{}")
        if r.get("isError"):
            raise RuntimeError(f"darktable {tool}: {text[:300]}")
        try:
            return json.loads(text)
        except ValueError:
            return {"text": text}

    def close(self) -> None:
        self.p.stdin.close()
        try:
            self.p.wait(20)
        except subprocess.TimeoutExpired:
            self.p.kill()
        self.log.close()


def _develop(path: Path, lens: bool, tmp: Path) -> tuple[np.ndarray, np.ndarray]:
    import tifffile
    dt = Darktable()
    try:
        out = []
        for name, stack in (("plain", []), ("clean", [{"operation": "denoiseprofile", "params": {}}])):
            if lens:
                stack = [*stack, {"operation": "lens", "params": {}}]
            r = dt.call("import_images", paths=[str(path)])
            if not r.get("images") or "imgid" not in r["images"][0]:
                raise RuntimeError(f"darktable cannot open {path.name}: {r}")
            imgid = r["images"][0]["imgid"]
            dt.call("reset_history", imgid=imgid)
            if stack:
                dt.call("render", input={"imgid": imgid}, width=64, height=64, stack=stack)
            tif = tmp / f"{name}.tif"
            r = dt.call("export_images", input={"imgid": imgid}, out_path=str(tif), format="tiff")
            if not tif.exists():
                raise RuntimeError(f"darktable could not develop {path.name}: {r}")
            out.append(tifffile.imread(tif).astype(np.float16))
            tif.unlink()
        return out[0], out[1]
    finally:
        dt.close()


# --- Expert RAW -----------------------------------------------------------------------------------------------------

def _rat(v, n: int) -> np.ndarray:
    a = np.array(v, np.float64).reshape(-1, 2)
    return (a[:, 0] / np.where(a[:, 1] == 0, 1, a[:, 1]))[:n]


def _gain_map(blob: bytes, h: int, w: int) -> np.ndarray | None:
    """Lens shading maps in DNG OpcodeList2, averaged over the colour planes; None when they are all 1."""
    n, o, maps = struct.unpack(">I", blob[:4])[0], 4, []
    for _ in range(n):
        op, _, _, size = struct.unpack(">IIII", blob[o:o + 16])
        d = blob[o + 16:o + 16 + size]
        o += 16 + size
        if op != 9:
            continue
        rows, cols = struct.unpack(">2I", d[32:40])
        planes = struct.unpack(">I", d[72:76])[0]
        g = np.frombuffer(d[76:76 + 4 * rows * cols * planes], ">f4").reshape(rows, cols, planes).mean(2)
        maps.append(cv2.resize(g.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR))
    if not maps:
        return None
    m = np.mean(maps, axis=0)
    return None if np.abs(m - 1).max() < 1e-3 else m


_LIGHT_K = {1: 5500, 2: 4230, 3: 2856, 9: 5500, 10: 6500, 11: 7500, 12: 6430, 13: 5000, 14: 4150, 15: 3450, 17: 2856,
            18: 4874, 19: 6774, 20: 5503, 21: 6504, 22: 7504, 23: 5003, 24: 3200}


def kelvin(xyz: np.ndarray) -> float:
    """Colour temperature of a white (McCamy)."""
    x, y = xyz[0] / xyz.sum(), xyz[1] / xyz.sum()
    n = (x - 0.3320) / (0.1858 - y)
    return float(np.clip(449 * n ** 3 + 3525 * n ** 2 + 6823.3 * n + 5520.33, 1500, 25000))


def _by_light(neutral, light, fwds, cms):
    """The camera's colour matrices for the light this photo was taken in, between the two it was measured under."""
    if cms[0] is None or cms[1] is None or None in light or light[0] == light[1]:
        first = 0 if cms[0] is not None else 1
        return fwds[first], cms[first]
    w = 0.5  # share of the first; the light depends on the matrix and the other way round, so go round a few times
    for _ in range(8):
        k = kelvin(np.linalg.inv(w * cms[0] + (1 - w) * cms[1]) @ neutral)
        w = float(np.clip((1 / k - 1 / light[1]) / (1 / light[0] - 1 / light[1]), 0, 1))

    def mix(m):
        return None if m[0] is None or m[1] is None else w * m[0] + (1 - w) * m[1]
    return mix(fwds), mix(cms)


# Expert RAW against the phone's own JPEG, fitted on 8 frames and checked on 4 others (colour within 2 Oklab points)
PHONE = np.array([[0.9731, 0.0197, 0.0072], [-0.1047, 1.2234, -0.1187], [-0.1053, 0.1959, 0.9095]])
PHONE_EV = 0.95  # and the brightness it adds, the median of the 12


def linear_dng(path: Path) -> tuple[np.ndarray, float, int] | None:
    """A DNG that is already three full colour planes (Expert RAW): (linear Rec.2020, baseline exposure in stops, EXIF orientation).
    None for a normal mosaic DNG, which darktable handles."""
    import tifffile
    with tifffile.TiffFile(path) as t:
        pages = [p for top in t.pages for p in (top, *(top.pages or []))]
        page = next((p for p in pages if int(p.photometric) == 34892 and p.samplesperpixel == 3), None)
        if page is None:
            return None
        main = t.pages[0].tags
        tag = lambda c: (page.tags.get(c) or main.get(c))  # noqa: E731
        a = page.asarray().astype(np.float32)
        black = np.mean(tag(50714).value) if tag(50714) else 0.0
        white = float(np.max(tag(50717).value)) if tag(50717) else 65535.0
        neutral = _rat(tag(50728).value, 3)
        # each matrix pair is measured under one light (tags 50778, 50779)
        light = [_LIGHT_K.get(int(tag(c).value), 6504) if tag(c) else None for c in (50778, 50779)]
        fwds, cms = ([m and _rat(m.value, 9).reshape(3, 3) for m in (tag(a), tag(b))] for a, b in ((50964, 50965), (50721, 50722)))
        ev = float(_rat(tag(50730).value, 1)[0]) if tag(50730) else 0.0
        gain = _gain_map(tag(51009).value, *a.shape[:2]) if tag(51009) else None
        orient = int(main[274].value) if 274 in main else 1
    fwd, cm = _by_light(neutral, light, fwds, cms)
    a = (a - black) / (white - black)
    if gain is not None:
        a *= gain[..., None]
    a /= neutral.astype(np.float32)  # camera white becomes 1,1,1
    a = np.minimum(a, 1 / float(neutral.max()))  # past this one channel has clipped: hold white, no pink skies
    if fwd is not None:
        to_xyz = np.diag(D65 / D50) @ fwd
    else:
        inv = np.linalg.inv(cm)
        to_xyz = inv @ np.diag(neutral)
        to_xyz = np.diag(D65 / to_xyz.sum(1)) @ to_xyz
    m = PHONE @ np.linalg.inv(XYZ_FROM_2020) @ to_xyz
    return np.maximum(cv2.transform(a, m.astype(np.float32)), 0), ev + PHONE_EV, orient


def upright(a: np.ndarray, orient: int) -> np.ndarray:
    if orient in (2, 4, 5, 7):  # mirrored
        a = a[:, ::-1]
        orient = {2: 1, 4: 3, 5: 8, 7: 6}[orient]
    return np.ascontiguousarray(np.rot90(a, {1: 0, 3: 2, 6: 3, 8: 1}.get(orient, 0)))


# --- phone photos ---------------------------------------------------------------------------------------------------

def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((np.maximum(x, 0.04045) + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.maximum(x, 0.0031308) ** (1 / 2.4) - 0.055)


def _picture(path: Path) -> np.ndarray:
    import io

    from PIL import Image, ImageCms, ImageOps
    with Image.open(path) as raw_im:
        icc = raw_im.info.get("icc_profile")
        im = ImageOps.exif_transpose(raw_im).convert("RGB")
        if icc:  # Display P3 phone photos: into sRGB
            try:
                im = ImageCms.profileToProfile(im, ImageCms.ImageCmsProfile(io.BytesIO(icc)),
                                               ImageCms.createProfile("sRGB"))
            except ImageCms.PyCMSError:
                pass
        a = np.asarray(im)
    lut = srgb_to_linear(np.arange(256) / 255).astype(np.float32)
    return cv2.transform(lut[a], M_2020_FROM_SRGB.astype(np.float32))


def soft_clean(a: np.ndarray) -> np.ndarray:
    """Noise reduction without a camera noise profile: edge-keeping smoothing, strong on colour, light on brightness."""
    y = np.maximum(a, 1e-5) ** (1 / 2.2)
    ycc = cv2.transform(y, np.array([[0.25, 0.5, 0.25], [1, 0, -1], [-0.5, 1, -0.5]], np.float32))
    g = ycc[..., 0]

    def guided(p, r, eps):
        b = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1))  # noqa: E731
        mg, mp = b(g), b(p)
        k = (b(g * p) - mg * mp) / (b(g * g) - mg * mg + eps)
        return b(k) * g + b(mp - k * mg)
    out = np.stack([guided(g, 3, 4e-4), guided(ycc[..., 1], 8, 2e-3), guided(ycc[..., 2], 8, 2e-3)], -1)
    inv = np.linalg.inv(np.array([[0.25, 0.5, 0.25], [1, 0, -1], [-0.5, 1, -0.5]]))
    return np.maximum(cv2.transform(out, inv.astype(np.float32)), 0) ** 2.2


# --- open with cache ------------------------------------------------------------------------------------------------

def exif(path: Path) -> dict:
    """Camera, lens, ISO, shutter, aperture, focal length, time taken: whatever the file says."""
    import tifffile
    from PIL import ExifTags, Image, UnidentifiedImageError
    top: dict = {}
    sub: dict = {}
    if path.suffix.lower() in RAW_EXT:
        try:
            with tifffile.TiffFile(path) as t:
                tags = t.pages[0].tags
                top = {272: tags[272].value if 272 in tags else None}
                sub = tags[34665].value if 34665 in tags else {}
        except (tifffile.TiffFileError, OSError, ValueError):
            return {}
        names = {"iso": "ISOSpeedRatings", "lens": "LensModel", "shutter": "ExposureTime", "aperture": "FNumber",
                 "focal": "FocalLength", "taken": "DateTimeOriginal"}
        sub = {k: sub.get(n) for k, n in names.items()}
    else:
        try:
            with Image.open(path) as im:
                e = im.getexif()
                top, s = {272: e.get(272)}, e.get_ifd(ExifTags.IFD.Exif)
        except (UnidentifiedImageError, OSError, ValueError, SyntaxError):
            return {}
        sub = {"iso": s.get(34855), "lens": s.get(42036), "shutter": s.get(33434), "aperture": s.get(33437),
               "focal": s.get(37386), "taken": s.get(36867)}
    out = {}
    for k, v in {"camera": top.get(272), **sub}.items():
        if isinstance(v, tuple):  # a fraction, or one ISO per setting
            v = v[0] / v[1] if len(v) == 2 and v[1] and k != "iso" else v[0]
        if v not in (None, "", 0):
            out[k] = v.strip("\0 ") if isinstance(v, str) else round(float(v), 6)
    return out


def embedded(path: Path) -> np.ndarray | None:
    """The largest JPEG preview inside a raw file, upright. Quick: nothing is developed."""
    import io

    from PIL import Image, ImageOps
    b = path.read_bytes()
    best, i, tries = None, -1, 0
    while (i := b.find(b"\xff\xd8\xff", i + 1)) >= 0 and tries < 12:
        tries += 1
        try:
            im = Image.open(io.BytesIO(b[i:]))
            if best is None or im.size[0] > best.size[0]:
                im.draft("RGB", (1000, 1000))
                im.load()
                best = im
        except (OSError, ValueError, SyntaxError):
            continue
    if best is None:
        return None
    orient = best.getexif().get(274) or 1
    if orient == 1:  # some previews leave the turn to the main file
        import tifffile
        with tifffile.TiffFile(path) as t:
            tag = t.pages[0].tags.get(274)
            orient = int(tag.value) if tag else 1
        return upright(np.asarray(best.convert("RGB")), orient)
    return np.asarray(ImageOps.exif_transpose(best).convert("RGB"))


def as_shot(path: Path) -> tuple[float, float] | None:
    """The camera's own white balance as Lightroom would show it (kelvin, tint), for reading and writing its files.
    From the camera's gains: within 2% of Lightroom's number on nine of Muk's photos. The tint is a fixed typical value."""
    if path.suffix.lower() not in RAW_EXT:
        return None
    try:
        import rawpy
        with rawpy.imread(str(path)) as r:
            wb, cm = np.array(r.camera_whitebalance[:3], float), np.array(r.rgb_xyz_matrix[:3], float)
    except Exception:  # noqa: BLE001  rawpy missing, or a file LibRaw cannot read: the caller says what did not carry over
        return None
    if not wb.all() or not cm.any():
        return None
    return 0.9385 * kelvin(np.linalg.inv(cm) @ (1 / wb)), 10.0


def _key(path: Path, lens: bool) -> str:
    st = path.stat()
    return hashlib.sha256(f"{VERSION}|{path.resolve()}|{st.st_size}|{int(st.st_mtime)}|{lens}".encode()).hexdigest()[:20]


def _evict(root: Path, keep: Path) -> None:
    items = sorted((d for d in root.iterdir() if (d / "info.json").exists()), key=lambda d: (d / "info.json").stat().st_mtime)
    total = sum(f.stat().st_size for d in items for f in d.iterdir())
    for d in items:
        if total <= CACHE_GB * 1e9:
            break
        if d != keep:
            for f in list(d.iterdir()):
                total -= f.stat().st_size
                f.unlink()
            d.rmdir()


_lock = threading.Lock()


@contextlib.contextmanager
def _alone():
    """One raw developed at a time on this machine: darktable refuses a second copy, and each needs about 1 GB."""
    cache_dir().mkdir(parents=True, exist_ok=True)
    with _lock, (cache_dir() / "develop.lock").open("w") as f:
        fcntl.flock(f, fcntl.LOCK_EX)
        yield


def _develop_into(path: Path, ext: str, lens: bool, d: Path) -> None:
    """Develop `path` into folder `d`. info.json is written last, so a folder without it is not a cache entry."""
    d.mkdir(parents=True, exist_ok=True)
    scene, ev, look = True, 0.0, "adobe"
    lin = linear_dng(path) if ext == ".dng" else None
    if lin is not None:
        a, ev, orient = lin
        look = "phone"
        plain = upright(a, orient)
        clean = soft_clean(plain)
    elif ext in RAW_EXT:
        plain, clean = _develop(path, lens, d)
    else:
        plain, scene, look = _picture(path), False, ""
        clean = soft_clean(plain)
    np.save(d / "plain.npy", plain.astype(np.float16))
    np.save(d / "clean.npy", clean.astype(np.float16))
    (d / "info.json").write_text(json.dumps({"scene": scene, "ev": ev, "look": look, "meta": exif(path)}, default=str))


def open_photo(path: Path, lens: bool = True) -> Photo:
    path = Path(path).expanduser()
    ext = path.suffix.lower()
    if ext not in RAW_EXT | IMG_EXT:
        raise ValueError(f"{path.name}: not a photo this can open ({', '.join(sorted(RAW_EXT | IMG_EXT))})")
    if not path.is_file():
        raise FileNotFoundError(path)
    lens = lens and ext in RAW_EXT
    root = cache_dir()
    d = root / _key(path, lens)
    done = (d / "info.json").exists()
    with contextlib.nullcontext() if done else _alone():  # asked twice, developed once
        if not (d / "info.json").exists():
            try:
                _develop_into(path, ext, lens, d)
            except BaseException:
                shutil.rmtree(d, ignore_errors=True)  # a half-developed folder must not stay: it blocks nothing but wastes disk
                raise
            _evict(root, d)
        else:
            (d / "info.json").touch()
    info = json.loads((d / "info.json").read_text())
    return Photo(path, np.load(d / "plain.npy", mmap_mode="r"), np.load(d / "clean.npy", mmap_mode="r"), info["scene"],
                 info["ev"], float(info["meta"].get("iso", 0) or 0), info["look"], info["meta"])
