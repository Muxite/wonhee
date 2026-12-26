"""Open a photo as linear light: float RGB in Rec.2020 primaries, 1.0 = the brightest the file can hold.

- Camera raws (ARW, DNG, ...): darktable as a separate program, twice: plain, and with its measured noise profile for
  that camera and ISO. The noise sliders mix the two, so they move live instead of redeveloping.
- Expert RAW (Samsung): JPEG XL inside a DNG, which no raw tool we tried opens. Decoded here.
- Phone photos (JPEG, PNG, HEIC if Pillow can): already developed, so only undone back to linear light.

Developed photos are cached as half-float arrays (about 290 MB a photo) under ~/.cache/wonhee/darkroom, oldest out first.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
import subprocess
import threading
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

VERSION = 1  # bump when the developed pixels change: it is part of the cache key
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
        fwd = tag(50965) or tag(50964)
        ev = float(_rat(tag(50730).value, 1)[0]) if tag(50730) else 0.0
        gain = _gain_map(tag(51009).value, *a.shape[:2]) if tag(51009) else None
        cm = tag(50722) or tag(50721)
        orient = int(main[274].value) if 274 in main else 1
        fwd, cm = (x and _rat(x.value, 9).reshape(3, 3) for x in (fwd, cm))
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
    m = np.linalg.inv(XYZ_FROM_2020) @ to_xyz
    return np.maximum(cv2.transform(a, m.astype(np.float32)), 0), ev, orient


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
    with _lock:  # two pages asking for one photo develop it once
        if not (d / "info.json").exists():
            d.mkdir(parents=True, exist_ok=True)
            scene, ev = True, 0.0
            lin = linear_dng(path) if ext == ".dng" else None
            if lin is not None:
                a, ev, orient = lin
                plain = upright(a, orient)
                clean = soft_clean(plain)
            elif ext in RAW_EXT:
                plain, clean = _develop(path, lens, d)
            else:
                plain, scene = _picture(path), False
                clean = soft_clean(plain)
            np.save(d / "plain.npy", plain.astype(np.float16))
            np.save(d / "clean.npy", clean.astype(np.float16))
            meta = exif(path)
            (d / "info.json").write_text(json.dumps({"scene": scene, "ev": ev, "meta": meta}, default=str))
            _evict(root, d)
        else:
            (d / "info.json").touch()
    info = json.loads((d / "info.json").read_text())
    return Photo(path, np.load(d / "plain.npy", mmap_mode="r"), np.load(d / "clean.npy", mmap_mode="r"), info["scene"],
                 info["ev"], float(info["meta"].get("iso", 0) or 0), info["meta"])
