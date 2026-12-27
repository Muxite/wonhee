"""Carousel layout: fit photos to a slide size; wide images span several slides, cut on exact pixel seams.

Adapted from slopcut/carousel.py.
"""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageFilter, ImageOps

SIZES = {"1:1": (1080, 1080), "4:5": (1080, 1350), "9:16": (1080, 1920)}
INSTAGRAM_MAX_SLIDES = 20


def parse_size(text: str) -> tuple[int, int]:
    if text in SIZES:
        return SIZES[text]
    try:
        w, h = text.lower().split("x")
        size = (int(w), int(h))
    except ValueError:
        raise ValueError(f"bad size {text!r}: use WxH (1080x1350) or one of {sorted(SIZES)}") from None
    if min(size) < 64 or max(size) > 4096:
        raise ValueError(f"bad size {text!r}")
    return size


def load(path: Path) -> Image.Image:
    with Image.open(path) as im:
        return ImageOps.exif_transpose(im).convert("RGB")


def span_for(width: int, height: int, slide: tuple[int, int]) -> int:
    """How many slides wide an image should be: its aspect ratio over the slide's, rounded."""
    return max(1, round((width / height) / (slide[0] / slide[1])))


def fit_to_canvas(img: Image.Image, size: tuple[int, int], fit: str) -> Image.Image:
    """'cover' centre-crops to fill; 'contain' letterboxes over a blurred copy of itself."""
    if fit == "cover":
        return ImageOps.fit(img, size, Image.LANCZOS, centering=(0.5, 0.5))
    canvas = ImageOps.fit(img, size, Image.LANCZOS).filter(ImageFilter.GaussianBlur(40))
    inner = ImageOps.contain(img, size, Image.LANCZOS)
    canvas.paste(inner, ((size[0] - inner.width) // 2, (size[1] - inner.height) // 2))
    return canvas


def slice_columns(big: Image.Image, slide_w: int, n: int) -> list[Image.Image]:
    return [big.crop((i * slide_w, 0, (i + 1) * slide_w, big.height)) for i in range(n)]


def layout(img: Image.Image, slide: tuple[int, int], fit: str, span: bool) -> list[Image.Image]:
    """One photo -> its slides (several if it is wide and spanning is on)."""
    n = span_for(img.width, img.height, slide) if span else 1
    return slice_columns(fit_to_canvas(img, (slide[0] * n, slide[1]), fit), slide[0], n)


# ---- finished-carousel checks (AUT-675) ---------------------------------------------------------------------
#
# A fault that got past review on both Toronto posts: `darkroom crop --long 1080` on a 4:5 portrait gave a slide
# 864 px wide (`long` caps the LONG side, so a portrait crop comes out narrower than 1080). `check_sizes` catches
# any tool giving an inconsistent or too-narrow finished set; `edge_sheet` is for the other row that stayed
# manual (cut subjects at the frame edge, AUT-622 slide 10): an automatic "text touching the exact border pixel"
# detector (MSER blobs) was tried on that real case and does not work -- it missed the cut letter (dark photo, no
# MSER region there) and fired constantly on ordinary scenery edges, so this writes the enlarged borders for a
# person to look at instead of claiming to catch it.

MIN_WIDTH = 1080
IMAGE_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def slide_paths(folder: Path) -> list[Path]:
    """Images in a folder, natural order (slide_2 before slide_10); sheets and previews are skipped."""
    import re
    skip = ("sheet", "edges", "contact", "preview")
    fs = [p for p in folder.iterdir() if p.suffix.lower() in IMAGE_EXT and not p.stem.lower().startswith(skip)]
    return sorted(fs, key=lambda p: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", p.name.lower())])


def check_sizes(paths: list[Path], min_width: int = MIN_WIDTH) -> list[tuple[str, str, str]]:
    """Every slide the same size, and at least `min_width` px wide (row 4, AUT-675)."""
    issues = []
    sizes = {p: load(p).size for p in paths}
    if not sizes:
        return [("fail", "no_slides", "no images to check")]
    first = next(iter(sizes.values()))
    for p, (w, h) in sizes.items():
        if (w, h) != first:
            issues.append(("fail", "slide_size_differs", f"{p.name} is {w}x{h}, slide 1 is {first[0]}x{first[1]}"))
        if w < min_width:
            issues.append(("fail", "slide_too_narrow", f"{p.name} is {w} px wide, minimum {min_width}"))
    return issues


def edge_sheet(paths: list[Path], out: Path, band: float = 0.12, scale_to: int = 520) -> Path:
    """One row per slide: its top, bottom, left and right bands (12% deep), each enlarged to the same width, for
    the reviewer to write one line per slide on what each edge cuts (row 3, AUT-675)."""
    from PIL import ImageDraw
    rows = []
    for i, p in enumerate(paths, 1):
        im = load(p)
        w, h = im.size
        bw, bh = max(1, round(w * band)), max(1, round(h * band))
        bands = [im.crop((0, 0, w, bh)), im.crop((0, h - bh, w, h)),
                 im.crop((0, 0, bw, h)).rotate(90, expand=True), im.crop((w - bw, 0, w, h)).rotate(90, expand=True)]
        tiles = []
        for b in bands:
            k = scale_to / b.width
            tiles.append(b.resize((scale_to, max(1, round(b.height * k)))))
        rows.append((i, tiles))
    gap, label, cols = 6, 22, 4
    heights = [max(t.height for t in tiles) for _, tiles in rows]
    sheet = Image.new("RGB", (cols * scale_to + (cols + 1) * gap, sum(h + label + gap for h in heights) + gap), "#202020")
    d = ImageDraw.Draw(sheet)
    y = gap
    for (i, tiles), h in zip(rows, heights):
        d.text((gap, y + 4), f"slide {i}: top | bottom | left | right (left/right turned 90 degrees)", fill="white")
        y += label
        for c, t in enumerate(tiles):
            sheet.paste(t, (gap + c * (scale_to + gap), y))
        y += h + gap
    sheet.save(out, quality=88)
    return out


def check_folder(folder: Path, out: Path | None = None) -> dict:
    """The one check for a finished photo carousel, whatever tool made it: slide_size_differs / slide_too_narrow
    (automatic), plus edges.jpg for the reviewer's cut-subject line (manual, by design -- see module docstring)."""
    paths = slide_paths(folder)
    issues = check_sizes(paths)
    edges = str(edge_sheet(paths, out or folder / "edges.jpg")) if paths else None
    return {"slides": [p.name for p in paths], "issues": [list(x) for x in issues], "fails": len(issues), "edges": edges}
