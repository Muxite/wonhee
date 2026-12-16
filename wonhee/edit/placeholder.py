"""Placeholder cards for shots not filmed yet, so a format renders a full storyboard before any footage exists."""
from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from wonhee.edit.igtext import FONTS, _weighted


def card(out: Path, size: tuple[int, int], lines: list[str], bg=(40, 52, 56)) -> Path:
    """A flat card with a bold first line and smaller notes, centred."""
    w, h = size
    im = Image.new("RGB", (w, h), bg)
    d = ImageDraw.Draw(im)
    big = _weighted(FONTS / "Inter-VF.ttf", max(18, w // 20), 800)
    small = _weighted(FONTS / "Inter-VF.ttf", max(14, w // 32), 500)
    y = h // 2 - 60
    for i, ln in enumerate(lines):
        f = big if i == 0 else small
        d.text((w // 2, y), ln, font=f, fill=(255, 255, 255) if i == 0 else (200, 210, 214), anchor="mm")
        y += 70 if i == 0 else 48
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    im.save(out)
    return Path(out)
