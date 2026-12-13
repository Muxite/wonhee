"""xfade transition pools per style: ffmpeg's built-in names plus the expression-based customs.

A style ("calm", "hype", "glitch", "slop") is a pool a seeded plan draws from, so one `--style` word picks a mood
without the caller naming every transition. `ALL` is the validation set for hand-edited plans.
"""
from .transitions_custom import CUSTOM

BUILTIN = [
    "fade", "wipeleft", "wiperight", "wipeup", "wipedown", "slideleft", "slideright",
    "slideup", "slidedown", "circlecrop", "rectcrop", "distance", "fadeblack",
    "fadewhite", "radial", "smoothleft", "smoothright", "smoothup", "smoothdown",
    "circleopen", "circleclose", "vertopen", "vertclose", "horzopen", "horzclose",
    "dissolve", "pixelize", "diagtl", "diagtr", "diagbl", "diagbr", "hlslice",
    "hrslice", "vuslice", "vdslice", "hblur", "fadegrays", "wipetl", "wipetr", "wipebl",
    "wipebr", "squeezeh", "squeezev", "zoomin", "fadefast", "fadeslow", "hlwind",
    "hrwind", "vuwind", "vdwind", "coverleft", "coverright", "coverup", "coverdown",
    "revealleft", "revealright", "revealup", "revealdown",
]
ALL = sorted(BUILTIN + list(CUSTOM))

HYPE_CUSTOM = ["cube_left", "spin", "card_flip", "circle_out_in"]
GLITCH_CUSTOM = ["block_dissolve", "glitch_slice"]


def _have(names: list[str]) -> list[str]:
    """Only customs that exist, so a pool never names a transition the renderer cannot build."""
    return [n for n in names if n in CUSTOM]


POOLS: dict[str, list[str]] = {
    "calm": ["fade", "dissolve", "smoothleft", "smoothright", "fadegrays"],
    "hype": ["wipeleft", "slideup", "circleopen", "pixelize", "radial", "zoomin",
             "fadeblack", "squeezeh", "slideleft"] + _have(HYPE_CUSTOM),
    "glitch": ["pixelize", "hblur", "distance", "squeezeh", "radial", "wiperight"] + _have(GLITCH_CUSTOM),
    "slop": ALL,
}


# ---- dips: fade to a colour, hold, fade back (not an xfade: the hold inserts frames) ---------------------------

from dataclasses import dataclass  # noqa: E402  (kept beside the dip code it serves)


@dataclass(frozen=True)
class Dip:
    """A dip to a colour between two clips, frame-exact (reference study 2026-12-13: DeZOeh / DgsF31 / Df2E).

    The last `up` frames of the outgoing clip fade linearly towards `color`, `hold` frames of pure colour follow, and
    the first `down` frames of the incoming clip fade back. Opacity is linear: up frame k (1-based) is k/(up+1),
    down frame k is 1 - k/(down+1), so the ramps never repeat a level. Measured: DeZOeh white 11-12 / 6 / 11-12 at
    60 fps with the vignette over the white (corners 0.615 of the centre); DgsF31 white 7-8 / 1 / 6-7 at 30 fps;
    Df2E black 13-15 / 2 / 13-14 at 60 fps (30 fps content)."""
    color: str = "white"
    up: int = 6
    hold: int = 6
    down: int = 6

    def __post_init__(self):
        if min(self.up, self.hold, self.down) < 0 or self.up + self.hold + self.down == 0:
            raise ValueError(f"dip needs non-negative frame counts and at least one frame: {self}")

    def up_opacity(self) -> list[float]:
        return [k / (self.up + 1) for k in range(1, self.up + 1)]

    def down_opacity(self) -> list[float]:
        return [1 - k / (self.down + 1) for k in range(1, self.down + 1)]

    def opacity(self) -> list[float]:
        """Colour opacity for every frame the dip touches: up ramp, hold, down ramp."""
        return self.up_opacity() + [1.0] * self.hold + self.down_opacity()

    def covered(self, threshold: float = 0.5) -> list[int]:
        """Indices into opacity() where the colour covers at least `threshold` of the picture: the frames where a
        caption may swap unseen."""
        return [i for i, o in enumerate(self.opacity()) if o >= threshold]


DIP_PRESETS: dict[str, Dip] = {
    "flash_white": Dip("white", 6, 6, 6),     # DeZOeh-style at 30 fps (half its 60 fps counts)
    "dip_white": Dip("white", 7, 1, 6),       # DgsF31: quick wash, swap at the peak
    "slow_white": Dip("white", 11, 1, 11),    # DgsF31's last, into the payoff
    "dip_black": Dip("black", 7, 1, 7),       # Df2E at 30 fps content
}
