"""picmerge video: replays a recorded game (move log + spawns) as frames piped to ffmpeg.

Why a replay: the bot plays offline in milliseconds; the video only draws what was logged, so a render is repeatable and
the frame count is decided by the length target, not by game speed. An 11-level game is about 1000 moves and cannot show
every swipe in 7 s, so frames-per-move clamps to 1 and, when even that is too long, one frame shows several moves. `ramp=True` is the opt-in speed
ramp: the first moves are animated (3 frames each) and the rest are skipped through, one frame per few moves, so the
video still lands near the target length. Without the ramp a long game is only skipped through."""
from __future__ import annotations

import math
import subprocess

import cv2
import numpy as np

from .engine import move
from .policy import Game
from .series import Series

_BG = (18, 18, 24)
_CELL_BG = (38, 38, 50)
_HI = (255, 214, 64)


def frame_plan(steps: int, fps: int, seconds: float, tail: float = 1.2) -> tuple[int, int]:
    """(frames_per_move, tail_frames). frames_per_move is at least 1 so long games still play."""
    fpm = max(1, math.floor(fps * max(seconds - tail, 0.0) / max(steps, 1)))
    return fpm, int(round(tail * fps))


def _ease(t: float) -> float:
    return t * t * (3 - 2 * t)


def _rounded(img: np.ndarray, radius: int) -> tuple[np.ndarray, np.ndarray]:
    """The picture and a 0..1 rounded-corner alpha mask of the same size."""
    h, w = img.shape[:2]
    m = np.zeros((h, w), np.uint8)
    r = max(1, min(radius, h // 2))
    cv2.rectangle(m, (r, 0), (w - r, h), 255, -1)
    cv2.rectangle(m, (0, r), (w, h - r), 255, -1)
    for cx, cy in ((r, r), (w - r - 1, r), (r, h - r - 1), (w - r - 1, h - r - 1)):
        cv2.circle(m, (cx, cy), r, 255, -1)
    return img, m.astype(np.float32)[..., None] / 255.0


class _Painter:
    def __init__(self, series: Series, n: int, size: tuple[int, int]):
        self.W, self.H = size
        self.n = n
        side = min(self.W * 0.94, self.H * 0.6)
        self.gap = max(4, int(side * 0.025))
        self.cell = int((side - self.gap * (n + 1)) / n)
        self.side = self.cell * n + self.gap * (n + 1)
        self.x0, self.y0 = (self.W - self.side) // 2, (self.H - self.side) // 2
        self.radius = max(3, self.cell // 9)
        self.series = series
        self._cache: dict[tuple[int, int], tuple[np.ndarray, np.ndarray]] = {}

    def pos(self, r: float, c: float) -> tuple[float, float]:
        return (self.x0 + self.gap + c * (self.cell + self.gap), self.y0 + self.gap + r * (self.cell + self.gap))

    def base(self) -> np.ndarray:
        f = np.empty((self.H, self.W, 3), np.uint8)
        f[:] = _BG
        cv2.rectangle(f, (self.x0, self.y0), (self.x0 + self.side, self.y0 + self.side), _CELL_BG, -1)
        for r in range(self.n):
            for c in range(self.n):
                x, y = self.pos(r, c)
                cv2.rectangle(f, (int(x), int(y)), (int(x) + self.cell, int(y) + self.cell), (28, 28, 38), -1)
        return f

    def _tile(self, level: int, px: int) -> tuple[np.ndarray, np.ndarray]:
        key = (level, px)
        if key not in self._cache:
            img = cv2.resize(self.series[level], (px, px), interpolation=cv2.INTER_AREA)
            self._cache[key] = _rounded(img, max(2, self.radius * px // max(self.cell, 1)))
        return self._cache[key]

    def draw(self, f: np.ndarray, level: int, r: float, c: float, scale: float = 1.0, alpha: float = 1.0) -> None:
        px = max(2, int(self.cell * scale))
        img, m = self._tile(level, px)
        x, y = self.pos(r, c)
        x = int(round(x + (self.cell - px) / 2))
        y = int(round(y + (self.cell - px) / 2))
        x1, y1 = min(x + px, self.W), min(y + px, self.H)
        if x1 <= max(x, 0) or y1 <= max(y, 0):
            return
        xs, ys = max(x, 0), max(y, 0)
        sub = f[ys:y1, xs:x1].astype(np.float32)
        a = m[ys - y:y1 - y, xs - x:x1 - x] * alpha
        f[ys:y1, xs:x1] = (sub * (1 - a) + img[ys - y:y1 - y, xs - x:x1 - x] * a).astype(np.uint8)

    def highlight(self, f: np.ndarray, r: int, c: int, t: float) -> None:
        x, y = self.pos(r, c)
        pad = int(2 + 4 * (0.5 + 0.5 * math.sin(t * 6)))
        cv2.rectangle(f, (int(x) - pad, int(y) - pad), (int(x) + self.cell + pad, int(y) + self.cell + pad), _HI,
                      max(2, self.gap // 2), cv2.LINE_AA)


def _moves_frames(p: _Painter, board: np.ndarray, d: int, spawn_cell: tuple, nframes: int):
    """Frames of one move: slide (eased), merge pop, spawn fade. Yields the post-move frame last."""
    nb, slides, _m = move(board, d)
    after = nb.copy()
    after[spawn_cell[0], spawn_cell[1]] = spawn_cell[2]
    merged_cells = {(s[2], s[3]) for s in slides if s[5]}
    base = p.base()
    for i in range(1, nframes + 1):
        t = i / nframes
        f = base.copy()
        if nframes == 1:                          # clamp case: just the end state
            for r in range(p.n):
                for c in range(p.n):
                    if after[r, c] >= 0 and (r, c) != spawn_cell[:2]:
                        p.draw(f, int(after[r, c]), r, c)
            p.draw(f, spawn_cell[2], spawn_cell[0], spawn_cell[1])
            yield f
            continue
        slide_t = _ease(min(1.0, t / 0.6))
        for r0, c0, r1, c1, lv, mg in slides:
            if mg and t >= 0.6:
                continue                          # the pair has arrived and is replaced by the merged tile
            p.draw(f, lv, r0 + (r1 - r0) * slide_t, c0 + (c1 - c0) * slide_t)
        if t >= 0.6:
            pop = 1.0 + 0.18 * math.sin(math.pi * (t - 0.6) / 0.4)
            for r, c in merged_cells:
                p.draw(f, int(nb[r, c]), r, c, scale=pop)
            a = (t - 0.6) / 0.4
            p.draw(f, spawn_cell[2], spawn_cell[0], spawn_cell[1], scale=0.6 + 0.4 * a, alpha=a)
        yield f


def render(game: Game, series: Series, dst: str, *, seconds: float = 7.0, fps: int = 30,
           size: tuple[int, int] = (1080, 1920), ramp: bool = False) -> dict:
    """Replay the game into an h264 mp4 of about `seconds`. Returns {"frames", "seconds", "path"}."""
    if len(series) < game.levels:
        raise ValueError(f"series has {len(series)} pictures but the game has {game.levels} levels")
    W, H = size[0] - size[0] % 2, size[1] - size[1] % 2
    steps = len(game.moves)
    fpm, tail = frame_plan(steps, fps, seconds)
    p = _Painter(series, game.n, (W, H))
    enc = subprocess.Popen(
        ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}", "-r", f"{fps}",
         "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart", dst],
        stdin=subprocess.PIPE)
    frames = 0

    def put(f: np.ndarray) -> None:
        nonlocal frames
        enc.stdin.write(f.tobytes())
        frames += 1

    try:
        board = game.start.copy()
        f = p.base()
        for r in range(p.n):
            for c in range(p.n):
                if board[r, c] >= 0:
                    p.draw(f, int(board[r, c]), r, c)
        for _ in range(max(1, fps // 6)):         # a short hold on the opening board
            put(f)
        budget = max(1, int(fps * max(seconds - 1.2, 0.0)))
        lead = 0                                   # moves animated in full before the game is skipped through
        if fpm > 1:
            lead = steps
        elif ramp:
            lead = min(steps, max(1, budget // 12))
        anim = fpm if fpm > 1 else 3
        rest = steps - lead
        stride = max(1, math.ceil(rest / max(1, budget - lead * anim))) if rest else 1
        last = f
        for k, (d, sp) in enumerate(zip(game.moves, game.spawns)):
            nb, _s, _m = move(board, d)
            if k < lead:
                for last in _moves_frames(p, board, d, sp, anim):
                    put(last)
            elif (k - lead + 1) % stride == 0 or k == steps - 1:
                # skipping: one frame per `stride` moves (a 1000-move game cannot be animated in 7 s)
                after = nb.copy()
                after[sp[0], sp[1]] = sp[2]
                last = p.base()
                for r in range(p.n):
                    for c in range(p.n):
                        if after[r, c] >= 0:
                            p.draw(last, int(after[r, c]), r, c)
                put(last)
            board = nb.copy()
            board[sp[0], sp[1]] = sp[2]
        final = last
        tr, tc = (int(v) for v in np.unravel_index(int(np.argmax(board)), board.shape))
        for i in range(tail):
            g = final.copy()
            p.highlight(g, tr, tc, i / fps)
            p.draw(g, int(board[tr, tc]), tr, tc, scale=1.0 + 0.06 * math.sin(i / fps * 6))
            p.highlight(g, tr, tc, i / fps)
            put(g)
    finally:
        enc.stdin.close()
        enc.wait()
    return {"frames": frames, "seconds": round(frames / fps, 2) if frames else None, "path": dst}
