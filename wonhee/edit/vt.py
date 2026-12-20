"""A small terminal emulator: enough of VT100/xterm to rebuild what bash, readline, ls and git print.

Used to turn a cast into screen text at any time t (for leak checks and stills). Colours are tracked per cell
as a foreground index so the renderer can draw them; unknown sequences are ignored.
"""
from __future__ import annotations

import re

TOKEN_RE = re.compile(r"\x1b\[([0-?]*)([ -/]*)([@-~])|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)?|\x1b([ -/]*)([0-~])|([\x00-\x1f\x7f])|([^\x00-\x1f\x7f\x1b]+)")


class Screen:
    def __init__(self, cols: int = 80, rows: int = 24):
        self.cols, self.rows = cols, rows
        self.reset()

    def reset(self):
        self.grid = [[" "] * self.cols for _ in range(self.rows)]
        self.fg = [[7] * self.cols for _ in range(self.rows)]
        self.src = [[-1] * self.cols for _ in range(self.rows)]   # stream index of the char in each cell
        self.wrapped = [False] * self.rows   # row continues on the next row (soft wrap)
        self.x = self.y = 0
        self.pending_wrap = False
        self.cur_fg = 7
        self.saved = (0, 0)
        self.alt = None
        self.top, self.bottom = 0, self.rows - 1
        self._carry = ""
        self._cur_src = -1

    # ---------- primitives ----------
    def _del_row(self, y):
        del self.grid[y]; del self.fg[y]; del self.src[y]; del self.wrapped[y]

    def _ins_row(self, y):
        self.grid.insert(y, [" "] * self.cols); self.fg.insert(y, [7] * self.cols)
        self.src.insert(y, [-1] * self.cols); self.wrapped.insert(y, False)

    def _scroll_up(self):
        self._del_row(self.top)
        self._ins_row(self.bottom)

    def _lf(self):
        if self.y == self.bottom:
            self._scroll_up()
        elif self.y < self.rows - 1:
            self.y += 1

    def _put(self, ch: str):
        if self.pending_wrap:
            self.wrapped[self.y] = True
            self.x = 0
            self._lf()
            self.pending_wrap = False
        self.grid[self.y][self.x] = ch
        self.fg[self.y][self.x] = self.cur_fg
        self.src[self.y][self.x] = self._cur_src
        if self.x == self.cols - 1:
            self.pending_wrap = True
        else:
            self.x += 1

    def _clamp(self):
        self.x = max(0, min(self.cols - 1, self.x))
        self.y = max(0, min(self.rows - 1, self.y))
        self.pending_wrap = False

    def _erase(self, y, x0, x1):
        for x in range(max(0, x0), min(self.cols, x1)):
            self.grid[y][x] = " "
            self.fg[y][x] = 7
            self.src[y][x] = -1

    # ---------- input ----------
    def feed(self, data: str, base: int | None = None):
        """Feed output. `base` is the stream index of data[0]; cells then remember where each char came from."""
        if base is not None:
            base -= len(self._carry)
        data = self._carry + data
        self._carry = ""
        # keep an unterminated escape for the next chunk
        k = data.rfind("\x1b")
        if k >= 0 and len(data) - k < 64 and _incomplete(data[k:]):
            self._carry = data[k:]
            data = data[:k]
        for m in TOKEN_RE.finditer(data):
            if m.group(3) is not None:
                self._csi(m.group(1), m.group(3))
            elif m.group(5) is not None:
                self._esc(m.group(4), m.group(5))
            elif m.group(6) is not None:
                self._ctl(m.group(6))
            elif m.group(7) is not None:
                s0 = m.start(7)
                for j, ch in enumerate(m.group(7)):
                    self._cur_src = base + s0 + j if base is not None else -1
                    self._put(ch)

    def _ctl(self, c: str):
        if c == "\r":
            self.x = 0; self.pending_wrap = False
        elif c == "\n" or c == "\x0b" or c == "\x0c":
            self.pending_wrap = False
            self._lf()
        elif c == "\b":
            if self.pending_wrap:
                self.pending_wrap = False
            elif self.x > 0:
                self.x -= 1
        elif c == "\t":
            self.x = min(self.cols - 1, (self.x // 8 + 1) * 8)

    def _esc(self, inter: str, f: str):
        if inter:
            return
        if f == "7":
            self.saved = (self.x, self.y)
        elif f == "8":
            self.x, self.y = self.saved; self._clamp()
        elif f == "M":
            if self.y == self.top:
                self._del_row(self.bottom)
                self._ins_row(self.top)
            else:
                self.y = max(0, self.y - 1)
        elif f == "D":
            self._lf()
        elif f == "E":
            self.x = 0; self._lf()
        elif f == "c":
            self.reset()

    def _csi(self, params: str, f: str):
        priv = params.startswith("?")
        nums = [int(p) if p.isdigit() else 0 for p in params.lstrip("?>=<").split(";")] if params.lstrip("?>=<") else []
        n = nums[0] if nums and nums[0] > 0 else 1
        if priv:
            if f in "hl" and any(p in (47, 1047, 1049) for p in nums):
                if f == "h" and self.alt is None:
                    self.alt = (self.grid, self.fg, self.src, self.wrapped, self.x, self.y)
                    self.grid = [[" "] * self.cols for _ in range(self.rows)]
                    self.fg = [[7] * self.cols for _ in range(self.rows)]
                    self.src = [[-1] * self.cols for _ in range(self.rows)]
                    self.wrapped = [False] * self.rows
                elif f == "l" and self.alt is not None:
                    self.grid, self.fg, self.src, self.wrapped, self.x, self.y = self.alt
                    self.alt = None
            return
        if f == "A":
            self.y -= n; self._clamp()
        elif f == "B" or f == "e":
            self.y += n; self._clamp()
        elif f == "C" or f == "a":
            self.x += n; self._clamp()
        elif f == "D":
            self.x -= n; self._clamp()
        elif f == "E":
            self.y += n; self.x = 0; self._clamp()
        elif f == "F":
            self.y -= n; self.x = 0; self._clamp()
        elif f == "G" or f == "`":
            self.x = n - 1; self._clamp()
        elif f == "d":
            self.y = n - 1; self._clamp()
        elif f in "Hf":
            r = nums[0] if len(nums) > 0 and nums[0] else 1
            c = nums[1] if len(nums) > 1 and nums[1] else 1
            self.y, self.x = r - 1, c - 1; self._clamp()
        elif f == "J":
            mode = nums[0] if nums else 0
            if mode == 0:
                self._erase(self.y, self.x, self.cols)
                for y in range(self.y + 1, self.rows):
                    self._erase(y, 0, self.cols); self.wrapped[y] = False
            elif mode == 1:
                self._erase(self.y, 0, self.x + 1)
                for y in range(0, self.y):
                    self._erase(y, 0, self.cols); self.wrapped[y] = False
            else:
                for y in range(self.rows):
                    self._erase(y, 0, self.cols); self.wrapped[y] = False
        elif f == "K":
            mode = nums[0] if nums else 0
            if mode == 0:
                self._erase(self.y, self.x, self.cols); self.wrapped[self.y] = False
            elif mode == 1:
                self._erase(self.y, 0, self.x + 1)
            else:
                self._erase(self.y, 0, self.cols); self.wrapped[self.y] = False
        elif f == "X":
            self._erase(self.y, self.x, self.x + n)
        elif f == "P":
            for g, fill in ((self.grid[self.y], " "), (self.fg[self.y], 7), (self.src[self.y], -1)):
                del g[self.x:self.x + n]
                g += [fill] * (self.cols - len(g))
        elif f == "@":
            for g, fill in ((self.grid[self.y], " "), (self.fg[self.y], 7), (self.src[self.y], -1)):
                g[self.x:self.x] = [fill] * n
                del g[self.cols:]
        elif f == "L":
            for _ in range(n):
                self._del_row(self.bottom)
                self._ins_row(self.y)
        elif f == "M":
            for _ in range(n):
                self._del_row(self.y)
                self._ins_row(self.bottom)
        elif f == "r":
            t = (nums[0] if nums and nums[0] else 1) - 1
            b = (nums[1] if len(nums) > 1 and nums[1] else self.rows) - 1
            if 0 <= t < b < self.rows:
                self.top, self.bottom = t, b
            self.x = self.y = 0
        elif f == "m":
            ps = nums or [0]
            i = 0
            while i < len(ps):
                p = ps[i]
                if p == 0 or p == 39:
                    self.cur_fg = 7
                elif 30 <= p <= 37:
                    self.cur_fg = p - 30
                elif 90 <= p <= 97:
                    self.cur_fg = p - 90 + 8
                elif p in (38, 48):
                    if i + 1 < len(ps) and ps[i + 1] == 5 and i + 2 < len(ps):
                        if p == 38:
                            self.cur_fg = ps[i + 2] if ps[i + 2] < 16 else 7
                        i += 2
                    elif i + 1 < len(ps) and ps[i + 1] == 2:
                        i += 4
                i += 1

    # ---------- output ----------
    def lines(self) -> list[str]:
        return ["".join(r).rstrip() for r in self.grid]

    def text_map(self) -> tuple[str, list]:
        """text() plus, for each char of it, its (row, col) cell (None for the joining newlines)."""
        out, cells = [], []
        cur, cur_cells = "", []
        for y, (row, w) in enumerate(zip(self.grid, self.wrapped)):
            cur += "".join(row)
            cur_cells += [(y, x) for x in range(self.cols)]
            if not w:
                t = cur.rstrip()
                out.append(t)
                cells += cur_cells[:len(t)] + [None]
                cur, cur_cells = "", []
        if cur:
            t = cur.rstrip()
            out.append(t)
            cells += cur_cells[:len(t)] + [None]
        return "\n".join(out), cells

    def text(self) -> str:
        """Screen text with soft-wrapped rows joined, so a wrapped secret reads as one string."""
        out, cur = [], ""
        for row, w in zip(self.grid, self.wrapped):
            s = "".join(row)
            if w:
                cur += s
            else:
                out.append((cur + s).rstrip())
                cur = ""
        if cur:
            out.append(cur.rstrip())
        return "\n".join(out)


def _incomplete(s: str) -> bool:
    if s == "\x1b":
        return True
    if s.startswith("\x1b["):
        return not re.match(r"\x1b\[[0-?]*[ -/]*[@-~]", s)
    if s.startswith("\x1b]"):
        return not ("\x07" in s or "\x1b\\" in s)
    return len(s) < 2


def replay(header: dict, events: list, times: list[float] | None = None):
    """Feed a cast's output events; yield (t, Screen) at each requested time (seconds from cast start)
    and after every event if times is None."""
    scr = Screen(int(header.get("width", 80)), int(header.get("height", 24)))
    want = sorted(times) if times is not None else None
    wi = 0
    for ev in events:
        if len(ev) < 3 or ev[1] != "o":
            continue
        t = float(ev[0])
        if want is not None:
            while wi < len(want) and want[wi] < t:
                yield want[wi], scr
                wi += 1
        scr.feed(ev[2])
        if want is None:
            yield t, scr
    if want is not None:
        while wi < len(want):
            yield want[wi], scr
            wi += 1
