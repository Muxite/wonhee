"""keystrokes.py -- plan believable human typing for a demo-video recorder.

Given a block of text, ``plan_typing`` returns every keypress together with the
moment it should be pressed, so a browser automation tool can replay the text
the way a fluent person would type it: an uneven but natural rhythm, longer
pauses at word and sentence boundaries, and occasional typos that the typist
notices, pauses on, and repairs with Backspace.

Standard library only. Python 3.12.

Public API
----------
Key                frozen dataclass (t: float, key: str)
NEIGHBORS          dict mapping each lowercase letter to its QWERTY neighbours
plan_typing(...)   -> list[Key]
replay(keys)       -> str            the text produced by pressing those keys
typing_duration(keys) -> float       last t - first t (0.0 for 0 or 1 keys)

Written by the local intern (Qwen3.8-Flash-Next via Hermes) as work package `keystrokes`, 2026-12-15: passed the
held-out suite (now tests/demo_reqs/test_keystrokes_reqs.py) in round 1; spec in automax
services/intern/packages/keystrokes/SPEC.md. Integrated unchanged apart from this paragraph.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

# ---------------------------------------------------------------------------
# API surface
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Key:
    t: float
    key: str


# Smallest gap the plan is ever allowed to produce (spec: >= 0.03 s).
# The extra margin keeps floating point differences safely above the limits.
MIN_GAP = 0.03
_MIN_USABLE = 0.032

# One "word" in the words-per-minute convention is 5 characters.
CHARS_PER_WORD = 5

# ---------------------------------------------------------------------------
# QWERTY adjacency
# ---------------------------------------------------------------------------

# Rows of a standard US QWERTY keyboard, each lower row shifted right by
# roughly a third/half of a key.  x is measured in key-widths.
_ROWS = ("qwertyuiop", "asdfghjkl", "zxcvbnm")
_ROW_SHIFT = (0.0, 0.5, 1.0)


def _build_neighbors() -> dict[str, str]:
    """Neighbours = immediate left/right in the same row, or a key in the
    adjacent row whose column overlaps the letter's own column."""
    pos = {}
    for row_index, row in enumerate(_ROWS):
        for col, ch in enumerate(row):
            pos[ch] = (row_index, col + _ROW_SHIFT[row_index])

    table: dict[str, set[str]] = {ch: set() for ch in pos}
    for a, (ra, xa) in pos.items():
        for b, (rb, xb) in pos.items():
            if a == b:
                continue
            dx = abs(xa - xb)
            dy = abs(ra - rb)
            if dy == 0:
                adjacent = dx == 1
            elif dy == 1:
                adjacent = dx <= 0.5
            else:
                adjacent = False
            if adjacent:
                table[a].add(b)
    return {ch: "".join(sorted(nbrs)) for ch, nbrs in table.items()}


NEIGHBORS: dict[str, str] = _build_neighbors()


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------

_PUNCT_END = ".!?"
_WORD_START_MULT = 1.30     # gap after a space, before the first letter of a word
_SPACE_MULT = 0.85          # reaching the space bar that ends a word
_SENTENCE_FLOOR = 0.305     # a sentence break is never shorter than this
_SENTENCE_MULT = (1.7, 2.2) # always >= 1.7x the nominal gap, so the pause reads
_LETTER_JITTER = (0.62, 1.38)  # per-key wobble around the nominal rhythm
_EXTRAS = 3                 # max extra correct characters typed after a typo
_NOTICE_PAUSE = (0.26, 0.60)  # the "oops" pause before the first Backspace
_BACKSPACE_GAP = (0.055, 0.195)


def _key_name(ch: str) -> str:
    return "Enter" if ch == "\n" else ch


def _is_letter(ch: str) -> bool:
    """Only ASCII a-z / A-Z can produce a QWERTY typo episode."""
    return ch.isascii() and ch.isalpha()


def plan_typing(
    text: str,
    *,
    wpm: float = 70.0,
    seed: int = 0,
    typo_rate: float = 0.03,
    start: float = 0.0,
) -> list[Key]:
    """Return the ordered list of keypresses (with timestamps) for ``text``.

    ``wpm`` sets the overall speed (1 word = 5 characters), ``seed`` makes the
    plan reproducible, ``typo_rate`` is the probability per letter of a typo
    episode and ``start`` is the time of the first keystroke.
    """
    if not text:
        return []

    rng = random.Random(seed)
    rate = float(wpm)
    if rate <= 0.0:
        rate = 1.0
    target = 12.0 / rate  # 60 / (wpm * 5 chars per word): seconds per keystroke

    n = len(text)
    # entries: [key_name, gap_from_previous_key, scalable]
    entries: list[list] = [[_key_name(text[0]), 0.0, False]]

    def natural_gap(i: int) -> tuple[float, bool]:
        """Gap that ends at text index ``i`` (i > 0)."""
        cur = text[i]
        prev = text[i - 1]
        if cur == " " or cur == "\n":
            mult = _SPACE_MULT
        elif prev == " " or prev == "\n":
            if i >= 2 and text[i - 2] in _PUNCT_END:
                # First letter of a new sentence: a deliberate pause.
                return max(_SENTENCE_FLOOR, target * rng.uniform(*_SENTENCE_MULT)), False
            mult = _WORD_START_MULT
        else:
            mult = 1.0
        return max(_MIN_USABLE, target * mult * rng.uniform(*_LETTER_JITTER)), True

    def record(i: int) -> None:
        gap, scalable = natural_gap(i)
        entries.append([_key_name(text[i]), gap, scalable])

    i = 1
    while i < n:
        ch = text[i]
        if typo_rate > 0.0 and _is_letter(ch) and rng.random() < typo_rate:
            # A neighbour of the intended letter, in the intended case.
            options = NEIGHBORS[ch.lower()]
            wrong = options[rng.randrange(len(options))]
            if ch.isupper():
                wrong = wrong.upper()
            gap, scalable = natural_gap(i)
            entries.append([wrong, gap, scalable])

            # The typist keeps typing: 0..3 further characters of the text,
            # stopping before the end of the text or before an Enter.
            room = 0
            while room < _EXTRAS and i + 1 + room < n and text[i + 1 + room] != "\n":
                room += 1
            # Typists usually notice almost at once, so most episodes have no
            # extra characters; up to three are allowed.
            roll = rng.random()
            want = 0 if roll < 0.55 else 1 if roll < 0.80 else 2 if roll < 0.95 else 3
            extras = min(want, room)
            for j in range(1, extras + 1):
                gap, scalable = natural_gap(i + j)
                entries.append([_key_name(text[i + j]), gap, scalable])

            # ... notices the mistake, then removes exactly the wrong keys.
            entries.append(["Backspace", rng.uniform(*_NOTICE_PAUSE), False])
            for _ in range(extras):
                entries.append(["Backspace", rng.uniform(*_BACKSPACE_GAP), False])

            # ... and resumes at the intended letter. The extras were typed
            # ahead and erased, so the loop re-types them in order afterwards.
            gap, scalable = natural_gap(i)
            entries.append([ch, gap, scalable])
            i += 1
        else:
            record(i)
            i += 1

    # Calibrate so the whole plan takes about the time the text would take at
    # ``wpm`` even though word/sentence pauses and typo repairs add some time.
    ideal = (n - 1) * target
    scalable = sum(e[1] for e in entries if e[2])
    fixed = sum(e[1] for e in entries if not e[2])
    if scalable > 0.0 and n >= 2:
        scale = (ideal - fixed) / scalable
        if 0.4 <= scale <= 1.6:
            for e in entries:
                if e[2]:
                    e[1] = max(_MIN_USABLE, e[1] * scale)

    keys: list[Key] = []
    t = float(start)
    for name, gap, _ in entries:
        if gap:
            t += gap
        keys.append(Key(t, name))
    return keys


# ---------------------------------------------------------------------------
# Replay / measurement
# ---------------------------------------------------------------------------


def _key_of(item) -> str:
    if isinstance(item, Key):
        return item.key
    if isinstance(item, (tuple, list)):
        return item[1]
    return str(item)


def replay(keys) -> str:
    """Apply the keypresses to an empty buffer and return the resulting text."""
    out: list[str] = []
    for item in keys:
        name = _key_of(item)
        if name == "Backspace":
            if out:
                out.pop()
        elif name == "Enter":
            out.append("\n")
        else:
            out.append(name)
    return "".join(out)


def typing_duration(keys) -> float:
    """Time from the first to the last keystroke (0.0 for 0 or 1 keys)."""
    times = [item.t if isinstance(item, Key) else item[0] for item in keys]
    if len(times) < 2:
        return 0.0
    return times[-1] - times[0]
