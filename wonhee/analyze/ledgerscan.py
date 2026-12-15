"""ledgerscan: find the bad frames in a per-frame render ledger (fruitface writes one; any renderer can).

Why: motion is judged on every frame, and a reviewer needs the runs of frames worth watching, not thousands of
numbers. Written by the local intern (Qwen3.8-Flash-Next Q2_0) against a held-out suite, 12/12, 2026-12-15.
Standard library only, Python 3.12.

Public API:
    load(path)                    -> list[dict]
    column(rows, name)            -> list
    stats(values)                 -> dict
    flag(rows, name, above=..., below=..., equals=...) -> list[int]
    runs(frames, gap=1)           -> list[tuple[int, int]]
    spikes(rows, name, k=4.0, min_abs=0.0) -> list[int]
    report(rows, rules)           -> str
    main(argv)                    -> exit code (1 if anything flagged)
"""

import csv
import sys

__all__ = ["load", "column", "stats", "flag", "runs", "spikes", "report", "main"]


# --------------------------------------------------------------------------
# R1 - loading
# --------------------------------------------------------------------------

def _parse_cell(cell):
    """Empty cell -> None; int-looking -> int; float-looking -> float; else str."""
    if cell is None:
        return None
    text = cell.strip()
    if text == "":
        return None
    try:
        return int(text)
    except ValueError:
        pass
    try:
        return float(text)
    except ValueError:
        pass
    return cell


def load(path):
    """Read a ledger CSV into a list of row dicts (R1)."""
    with open(path, newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        rows = []
        for raw in reader:
            row = {}
            for key, value in raw.items():
                if key is None:          # extra cells beyond the header
                    continue
                row[key] = _parse_cell(value)
            rows.append(row)
    return rows


# --------------------------------------------------------------------------
# R2 - column access
# --------------------------------------------------------------------------

def _values(rows, name):
    """Column values, raising KeyError for a column that appears in no row."""
    if rows and not any(name in row for row in rows):
        raise KeyError(name)
    return [row.get(name) for row in rows]


def column(rows, name):
    """Values of one column in row order (R2). None values are kept."""
    return _values(rows, name)


# --------------------------------------------------------------------------
# R3 - statistics
# --------------------------------------------------------------------------

def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _percentile(sorted_values, q):
    """numpy's default (linear interpolation between closest ranks)."""
    n = len(sorted_values)
    if n == 0:
        return None
    position = (q / 100.0) * (n - 1)
    lower = int(position)
    upper = lower + 1
    if upper >= n:
        upper = n - 1
    fraction = position - lower
    return sorted_values[lower] + (sorted_values[upper] - sorted_values[lower]) * fraction


def _median(sorted_values):
    return _percentile(sorted_values, 50)


def stats(values):
    """n, missing, min, max, mean, p50, p95, p99 (R3)."""
    numbers = [v for v in values if _is_number(v)]
    missing = sum(1 for v in values if v is None)
    n = len(numbers)
    if n == 0:
        return {"n": 0, "missing": missing, "min": None, "max": None,
                "mean": None, "p50": None, "p95": None, "p99": None}
    ordered = sorted(numbers)
    return {
        "n": n,
        "missing": missing,
        "min": ordered[0],
        "max": ordered[-1],
        "mean": sum(numbers) / n,
        "p50": _percentile(ordered, 50),
        "p95": _percentile(ordered, 95),
        "p99": _percentile(ordered, 99),
    }


# --------------------------------------------------------------------------
# R4 - flagging
# --------------------------------------------------------------------------

def flag(rows, name, above=None, below=None, equals=None):
    """Frames matching any of above/below/equals (R4), sorted ascending."""
    frames = []
    values = _values(rows, name)
    for row, value in zip(rows, values):
        if value is None:
            continue
        matched = False
        if above is not None and value > above:
            matched = True
        if below is not None and value < below:
            matched = True
        if equals is not None and value == equals:
            matched = True
        if matched:
            frame = row.get("frame")
            if frame is not None:
                frames.append(frame)
    return sorted(frames)


# --------------------------------------------------------------------------
# R5 - runs
# --------------------------------------------------------------------------

def runs(frames, gap=1):
    """Group frame numbers into inclusive (start, end) runs (R5)."""
    if not frames:
        return []
    ordered = sorted(set(frames))
    result = []
    start = previous = ordered[0]
    for frame in ordered[1:]:
        if frame - previous <= gap:
            previous = frame
        else:
            result.append((start, previous))
            start = previous = frame
    result.append((start, previous))
    return result


# --------------------------------------------------------------------------
# R6 - spikes (median / MAD)
# --------------------------------------------------------------------------

def spikes(rows, name, k=4.0, min_abs=0.0):
    """Frames deviating from the median by more than k * MAD (R6)."""
    values = _values(rows, name)
    numbers = [v for v in values if _is_number(v)]
    if not numbers:
        return []
    ordered = sorted(numbers)
    median = _median(ordered)
    deviations = sorted(abs(v - median) for v in numbers)
    mad = _median(deviations)

    frames = []
    for row in rows:
        value = row.get(name)
        if not _is_number(value):
            continue
        deviation = abs(value - median)
        if mad == 0:
            hit = deviation > min_abs and deviation > 0
        else:
            hit = deviation > k * mad and deviation > min_abs
        if hit:
            frame = row.get("frame")
            if frame is not None:
                frames.append(frame)
    return sorted(frames)


# --------------------------------------------------------------------------
# R7 - markdown report
# --------------------------------------------------------------------------

def _fmt(value):
    if value is None:
        return "-"
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, int):
        return str(value)
    return str(round(value, 3))


def _rule_frames(rows, rule):
    name = rule.get("name")
    if rule.get("spikes"):
        return spikes(rows, name, k=rule.get("k", 4.0), min_abs=rule.get("min_abs", 0.0))
    return flag(rows, name,
                above=rule.get("above"),
                below=rule.get("below"),
                equals=rule.get("equals"))


def report(rows, rules):
    """Markdown report of the rules' hits (R7)."""
    lines = ["# Ledger report", "frames: %d" % len(rows)]
    for rule in rules:
        name = rule.get("name")
        values = column(rows, name)
        s = stats(values)
        flagged = _rule_frames(rows, rule)
        lines.append("")
        lines.append("## %s" % name)
        lines.append("n=%s missing=%s min=%s p50=%s p99=%s max=%s" % (
            _fmt(s["n"]), _fmt(s["missing"]), _fmt(s["min"]),
            _fmt(s["p50"]), _fmt(s["p99"]), _fmt(s["max"])))
        if not flagged:
            lines.append("ok")
        else:
            for start, end in runs(flagged):
                if start == end:
                    lines.append("- frame %s" % start)
                else:
                    lines.append("- frames %s-%s (count %d)" % (start, end, end - start + 1))
    return "\n".join(lines) + "\n"


# --------------------------------------------------------------------------
# R8 - command line
# --------------------------------------------------------------------------

def parse_rule(text):
    """`NAME:above:4`, `NAME:below:2`, `NAME:equals:1`, `NAME:spikes:5`."""
    parts = text.split(":")
    if len(parts) < 2:
        raise ValueError("bad rule %r (expected NAME:kind:VALUE)" % text)
    name = parts[0]
    kind = parts[1].strip().lower()
    argument = parts[2] if len(parts) > 2 else None
    if kind == "spikes":
        rule = {"name": name, "spikes": True}
        if argument is not None and argument != "":
            rule["k"] = _parse_cell(argument)
        return rule
    if kind in ("above", "below", "equals"):
        return {"name": name, kind: _parse_cell(argument)}
    raise ValueError("unknown rule kind %r" % kind)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)

    ledger = None
    rules = []
    rest = []
    index = 0
    while index < len(argv):
        token = argv[index]
        if token == "--rule" or token == "-r":
            if index + 1 >= len(argv):
                raise SystemExit("--rule needs a value like NAME:above:4")
            rules.append(parse_rule(argv[index + 1]))
            index += 2
        elif token.startswith("--rule="):
            rules.append(parse_rule(token[len("--rule="):]))
            index += 1
        elif token == "--gap":
            if index + 1 >= len(argv):
                raise SystemExit("--gap needs a value")
            rest.append(("gap", _parse_cell(argv[index + 1])))
            index += 2
        elif token in ("--help", "-h"):
            print("usage: python ledgerscan.py LEDGER.csv "
                  "[--rule NAME:above:X | NAME:below:X | NAME:equals:X | NAME:spikes:K]...")
            return 0
        else:
            rest.append(("positional", token))
            index += 1

    if ledger is None:
        positionals = [value for kind, value in rest if kind == "positional"]
        if not positionals:
            raise SystemExit("usage: python ledgerscan.py LEDGER.csv --rule NAME:above:4")
        ledger = positionals[0]

    rows = load(ledger)
    text = report(rows, rules)
    print(text, end="" if text.endswith("\n") else "\n")

    for rule in rules:
        if _rule_frames(rows, rule):
            return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
