"""The effect budget (assurance layer 2): every effect in an edit spec says what story job it does, and polish does
not crowd the hook.

Muk, 2026-12-17: "everyone can fancy edit, not everyone has something good to say or show". So the gate reads every
effect in a timeline spec (EDL v1: `video[k].fx` items and top-level `effects`) against the technique catalog
(wonhee/fx/catalog.toml) and checks:

- each effect names a known technique and carries a `purpose` from the catalog (hook, clarity, emphasis, hide-a-cut,
  polish); a missing or unknown purpose fails, a purpose the technique is not catalogued for warns;
- nothing polish-only starts in the first 2 s (the hook belongs to the content);
- at most one non-editorial effect starts in any ~3 s window, unless one of them (or the spec's `effects_why`) says
  why.
"""
from __future__ import annotations

from wonhee.review.gates import Gate

HOOK_S = 2.0
WINDOW_S = 3.0


def _technique(cat, name: str):
    t = cat.techniques.get(name)
    if t is not None:
        return t
    return next((x for x in cat.techniques.values() if x.engine.endswith(":" + name)), None)


def effects(spec: dict, res: dict | None = None) -> list[dict]:
    """Every effect with its timeline start/end: top-level `effects` (timeline seconds) plus each video entry's fx
    (source seconds `start`/`end` mapped through the entry's at/in/speed, else the entry's whole span)."""
    out = [dict(e, _where="effects", _at=float(e.get("at", 0)), _until=e.get("until")) for e in spec.get("effects", [])]
    placed = (res or {}).get("video") or []
    for k, v in enumerate(spec.get("video", [])):
        for f in v.get("fx", []) or []:
            pv = placed[k] if k < len(placed) else {}
            at, i0, speed = float(pv.get("at", 0) or 0), float(pv.get("in", 0) or 0), float(v.get("speed", 1) or 1)
            until = pv.get("until")
            a = at + (float(f["start"]) - i0) / speed if "start" in f else at
            b = at + (float(f["end"]) - i0) / speed if "end" in f else until
            out.append(dict(f, _where=f"video[{k}].fx", _at=a, _until=b))
    return out


def check(spec: dict, res: dict | None = None) -> Gate | None:
    """The `effects` gate, or None when the spec has no effects."""
    from wonhee.fx import catalog

    fx = effects(spec, res)
    if not fx:
        return None
    cat = catalog.load()
    fails, warns = [], []
    timed = []
    for e in fx:
        name = e.get("technique") or e.get("fx")
        t = _technique(cat, name) if name else None
        where = f"{e['_where']} {name or '?'}"
        if t is None:
            fails.append(f"{where}: not a catalogued technique (`wonhee fx map`)")
            continue
        p = e.get("purpose")
        if not p:
            fails.append(f"{where}: no purpose (one of {', '.join(cat.purposes)})")
            continue
        if p not in cat.purposes:
            fails.append(f"{where}: purpose {p!r} is not one of {', '.join(cat.purposes)}")
            continue
        if p not in t.purpose:
            warns.append(f"{where}: catalogued for {', '.join(t.purpose)}, tagged {p}")
        polish = t.purpose == ("polish",) or p == "polish"
        if polish and e["_at"] < HOOK_S:
            warns.append(f"{where}: polish at {e['_at']:.2f} s, inside the first {HOOK_S:g} s (the hook belongs to the "
                         "content)")
        if t.kind != "editorial":
            timed.append((e["_at"], where, bool(e.get("why"))))
    timed.sort()
    excused = bool(spec.get("effects_why"))
    for i in range(len(timed)):
        j = i
        while j + 1 < len(timed) and timed[j + 1][0] - timed[i][0] < WINDOW_S:
            j += 1
        group = timed[i:j + 1]
        if len(group) > 1 and not excused and not any(g[2] for g in group):
            warns.append(f"{len(group)} effects start within {WINDOW_S:g} s at {group[0][0]:.2f} s ("
                         + ", ".join(g[1] for g in group) + "); add a `why` or drop one")
            break
    detail = "; ".join(fails + warns) or f"{len(fx)} effect(s), each with a purpose, none crowding the hook"
    return Gate("effects", "fail" if fails else "warn" if warns else "pass", detail)
