"""The editing-technique catalog: techniques -> primitives -> methods, read from catalog.toml.

Why: one better model should improve many effects. A technique ("text behind me") is a chain of primitives (matte,
layer order, text); a primitive is made by a swappable method (SAM 2.1 video today, SAM 3.1 later). `upgrades()`
answers "which method upgrade pays off most", `why()` prints a chain, `search()` finds a technique by what a person
would call it. Plain data, no DB, no models.
"""
from __future__ import annotations

import tomllib
from dataclasses import dataclass, field
from functools import lru_cache
from importlib import import_module
from pathlib import Path

PATH = Path(__file__).with_name("catalog.toml")
STATUSES = ("built", "partial", "missing")
METHOD_STATUSES = ("built", "stub", "candidate", "rejected")


@dataclass(frozen=True)
class Primitive:
    id: str
    name: str
    what: str
    bundle: str = ""


@dataclass(frozen=True)
class Method:
    id: str
    primitive: str
    name: str
    source: str
    licence: str
    commercial: bool
    vram_mb: int
    status: str
    module: str
    reuse: str
    default: bool = False


@dataclass(frozen=True)
class Technique:
    id: str
    name: str
    section: str
    kind: str
    chain: tuple[str, ...]
    status: str
    purpose: tuple[str, ...]
    priority: int
    engine: str = ""
    aliases: tuple[str, ...] = ()
    parked: bool = False
    note: str = ""


@dataclass
class Catalog:
    purposes: tuple[str, ...]
    sections: tuple[str, ...]
    primitives: dict[str, Primitive] = field(default_factory=dict)
    methods: dict[str, Method] = field(default_factory=dict)
    techniques: dict[str, Technique] = field(default_factory=dict)

    def methods_for(self, primitive: str) -> list[Method]:
        return [m for m in self.methods.values() if m.primitive == primitive]

    def default_method(self, primitive: str) -> Method | None:
        return next((m for m in self.methods_for(primitive) if m.default), None)

    def users(self, primitive: str) -> list[Technique]:
        """Techniques whose chain uses the primitive."""
        return [t for t in self.techniques.values() if primitive in t.chain]


def _tuple(d: dict, *keys: str) -> dict:
    return {k: (tuple(v) if k in keys and isinstance(v, list) else v) for k, v in d.items()}


def parse(raw: dict) -> Catalog:
    c = Catalog(tuple(raw["purposes"]), tuple(raw["sections"]))
    for p in raw.get("primitive", []):
        c.primitives[p["id"]] = Primitive(**p)
    for m in raw.get("method", []):
        c.methods[m["id"]] = Method(**m)
    for t in raw.get("technique", []):
        c.techniques[t["id"]] = Technique(**_tuple(t, "chain", "purpose", "aliases"))
    return c


@lru_cache(maxsize=1)
def load(path: Path = PATH) -> Catalog:
    return parse(tomllib.loads(Path(path).read_text()))


def problems(c: Catalog, *, imports: bool = False) -> list[str]:
    """Everything that makes the catalog lie: unknown primitives in a chain, bad status or purpose, a built
    technique with no engine, two defaults for one primitive, a non-commercial default. With imports=True also
    imports every engine/module path (the test does this so a renamed function cannot leave a stale row)."""
    out = []
    for t in c.techniques.values():
        for p in t.chain:
            if p not in c.primitives:
                out.append(f"{t.id}: unknown primitive {p!r}")
        if t.status not in STATUSES:
            out.append(f"{t.id}: status {t.status!r}")
        if not t.purpose or any(p not in c.purposes for p in t.purpose):
            out.append(f"{t.id}: purpose {t.purpose!r}")
        if t.section not in c.sections:
            out.append(f"{t.id}: section {t.section!r}")
        if t.kind not in ("effect", "editorial"):
            out.append(f"{t.id}: kind {t.kind!r}")
        if t.status == "built" and not t.engine:
            out.append(f"{t.id}: built but no engine")
        if t.parked and t.purpose != ("polish",):
            out.append(f"{t.id}: parked but not polish-only")
    for pid in c.primitives:
        defaults = [m.id for m in c.methods_for(pid) if m.default]
        if len(defaults) > 1:
            out.append(f"{pid}: several defaults {defaults}")
    for m in c.methods.values():
        if m.primitive not in c.primitives:
            out.append(f"method {m.id}: unknown primitive {m.primitive!r}")
        if m.status not in METHOD_STATUSES:
            out.append(f"method {m.id}: status {m.status!r}")
        if m.default and not m.commercial:
            out.append(f"method {m.id}: non-commercial method cannot be a default")
        if m.status in ("built", "stub") and m.default and not m.module:
            out.append(f"method {m.id}: built default with no module")
    if imports:
        paths = [(t.id, t.engine) for t in c.techniques.values() if t.engine]
        paths += [(m.id, m.module) for m in c.methods.values() if m.module and m.status in ("built", "stub")]
        for who, path in paths:
            mod, _, attr = path.partition(":")
            try:
                obj = import_module(mod)
                if attr and not hasattr(obj, attr):
                    out.append(f"{who}: {path} has no {attr}")
            except Exception as e:  # noqa: BLE001 - any import failure is a stale row
                out.append(f"{who}: cannot import {mod} ({type(e).__name__}: {e})")
    return out


def upgrades(c: Catalog) -> list[tuple[Method, int, list[str]]]:
    """Every non-default, non-rejected method with how many techniques (not parked) it would improve, most first."""
    rows = []
    for m in c.methods.values():
        if m.default or m.status == "rejected":
            continue
        ts = [t.id for t in c.users(m.primitive) if not t.parked]
        rows.append((m, len(ts), ts))
    return sorted(rows, key=lambda r: (-r[1], r[0].id))


def search(c: Catalog, words: str) -> list[Technique]:
    """Techniques matching what a person would type ("text behind me"), best first."""
    q = [w for w in words.lower().replace("-", " ").split() if len(w) > 1]
    scored = []
    for t in c.techniques.values():
        hay = " ".join((t.id.replace("_", " "), t.name, *t.aliases)).lower()
        s = sum(w in hay for w in q)
        if s:
            scored.append((s, t))
    return [t for _, t in sorted(scored, key=lambda x: (-x[0], x[1].priority, x[1].id))]


def map_text(c: Catalog, purpose: str | None = None, status: str | None = None) -> str:
    """The `wonhee fx map` page: techniques grouped by status (filtered by purpose/status), then method upgrades."""
    out = []
    for st in STATUSES:
        if status and st != status:
            continue
        ts = [t for t in c.techniques.values() if t.status == st and (not purpose or purpose in t.purpose)]
        if not ts:
            continue
        out.append(f"{st.upper()} ({len(ts)})")
        for t in sorted(ts, key=lambda t: (t.parked, t.priority, t.section, t.id)):
            tag = "editorial" if t.kind == "editorial" else ",".join(t.purpose)
            park = "  [parked: on request]" if t.parked else ""
            out.append(f"  p{t.priority} {t.id:<24} {tag:<22} {t.section}{park}")
    by = {p: sum(1 for t in c.techniques.values() if p in t.purpose) for p in c.purposes}
    out.append("by purpose: " + ", ".join(f"{k} {v}" for k, v in by.items()))
    out.append("")
    out.append("METHOD UPGRADES (techniques improved; licence; status)")
    for m, n, _ in upgrades(c):
        nc = "" if m.commercial else "  NON-COMMERCIAL: opt-in only"
        out.append(f"  {n:>2}  {m.id:<20} -> {m.primitive:<14} {m.licence:<34} {m.status}{nc}")
    return "\n".join(out)


def why_text(c: Catalog, technique: str) -> str:
    """The `wonhee fx why` page: a technique's chain with the method that makes each primitive and its alternatives."""
    t = c.techniques.get(technique)
    if t is None:
        hits = search(c, technique)
        if not hits:
            return f"no technique {technique!r}; try `wonhee fx map`"
        t = hits[0]
    out = [f"{t.name} ({t.id}): {t.status}, {t.kind}, purpose {', '.join(t.purpose)}, priority {t.priority}"
           + (", parked (on request)" if t.parked else "")]
    if t.engine:
        out.append(f"  engine: {t.engine}")
    if t.note:
        out.append(f"  note: {t.note}")
    if not t.chain:
        out.append("  chain: none (a cut choice; the timeline plays it)")
    for i, p in enumerate(t.chain, 1):
        prim = c.primitives[p]
        d = c.default_method(p)
        out.append(f"  {i}. {prim.name} [{p}] <- {d.id + ' (' + d.licence + ')' if d else 'NO METHOD YET'}")
        for m in c.methods_for(p):
            if m is not d and m.status != "rejected":
                flag = "" if m.commercial else ", non-commercial: opt-in"
                out.append(f"       alt {m.id} ({m.status}, {m.licence}{flag})")
    return "\n".join(out)


MD_MARK = "<!-- generated by `python -m wonhee.fx.catalog --md`: edit catalog.toml, not below -->"


def markdown(c: Catalog) -> str:
    """The generated half of docs/production/techniques.md: techniques by section, primitives, methods."""
    out = [MD_MARK, "", "## Techniques", ""]
    for sec in c.sections:
        ts = [t for t in c.techniques.values() if t.section == sec]
        if not ts:
            continue
        out += [f"### {sec}", "", "| technique | kind | purpose | status | p | chain | also called |", "|---|---|---|---|---|---|---|"]
        for t in sorted(ts, key=lambda t: (t.priority, t.id)):
            st = t.status + (" (parked)" if t.parked else "")
            out.append(f"| **{t.name}** `{t.id}` | {t.kind} | {', '.join(t.purpose)} | {st} | {t.priority} | "
                       f"{' -> '.join(t.chain) or 'a cut'} | {', '.join(t.aliases)} |")
        out.append("")
    out += ["## Primitives", "", "| primitive | what | used by | default method |", "|---|---|---|---|"]
    for p in c.primitives.values():
        d = c.default_method(p.id)
        out.append(f"| `{p.id}` {p.name} | {p.what} | {len(c.users(p.id))} | {d.id if d else 'none yet'} |")
    out += ["", "## Methods (reuse decisions)", "",
            "| method | primitive | licence | commercial | VRAM MB | status | reuse decision |", "|---|---|---|---|---|---|---|"]
    for m in sorted(c.methods.values(), key=lambda m: (m.primitive, not m.default, m.status, m.id)):
        out.append(f"| `{m.id}`{' (default)' if m.default else ''} [{m.name}]({m.source if m.source.startswith('http') else '#'}) "
                   f"| {m.primitive} | {m.licence} | {'yes' if m.commercial else '**no: opt-in**'} | {m.vram_mb} "
                   f"| {m.status} | {m.reuse} |")
    return "\n".join(out) + "\n"


if __name__ == "__main__":
    import sys
    doc = Path(__file__).resolve().parents[2] / "docs" / "production" / "techniques.md"
    if "--md" in sys.argv:
        head = doc.read_text().split(MD_MARK)[0] if doc.exists() else ""
        doc.write_text(head + markdown(load()))
        print(f"wrote {doc}")
    else:
        print(map_text(load()))
