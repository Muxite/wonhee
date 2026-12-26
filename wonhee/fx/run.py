"""One entry point for running a technique from data (CLI, MCP, node, EDL): bundle what it needs, call it, write
the report. Kept apart from techniques.py so those stay plain functions on files and arrays.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from wonhee.fx import bundle as bd
from wonhee.fx import techniques as tq


def needs(technique: str, params: dict) -> tuple[list[str], list[str]]:
    """(primitives, matte prompts) a run of `technique` with `params` reads from the bundle."""
    if technique not in tq.TECHNIQUES:
        raise ValueError(f"unknown technique {technique!r}; built: {', '.join(tq.TECHNIQUES)}")
    need = list(tq.NEEDS[technique])
    prompts = [params.get("subject", "person")] if "matte" in need else []
    prompts += list(params.get("occluders", []))
    if technique == "screen_insert" and params.get("hand", "hand"):
        need.append("matte")
        prompts.append(params.get("hand", "hand"))
    if technique == "punch_in" and not params.get("emphasis"):
        need = [n for n in need if n != "words"]
    if technique == "callout" and params.get("box"):
        need = []
    if technique == "vertical_reframe":
        subs = params.get("subjects") or ["face"]
        named = [x for x in subs if isinstance(x, str) and x != "face"]
        need = (["face"] if "face" in subs else []) + (["matte"] if named else [])
        prompts = named
    if technique == "blur_follow" and params.get("prompt"):
        need = ["matte"]
        prompts = [params["prompt"]]
    return need, prompts


def run(technique: str, src: Path, out: Path, params: dict | None = None, *, home: Path, matte: str | None = None,
        progress=None, lock=None, bundle_src: Path | None = None) -> dict:
    """Bundle, run, write <out>.fx.json; returns the report. `lock` = (acquire(what) -> token, release(token)) for
    GPU methods. `bundle_src`: measure primitives on this file instead of `src` (a chain step whose input is an
    earlier step's render keeps reading the original footage's matte, frame for frame)."""
    from wonhee.edit.text import TextSpec

    p = dict(params or {})
    need, prompts = needs(technique, p)
    b = None
    if need:
        methods = {"matte": matte} if matte else {}
        chosen = {**bd.DEFAULT, **methods}
        gpu = any(bd.METHODS[n][chosen[n]].gpu for n in need)
        token = lock[0](f"wonhee: fx {technique}") if gpu and lock else None
        try:
            b = bd.build(bundle_src or src, home / "bundle", need, models_dir=home / "models", prompts=prompts or None,
                         methods=methods, progress=progress)
        finally:
            if lock:
                lock[1](token)
    fn = tq.TECHNIQUES[technique]
    subject = p.pop("subject", "person")
    if technique == "text_behind":
        spec = TextSpec(content=str(p.pop("text")).replace("\\n", "\n"), preset=p.pop("preset", "outline"),
                        position=p.pop("position", "center"), size_frac=p.pop("size_frac", 0.12),
                        width_frac=p.pop("width_frac", 0.9), colours=tuple(p.pop("colours", ["#ffffff"])),
                        at=tuple(p.pop("at")) if p.get("at") else None)
        p.pop("at", None)
        p["occluders"] = tuple(p.get("occluders", ()))
        rep = fn(src, out, spec, b, subject=subject, **p)
    elif technique in ("freeze_cutout", "spotlight"):
        rep = fn(src, out, b, subject=subject, **p)
    elif technique == "screen_insert":
        rep = fn(src, out, Path(p.pop("insert")).expanduser(), [tuple(q) for q in p.pop("quad")], b=b, **p)
    elif technique == "callout":
        if p.get("box"):
            p["box"] = tuple(p["box"])
        rep = fn(src, out, b=b, **p)
    elif technique == "loupe":
        rep = fn(src, out, box=tuple(p.pop("box")), **p)
    elif technique == "blur_follow":
        if p.get("box"):
            p["box"] = tuple(p["box"])
        p.pop("models_dir", None)   # always the clip bundle's own models dir, not a caller's
        rep = fn(src, out, b, models_dir=home / "models", **p)
    else:
        if "times" in p:
            p["times"] = [tuple(t) for t in p["times"]]
        rep = fn(src, out, b, **p)
    out.with_suffix(".fx.json").write_text(json.dumps(rep, indent=1))
    return rep


def summary(technique: str, out: Path, rep: dict) -> str:
    lines = [f"{technique}: {out}"]
    lines += [f"  {c['result'].upper():<4} {c['check']}: {c['detail']}" for c in rep.get("checks", [])]
    lines += [f"  FLAG {f}" for f in rep.get("flags", [])]
    return "\n".join(lines)


def apply_chain(src: Path, fx: list[dict], cache: Path, *, home: Path, lock=None) -> tuple[Path, list[dict]]:
    """A timeline entry's `fx` list run in order on the whole source, cached by (source content, fx list, bundle
    methods). Returns (rendered file, reports). Techniques that change the clip's length are refused here: render
    them on their own and place the result as its own entry. Put punch_in last: it moves the picture, so a later
    step's matte (measured on the original) would no longer line up."""
    for f in fx:
        if f.get("technique") in tq.RETIMES:
            raise ValueError(f"{f['technique']} changes the clip's length: render it alone (wonhee fx run) and place "
                             "the result as its own video entry")
    key = hashlib.sha1(json.dumps([bd.cache_key(src), fx, bd.DEFAULT], sort_keys=True).encode()).hexdigest()[:12]
    dst = Path(cache) / f"{Path(src).stem}_fx_{key}.mp4"
    reps: list[dict] = []
    if dst.is_file():
        rp = dst.with_suffix(".fx.json")
        return dst, json.loads(rp.read_text()) if rp.exists() else []
    cur = Path(src)
    Path(cache).mkdir(parents=True, exist_ok=True)
    for k, f in enumerate(fx):
        params = {a: v for a, v in f.items() if a not in ("technique", "purpose", "why")}
        step = dst.with_name(f"{dst.stem}.step{k}.mp4")
        reps.append(run(f["technique"], cur, step, params, home=home, lock=lock, bundle_src=Path(src)))
        cur = step
    cur.replace(dst)
    dst.with_suffix(".fx.json").write_text(json.dumps(reps, indent=1))
    return dst, reps
