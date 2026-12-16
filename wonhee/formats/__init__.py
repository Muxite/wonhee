"""Kinds of reel: one subpackage per kind, each small and built on the kit (wonhee/analyze, wonhee/edit, ...).

Why this exists: wonhee is a big kit for a few kinds of reel, not one pipeline for every reel. A new kind of reel gets
its own code here (a README with the joke shape it serves, a make.py with `make(spec, out_dir, draft) -> str`, tests),
reusing the kit as much as it can. Rules (docs/specs/2026-11-29-reel-engine-redesign.md › 3.0): the kit never imports
a format, formats never import each other, and code moves here from a post folder only when a second post needs it.
"""
from __future__ import annotations

import importlib
from pathlib import Path

HERE = Path(__file__).parent


def names() -> list[str]:
    return sorted(d.name for d in HERE.iterdir() if (d / "make.py").exists())


def describe(name: str) -> str:
    """The format's README: its joke shape and spec keys."""
    return (HERE / name / "README.md").read_text(encoding="utf-8")


def run(name: str, spec: dict, out_dir: Path, draft: bool = True) -> str:
    if name not in names():
        raise ValueError(f"unknown format {name!r}; have: {', '.join(names())}")
    return importlib.import_module(f"wonhee.formats.{name}.make").make(spec, Path(out_dir), draft=draft)
