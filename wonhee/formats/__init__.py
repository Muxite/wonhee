"""Kinds of reel: one subpackage per kind, each small and built on the kit (wonhee/analyze, wonhee/edit, ...).

Why this exists: wonhee is a big kit for a few kinds of reel, not one pipeline for every reel. A new kind of reel gets
its own code here (a README with the joke shape it serves, a make.py, tests), reusing the kit as much as it can.
Rules (docs/specs/2026-11-29-reel-engine-redesign.md › 3.0): the kit never imports a format, formats never import each
other, and code moves here from a post folder only when a second post needs it.
"""
