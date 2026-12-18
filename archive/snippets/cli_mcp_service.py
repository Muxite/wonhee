# ---- parser block 'account' from wonhee/cli.py
    s = sub.add_parser("account", help="account bookkeeping").add_subparsers(dest="sub", required=True).add_parser("mark")
    s.add_argument("handle"); s.add_argument("relation", choices=list(service.RELATIONS)); s.set_defaults(fn=_cmd_account)

# ---- parser block 'atlas' from wonhee/cli.py
    s = sub.add_parser("atlas", help="measure what is in a source: cuts, motion, still/busy stretches, faces, loop "
                                     "match, beats and drop ($0, cached by content)")
    s.add_argument("file"); s.add_argument("--out", help="folder for <stem>.atlas.json")
    s.add_argument("--no-faces", action="store_true", help="skip face tracking (faster)")
    s.add_argument("--force", action="store_true", help="measure again even if cached")
    s.set_defaults(fn=_cmd_atlas)

# ---- parser block 'clip' from wonhee/cli.py
    s = sub.add_parser("clip", help="the reel library: memes, sounds, reactions and b-roll with the moment that "
                                    "matters (add, list, search)")
    s.add_argument("action", choices=["add", "list", "search"])
    s.add_argument("file", nargs="?", help="add: the file; search: the words")
    s.add_argument("--name"); s.add_argument("--kind", choices=["meme", "sound", "reaction", "broll", "own"])
    s.add_argument("--anchor", help="drop | cut (measured) | seconds | name=seconds")
    s.add_argument("--audio", default="keep", choices=["keep", "replace", "mute"])
    s.add_argument("--tags", default=""); s.add_argument("--credit"); s.add_argument("--source", help="source URL")
    s.add_argument("--notes", default="")
    s.set_defaults(fn=_cmd_clip)

# ---- parser block 'loop' from wonhee/cli.py
    s = sub.add_parser("loop", help="find the window of a take whose end matches its start (a seamless Reels loop)")
    s.add_argument("file"); s.add_argument("--length", type=float, required=True, help="loop length in seconds")
    s.add_argument("--earliest", type=float, default=0.0, help="earliest in-point")
    s.add_argument("--latest", type=float, help="latest in-point")
    s.set_defaults(fn=_cmd_loop)

# ---- from wonhee/cli.py

def _cmd_account(a, settings) -> int:
    print(service.mark_account(_open(settings), a.handle, a.relation))
    return 0


def _cmd_atlas(a, settings) -> int:
    print(service.atlas(Path(a.file), cache_dir=settings.home / "atlas",
                        models_dir=None if a.no_faces else settings.home / "models",
                        out_dir=Path(a.out) if a.out else None, force=a.force))
    return 0


def _cmd_clip(a, settings) -> int:
    conn = _open(settings)
    if a.action == "add":
        if not (a.file and a.name and a.kind):
            raise SystemExit("clip add needs FILE --name NAME --kind KIND")
        print(service.clip_add(conn, settings.home, Path(a.file), name=a.name, kind=a.kind, anchor=a.anchor,
                               audio=a.audio, tags=a.tags, credit=a.credit, source_url=a.source, notes=a.notes))
    else:
        print(service.clip_find(conn, a.file if a.action == "search" else None, kind=a.kind))
    return 0


def _cmd_loop(a, settings) -> int:
    print(service.loop(Path(a.file), a.length, earliest=a.earliest, latest=a.latest))
    return 0


# ---- from wonhee/mcp_server.py

@mcp.tool()
@_guard
def atlas(file: str, out: str | None = None, faces: bool = True, force: bool = False) -> str:
    """Measure what is in a source file once ($0, CPU, cached by content): scene cuts, motion per second, stillest
    and busiest stretches, end-vs-start match, face boxes over time, and with sound the beats, gaps and drop. Read
    in/out points and caption-safe areas from it instead of guessing from frames."""
    s = get_settings()
    return service.atlas(_in_path(file), cache_dir=s.home / "atlas", models_dir=s.home / "models" if faces else None,
                         out_dir=_out_path(out) if out else None, force=force)


@mcp.tool()
@_guard
def clip_add(file: str, name: str, kind: str, anchor: str | None = None, audio: str = "keep", tags: str = "",
             credit: str | None = None, source_url: str | None = None, notes: str = "") -> str:
    """Put a reel part in the library (kind: meme, sound, reaction, broll, own) with the moment that matters. anchor:
    "drop" or "cut" (measured), seconds, or "name=seconds". Timelines then use "lib:<name>" as a src and
    "lib:<name>@anchor-0.5" as a time. Third-party media stays in data/, never in git."""
    conn, s = _open()
    try:
        return service.clip_add(conn, s.home, _in_path(file), name=name, kind=kind, anchor=anchor, audio=audio,
                                tags=tags, credit=credit, source_url=source_url, notes=notes)
    finally:
        conn.close()


@mcp.tool()
@_guard
def clip_search(query: str | None = None, kind: str | None = None) -> str:
    """List the reel library, or search it by words (name, tags, notes, anchor). Each part shows its anchor."""
    conn, _s = _open()
    try:
        return service.clip_find(conn, query, kind=kind)
    finally:
        conn.close()


@mcp.tool()
@_guard
def loop(file: str, length: float, earliest: float = 0.0, latest: float | None = None) -> str:
    """Find the in-point of a `length` s window of a take whose last frame matches its first and is still around both
    ends, so the Reels restart is invisible (pixels only, $0). Use it for POV-over-one-take reels and looping faces."""
    return service.loop(_in_path(file), length, earliest=earliest, latest=latest)


# ---- from wonhee/service.py

def mark_account(conn, handle: str, relation: str) -> str:
    if relation not in RELATIONS:
        raise ValueError(f"relation must be one of {', '.join(RELATIONS)}")
    handle = handle.strip().lstrip("@")
    repo.set_relation(conn, "instagram", handle, relation)
    return f"@{handle} marked {relation}"


def clip_add(conn, home: Path, src: Path, *, name: str, kind: str, anchor: str | None = None, audio: str = "keep",
             tags: str = "", credit: str | None = None, source_url: str | None = None, notes: str = "") -> str:
    """Put a reel part (meme, sound, reaction, b-roll, own footage) in the library under data/library/<kind>/ with the
    moment that matters. anchor: "drop" or "cut" (measured with the atlas), a time ("0.12"), or a named time
    ("snap=9.9"). Timelines then use "lib:<name>" as a src and "lib:<name>@anchor-0.5" as a time."""
    import json
    import shutil

    from wonhee.analyze import atlas as at
    from wonhee.db.repo import library
    from wonhee.media import sha256_file

    src = Path(src).expanduser()
    a, _ = at.cached(src, home / "atlas")
    a_name, a_t = None, None
    if anchor:
        a_name, _, val = anchor.partition("=")
        if val:
            a_t = float(val)
        elif anchor == "drop":
            a_t = (a.get("audio") or {}).get("drop")
            if a_t is None:
                raise ValueError(f"{src.name}: no drop measured (no audio, or no drop found); give a time instead")
        elif anchor == "cut":
            cs = (a.get("video") or {}).get("cuts") or []
            if not cs:
                raise ValueError(f"{src.name}: no cut measured; give a time instead")
            a_t = cs[0]
        else:
            try:
                a_name, a_t = "anchor", float(anchor)
            except ValueError:
                raise ValueError(f"anchor {anchor!r}: use drop, cut, a time, or name=time") from None
    dest = home / "library" / kind / f"{name}{src.suffix.lower()}"
    dest.parent.mkdir(parents=True, exist_ok=True)
    if src.resolve() != dest.resolve():
        shutil.copy2(src, dest)
    library.put(conn, {"name": name, "kind": kind, "path": str(dest), "sha256": sha256_file(dest),
                       "duration": a["duration"], "anchor_name": a_name, "anchor_t": a_t, "audio_role": audio,
                       "tags": tags, "credit": credit, "source_url": source_url, "notes": notes,
                       "atlas_json": json.dumps(a)})
    where = f", {a_name} at {a_t:.3f} s" if a_t is not None else ""
    return f"library: {name} ({kind}, {a['duration']:.2f} s{where}, audio {audio}) -> {dest}"


def clip_find(conn, query: str | None = None, *, kind: str | None = None) -> str:
    """List the library, or search it by words (name, tags, notes, anchor)."""
    from wonhee.db.repo import library

    rows = [(None, c) for c in library.all_(conn, kind)] if not query else library.search(conn, query, kind)
    if not rows:
        return "library: nothing" + (f" matches {query!r}" if query else " yet (wonhee clip add)")
    out = []
    for score, c in rows:
        anc = f" · {c['anchor_name']} {c['anchor_t']:.2f} s" if c["anchor_t"] is not None else ""
        out.append(f"{c['name']:<18} {c['kind']:<8} {c['duration'] or 0:5.2f} s{anc} · audio {c['audio_role']}"
                   + (f" · {c['tags']}" if c["tags"] else "") + (f" · credit {c['credit']}" if c["credit"] else "")
                   + (f"  ({score:.2f})" if score is not None else ""))
    return "\n".join(out)


def atlas(src: Path, *, cache_dir: Path, models_dir: Path | None = None, out_dir: Path | None = None,
          force: bool = False) -> str:
    """What is in a source file, measured once ($0, CPU) and cached by content hash: scene cuts, motion per second,
    the stillest and busiest stretches, how well the end matches the start, face boxes over time, and with sound the
    beats, gaps and drop. Writes <stem>.atlas.json. Use its numbers for in/out points instead of guessing."""
    import json

    from wonhee.analyze import atlas as at

    src = Path(src).expanduser()
    a, hit = at.cached(src, cache_dir, models_dir, force=force)
    out = (Path(out_dir) if out_dir else src.parent) / f"{src.stem}.atlas.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(a, indent=1), encoding="utf-8")
    return "\n".join(at.summary(a) + [f"  not measured: {', '.join(a['not_measured'])}",
                                      f"-> {out}" + (" (cached)" if hit else "")])


def loop(src: Path, length: float, *, earliest: float = 0.0, latest: float | None = None) -> str:
    """Find where a take loops best: the in-point of a `length` s window whose last frame looks like its first, with
    the picture still around both ends. Measured on pixels, no model."""
    from wonhee.analyze.loops import loop_in_take

    lp = loop_in_take(Path(src).expanduser(), length, earliest=earliest, latest=latest)
    feel = "invisible" if lp.seam < 0.02 else "slight" if lp.seam < 0.04 else "visible"
    alts = ", ".join(f"{s:.1f} s" for s, _ in lp.others) or "none"
    return (f"loop {lp.start:.2f}-{lp.end:.2f} s: seam {lp.seam:.3f} ({feel} jump), motion {lp.motion:.3f}\n"
            f"also good: {alts}\nuse it as a clip's \"in\": {lp.start:.2f} with \"out\": {lp.end:.2f}")


# ---- from wonhee/service.py

def resolve_library(conn, spec):
    """Replace "lib:<name>" with the file's path and "lib:<name>@anchor[+-x]" with the anchor time (in the file's own
    seconds), anywhere in a spec. Unknown names fail with the name."""
    import re

    from wonhee.db.repo import library

    pat = re.compile(r"^lib:([\w.-]+)(?:@anchor([+-][0-9.]+)?)?$")

    def walk(x):
        if isinstance(x, dict):
            return {k: walk(v) for k, v in x.items()}
        if isinstance(x, list):
            return [walk(v) for v in x]
        if isinstance(x, str) and x.startswith("lib:"):
            m = pat.match(x)
            if not m:
                raise ValueError(f"{x!r}: write lib:<name> or lib:<name>@anchor-0.5")
            c = library.get(conn, m.group(1))
            if c is None:
                raise ValueError(f"{x!r}: no library part named {m.group(1)!r} (wonhee clip list)")
            if "@anchor" not in x:
                return c["path"]
            if c["anchor_t"] is None:
                raise ValueError(f"{x!r}: {m.group(1)} has no anchor")
            return round(c["anchor_t"] + float(m.group(2) or 0), 4)
        return x
    return walk(spec)


# ---- from wonhee/service.py make(): the lib: hook (put back after the spec is loaded)
    if conn is not None and "lib:" in json.dumps(spec):   # library parts by name ("lib:bw_man@anchor")
        spec = resolve_library(conn, spec)
