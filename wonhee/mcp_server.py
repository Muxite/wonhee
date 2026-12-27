"""MCP server `wonhee`. stdio by default; `--http` for streamable HTTP. Run: python -m wonhee.mcp_server [--http]"""
from __future__ import annotations

import functools
import json
from pathlib import Path

from wonhee import envfile, errlog, llm, service
from wonhee.config import REPO_ROOT, get_settings
from wonhee.db.connect import open_db
from mcp.server.fastmcp import Context
from pydantic import BaseModel, ConfigDict, Field
from typing import Literal

try:  # mcp 1.x
    from mcp.server.fastmcp import FastMCP as _Server
except ModuleNotFoundError:  # mcp 2.x renamed it
    from mcp.server.mcpserver import MCPServer as _Server

mcp = _Server("wonhee")


def _safe_log(label: str) -> str:
    try:
        return str(errlog.log_traceback(get_settings().home, label))
    except Exception:  # noqa: BLE001 - a broken log must not hide the real answer
        return "(log unavailable)"


def _under(p: Path, roots) -> bool:
    return any(p == r or r in p.parents for r in roots)


def _in_path(p: str) -> Path:
    """An input file or folder: resolved, and inside the user's home, the repo or the data home."""
    q = Path(p).expanduser().resolve()
    if not _under(q, {Path.home().resolve(), REPO_ROOT, get_settings().home.resolve()}):
        raise ValueError(f"{p}: input paths must be under {Path.home()}")
    return q


def _out_path(p: str) -> Path:
    """Somewhere to write: resolved, and inside the wonhee data home or the repo's data/ folder."""
    q = Path(p).expanduser().resolve()
    if not _under(q, {get_settings().home.resolve(), (REPO_ROOT / "data").resolve()}):
        raise ValueError(f"{p}: output paths must be under {get_settings().home}")
    return q


def _ref(v):
    """A port value that is a content:<id>, sha or <id>.<port> reference passes; anything path-like is checked."""
    from wonhee.nodes.types import CONTENT, SHA
    if not isinstance(v, str) or CONTENT.match(v) or SHA.match(v):
        return v
    return str(_in_path(v)) if ("/" in v or v.startswith("~") or Path(v).exists()) else v


def _guard(fn):
    """Expected errors become readable text; unexpected ones are logged and pointed to."""
    @functools.wraps(fn)
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except (KeyError, ValueError) as e:
            _safe_log(f"mcp {fn.__name__} (expected)")
            import inspect
            if inspect.signature(fn).return_annotation not in (str, 'str'):
                from mcp.types import CallToolResult,TextContent
                payload={'error':{'code':'invalid_request','message':str(e.args[0] if e.args else e)[:1500],'retryable':False}}
                return CallToolResult(isError=True,structuredContent=payload,
                                      content=[TextContent(type='text',text=json.dumps(payload))])
            return f"error: {e.args[0] if e.args else e}"
        except llm.LLMError as e:
            log = _safe_log(f"mcp {fn.__name__}")
            return f"model call failed: {errlog.one_line(e)} (details: {log})"
        except Exception:  # noqa: BLE001
            log = _safe_log(f"mcp {fn.__name__}")
            return f"unexpected error — see {log}"
    # Python 3.14 (PEP 649) makes functools.wraps skip annotations, so mcp could not find the Context
    # parameter on the wrapper and leaked `ctx` into the tool's input schema. Copy them explicitly.
    wrapper.__annotations__ = dict(fn.__annotations__)
    return wrapper


def _open():
    settings = get_settings()
    return open_db(settings), settings


def _deps(settings):
    from wonhee.pipeline.deps import Deps
    return Deps.live(settings)


@mcp.tool()
@_guard
def breakdown(video: str, out: str | None = None, layout: str = "full", golden: str | None = None,
              full: bool = False) -> str:
    """Measured shot-by-shot breakdown of a reel (CPU, no model). Without `golden`: writes a VIDEO.md package
    (card, map, timeline with cut times and frame numbers, motion curves per region, loudness, typing hits) to
    `out` and returns the card; read the map, then only the file a question needs. With `golden`: a measured
    pass/warn/fail compare of `video` against it (catches a static top half, a dead first half second, quiet or
    sparse typing) plus a synced side-by-side video (golden left) to watch; a still golden makes motion n/a. `layout` full | codesweat (G1 stack). Run it on every codesweat draft before review.
    `full`: every frame at the native rate instead of 12 fps (dips with up/hold/down frames, jump cuts, overlays,
    reused footage, cadence); writes LEDGER.md. Use it for references: 12 fps misses 1-2 frame events.
    `video` can instead be a picture (poster, carousel slide, board slide): `golden` is then required and this
    measures element positions, sizes, colours, missing/extra elements and texture density instead, with a
    side-by-side picture of the failing boxes (`layout`/`full` do not apply)."""
    ok, text = service.breakdown(video, out, layout, golden, full=full)
    return text if ok else "FAIL\n" + text


@mcp.tool()
@_guard
def study(targets: list[str], out: str | None = None, context: str = "", fps: float = 10.0, model: str | None = None,
          max_usd: float | None = None, confirm_over_5: bool = False, watch: bool = True, sheets: bool = True,
          pro: bool = False) -> str:
    """The standard two-pass study of reference reels (URLs or files). Pass 1: a Gemini video model watches each
    reel WITH sound through a frame strip at `fps` (default 10; the model's own ~1 fps sampling misses 0.2 s
    features); pass 2: every frame measured (cuts, jump cuts, dips with up/hold/down frames, overlays, reused
    footage, cadence); then reconciled, with a close-look sheet per event. Writes STUDY.md + study.json per reel.
    Capped at `max_usd` per study (default US$1); over US$5 needs confirm_over_5, which only Muk gives. Pass 1 runs on
    the Flash tier; `pro` uses the Pro tier (about 5x the cost) when the inside of a clip to copy matters."""
    conn, settings = _open()
    ok, text = service.study(conn, settings, targets, out, context, fps,
                             model or ("study-pro" if pro else None), max_usd, confirm_over_5,
                             watch, sheets)
    return text if ok else "FAIL\n" + text


@mcp.tool()
@_guard
def cut(action: str, target: str, footage: str | None = None, work: str | None = None, out: str | None = None,
        only: list[int] | None = None, fit: bool = False, slack: float = 0.7, keep: list[int] | None = None,
        target_luma: float = 105.0, src: str | None = None, dst: str | None = None, clicks_db: float = -3.0,
        tz: str = "America/Toronto", search: bool = False, strength: float = 0.85, stack: str | None = None,
        at: float = 0.0, dur: float | None = None, ref: str | None = None, ref_in: float = 0.0,
        no_pin: str | None = None, over_cap: str | None = None) -> str:
    """Footage reels (the dayinlife shape; docs/production/footage.md). action: scan (target = footage folder:
    measured table of every clip, nested folders included, outputs/ skipped, cached in footage.json), pace (target =
    edit.json: read-time gate per card; fit=True tightens cards by speeding whole shots up), match (set each shot's
    gamma toward target_luma), screens (pre-cut private screens), render (cards -> mp4 + preview + contact sheet;
    `only` = card numbers to redo), audio (key clicks under the type-on, src -> dst), needs (the edit's `needs` list: covered by footage, shot requests
    for Muk with framing and why, questions for the Muse; search=True runs the SigLIP shot search, take the GPU lock),
    steady (target = a clip: damp phone auto-exposure swings into dst, `strength` share removed, reports the measured swing before and after),
    looks (target = a clip: measure it and render a labelled side-by-side of the original and up to four effect
    stacks that fit, from `at` for `dur` s into dst; `stack` = comma-separated preset names forces them), fx (target =
    a clip: run `stack`, a preset name or a JSON list of vfx steps, into dst; in an edit put it on a shot as "vfx"),
    beats (target = a beats spec.json: trend / beat-cut reel on one continuous music bed, dips with the caption swapped
    on the peak, letterboxed inserts; writes preview, blank, events.jpg, plan.json; "beat": "auto" measures the bed,
    plan.json lists every boundary's distance from the beat), listen (target = a reel: with
    ref = the bed's source (from ref_in s), fails on a splice or loop in the bed; lists speech), grid (target = a song
    or reel: measured beat grid from `at` for `dur` s, BPM, kick/snare/hat hits, sections, impact kicks; src = a
    rendered reel whose bed starts at `at`: each cut's distance from the beat in frames), legible (target = a captioned
    video, ref = the same render without captions: WCAG contrast of each caption against what is behind it, 4 per s;
    fails under 3:1 and names the fix; beats runs it on every render), stack (target = a photo-stack spec.json:
    framed prints land one by one on a blurred backdrop, earlier ones piling under; cards name a clip + time (a
    number, null for an image, or "sharp" for the crispest frame), frame style, entrance, size, angle, spot; writes
    dst, default <spec dir>/outputs/stack.mp4), sharpest (target = a clip: its `dur` (default 3) crispest frames,
    each at least 0.8 s apart, with times and scores), count (target = a count-up spec.json: a number counts
    from `from` to `to`, eases out and holds; prefix/suffix/decimals/thousands, optional second row and bar, start at a
    time, word or beat; writes dst, default <spec dir>/outputs/count.mp4 plus a per-frame log, and checks the final
    value, hold, range, drift, UI zones, contrast, OCR).
    Paths default to the project
    layout (<project>/broll, <project>/work, <project>/outputs/<version>)."""
    ok, text = service.cut(action, target, footage, work, out, only, fit, slack, keep, target_luma, src, dst,
                           clicks_db, tz, search, strength, stack, at, dur, ref, ref_in, no_pin,
                           over_cap)
    return text if ok else "FAIL\n" + text


@mcp.tool()
@_guard
def trend(action: str, project: str, refs: list[str] | None = None, clips: list[str] | None = None,
          bed: str | None = None, over_cap: str | None = None) -> str:
    """Trend reels (docs/playbooks/trend.md). action: pin (refs = trend examples, URLs or files; clips = input
    clips in order; bed = audio bed, default the first ref): writes <project>/pin/ with each ref's drop, beat, shot
    cuts and 5 fps sheet, ref audio aligned by FFT xcorr, timing.md/json relative to the drop with a median consensus,
    a sheet of every clip, taste_questions.md and pin.json. build / v1: a cut-beats spec on the consensus timeline
    with the bed placed so the drop lands where the refs put it, rendered; refused without a pin and past the
    3-version cap unless over_cap gives Muk's reason. cut beats on a kind=trend project also needs the pin (no_pin =
    a logged reason to skip it)."""
    ok, text = service.trend(action, project, refs, clips, bed, over_cap)
    return text if ok else "FAIL\n" + text


@mcp.tool()
@_guard
def dayx(action: str, target: str, force: bool = False, no_llm: bool = False, fresh: bool = False,
         search: bool = False, max_usd: float | None = None, seconds: str = "30-60", hook: str = "") -> str:
    """"Day X of making Y" series: Muk's multi-device recordings (voice mic, iPad, face cam, laptop) in one day folder
    -> a synced, editorially cut 9:16 reel (docs/production/dayx.md). target = the local day folder or its Drive path
    making-<y>/day-<NN>. action: run (everything below in order), ingest (which file is which device/take; guesses
    marked for Muk), sync (3-clap + GCC-PHAT offsets, drift, confidence, a 2x2 check mosaic), transcribe (Whisper on
    the voice; takes the GPU lock), cut (editorial plan by the LLM within max_usd; no_llm keeps every clean line;
    fresh re-plans, else recorded retakes are slotted into the existing plan), angle (layout per beat), source (b-roll
    list; search = Muk's indexed footage), retakes (dayx_retakes.md: line, devices, framing, slate), render (preview
    with centred captions), pull (Drive -> local), deliver (outputs -> the Drive day folder, new versioned names), rig (a studio-rig session
    folder: leak-gated casts + telemetry + board on the session clock -> rough 9:16 preview; hook = beat-1 caption)."""
    conn, settings = _open()
    ok, text = service.dayx(conn, settings, action, target, force, no_llm, fresh, search, max_usd, seconds,
                            hook=hook)
    return text if ok else "FAIL\n" + text


@mcp.tool()
@_guard
def series(action: str, cut: str, ep: int | None = None, target: str = "", no_llm: bool = False,
           keyword: str = "") -> str:
    """A Day N series cut. action review: six checks into <cut>.review.md beside the cut (hook by 1.5 s, length,
    captions in the 9:16 safe area and readable muted, banner/chip, and the strict ones: every on-screen number has a
    revealed/baseline ledger row or session row, and the leak gate passed); FAIL first line on a strict failure.
    action pack: ready-to-post folder (cut, caption with hook + keyword, hashtags, receipts-checked hooks) for a cut
    whose newest review passed the strict checks. target = lo-hi seconds; no_llm skips the cheap-model notes."""
    _, settings = _open()
    ok, text = service.series(settings, action, cut, ep, target, no_llm, keyword)
    return text if ok else "FAIL\n" + text


@mcp.tool()
@_guard
def demo(action: str, target: str, out: str | None = None, camera: str | None = None, audio: bool = True) -> str:
    """Record a real local site as a polished demo: human-like cursor, typing with rhythm and fixed typos, a soft
    camera that leads the eye, on a virtual clock so slow pages and dropped frames never show. action `record`
    (target = demo script YAML/JSON, out = .mp4), `compose` (target = a .take folder, re-cut with `camera` JSON
    options), `check` (target = .mp4: freezes, jumps, camera jerk)."""
    return service.demo(action, target, out, camera, audio)


@mcp.tool()
@_guard
def worksim(action: str, spec: str, out: str, seconds: float = 14.0, start: float = 0.0, tail: float = 2.2,
            at: float = 0.6, keys_out: str | None = None, synth_keys: bool = False, caption: str | None = None) -> str:
    """codesweat: a human-looking screen recording of the work the caption is about, in the fitting tool (spec
    "scene": drawio, agents). action `still` (one frame), `render` (top video, keys when keys_out is set) or `reel`
    (out = a folder: stacked blank.mp4 + preview.mp4 with `caption`, G1 layout) or `layout` (spec = a drawio
    spec; places every box without overlaps, fewer lines through boxes; writes the placed spec JSON to `out` and
    returns the old-vs-new table)."""
    return service.worksim(action, spec, out, seconds, start, tail, at, keys_out,
                           None if synth_keys else service.WORKSIM_TYPING, caption)


@mcp.tool()
@_guard
def history(action: str = "show", grep: str | None = None, limit: int = 40, max_usd: float = 1.0,
            dry_run: bool = False, paperclip: bool = True) -> str:
    """Muk's past words to Wonhee (his chats and Paperclip comments). action: `show` pulls up raw turns (grep is a
    regex), `mine` digests new turns with a cheap model, `distill` has the analyst rewrite docs/taste/LEARNED.md."""
    conn, settings = _open()
    try:
        return service.history(conn, settings, action, grep, limit, max_usd, dry_run, paperclip)
    finally:
        conn.close()


@mcp.tool()
@_guard
def scout_ask(text: str, intent_id: int | None = None) -> str:
    """One compile turn of a trend-scout request. Returns questions, or a confirmation to answer with 'go'."""
    conn, settings = _open()
    try:
        r = service.ask(conn, settings, text, intent_id)
        return f"{r.message}\n[intent {r.intent_id}: {r.status}]"
    finally:
        conn.close()


@mcp.tool()
@_guard
def scout_go(intent_id: int) -> str:
    """Run the scout for a confirmed intent; returns the shot list (or what went wrong)."""
    conn, settings = _open()
    try:
        return service.go(conn, settings, _deps(settings), intent_id)[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def scout_resume(run_id: int, from_stage: str, overrides: dict | None = None) -> str:
    """Re-run a scout from a stage; overrides may include cost_cap_usd."""
    conn, settings = _open()
    try:
        return service.resume(conn, settings, _deps(settings), run_id, from_stage, overrides or {})
    finally:
        conn.close()


@mcp.tool()
@_guard
def library_grab(urls: list[str], relation: str = "external") -> str:
    """Store Instagram reels by URL: metadata, a metric snapshot, the video and its analysis (cuts, transcript,
    keyframe paths you can look at). relation: ours | friend | external."""
    conn, settings = _open()
    try:
        return service.grab(conn, settings, _deps(settings), urls, relation)[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def scout_show_run(run_id: int) -> str:
    """Per-stage status, cost and flags of a run."""
    conn, settings = _open()
    try:
        return service.show_run(conn, run_id, settings.media_dir)
    finally:
        conn.close()


@mcp.tool()
@_guard
def nodes_list(name: str | None = None) -> str:
    """The building blocks of a chain: each node's name, input and output ports (with types) and what it does.
    With name: that one node's ports and its params JSON schema (what node_run / chain_run accept)."""
    from wonhee.nodes import registry
    if name is not None:
        if name not in registry.all_nodes():
            raise ValueError(f"unknown node '{name}'; call nodes_list() with no name to see them")
        n = registry.get(name)
        return "\n".join([f"{n.name} (v{n.version}): {n.doc}",
                          "inputs:  " + (", ".join(f"{k}:{v}" for k, v in n.inputs.items()) or "-"),
                          "outputs: " + ", ".join(f"{k}:{v}" for k, v in n.outputs.items()),
                          "params (JSON schema):", json.dumps(n.params.model_json_schema(), indent=2)])
    lines = []
    for n in registry.all_nodes().values():
        ins = ", ".join(f"{k}:{v}" for k, v in n.inputs.items()) or "-"
        outs = ", ".join(f"{k}:{v}" for k, v in n.outputs.items())
        lines.append(f"{n.name}  [{ins} -> {outs}]  {n.doc}")
    return "\n".join(lines)


@mcp.tool()
@_guard
def node_usage(since: str | None = None, project: str | None = None) -> str:
    """Which nodes ran, how often (runs, steps, ok, failed, cache hits), when last, for which projects; plus the
    registered nodes that never ran. since = YYYY-MM-DD; project = a substring of the project title."""
    conn, _ = _open()
    try:
        return service.node_usage(conn, since, project)
    finally:
        conn.close()


@mcp.tool()
@_guard
def node_run(node: str, inputs: dict, params: dict | None = None, wait: bool = True, no_cache: bool = False) -> str:
    """Run one node. inputs: port -> content:<id> | blob sha | local file path. wait=False returns a run id at once
    (check with chain_show). no_cache=True re-runs instead of reusing a cached result."""
    inputs = {k: _ref(v) for k, v in inputs.items()}
    if node == 'drive_download' and params and 'dest' in params:
        params = {**params, 'dest': str(_out_path(params['dest']))}
    conn, settings = _open()
    try:
        return service.node_run(conn, settings, _deps(settings), node, inputs, params or {}, wait,
                               no_cache=no_cache)[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def chain_run(chain: list | dict, wait: bool = True, no_cache: bool = False) -> str:
    """Run a chain: a list of {id, node, in: {port: "<id>.<port>" | ref | path}, params, cache}, or
    {nodes: [...], cost_cap_usd, no_cache}. no_cache=True skips the cache for every node. The whole chain is validated first and nothing runs if it is invalid.
    wait=False returns a run id at once (check with chain_show)."""
    for n in chain if isinstance(chain, list) else (chain.get("nodes") or []) if isinstance(chain, dict) else []:
        if isinstance(n, dict) and n.get('node') == 'drive_download' and 'dest' in (n.get('params') or {}):
            n['params'] = {**n['params'], 'dest': str(_out_path(n['params']['dest']))}
        if isinstance(n, dict) and isinstance(n.get("in"), dict):
            n["in"] = {k: _ref(v) for k, v in n["in"].items()}
    conn, settings = _open()
    try:
        return service.chain_run(conn, settings, _deps(settings), chain, wait=wait, no_cache=no_cache)[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def larp(task: str, image: str | None = None, video: str | None = None, pick: int | None = None,
         engine: str = "remote", register: list[str] | None = None) -> str:
    """Frame any mundane task as a professional moment (LinkedIn announcement, founder update, earnings call, ...):
    on-screen lines, captions, hashtags, the fitting text preset / look, and the shot to capture. With an image or
    video (path or sha), also render the chosen line onto it. engine="local" uses the on-box model ($0). register: ask for specific registers, e.g.
    ["linkedin_announcement", "earnings_call"]."""
    image, video = (_ref(image) if image else image), (_ref(video) if video else video)
    conn, settings = _open()
    try:
        return service.larp(conn, settings, _deps(settings), task, image=image, video=video, pick=pick, engine=engine,
                             registers=register or None)
    finally:
        conn.close()


@mcp.tool()
@_guard
def dottitle(text: str, out: str, box: str = "992x152", colour: str = "#ffffff", dot: float = 0.8,
             letter_spacing: int = 1, word_gap: int = 3, align: str = "center", shape: str = "round",
             background: str | None = None) -> str:
    """Dotted title: `text` drawn as equal dots whose ink fills `box` (WxH px) on the side that limits it, written
    to PNG `out` (transparent unless `background`). `dot` is the dot size as a fraction of the pitch; spacing is in
    dot columns. Same engine as the compose `dottitle` layer and the `dots-title` art effect. Never publishes."""
    return service.dot_title(text, out, box=box, colour=colour, dot=dot, letter_spacing=letter_spacing,
                             word_gap=word_gap, align=align, shape=shape, background=background)[1]


@mcp.tool()
@_guard
def photobash(images: list[str], out: str, spec: str | None = None, style: str = "film", seed: int = 0,
              size: str = "1080x1350") -> str:
    """Photobash: layer several photos (masks, blend modes, art effects, a finishing stack) into one picture `out`.
    `style` dream | noir | print | glitch | film draws a seeded plan; `spec` is a JSON file for full control. The
    resolved spec is written to `<out>.json`. Usage: docs/production/photobash.md. Never publishes."""
    ok, text = service.photobash(images, out, spec=spec, style=style, seed=seed, size=size)
    return text


@mcp.tool()
@_guard
def photobash_scene(action: str, target: str | None = None, out: str | None = None, model: str = "birefnet-lite",
                    sheet: bool = True) -> str:
    """Realistic photobash: make a cut-out look shot in another photo. action `cutout` (target = image: RGBA png with
    a refined, decontaminated edge; `model` birefnet-lite | birefnet | object | person | text:<what>), `scene`
    (target = spec .toml/.json: plate + layers with placement, harmony, shadow; a clip plate makes a clip), `check`
    (target = spec: naive vs full, measured checks, before/after sheet at `out`), `bench` (the CC0 benchmark),
    `example` (write a commented spec to `out`). Usage: docs/production/photobash.md. Never publishes."""
    tgt = str(_in_path(target)) if target else None
    dest = str(_out_path(out)) if out else None
    ok, text = service.photobash_scene(get_settings(), action, tgt, dest, model=model, sheet=sheet)
    return text


@mcp.tool()
@_guard
def readme(action: str, spec: str | None = None, only: list[str] | None = None, out: str | None = None,
           images: list[str] | None = None) -> str:
    """README presentation assets in one identity. action `build` (spec = readme.json: hero.jpg with the proof
    number, diagram.svg nested architecture, curve.gif, demo.gif next to it; `only` picks some), `sheet` (images ->
    out JPEG contact sheet), `shot` (spec = README.md, out = folder: desktop + phone screenshots),
    `example` (a starter readme.json). Usage: docs/production/readme-kit.md."""
    ok, text = service.readme(action, str(_in_path(spec)) if spec else None, only=only,
                              out=str(_in_path(out)) if out else None,
                              images=[str(_in_path(i)) for i in images] if images else None)
    return text


@mcp.tool()
@_guard
def recolor(action: str, src: str | None = None, out: str | None = None, ref: str | None = None,
            colors: list[str] | None = None, k: int = 5, strength: float = 1.0, keep_luma: float = 0.45,
            keep_chroma: float = 0.25, at: list[float] | None = None, cube: str | None = None, seed: int = 0) -> str:
    """Palette recolor. action `palette` (src = picture: its k colours as JSON), `image` / `video` (regrade src into
    the palette of `ref` or hex `colors`, write `out`), `reel` (src = spec.json: the palette-pull demo reel, 9:16;
    with `at` = seconds it writes storyboard stills instead), `example` (a starter reel spec). Usage:
    docs/production/recolor.md."""
    ok, text = service.recolor(action, src, out, ref=ref, colors=colors, k=min(max(k, 2), 8), strength=strength,
                               keep_luma=keep_luma, keep_chroma=keep_chroma, at=at, cube=cube, seed=seed)
    return text


@mcp.tool()
@_guard
def darkroom(action: str, photo: str | None = None, name: str = "main", folder: str | None = None,
            changes: dict | None = None, force: bool = False, by: str = "agent", why: str = "",
            ratio: str | None = None, at: list[float] | None = None, zoom: float = 1.0, crop_name: str | None = None,
            long: int | None = None, out: str | None = None, path: str | None = None, to: int | None = None) -> str:
    """Raw photos into primes and crops: the same edit files the slider page (`wonhee darkroom serve`) reads and
    writes, so work passes between an agent and Muk at any point.

    `open` (photo): size, meta, current sliders, edit names, history. `edits` (photo): every edit of this photo.
    `new` (photo, name): another edit, starting blank. `set` (photo, changes): apply slider changes and save a new
    version — keys like `exposure`, `mixer.orange.sat`, `grade.shadows.hue`, `curve` ("0,0;0.3,0.2;1,1"),
    `mask.sky.exposure`, `mono`, `filter`, `lens`; a value like "+=5" moves from where it is; refused on a slider a
    person locked unless `force`. `preview` (photo, out, long): render the current edit to a JPEG. `check` (photo):
    damage against the unedited photo, and sliders further than Muk's own edits usually go. `prime` (photo): the
    full frame, full size, into primes/. `crop` (photo, ratio, at, zoom, crop_name, long): a crop box saved and
    exported into crops/. `origin` (path): where a prime or crop came from. `undo` (photo, to): back a version.
    Usage: docs/production/darkroom.md, the contract: docs/specs/2026-12-26-darkroom-design.md."""
    ok, text = service.darkroom(action, str(_in_path(photo)) if photo else None, name=name,
                               folder=str(_in_path(folder)) if folder else None, changes=changes, force=force, by=by,
                               why=why, ratio=ratio, at=at, zoom=zoom, crop_name=crop_name, long=long,
                               out=str(_out_path(out)) if out else None, path=str(_in_path(path)) if path else None, to=to)
    return text


@mcp.tool()
@_guard
def wrapped(spec: str | None = None, example: str | None = None, video: bool = False, seconds: float = 6.0,
            out: str | None = None, post: bool = False) -> str:
    """Wrapped-style 1080x1920 story cards with any picture and text. spec: path to a JSON card (or list of cards);
    example: "profile", "stats", "songs" or "artist" returns a starter spec. Writes PNGs (and .mp4 loops with video) into out
    (default: out/ beside the spec) and returns their paths. post: also a 4:5 feed version of each card."""
    ok, text = service.wrapped(get_settings(), spec, example=example, video=video,
                               seconds=min(max(seconds, 1.0), 30.0), out=out, post=post)
    return text


@mcp.tool()
@_guard
def board(spec: str | None = None, example: str | None = None, out: str | None = None, style: str | None = None) -> str:
    """Board carousel slides (title in the middle, tilted cards with captions; looks: elegant, chaos, y2k, techpunk, swiss, win98).
    spec: path to a JSON deck; example: a look's name returns a starter deck. style: re-render the deck in another look.
    Writes one PNG per slide, sheet.png and check.json (the measured review) into out (default: out/ beside the deck)
    and returns the paths plus each slide's check. Read docs/playbooks/board.md before writing a deck."""
    ok, text = service.board(get_settings(), spec, example=example, out=out, style=style)
    return text if ok else "CHECK FAILED (fix the deck and re-render)\n" + text


@mcp.tool()
@_guard
def stills(action: str, spec: str | None = None, out: str | None = None, preset: list[str] | None = None,
          script: str | None = None) -> str:
    """Movie stills (AUT-614): flexible subtitles, frames, Y2K overlays and film looks from Muk's own photos.
    action: example (spec optional; a starter set, or 'list' in preset for every preset name), render (spec:
    a JSON file; writes one PNG per slide, sheet.jpg and check.json into out, default out/ beside the spec),
    check (spec: a JSON file to render-then-check, or an already-rendered folder to re-summarise). preset:
    'kind/name' tokens patching the set-level defaults (frame/white look/vhs-tape text/yellow-narrow), repeatable.
    script: approved subtitle lines (text file); differing slide text fails. carousel (spec = folder of finished
    slides from any tool): same size, 1080+ wide, writes edges.jpg.
    Read docs/playbooks/movie-stills.md before writing a spec (how to choose a look, frame and text for a photo)."""
    ok, text = service.stills(get_settings(), action, spec, out=out, preset=preset, script=script)
    return text if ok else "CHECK FAILED (fix the spec and re-render)\n" + text


@mcp.tool()
@_guard
def corpus(action: str, format: str | None = None, niche: str | None = None) -> str:
    """The niche corpus. action: status (agent-hours, queue depth, posts, spend), prior (format's median plays with
    n, outlier ratio and fresh_evidence for a content card; give format), rank (rebuild medians, priors, cards and
    the scatter page). Pulls and the work lanes run on timers, not from here."""
    if action not in ("status", "prior", "rank", "page"):
        return "action must be status, prior, rank or page"
    ok, text = service.corpus(get_settings(), action, niche=niche, fmt=format)
    return text


@mcp.tool()
@_guard
def sponge(action: str, sources: list[str] | None = None, ids: list[str] | None = None, tag: str = "",
           deep: bool = False, note: str = "", max_usd: float = 1.0, engine: str = "auto",
           notes: list[str] | None = None, words: bool = True, limit: int | None = None, redo: bool = False) -> str:
    """The sponge: distill inspo into Wonhee recipes. action: add (sources = files, folders, reel URLs; deep = full
    two-pass study; note = what Muk said), run (1 fps sheets + a card per item: idea, aesthetic, edit, remake steps,
    audience block, capability gaps; max_usd caps the run, engine auto|flash|intern), show (ids for full cards),
    rollup (data/sponge/BACKLOG.md + data/brief/sponge.md for ideate)."""
    ok, text = service.sponge(get_settings(), action, sources, ids=ids, tag=tag, deep=deep, note=note,
                              max_usd=max_usd, engine=engine, notes=notes, words=words, limit=limit, redo=redo)
    return text if ok else "PROBLEMS\n" + text


@mcp.tool()
@_guard
def illustrate(action: str, target: str, out: str | None = None, context: str = "", handle: str = "",
               preview: bool = False, music: str | None = None, look: str = "default",
               tiers: list[str] | None = None, cta: str = "") -> str:
    """Illustrate a talking clip: a picture for every named thing, one-word captions, varied layouts. action: draft
    (target = the clip; writes words.json + plan.json, the free intern picks cues), fill (target = plan.json; collect
    pictures), render (plan.json -> illustrated.mp4 + sheet.jpg + report.json), run (all). Edit plan.json between
    steps: cues have word, layout (card|stack|band|full|split|pip|credit|top|eq|plot|title|tier), query, image,
    motion, flash, label, tex, plot, highlight, tier. look=explainer: pictures above the head, equations, yellow
    keyword titles, bold sans captions; tiers: tier board rows (top first); cta: end line like 'Comment "MATH"'."""
    ok, text = service.illustrate(get_settings(), action, target, out=out, context=context, handle=handle,
                                  preview=preview, music=music, look=look, tiers=tiers, cta=cta)
    return text if ok else "PROBLEMS\n" + text


@mcp.tool()
@_guard
def collect(queries: list[str] | None = None, n: int = 4, kind: str = "photo", shot: list[str] | None = None,
            out: str | None = None, rank: bool = True, dark: bool = False) -> str:
    """Collect pictures for an edit: one free image search per query (kind photo|logo|screenshot), keeps n good,
    de-duplicated pictures ranked by SigLIP match, with provenance.json; shot = page URLs to screenshot."""
    ok, text = service.collect(get_settings(), queries or [], out=out, n=n, kind=kind, shot=shot, rank=rank,
                               dark=dark)
    return text if ok else "PROBLEMS\n" + text


@mcp.tool()
@_guard
def picmerge(series: str = "smiley", levels: int = 11, n: int = 4, seed: int = 0, max_steps: int = 5000,
             tries: int = 20, seconds: float = 7.0, ramp: bool = False, out: str | None = None) -> str:
    """Picmerge: a bot plays 2048 with pictures (series "smiley" or a folder of ordered images) to the top level and the
    replay is rendered to a 9:16 video. Writes picmerge-<seed>.mp4 and game.json into out (default data/picmerge/<date>/)."""
    ok, text = service.picmerge(get_settings(), series=series, levels=min(max(levels, 2), 16), n=min(max(n, 2), 8),
                                seed=seed, max_steps=max_steps, tries=min(max(tries, 1), 100),
                                seconds=min(max(seconds, 2.0), 60.0), out=out, ramp=ramp)
    return text


@mcp.tool()
@_guard
def slop_next(n: int = 2, engine: str = "local") -> str:
    """GitHub slop: pick N unseen public repos, have a model write the voice lines (engine local|remote), render a
    credited 4:5 card set for each into data/slop/<date>/. Returns the output folders."""
    conn, settings = _open()
    try:
        return service.slop_next(conn, settings, _deps(settings), min(max(n, 1), 10), engine)[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def slop_pick(repo: str | None = None) -> str:
    """GitHub slop, agent path step 1: pick one unseen public repo (or repo="owner/name") and return its dossier JSON.
    Write a script from it (hook, what, why, roast, caption, hashtags; no invented facts), then call slop_render."""
    conn, settings = _open()
    try:
        return service.slop_pick(conn, settings, _deps(settings), repo)[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def slop_render(dossier: str, script: dict) -> str:
    """GitHub slop, agent path step 2: render the card set. dossier: "owner/name" from slop_pick (or a dossier file
    path); script: {hook <=9 words, what <=24, why <=24, roast <=16, caption <=300 chars, hashtags <=6 without #}."""
    import re
    ref = dossier if re.fullmatch(r"[\w.-]+/[\w.-]+", dossier) and not Path(dossier).exists() else _ref(dossier)
    conn, settings = _open()
    try:
        return service.slop_render(conn, settings, _deps(settings), ref, json.dumps(script))[1]
    finally:
        conn.close()


@mcp.tool()
@_guard
def postgame_add(snapshot: str, dry_run: bool = False, force: bool = False) -> str:
    """Write one Instagram "Reel insights" snapshot into its post-game analysis (docs/postgame/<slug>.md) and the
    registry. `snapshot` is the JSON text (shape: the example from `postgame_schema`) that the caller already read off
    the screenshots; unreadable numbers are null, never guessed. Computes rates and deltas against the previous snapshot
    and refuses to write when the numbers contradict each other (force overrides). It does not write PGA section 3
    (why it worked): that needs judgement."""
    return service.postgame_add(snapshot, None, dry_run, force)


@mcp.tool()
@_guard
def postgame_ingest(slug: str, posted: str, images: list[str], taken: str | None = None, clip_seconds: float | None = None,
                    dry_run: bool = False, force: bool = False) -> str:
    """Screenshots in, post-game numbers out. `images` are file paths on this machine to the Instagram Reel insights
    screenshots (Overview, Engagement, Audience; any order). wonhee reads them with its own vision model (one paid call,
    about a cent), checks the numbers against each other, then writes the PGA like `postgame_add`. Use this when the
    caller cannot or should not read the images itself. `slug` is the PGA file stem, `posted` the post date."""
    conn, settings = _open()
    try:
        return service.postgame_ingest(conn, settings, images, slug, posted, taken, clip_seconds, dry_run, force)
    finally:
        conn.close()


@mcp.tool()
@_guard
def card_check(paths: list[str]) -> str:
    """Run the audience-block contract's hard gates on content card JSON files (docs/audience/README.md § 7):
    one fear, a real cure for pressure_cure, checked and sourced claims, Muk's signoff before approval, our own
    pixels/caption/edit, the move graded on its own signal, a complete serial block, the 1-in-3 pressure_cure cap and
    serial continuity. Gates reject, they don't warn; the report ends with the two gates only Muk can judge."""
    text, ok = service.card_check([str(_in_path(p)) for p in paths])
    return ("PASS\n" if ok else "REJECTED\n") + text


@mcp.tool()
@_guard
def card_morning(day: str | None = None, push: bool = True, engine: str = "flash") -> str:
    """Draft the day's 3 reel cards from the hot list (X velocity, scout picks) and the corpus top decile, remonbiz
    template with 3 hook variants each; receipts point only at real sources or say "receipt needed". Writes
    data/reel-cards/<day>/ and pushes to Drive reel-cards/<day>. Never posts."""
    ok, text = service.cards_morning(get_settings(), day=day, push=push, engine=engine)
    return text


@mcp.tool()
@_guard
def stage(action: str, slug: str = "", core: str = "", card: str = "", state: str = "brief") -> str:
    """Drive content/stage: action `new` writes stage/<slug>/brief.md for core counter|consumer|ladder|research
    (+ notes.md, review.md); `board` regenerates stage/BOARD.md. Staging only: never renders or posts."""
    if action == "new":
        return service.stage_new(get_settings(), slug, core, card=card, state=state)
    if action == "board":
        return service.stage_board(get_settings())
    raise ValueError("action: new | board")


@mcp.tool()
@_guard
def card_schema() -> str:
    """The content card's JSON Schema 2020-12 (audience block, serial, credibility, originality, fresh evidence)."""
    return service.card_schema()


@mcp.tool()
@_guard
def ready(push: bool = True, repredict: bool = False) -> str:
    """Build today's ready-to-post pack (Drive content/ready-to-post/<date>/: files, caption, hashtags, slot, prediction
    per finished unposted item). Never posts anything; Muk posts by hand."""
    return service.ready(get_settings(), push=push, repredict=repredict)


@mcp.tool()
@_guard
def ready_score(item: str, snapshot: str) -> str:
    """Score a ready-pack prediction from a postgame snapshot (JSON text or a postgame slug with stored snapshots)."""
    return service.ready_score(get_settings(), item, snapshot)


@mcp.tool()
@_guard
def card_score(path: str, card_id: str | None = None, posted_at: str = "", reach: int | None = None,
               sends: int | None = None, saves: int | None = None, follows: int | None = None,
               keyword_comments: int | None = None, profile_visits: int | None = None, notes: str = "",
               dry_run: bool = False) -> str:
    """Write a card's prediction-ledger row. Before posting (no actuals) it records the prediction; after posting it
    scores the target signal only (prediction_error = actual - predicted). Unknown numbers stay null."""
    return service.card_score(get_settings(), str(_in_path(path)), card_id, posted_at, reach, sends, saves, follows,
                              keyword_comments, profile_visits, notes, dry_run)


@mcp.tool()
@_guard
def postgame_schema() -> str:
    """The JSON shape postgame_add takes, as an example snapshot."""
    return service.postgame_schema()


@mcp.tool()
@_guard
def inspire(content_ids: list[int] | None = None, since: str | None = None, relation: str | None = None) -> str:
    """Tear down stored inspiration posts (cached per post; ~$0.001 each, translation on-box) and write a report:
    formats, text/footage coupling, what to build, best to replicate, a shoot list and a line bank."""
    conn, settings = _open()
    try:
        return service.inspire(conn, settings, _deps(settings), content_ids, since, relation)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def ideate(n: int = 20, focus: str | None = None, engine: str = "remote", content_ids: list[int] | None = None,
           since: str | None = None) -> str:
    """Ideas for posts to make and the b-roll plates to film, from saved inspiration posts (teardowns, cached) and
    the creator's own brief (data/brief/*.md). Each idea cites its sources and is tagged inspiration / own / blend /
    new; plates are ranked by how many ideas they serve. engine="local" uses the on-box model ($0)."""
    conn, settings = _open()
    try:
        return service.ideate(conn, settings, _deps(settings), n=n, focus=focus, engine=engine,
                              content_ids=content_ids, since=since)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def vibe(like: list[str], photos: list[str] | None = None, name: str = "look", engine: str = "local",
         guide: bool = True, guide_engine: str = "remote", set: dict | None = None) -> str:
    """Learn a photographic look from references (folders, image files or content:<id> posts; reels give their
    keyframes), write a shooting guide for it (remote vision, ~$0.003, guide=False skips), and edit each photo
    toward it: a vision model picks clamped knobs (engine local = $0), the edit is deterministic (tone and
    per-band colour match, subject mask, fisheye / blur / bloom / vignette / grain). No image generation.
    guide_engine: remote | local, who writes the guide. set: force edit knobs, e.g. {"fisheye": 0.6}."""
    like = [_ref(x) for x in like]
    photos = [_in_path(p) for p in photos or []]
    conn, settings = _open()
    try:
        return service.vibe(conn, settings, _deps(settings), like, photos, name=name,
                            engine=engine, guide=guide, guide_engine=guide_engine, overrides=set or {})[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def filter_make(description: str, photos: list[str], name: str, start: str | None = None, rounds: int = 3,
                engine: str = "local") -> str:
    """Make a photo filter from a description of a vibe ("late-summer film, a bit faded"), tune it on 1-3 photos
    (render, measure, a vision model scores before|after and moves a few clamped knobs) and save it by name for
    later. start = an existing pack or saved filter to tweak instead. engine local = $0. No image generation."""
    photos = [_in_path(p) for p in photos]
    conn, settings = _open()
    try:
        return service.filter_make(conn, settings, _deps(settings), description, photos,
                                   name=name, rounds=rounds, engine=engine, start=start)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def viz(kind: str, path: str | None = None, themes: list[str] | None = None, params: dict | None = None,
        then: str | None = None, name: str | None = None) -> str:
    """Picture from data. kind: depgraph | diskviz | history | wavegen. params: rev, include, exclude, focus, hops,
    chart, layout, title, size, ... (see nodes_list(name="viz_<kind>")). then: look=<preset> | filter=<name> |
    cutout=<kind>[:<background>]. themes default ["paper"]; ["paper", "dark"] for a light/dark pair."""
    folder = str(_in_path(path)) if path else None
    conn, settings = _open()
    try:
        return service.viz(conn, settings, _deps(settings), kind, folder, themes=tuple(themes or ["paper"]),
                           params=params, then=then, name=name)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def reel(video: str, style: str, title: str | None = None, cta: str | None = None, items: list[str] | None = None,
         insets: list[str] | None = None, set: dict | None = None) -> str:
    """Make a reel from a talking clip (path) in a style (see reel_styles): speech_subs then compose_video with the
    style's template, one encode, pauses trimmed in the talking-head styles. title / cta / items (list entries,
    scrapbook chapters or lecture theses) / insets (image paths) fill the style's slots; set overrides any slot or
    tighten, encoder, quality, look, engine, name. The lecture style writes its own slots with the larp lecture register
    (local model). Writes <data home>/reels/<date>/<name>/ with the mp4 and report.md; returns the path."""
    conn, settings = _open()
    try:
        return service.reel(conn, settings, _deps(settings), str(_in_path(video)), style, title=title, cta=cta,
                            items=items, insets=[str(_in_path(p)) for p in insets or []] or None, overrides=set)
    finally:
        conn.close()


@mcp.tool()
@_guard
def reel_styles() -> str:
    """The reel styles `reel` can make, one line each."""
    return service.reel_styles()


@mcp.tool()
@_guard
def publish_muksite(image: str, slug: str, name: str, caption: str, alt: str, dark: str | None = None,
                    size: str = "hero", fit: str = "partial", overwrite: bool = False) -> str:
    """Upload a finished still (ref or file, plus an optional dark twin) to muksite's PUBLIC image storage under
    projects/<slug>/<name>; returns the YAML photos: entry. Only call this when the user asked to publish."""
    conn, settings = _open()
    try:
        return service.publish_muksite(conn, settings, _deps(settings), _ref(image), slug=slug, name=name,
                                       caption=caption, alt=alt, dark=_ref(dark) if dark else None, size=size,
                                       fit=fit, overwrite=overwrite)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def filter_apply(name: str, photos: list[str] | None = None, intensity: float | None = None) -> str:
    """Apply a pack or saved filter to photos (intensity 0..2; default is your usual for that filter, else 1).
    With no photos, lists the pack and saved filters."""
    photos = [_in_path(p) for p in photos or []]
    conn, settings = _open()
    try:
        if not photos:
            return service.filter_list(settings)
        return service.filter_apply(conn, settings, _deps(settings), name, photos,
                                    intensity=intensity)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def filter_show(name: str, cube: bool = False) -> str:
    """One filter's knobs and history (a pack or saved filter). cube=True also writes its colour part as a .cube LUT
    (CapCut, VN, Lightroom, Resolve) under the wonhee data home and returns its path."""
    conn, settings = _open()
    try:
        out = None
        if cube:
            out = _out_path(str(settings.home / "filters" / "cube" / f"{name}.cube"))
        return service.filter_show(settings, name, cube=out)
    finally:
        conn.close()


@mcp.tool()
@_guard
def filter_calibrate(photos: list[str], n: int = 40, engine: str = "local") -> str:
    """Measure which filter knobs the reviewer model can see (move one knob, show before|after, ask which moved);
    `filter_make` then hides the knobs it cannot see from the reviewer. Writes <data home>/filters/_calibration.json.
    engine local = $0."""
    paths = [_in_path(p) for p in photos]
    conn, settings = _open()
    try:
        return service.filter_calibrate(conn, settings, _deps(settings), paths, n=n, engine=engine)[0]
    finally:
        conn.close()


@mcp.tool()
@_guard
def track(video: str, prompt: str = "", box: list[float] | None = None, start: float = 0.0,
          dur: float | None = None, out: str | None = None) -> str:
    """Follow a subject through a clip on the GPU (SAM 2.1 video): writes mask.mp4 (white = subject) and track.json
    (box per frame). prompt: what to follow ('person', 'white plate'); or box: first-frame x1,y1,x2,y2 in source
    pixels. For text behind a subject, a subject-only grade, a tracked blur or a sticker that follows."""
    settings = get_settings()
    return service.track(settings, _in_path(video), prompt=prompt or None, box=box, start=start, dur=dur,
                         out=_out_path(out) if out else None)


@mcp.tool()
@_guard
def make_reel(format: str, spec: str | None = None, out: str | None = None, final: bool = False,
              plan: bool = False) -> str:
    """Build a reel of one kind (a format under wonhee/formats) from a short spec. format "list" names the kinds; a
    format with no spec returns its README (the joke shape it serves and its keys). spec is a JSON object as a string,
    or a path to a JSON file. Renders a 540 px draft unless final. Writes the timeline JSON it rendered beside the mp4.
    format "timeline" renders a raw timeline spec; with plan, it only resolves times and returns the ffmpeg command."""
    import json as _json
    conn, _s = _open()
    try:
        return _make(format, spec, out, final, plan, conn, _json)
    finally:
        conn.close()


def _make(format, spec, out, final, plan, conn, _json):
    if spec and spec.lstrip().startswith("{"):
        sp = _json.loads(spec)
        dest = _out_path(out) if out else None
        if dest is None:
            raise ValueError("out (a folder under the wonhee data home) is required with an inline spec")
        return service.make(format, sp, out_dir=dest, final=final, plan=plan, conn=conn)
    return service.make(format, _in_path(spec) if spec else None, out_dir=_out_path(out) if out else None, final=final,
                        plan=plan, conn=conn)


@mcp.tool()
@_guard
def fruitface(face: str, object: str, box: list[float], ref: float, obj_start: float = 0.0,
              obj_dur: float | None = None, obj_speed: float = 1.0, face_start: float = 0.0, dur: float | None = None,
              params: dict | None = None, out: str | None = None, name: str = "fruitface",
              voice_pitch: float = 0.0, voice_formant: str = "preserved") -> str:
    """Put a person's real eyes and mouth on an object (talking fruit / mug) on the CPU. face: a mostly-still face
    clip; object: the object clip (handheld is fine); box: x1,y1,x2,y2 around the object on the reference frame at
    1080-wide pixels; ref: that frame's time (s) in the object clip. obj_start/obj_dur pick the stretch where the
    object is in shot (ping-pongs if the face clip is longer), obj_speed 0.5 plays it at half speed. params: overrides
    of fruitface.Params (eye_y, eye_gap, mouth_y, eye_gain, mouth_gain, feather, tint, texture, dx, dy, ...).
    voice_pitch: semitones to raise the voice with its timing kept (+9..+12 = the talking-fruit voice);
    voice_formant: preserved (high but mouth-like) or shifted (sped-up chipmunk timbre).
    Writes <name>.mp4, <name>_sbs.mp4, <name>_ledger.csv (one row per frame) and <name>_report.json."""
    settings = get_settings()
    params = {**(params or {}), **({"voice_pitch": voice_pitch, "voice_formant": voice_formant} if voice_pitch else {})}
    return service.fruitface(settings, _in_path(face), _in_path(object), box=box, ref=ref, obj_start=obj_start,
                             obj_dur=obj_dur, obj_speed=obj_speed, face_start=face_start, dur=dur, params=params or None,
                             out=_out_path(out) if out else None, name=name)


@mcp.tool()
@_guard
def assure_cut(action: str, path: str) -> str:
    """Assurance-pyramid checks on a cut ($0, measured). action "timeline" (before render): every asset exists, every
    time resolves, clips stay inside their sources and the cut, captions are readable and inside the cut, the canvas is
    a reel, and the spec's must_keep source ranges are all used. action "export" (after render): the file decodes
    clean, its length matches the timeline, and the review gates pass. path: a spec / render or a project folder.
    ASSURE-ASK / ASSURE-DECIDE lines are what the numbers can't settle: a reviewer question, an owner decision."""
    text, _ = service.assure(action, _in_path(path))
    return text


@mcp.tool()
@_guard
def check_reel(file: str, out: str | None = None) -> str:
    """Automatic checks on a rendered reel ($0, measured): 1080x1920 / fps / length / codec; black (a black last frame
    flashes at the loop point), frozen and silent stretches; loudness and true peak; the loop seam (last frame vs
    first); burned text and a planned native caption inside Instagram's safe zones. Run on every draft before sending
    it to the owner; fix anything marked FAIL."""
    return service.check(_in_path(file), out_dir=_out_path(out) if out else None)


@mcp.tool()
@_guard
def depth(image: str, blur: float = 0.0, focus: float | None = None, out: str | None = None) -> str:
    """Depth map of a photo (Depth Anything V2 Small): <name>.depth.png, 16-bit, white = near. blur > 0 also writes
    <name>.lens.jpg, a fake shallow depth of field focused on the nearest subject (or focus, 0 far .. 1 near)."""
    settings = get_settings()
    return service.depth(settings, _in_path(image), blur=blur, focus=focus, out=_out_path(out) if out else None)


@mcp.tool()
@_guard
def fx_map(purpose: str | None = None, status: str | None = None) -> str:
    """The editing-technique catalog: techniques by status (built/partial/missing) and story purpose (hook, clarity,
    emphasis, hide-a-cut, polish), and which method upgrade (e.g. SAM 3.1) would improve the most techniques."""
    return service.fx_map(purpose, status)


@mcp.tool()
@_guard
def fx_why(technique: str) -> str:
    """A technique's chain of primitives (matte, track, words...) and the method behind each, with licences. Takes
    what a person would call it, e.g. "text behind me" or "app demo on phone"."""
    return service.fx_why(technique)


@mcp.tool()
@_guard
def fx_run(technique: str, clip: str, out: str, params: dict | None = None, matte: str | None = None) -> str:
    """Run a hook/clarity technique on a clip: text_behind, freeze_cutout, spotlight, loupe, callout, punch_in,
    screen_insert, stabilize_shot (params: strength 0..1), blur_follow. Needed primitives are bundled first (cached).
    Writes out + <out>.fx.json with pass/fail checks."""
    return service.fx_run(get_settings(), technique, _in_path(clip), _out_path(out), params, matte=matte)


@mcp.tool()
@_guard
def bundle(clip: str, need: str = "matte", prompts: list[str] | None = None, methods: dict | None = None,
           force: bool = False) -> str:
    """Measure a clip's primitives once: matte (one per prompt), face, words, beats, depth. Cached by content and
    method version, so a better method re-makes only its own output."""
    return service.bundle(get_settings(), _in_path(clip), need.split(","), prompts=prompts, methods=methods,
                          force=force)


@mcp.tool()
@_guard
def voice_check(text: str, kind: str = "") -> str:
    """Check a caption against the owner's voice rules before showing it (docs/production/voice.md; checkable lines
    by program). Read the whole page with voice_rules before writing captions."""
    return service.voice_check(text, kind=kind)


@mcp.tool()
@_guard
def voice_rules() -> str:
    """The owner's voice rules: every caption-writing step reads these first. Corrections become new lines here."""
    from wonhee.review import voice
    return voice.DOC.read_text(encoding="utf-8")


@mcp.tool()
@_guard
def joke_card(action: str, folder: str, fields: dict | None = None) -> str:
    """The joke card for a new post, agreed before any build. action: new (writes joke.json; fields fill what is
    known), check (missing fields, unknown format, a landing time the timeline can't resolve, voice rules on the
    caption), show (the card for the owner). Build only after the owner's OK."""
    return service.joke(action, _in_path(folder), fields)


@mcp.tool()
@_guard
def ideas(topic: str, n: int = 24, top: int = 5, out: str | None = None, model: str | None = None) -> str:
    """Idea matrix for a topic: n joke cards across the four kinds (trend, subvert, hook_explain, absurd) and the
    formats, ranked by a second model call against the owner's voice rules and past results; captions breaking a voice
    rule are marked down. Writes ideas.json and ideas.md. Paid: about $0.05-0.50. Show the top cards to the owner, then
    joke_card(new, folder, {"idea": "<ideas.json>:<n>"}) for the one they pick."""
    conn, s = _open()
    try:
        return service.ideas(conn, s, topic, n=n, top=top, out_dir=_out_path(out) if out else None, model=model)
    finally:
        conn.close()


@mcp.tool()
@_guard
def review_packet(file: str, out: str | None = None, watch: bool = False, intended: str | None = None) -> str:
    """The packet that goes to the owner with a draft: a contact sheet of frames at the timeline's events (each cut,
    caption on/off, the loop seam as a last/first pair), the checks, the viewer's read (watch=true runs it, about
    $0.001), what nobody checked, and a reply template. Writes <stem>.packet.png and .md; send both with the draft."""
    return service.packet(_in_path(file), out_dir=_out_path(out) if out else None, watch_too=watch, intended=intended)


@mcp.tool()
@_guard
def loop(file: str, length: float, earliest: float = 0.0, latest: float | None = None) -> str:
    """Find the in-point of a `length` s window of a take whose last frame matches its first and is still around both
    ends, so the Reels restart is invisible (pixels only, $0). Use it for POV-over-one-take reels and looping faces."""
    return service.loop(_in_path(file), length, earliest=earliest, latest=latest)


@mcp.tool()
@_guard
def watch(file: str, intended: str | None = None, context: str = "", out: str | None = None,
          model: str | None = None) -> str:
    """Have a cheap vision model (gemini flash-lite, ~$0.005) watch a draft as a scrolling stranger: what it sees,
    on-screen text and readability, the joke it gets and by when, dead stretches, the ending and loop, one fix. With
    intended, it then says whether the reel delivers that joke. Writes <stem>.watch.json. Its timestamps drift: check
    them on a contact sheet before acting on them. Run it on every draft before sending it to the owner."""
    return service.watch(_in_path(file), intended=intended, context=context,
                         out_dir=_out_path(out) if out else None, model=model)


@mcp.tool()
@_guard
def caption(file: str, text: str, style: str | None = None, mode: str | None = None, at: str = "auto",
            start: float = 0.0, end: float | None = None, out: str | None = None, preview: bool = False) -> str:
    """Plan a native Instagram caption the owner will type in the app: picks Classic (short line) or Modern (long
    jargon wall), the label mode for the background (plain_white, plain_black, label_white, label_black, outline) and
    the calmest place (top, upper, middle, lower) inside the safe zone, unless given. Writes <stem>.slot.json and
    <stem>.slot.png (frame with the preview drawn in the slot) next to the file or in out; preview=True also writes a
    540 px draft mp4 with the caption burned in. Use \\n in text for a forced line break."""
    src = _in_path(file)
    dest = _out_path(out) if out else None
    return service.caption(src, text.replace("\\n", "\n"), style=style, mode=mode, at=at, start=start, end=end,
                           out_dir=dest, preview=preview, models_dir=get_settings().home / "models")


@mcp.tool()
@_guard
def beats(file: str, out: str | None = None, window_start: float | None = None, window_end: float | None = None,
          bpm: float | None = None) -> str:
    """Measure a sound's beats, gaps (pre-drop silences) and drop candidates from the waveform, so cut and caption
    times come from measurement, never from a vision model's guess. Writes <stem>.beats.json and <stem>.beats.png (a
    strip: loudness, numbered beats, gaps shaded, drops in red) next to the file or in out (a folder under the
    wonhee data home); look at the png before trusting a drop. window_start/window_end: seconds treated as the
    song. bpm: known tempo for clips under ~6 s. For speech use word times (speech_subs), not beats."""
    src = _in_path(file)
    dest = _out_path(out) if out else None
    win = (window_start, window_end) if window_start is not None and window_end is not None else None
    return service.beats(src, out_dir=dest, window=win, bpm_hint=bpm)


@mcp.tool()
@_guard
def audio(file: str, preset: str = "voice", check: bool = False, isolate: bool = False,
          music_db: float | None = None, out: str | None = None, sync_with: str | None = None) -> str:
    """Measure a clip's audio (LUFS, true peak, range, speech-to-noise) and, unless check, clean it on the box:
    rumble cut, RNNoise denoise, compression, two-pass loudness to -14 LUFS / -1.5 dBTP. Writes <file>.clean.mp4,
    or out (a file path under the wonhee data home). preset: voice | mixed | music. isolate: GPU, split the voice
    from music / street noise first; music_db (with isolate): keep the music this many dB down, e.g. -15.
    sync_with: a second clip; only measure how many ms this file's audio trails that one's (limit 5), no cleaning."""
    src = _in_path(file)
    dest = _out_path(out) if out else None
    conn, settings = _open()
    try:
        return service.audio(conn, settings, _deps(settings), src, preset=preset, check_only=check, isolate=isolate,
                             music_db=music_db, dest=dest,
                             sync_with=_in_path(sync_with) if sync_with else None)
    finally:
        conn.close()


@mcp.tool()
@_guard
def shots(query: str = "", video: str = "", k: int = 8, find: str = "", moments: str = "", top: int = 40,
          labels: str = "") -> str:
    """Shot search over all indexed footage. With video: index that file first (cut into shots, SigLIP2 vector and
    tags per keyframe; needs the GPU group). With query: the k shots best matching a description, e.g.
    "bus at sunset", each with its keyframe path. With find: words against the written b-roll index of Drive content/
    ("train window night"): clips, what is in them, the best in/out seconds and a privacy flag; no GPU. Try find first.
    With moments: a folder of raw clips; returns the `top` best moments (clip, in, out, still, energy 1-5, why) and
    writes moments.json, shots.json (loads as `cut` shots) and contact sheets to a new folder; CPU only, originals are
    only read. `labels` is a file replacing the CLIP label list (one `label` or `label | weight` per line)."""
    conn, settings = _open()
    try:
        parts = []
        if find:
            parts.append(service.broll(settings, "find", find, k=k)[1])
        if moments:
            parts.append(service.shots_moments(settings, _in_path(moments), top=top, labels=labels or None))
        if video:
            parts.append(service.shots_index(conn, settings, _deps(settings), _in_path(video)))
        if query:
            parts.append(service.shots_search(conn, settings, query, k=k))
        return "\n\n".join(parts) or "error: give find, a query, a video or moments"
    finally:
        conn.close()


@mcp.tool()
@_guard
def workers() -> str:
    """Warm GPU workers and the job queue. A detached node_run whose chain needs the GPU goes to a live worker
    (models already loaded, no per-call load) and otherwise to a cold background process. Start one with
    `wonhee worker serve --lane cuda --preload whisper,mask`."""
    from wonhee import worker
    conn, _ = _open()
    try:
        return worker.status(conn)
    finally:
        conn.close()


@mcp.tool()
@_guard
def drive_download(url: str, dest: str) -> dict:
    """Download a public Google Drive file or folder into dest, preserving subfolders. Never overwrites files."""
    destination = _out_path(dest)
    conn, settings = _open()
    try:
        return service.drive_download(conn, settings, _deps(settings), url, destination)
    finally:
        conn.close()


@mcp.tool()
@_guard
def export(ref: str, dest: str) -> str:
    """Copy a stored result into a local folder for posting: a video or image (one file), an images manifest or
    content:<id> photo post (01.jpg, 02.jpg, ...). Returns the written paths."""
    out = _out_path(dest)
    conn, settings = _open()
    try:
        return "\n".join(str(p) for p in service.export(conn, settings, ref, out))
    finally:
        conn.close()


@mcp.tool()
@_guard
def chain_show(run_id: int) -> str:
    """Status, steps and final outputs (full file paths) of a chain run."""
    conn, settings = _open()
    try:
        return service.chain_show(conn, settings, run_id)
    finally:
        conn.close()



class _CreativeRoute(BaseModel):
    model_config = ConfigDict(extra='forbid')
    channel: Literal['telegram']
    chat_id: str = Field(min_length=1, max_length=64)
    owner_id: str = Field(min_length=1, max_length=128)
    message_id: int | None = None
    message_thread_id: int | None = None
    route_key: str = Field(min_length=1, max_length=256)


class _CreativeOrigin(BaseModel):
    version: Literal[1]
    project_id: int = Field(gt=0)
    request_id: str = Field(min_length=1, max_length=256)
    route: _CreativeRoute


def _creative_arguments(action: str, kwargs: dict, ctx: Context | None) -> dict:
    """Bind provenance and destination outside the model-controlled argument schema."""
    if ctx is None or ctx.request_context.meta is None:
        return kwargs
    meta = ctx.request_context.meta.model_dump(mode='json')
    if meta.get('wonhee') is None:
        return kwargs
    origin = _CreativeOrigin.model_validate(meta['wonhee'])
    route = origin.route.model_dump(mode='json')
    kwargs = dict(kwargs)
    if action in {'memory_remember', 'memory_correct', 'memory_forget', 'idea_save', 'idea_update','project_brief_save'}:
        source = dict(kwargs.get('source') or {})
        source.update({**route, 'request_id': origin.request_id, 'origin_project_id': origin.project_id})
        kwargs['source'] = source
    if action in {'memory_remember', 'memory_query', 'idea_save', 'make_submit', 'outbox_add', 'inbox_add'}:
        if kwargs.get('scope') == 'creator':
            kwargs['project_id'] = None
        elif kwargs.get('project_id') is None:
            kwargs['project_id'] = origin.project_id
    if action=='project_show' and kwargs.get('project_id') is None and kwargs.get('route_key') is None:
        kwargs['project_id']=origin.project_id
    if action in {'stagecraft_build','stagecraft_submit', 'stagecraft_show', 'stagecraft_review', 'stagecraft_retry','stagecraft_list','stagecraft_benchmarks','stagecraft_dataset','project_brief_save'}:
        kwargs['project_id'] = origin.project_id
    if action in {'make_submit', 'outbox_add', 'stagecraft_submit','stagecraft_build','stagecraft_dataset'}:
        kwargs['route'] = route
    if action in {'make_submit', 'stagecraft_submit','stagecraft_build','stagecraft_dataset'}:
        kwargs['request_key'] = origin.request_id
    if action == 'project_select':
        kwargs['route_key'] = route['route_key']
    return kwargs


def _register_creative_tools() -> None:
    """Project services keep their real signatures while connections stay behind the MCP boundary."""
    import inspect
    from typing import get_type_hints
    from wonhee.creative import ACTIONS
    descriptions = {
        'memory_query': 'Search wonhee memory with ordinary words and optional project, kind, status, since/until filters. '
                        'scope auto includes creator preferences and the project; all explicitly searches all wonhee projects. '
                        'Use operation count/list/timeline for structured questions. Sources accompany every record.',
        'memory_remember': 'Persist a stated user preference, decision or feedback before acknowledging it. '
                           'In a creative conversation the active project is the default; scope=creator explicitly saves wonhee-wide preferences. '
                           'Save model suggestions as proposed, never confirmed.',
        'make_submit': 'Create one durable background reel from a stored video asset. request_key must identify the '
                       'source user request; reuse it after timeouts. Use make_show for status; never poll in a loop. '
                       'Supply the trusted route from the peer context for delivery. For desktop_caption provide caption '
                       'or caption_lines=[hook, metric, proof, caveat]; brief is saved context, NEVER rendered text. '
                       'Empty copy is rejected. Lines use persistent varied fonts/sizes above the complete desktop. '
                       'A prior finished asset resolves to its original desktop automatically. For 9:16 use style=desktop_reel. '
                       'For progressive reveals pass caption_cues with start_seconds,end_seconds,text; '
                       'cues must cover the source exactly, without gaps or overlaps. Never mix cues with other copy. '
                       'For multiple cuts in one request give each a stable variant label, e.g. viral-discovery and slow-unravel. '
                       'Retry with the same label to reuse its job.',
        'inbox_add': 'Save a local file or public Google Drive file/folder into the project. Folders return assets; dest is optional. '
                     'Use the transport source_key on retries. Does not render or start GPU analysis.',
    }
    # Delivery acknowledgements are host-only: agents can inspect/retry but cannot claim a file was sent.
    excluded = {'delivery_show', 'media_info', 'stagecraft_complete','stagecraft_dataset_complete', 'contract'}
    for action, fn in ACTIONS.items():
        if action in excluded:
            continue
        name = 'creative_' + action if action.startswith('project_') or action == 'health' else action
        target = getattr(service, name)
        def build(target=target, action=action):
            @functools.wraps(target)
            def call(ctx: Context | None = None, **kwargs):
                kwargs = _creative_arguments(action, kwargs, ctx)
                if action == 'inbox_add' and not str(kwargs.get('source','')).startswith(('http:', 'https:')):
                    kwargs['source'] = str(_in_path(kwargs['source']))
                if action == 'inbox_add':
                    from wonhee.drive import folder_identity
                    folder = folder_identity(str(kwargs.get('source', '')))
                    if kwargs.get('dest') is not None or folder:
                        default = get_settings().home / 'drive' / folder[0] if folder else None
                        kwargs['dest'] = str(_out_path(kwargs.get('dest') or str(default)))
                conn, settings = _open()
                try:
                    return target(conn, settings, **kwargs)
                finally:
                    conn.close()
            signature = inspect.signature(target)
            hints = get_type_hints(target)
            hidden={'conn','settings'} | ({'project_id','request_key','route'} if action in {'stagecraft_build','stagecraft_list','stagecraft_benchmarks','stagecraft_review','stagecraft_dataset'} else set())
            parameters = [p.replace(annotation=hints.get(k, p.annotation)) for k, p in signature.parameters.items()
                          if k not in hidden]
            parameters.append(inspect.Parameter('ctx', inspect.Parameter.KEYWORD_ONLY, default=None, annotation=Context))
            call.__annotations__ = {k:v for k,v in hints.items() if k not in hidden}
            call.__annotations__['ctx'] = Context
            call.__signature__ = signature.replace(parameters=parameters, return_annotation=hints.get('return', dict))
            call.__doc__ = descriptions.get(action, target.__doc__ or f'Wonhee creative action: {action}. Returns structured records.')
            return call
        mcp.tool(name=name)(_guard(build()))


@mcp.tool()
@_guard
def delivery_show(delivery_id: int | None = None) -> dict:
    """Read delivery status. Transport acknowledgements can only be written by the trusted host adapter."""
    conn, settings = _open()
    try:
        return service.delivery_show(conn, settings, delivery_id=delivery_id)
    finally:
        conn.close()


@mcp.tool()
@_guard
def media_info(asset_id: int, analyze: bool = False):
    """Probe a stored asset and read saved transcripts. analyze=true explicitly makes a CPU contact sheet
    and returns its real image for visual inspection. Never infer video content from filenames alone."""
    import base64
    import json
    from mcp.types import CallToolResult, ImageContent, TextContent
    conn, settings = _open()
    try:
        result = service.media_info(conn, settings, asset_id=asset_id, analyze=analyze)
        content = [TextContent(type='text', text=json.dumps(result, ensure_ascii=False))]
        if result.get('contact_sheet'):
            data = Path(result['contact_sheet']['path']).read_bytes()
            content.append(ImageContent(type='image', data=base64.b64encode(data).decode(), mimeType='image/jpeg'))
        elif result.get('mime') in {'image/jpeg','image/png','image/webp'} and analyze:
            from PIL import Image
            import io
            with Image.open(result['path']) as original:
                if original.width*original.height>32_000_000:
                    raise ValueError('reference image exceeds 32 megapixels')
                original.thumbnail((1600,1600))
                buffer=io.BytesIO()
                original.convert('RGB').save(buffer,format='JPEG',quality=85)
            content.append(ImageContent(type='image',data=base64.b64encode(buffer.getvalue()).decode(),mimeType='image/jpeg'))
        return CallToolResult(content=content, structuredContent=result)
    finally:
        conn.close()


_register_creative_tools()

def main(argv: list[str] | None = None) -> None:
    """stdio by default. --http serves streamable HTTP at /mcp for the automax mesh, where a
    Tailscale sidecar on the same host proxies https://automax-wonhee.<tailnet> to it."""
    import argparse
    import os

    from mcp.server.transport_security import TransportSecuritySettings

    p = argparse.ArgumentParser(prog="python -m wonhee.mcp_server")
    p.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=int(os.environ.get("WONHEE_MCP_PORT", "8765")))
    p.add_argument("--allow-host", action="append", default=[],
                   help="extra Host header to accept, e.g. automax-wonhee.<tailnet>.ts.net (repeatable); "
                        "also read from WONHEE_MCP_ALLOWED_HOSTS, comma separated")
    a = p.parse_args(argv)
    envfile.load_entry_env()
    if not a.http:
        mcp.run()
        return
    extra = a.allow_host + [h for h in os.environ.get("WONHEE_MCP_ALLOWED_HOSTS", "").split(",") if h]
    mcp.settings.host, mcp.settings.port = a.host, a.port
    mcp.settings.transport_security = TransportSecuritySettings(
        enable_dns_rebinding_protection=True,
        allowed_hosts=["127.0.0.1:*", "localhost:*", "[::1]:*"] + [h for x in extra for h in (x, f"{x}:*")],
        allowed_origins=["http://127.0.0.1:*", "http://localhost:*"] + [f"https://{x}" for x in extra],
    )
    _bind_job_key()
    mcp.run(transport="streamable-http")


def _bind_job_key() -> None:
    """Over HTTP, a tool call may carry X-Automax-LLM-Key: that job's capped gateway key. Bind it for the call
    so llm.py uses it (the gateway then enforces the job's budget); without the header nothing changes."""
    from mcp import types
    from mcp.server.lowlevel.server import request_ctx

    server = mcp._mcp_server
    original = server.request_handlers[types.CallToolRequest]

    async def call_tool(req):
        request = getattr(request_ctx.get(None), "request", None)
        job_key = request.headers.get("x-automax-llm-key") if request is not None else None
        token = llm.LLM_KEY.set(job_key or None)
        try:
            return await original(req)
        finally:
            llm.LLM_KEY.reset(token)

    server.request_handlers[types.CallToolRequest] = call_tool


if __name__ == "__main__":
    main()
