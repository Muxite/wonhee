"""`wonhee` command line. Expected errors (KeyError/ValueError) print one line; anything else is logged."""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from wonhee import envfile, errlog, llm, service
from wonhee.config import Settings, get_settings
from wonhee.db.connect import open_db
from wonhee.nodes.chain import ChainError

READ_ONLY_PREFIXES = ("select", "with", "pragma")


def parse_value(v: str):
    """int, then float, then true/false, then a JSON list/object, else the string as given."""
    t = v.strip()
    if "_" not in t:
        for conv in (int, float):
            try:
                x = conv(t)
            except ValueError:
                continue
            if x == x and abs(x) != float("inf"):
                return x
    if t.lower() in ("true", "false"):
        return t.lower() == "true"
    if t[:1] in "[{":
        try:
            return json.loads(t)
        except json.JSONDecodeError:
            pass
    return v


def parse_sets(items: list[str]) -> dict:
    out: dict = {}
    for item in items or []:
        if "=" not in item:
            raise ValueError(f"expected k=v, got {item!r}")
        k, v = item.split("=", 1)
        out[k.strip()] = parse_value(v)
    return out


_conns: list = []


def _open(settings):
    """open_db whose connection main() closes when the command ends."""
    conn = open_db(settings)
    _conns.append(conn)
    return conn


def build_deps(settings: Settings):
    from wonhee.pipeline.deps import Deps
    return Deps.live(settings)


def _progress(line: str) -> None:
    print(line, file=sys.stderr, flush=True)


def _table(cursor) -> str:
    cols = [d[0] for d in cursor.description or []]
    rows = [["" if v is None else str(v) for v in r] for r in cursor.fetchall()]
    widths = [max([len(c)] + [len(r[i]) for r in rows]) for i, c in enumerate(cols)]
    line = lambda cells: "  ".join(c.ljust(w) for c, w in zip(cells, widths)).rstrip()
    return "\n".join([line(cols), line(["-" * w for w in widths]), *(line(r) for r in rows), f"({len(rows)} rows)"])


def _cmd_doctor(a, settings) -> int:
    from wonhee import doctor
    failed = 0
    for c in doctor.checks(settings):
        mark = "✓" if c.ok else ("✗" if c.severity == "required" else "!")
        print(f"{mark} {c.name}: {c.detail}" + (f" ({c.hint})" if c.hint else ""))
        failed += (not c.ok) and c.severity == "required"
    print("all required checks pass" if not failed else f"{failed} required check(s) failed")
    return 1 if failed else 0


def _cmd_ask(a, settings) -> int:
    conn = _open(settings)
    r = service.ask(conn, settings, a.text, a.intent)
    print(f"{r.message}\n[intent {r.intent_id}: {r.status}]")
    return 0


def _cmd_scout(a, settings) -> int:
    conn = _open(settings)
    r = service.ask(conn, settings, a.text)
    while True:
        print(f"{r.message}\n[intent {r.intent_id}: {r.status}]")
        if r.status == "confirmed":
            break
        try:
            line = input("> ").strip()
        except EOFError:
            line = ""
        if not line:
            print(f"Paused. Continue later with: wonhee ask --intent {r.intent_id} \"<your answer>\"")
            return 0
        r = service.ask(conn, settings, line, r.intent_id)
    print("Running it now; progress goes to stderr.")
    run_id, text = service.go(conn, settings, build_deps(settings), r.intent_id, progress=_progress)
    print(text)
    return 0


def _cmd_go(a, settings) -> int:
    conn = _open(settings)
    print(service.go(conn, settings, build_deps(settings), a.intent_id, progress=_progress)[1])
    return 0


def _cmd_resume(a, settings) -> int:
    conn = _open(settings)
    print(service.resume(conn, settings, build_deps(settings), a.run_id, a.from_stage, parse_sets(a.set),
                         progress=_progress))
    return 0


def _cmd_show(a, settings) -> int:
    conn = _open(settings)
    if a.what == "run":
        print(service.show_run(conn, a.id, settings.media_dir))
    else:
        print(service.show_project(conn, a.id, settings.media_dir))
    return 0


def _cmd_grab(a, settings) -> int:
    conn = _open(settings)
    relation = "ours" if a.mine else "friend" if a.friend else "external"
    run_id, text = service.grab(conn, settings, build_deps(settings), a.urls, relation, progress=_progress,
                                refetch=a.refetch)
    print(text)
    print(f"\nrun {run_id} · details: wonhee show run {run_id}")
    return 0


def _cmd_node(a, settings) -> int:
    from wonhee.nodes import registry
    if a.sub == "list":
        for n in registry.all_nodes().values():
            ins = ", ".join(f"{k}:{v}" for k, v in n.inputs.items()) or "-"
            outs = ", ".join(f"{k}:{v}" for k, v in n.outputs.items())
            print(f"{n.name}  [{ins} -> {outs}]  {n.doc}")
    elif a.sub == "show":
        n = registry.get(a.name)
        print(f"{n.name} (v{n.version}): {n.doc}")
        print("inputs:  " + (", ".join(f"{k}:{v}" for k, v in n.inputs.items()) or "-"))
        print("outputs: " + ", ".join(f"{k}:{v}" for k, v in n.outputs.items()))
        print("params (JSON schema):")
        print(json.dumps(n.params.model_json_schema(), indent=2))
    elif a.sub == "usage":
        print(service.node_usage(_open(settings), a.since, a.project))
    else:
        inputs = {}
        for item in a.inputs:
            if "=" not in item:
                raise ValueError(f"expected port=ref|path, got {item!r}")
            k, v = item.split("=", 1)
            inputs[k.strip()] = v
        conn = _open(settings)
        _, text = service.node_run(conn, settings, build_deps(settings), a.name, inputs, parse_sets(a.set),
                                   wait=not a.detach, progress=_progress, no_cache=a.no_cache)
        print(text)
    return 0


def _cmd_chain(a, settings) -> int:
    conn = _open(settings)
    if a.sub == "run":
        raw = sys.stdin.read() if a.file == "-" else Path(a.file).read_text()
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError as e:
            raise ChainError([f"chain file is not valid JSON: {e}"]) from None
        _, text = service.chain_run(conn, settings, build_deps(settings), obj, wait=not a.detach,
                                    progress=_progress, no_cache=a.no_cache)
        print(text)
    elif a.sub == "show":
        print(service.chain_show(conn, settings, a.run_id))
    else:
        print(service.chain_exec(conn, settings, build_deps(settings), a.run_id, progress=_progress))
    return 0


def _cmd_larp(a, settings) -> int:
    print(service.larp(_open(settings), settings, build_deps(settings), a.task, image=a.image, video=a.video,
                       pick=a.pick, engine=a.engine, registers=a.register or None))
    return 0


def _cmd_inspire(a, settings) -> int:
    text, _ = service.inspire(_open(settings), settings, build_deps(settings), a.ids or None, a.since,
                              a.relation, progress=_progress)
    print(text)
    return 0


def _cmd_breakdown(a, settings) -> int:
    ok, text = service.breakdown(a.video, a.out, a.layout, a.golden, full=a.full)
    print(text)
    return 0 if ok else 1


def _cmd_study(a, settings) -> int:
    ok, text = service.study(_open(settings), settings, a.targets, a.out, a.context, a.fps,
                             a.model or ("study-pro" if a.pro else None), a.max_usd,
                             a.confirm_over_5, not a.no_watch, not a.no_sheets)
    print(text)
    return 0 if ok else 1


def _cmd_cut(a, settings) -> int:
    ok, text = service.cut(a.action, a.target, footage=a.footage, work=a.work, out=a.out, only=a.only, fit=a.fit,
                           slack=a.slack, keep=a.keep, target_luma=a.target_luma, src=a.src, dst=a.dst,
                           clicks_db=a.clicks, tz=a.tz, search=a.search, strength=a.strength, stack=a.stack,
                           at=a.at, dur=a.dur, ref=a.ref, ref_in=a.ref_in, no_pin=a.no_pin, over_cap=a.over_cap)
    print(text)
    return 0 if ok else 1


def _cmd_trend(a, settings) -> int:
    ok, text = service.trend(a.action, a.project, refs=a.ref, clips=a.clip, bed=a.bed, over_cap=a.over_cap,
                             progress=lambda m: print(f"  .. {m}", flush=True))
    print(text)
    return 0 if ok else 1


def _cmd_dayx(a, settings) -> int:
    ok, text = service.dayx(_open(settings), settings, a.action, a.target, a.force, a.no_llm, a.fresh, a.search,
                            a.max_usd, a.seconds, progress=lambda m: print(f"  .. {m}", flush=True),
                            hook=a.hook or "")
    print(text)
    return 0 if ok else 1


def _cmd_series(a, settings) -> int:
    ok, text = service.series(settings, a.action, a.cut, a.ep, a.target or "", a.no_llm, a.keyword or "",
                              progress=lambda m: print(f"  .. {m}", flush=True))
    print(text)
    return 0 if ok else 1


def _cmd_demo(a, settings) -> int:
    print(service.demo(a.action, a.target, a.out, a.camera, not a.no_audio))
    return 0


def _cmd_worksim(a, settings) -> int:
    print(service.worksim(a.action, a.spec, a.out, a.seconds, a.start, a.tail, a.at, a.keys,
                          None if a.synth_keys else service.WORKSIM_TYPING, a.caption))
    return 0


def _cmd_history(a, settings) -> int:
    print(service.history(_open(settings), settings, a.action, a.grep, a.limit, a.max_usd, a.dry_run,
                          not a.no_paperclip))
    return 0


def _cmd_postgame(a, settings) -> int:
    try:
        if a.pg == "schema":
            print(service.postgame_schema())
        elif a.pg == "ingest":
            print(service.postgame_ingest(_open(settings), settings, a.images, a.slug, a.posted, a.taken, a.clip_seconds,
                                          a.dry_run, a.force))
        else:
            print(service.postgame_add(a.snapshot, a.pga, a.dry_run, a.force))
    except (ValueError, FileNotFoundError) as e:
        print(f"postgame: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_ready(a, settings) -> int:
    try:
        if a.action == "score":
            if not (a.item and a.snapshot):
                print("ready score ITEM SNAPSHOT (a JSON file or a postgame slug)", file=sys.stderr)
                return 2
            print(service.ready_score(settings, a.item, a.snapshot))
        elif a.action == "posted":
            if not (a.item and a.date):
                print("ready posted ITEM --date YYYY-MM-DD [--unconfirmed]", file=sys.stderr)
                return 2
            print(service.ready_posted(settings, a.item, a.date, confirmed=not a.unconfirmed))
        else:
            print(service.ready(settings, push=not a.no_push, repredict=a.repredict))
    except (ValueError, FileNotFoundError) as e:
        print(f"ready: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_stage(a, settings) -> int:
    try:
        if a.sc == "new":
            print(service.stage_new(settings, a.slug, a.core, card=a.card or "", state=a.state))
        else:
            print(service.stage_board(settings))
    except (ValueError, FileNotFoundError, FileExistsError) as e:
        print(f"stage: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_card(a, settings) -> int:
    try:
        if a.cc == "schema":
            print(service.card_schema())
        elif a.cc == "morning":
            ok, text = service.cards_morning(settings, day=a.day, push=not a.no_push, engine=a.engine,
                                             scout_db=a.scout_db)
            print(text)
            return 0 if ok else 1
        elif a.cc == "check":
            text, ok = service.card_check(a.files)
            print(text)
            return 0 if ok else 1
        else:
            print(service.card_score(settings, a.file, a.card_id, a.posted_at or "", a.reach, a.sends, a.saves,
                                     a.follows, a.keyword_comments, a.profile_visits, a.notes or "", a.dry_run))
    except (ValueError, FileNotFoundError) as e:
        print(f"card: {e}", file=sys.stderr)
        return 2
    return 0


def _cmd_ideate(a, settings) -> int:
    text, _ = service.ideate(_open(settings), settings, build_deps(settings), n=a.n, focus=a.focus, engine=a.engine,
                             content_ids=a.ids or None, since=a.since, relation=a.relation, progress=_progress)
    print(text)
    return 0


def _cmd_filter(a, settings) -> int:
    if a.sub == "list":
        print(service.filter_list(settings))
        return 0
    if a.sub == "show":
        print(service.filter_show(settings, a.name, cube=Path(a.cube) if a.cube else None))
        return 0
    conn, deps = _open(settings), build_deps(settings)
    if a.sub == "calibrate":
        text, out = service.filter_calibrate(conn, settings, deps, [Path(p) for p in (a.on or [])], n=a.n,
                                             engine=a.engine, progress=_progress)
    elif a.sub == "apply":
        text, out = service.filter_apply(conn, settings, deps, a.name, [Path(p) for p in a.photos],
                                         intensity=a.intensity, dest=Path(a.out) if a.out else None,
                                         progress=_progress)
    else:
        text, out = service.filter_make(conn, settings, deps, a.description, [Path(p) for p in a.on], name=a.name,
                                        rounds=a.rounds, engine=a.engine, start=a.start, progress=_progress)
    print(text)
    return 0 if out else 1  # nothing succeeded


def _cmd_vibe(a, settings) -> int:
    over = parse_sets(a.set)
    text, out_dir = service.vibe(_open(settings), settings, build_deps(settings), a.like, [Path(p) for p in a.photos],
                           name=a.name, engine=a.engine, guide=not a.no_guide, guide_engine=a.guide_engine,
                           overrides=over, progress=_progress)
    print(text)
    return 0 if out_dir else 1


def _cmd_track(a, settings) -> int:
    box = [float(v) for v in a.box.split(",")] if a.box else None
    print(service.track(settings, Path(a.video), prompt=a.prompt, box=box, start=a.start, dur=a.dur,
                        out=Path(a.out) if a.out else None, progress=_progress))
    return 0


def _fruit_params(a) -> dict | None:
    pr = json.loads(a.params) if a.params else {}
    if a.voice_pitch is not None:
        pr["voice_pitch"] = a.voice_pitch
    if a.voice_formant is not None:
        pr["voice_formant"] = a.voice_formant
    if a.voice_lufs is not None:
        pr["voice_lufs"] = a.voice_lufs
    return pr or None


def _cmd_fruitface(a, settings) -> int:
    print(service.fruitface(settings, Path(a.face), Path(a.object), box=[float(v) for v in a.box.split(",")],
                            ref=a.ref, obj_start=a.obj_start, obj_dur=a.obj_dur, obj_speed=a.obj_speed,
                            face_start=a.face_start, dur=a.dur, params=_fruit_params(a),
                            out=Path(a.out) if a.out else None, name=a.name, progress=_progress))
    return 0


def _cmd_depth(a, settings) -> int:
    print(service.depth(settings, Path(a.image), blur=a.blur, focus=a.focus, out=Path(a.out) if a.out else None))
    return 0


def _cmd_audio(a, settings) -> int:
    conn, deps = _open(settings), build_deps(settings)
    text = service.audio(conn, settings, deps, Path(a.file), preset=a.preset, check_only=a.check, isolate=a.isolate,
                         music_db=a.music_db, sync_with=Path(a.sync) if a.sync else None,
                         dest=Path(a.out) if a.out else None, progress=_progress)
    print(text)
    return 0


def _cmd_make(a, settings) -> int:
    print(service.make(a.format, Path(a.spec) if a.spec else None, out_dir=Path(a.out) if a.out else None,
                       final=a.final, plan=a.plan, conn=_open(settings)))
    return 0


def _cmd_caption(a, settings) -> int:
    print(service.caption(Path(a.file), a.text.replace("\\n", "\n"), style=a.style, mode=a.mode, at=a.at, start=a.start, end=a.end,
                          out_dir=Path(a.out) if a.out else None, preview=a.preview,
                          models_dir=settings.home / "models"))
    return 0


def _cmd_packet(a, settings) -> int:
    print(service.packet(Path(a.file), out_dir=Path(a.out) if a.out else None, watch_too=a.watch,
                         intended=a.intended))
    return 0


def _cmd_fx(a, settings) -> int:
    import json
    if a.sub == "map":
        print(service.fx_map(a.purpose, a.status))
    elif a.sub == "why":
        print(service.fx_why(" ".join(a.technique)))
    else:
        params = json.loads(a.params) if a.params else {}
        if a.strength is not None:
            params["strength"] = a.strength
        text = service.fx_run(settings, a.technique, Path(a.clip), Path(a.out), params, matte=a.matte, progress=print)
        print(text)
        return 1 if " FAIL " in f" {text} " else 0
    return 0


def _cmd_bundle(a, settings) -> int:
    methods = dict(m.split("=", 1) for m in a.method or [])
    print(service.bundle(settings, Path(a.clip), a.need.split(","), prompts=a.prompt or None, methods=methods,
                         force=a.force, progress=print))
    return 0


def _cmd_voice(a, settings) -> int:
    if a.action == "show":
        from wonhee.review import voice
        print(voice.DOC.read_text(encoding="utf-8"))
    else:
        print(service.voice_check(a.text.replace("\\n", "\n"), kind=a.kind))
    return 0


def _cmd_joke(a, settings) -> int:
    import json
    fields = json.loads(a.fields) if a.fields else {}
    if a.idea:
        fields["idea"] = a.idea
    print(service.joke(a.action, Path(a.folder), fields or None))
    return 0


def _cmd_ideas(a, settings) -> int:
    print(service.ideas(_open(settings), settings, a.topic, n=a.n, top=a.top, out_dir=Path(a.out) if a.out else None,
                        model=a.model, results=Path(a.results) if a.results else None))
    return 0


def _cmd_check(a, settings) -> int:
    print(service.check(Path(a.file), out_dir=Path(a.out) if a.out else None))
    return 0


def _cmd_assure(a, settings) -> int:
    text, ok = service.assure(a.action, Path(a.path))
    print(text)
    return 0 if ok else 1


def _cmd_loop(a, settings) -> int:
    print(service.loop(Path(a.file), a.length, earliest=a.earliest, latest=a.latest))
    return 0


def _cmd_watch(a, settings) -> int:
    print(service.watch(Path(a.file), intended=a.intended, context=a.context or "",
                        out_dir=Path(a.out) if a.out else None, model=a.model))
    return 0


def _cmd_beats(a, settings) -> int:
    print(service.beats(Path(a.file), out_dir=Path(a.out) if a.out else None,
                        window=tuple(a.window) if a.window else None, bpm_hint=a.bpm))
    return 0


def _cmd_reel(a, settings) -> int:
    if a.video == "styles":
        print(service.reel_styles())
        return 0
    if not a.style:
        raise ValueError("--style is required (see: wonhee reel styles)")
    items = [t.strip() for t in a.items.split(",") if t.strip()] if a.items else None
    print(service.reel(_open(settings), settings, build_deps(settings), a.video, a.style, title=a.title, cta=a.cta,
                       items=items, insets=a.inset or None, overrides=parse_sets(a.set), progress=_progress))
    return 0


def _cmd_viz(a, settings) -> int:
    params: dict = {}
    for flag in ("rev", "title", "size", "layout", "chart", "branch"):
        v = getattr(a, flag, None)
        if v is not None:
            params[flag] = v
    for flag in ("include", "exclude", "focus"):
        if getattr(a, flag, None):
            params[flag] = getattr(a, flag)
    if a.kind == "depgraph" and a.hops is not None:
        params["hops"] = a.hops
    if a.kind == "diskviz" and a.labels:
        params["labels"] = True
    params.update(parse_sets(a.set))
    themes = ("paper", "dark") if a.theme == "both" else (a.theme,)
    text, out_dir = service.viz(_open(settings), settings, build_deps(settings), a.kind, a.path, themes=themes,
                                params=params, then=a.then, name=a.name, dest=Path(a.out) if a.out else None,
                                progress=_progress)
    print(text)
    return 0 if out_dir else 1


def _cmd_slop(a, settings) -> int:
    conn, deps = _open(settings), build_deps(settings)
    if a.sub == "next":
        ok, text = service.slop_next(conn, settings, deps, a.n, a.engine, a.loop, progress=_progress)
    elif a.sub == "pick":
        ok, text = service.slop_pick(conn, settings, deps, a.repo)
    elif a.sub == "render":
        ok, text = service.slop_render(conn, settings, deps, a.dossier, Path(a.script).read_text(encoding="utf-8"),
                                       progress=_progress)
    else:  # feed / serve
        server = service.slop_serve(settings, a.port)
        print(f"feed: http://127.0.0.1:{a.port}/  (ctrl-c to stop)")
        try:
            server.serve_forever()
        finally:
            server.server_close()
        return 0
    print(text)
    return 0 if ok else 1


def _cmd_picmerge(a, settings) -> int:
    ok, text = service.picmerge(settings, series=a.series, levels=a.levels, n=a.n, seed=a.seed, max_steps=a.max_steps,
                                tries=a.tries, seconds=a.seconds, out=a.out, ramp=a.ramp)
    print(text)
    return 0 if ok else 1


def _cmd_dottitle(a, settings) -> int:
    ok, text = service.dot_title(a.text, a.out, box=a.box, colour=a.colour, dot=a.dot, letter_spacing=a.letter_spacing,
                                 word_gap=a.word_gap, align=a.align, shape=a.shape, background=a.background)
    print(text)
    return 0 if ok else 1


def _cmd_photobash(a, settings) -> int:
    if a.images[0] in service.PHOTOBASH_ACTIONS:  # realistic mode: photobash <action> [target]
        if len(a.images) > 2:
            print(f"photobash {a.images[0]}: takes one target, got {len(a.images) - 1}")
            return 2
        ok, text = service.photobash_scene(settings, a.images[0], a.images[1] if len(a.images) > 1 else None, a.out,
                                           model=a.model, sheet=not a.no_sheet,
                                           progress=lambda m: print(m, file=sys.stderr, flush=True))
        print(text)
        return 0 if ok else 1
    if not a.out:
        print("photobash: --out is required")
        return 2
    ok, text = service.photobash(a.images, a.out, spec=a.spec, style=a.style, seed=a.seed, size=a.size)
    print(text)
    return 0 if ok else 1


def _cmd_readme(a, settings) -> int:
    ok, text = service.readme(a.action, a.target[0] if a.action in ("build", "shot") and a.target else None,
                              only=a.only.split(",") if a.only else None, out=a.out,
                              images=a.target if a.action == "sheet" else None)
    print(text)
    return 0 if ok else 1


def _cmd_recolor(a, settings) -> int:
    ok, text = service.recolor(a.action, a.src, a.out, ref=a.ref, colors=a.colors.split(",") if a.colors else None,
                               k=a.k, strength=a.strength, keep_luma=a.keep_luma, keep_chroma=a.keep_chroma,
                               at=[float(x) for x in a.at.split(",")] if a.at else None, cube=a.cube, seed=a.seed)
    print(text)
    return 0 if ok else 1


def _darkroom_changes(pairs: list[str] | None) -> dict:
    out = {}
    for kv in pairs or []:
        k, _, v = kv.partition("=")
        if not _:
            raise ValueError(f"--set wants KEY=VALUE, got {kv!r}")
        out[k] = v
    return out


def _cmd_darkroom(a, settings) -> int:
    from wonhee.darkroom import raw

    if a.action == "setup":
        print(raw.setup())
        return 0
    if a.action == "serve":
        from wonhee.darkroom import server
        if not a.photo:
            print("darkroom serve: give a folder")
            return 1
        srv = server.serve(Path(a.photo).expanduser(), a.host, a.port)
        print(f"darkroom on http://{a.host}:{a.port}/  (Ctrl-C to stop)")
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        return 0
    try:
        changes = _darkroom_changes(a.changes)
    except ValueError as e:
        print(e)
        return 1
    ok, text = service.darkroom(a.action, a.photo, name=a.name, folder=a.folder, changes=changes, force=a.force,
                               by=a.by, why=a.why, ratio=a.ratio, at=[float(x) for x in a.at.split(",")] if a.at else None,
                               zoom=a.zoom, crop_name=a.crop_name, long=a.long, out=a.out, path=a.path, to=a.to)
    print(text)
    return 0 if ok else 1


def _cmd_wrapped(a, settings) -> int:
    ok, text = service.wrapped(settings, a.spec, example=a.example, video=a.video, seconds=a.seconds, out=a.out,
                               post=a.post)
    print(text)
    return 0 if ok else 1


def _cmd_board(a, settings) -> int:
    ok, text = service.board(settings, a.spec, example=a.example, out=a.out, style=a.style)
    print(text)
    return 0 if ok else 1


def _cmd_stills(a, settings) -> int:
    ok, text = service.stills(settings, a.sub, getattr(a, "spec", None), out=getattr(a, "out", None),
                              preset=getattr(a, "preset", None), script=getattr(a, "script", None))
    print(text)
    return 0 if ok else 1


def _cmd_sponge(a, settings) -> int:
    ok, text = service.sponge(settings, a.action, a.sources, ids=a.id, tag=a.tag, deep=a.deep, note=a.note,
                              max_usd=a.max_usd, engine=a.engine, notes=a.notes, words=not a.no_words,
                              limit=a.limit, redo=a.redo, progress=_progress)
    print(text)
    return 0 if ok else 1


def _cmd_corpus(a, settings) -> int:
    ok, text = service.corpus(settings, a.action, niche=a.niche, fmt=a.format, force=a.force, lane=a.lane,
                              forever=a.forever, limit=a.limit, out=a.out, export=a.export, progress=_progress)
    print(text)
    return 0 if ok else 1


def _cmd_illustrate(a, settings) -> int:
    ok, text = service.illustrate(settings, a.action, a.target, out=a.out, context=a.context, handle=a.handle,
                                  preview=a.preview, music=a.music, look=a.look,
                                  tiers=[x.strip() for x in a.tiers.split(",") if x.strip()] if a.tiers else None,
                                  cta=a.cta, progress=_progress)
    print(text)
    return 0 if ok else 1


def _cmd_collect(a, settings) -> int:
    ok, text = service.collect(settings, a.queries, out=a.out, n=a.n, kind=a.kind, shot=a.shot, rank=not a.no_rank,
                               dark=a.dark)
    print(text)
    return 0 if ok else 1


def _cmd_publish(a, settings) -> int:
    if not a.yes:
        print(f"This uploads to muksite's public image storage as projects/{a.slug}/{a.name}. Add --yes to go ahead.")
        return 1
    text, ok = service.publish_muksite(_open(settings), settings, build_deps(settings), a.image, slug=a.slug,
                                       name=a.name, caption=a.caption, alt=a.alt, dark=a.dark, size=a.size,
                                       fit=a.fit, overwrite=a.overwrite, progress=_progress)
    print(text)
    return 0 if ok else 1


def _cmd_worker(a, settings) -> int:
    from wonhee import worker

    if a.sub == "status":
        print(worker.status(_open(settings)))
        return 0
    import signal

    preload = [m for m in (a.preload or "").split(",") if m]
    w = worker.Worker(settings, lane=a.lane, preload=preload, **({"name": a.name} if a.name else {}))
    signal.signal(signal.SIGTERM, lambda *_: w.stop.set())  # systemd stop: finish the current job, then exit
    try:
        n = w.serve(build_deps(settings), max_jobs=a.max_jobs, drain=a.drain, progress=_progress)
    except KeyboardInterrupt:
        w.stop.set()
        n = w.done
    print(f"worker {w.name}: {n} jobs")
    return 0


def _cmd_shots(a, settings) -> int:
    conn = _open(settings)
    if a.sub == "index":
        print(service.shots_index(conn, settings, build_deps(settings), Path(a.video), progress=_progress))
    elif a.sub == "moments":
        print(service.shots_moments(settings, Path(a.folder), top=a.top, labels=a.labels,
                                    out=Path(a.out) if a.out else None, progress=_progress))
    elif a.sub in ("scan", "describe", "find", "publish"):
        ok, text = service.broll(settings, a.sub, getattr(a, "what", "") or "", k=getattr(a, "k", 10),
                                 clear=getattr(a, "clear", False), out=getattr(a, "out", None), progress=_progress)
        print(text)
        return 0 if ok else 1
    else:
        print(service.shots_search(conn, settings, a.query, k=a.k))
    return 0


def _cmd_download(a, settings) -> int:
    result = service.drive_download(_open(settings), settings, build_deps(settings), a.url, Path(a.dest))
    print(json.dumps(result, ensure_ascii=False))
    return 0


def _cmd_export(a, settings) -> int:
    for p in service.export(_open(settings), settings, a.ref, Path(a.dest)):
        print(p)
    return 0


def _cmd_sql(a, settings) -> int:
    q = a.query.strip()
    if not q.lower().startswith(READ_ONLY_PREFIXES) or (q.lower().startswith("pragma") and "=" in q):
        print("db sql is read-only: only SELECT, WITH and read-form PRAGMA queries are allowed", file=sys.stderr)
        return 2
    conn = _open(settings)
    conn.execute("PRAGMA query_only = ON")
    try:
        print(_table(conn.execute(q)))
    except Exception as e:  # noqa: BLE001 - sqlite errors are the user's query problem
        import sqlite3
        if isinstance(e, sqlite3.Error):
            print(f"sql error: {e}", file=sys.stderr)
            return 1
        raise
    return 0


def _cmd_creative(a, settings) -> int:
    from wonhee import creative
    if a.action == "serve":
        from wonhee.creative_worker import serve
        serve(settings, host=a.host, once=a.once)
        return 0
    data = json.loads(a.data)
    if not isinstance(data, dict):
        raise ValueError("--data must be a JSON object")
    name = 'creative_' + a.action if a.action.startswith('project_') or a.action == 'health' else a.action
    print(json.dumps(getattr(service, name)(_open(settings), settings, **data), ensure_ascii=False))
    return 0


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="wonhee", description="Trend scout: request -> confirmed scout -> shot list.")
    p.add_argument("--env-file", metavar="PATH",
                   help="KEY=VALUE file with API keys (default: $WONHEE_ENV_FILE, else .env in the repo); "
                        "variables already in the environment win")
    sub = p.add_subparsers(dest="cmd", required=True)
    from wonhee.creative import ACTIONS
    s = sub.add_parser("creative", help="creative projects, intake, memory, submissions and private outbox")
    s.add_argument("action", choices=[*ACTIONS, "serve"])
    s.add_argument("--data", default="{}", help="JSON arguments for the action")
    s.add_argument("--host", help="private download bind host; default Tailscale IPv4")
    s.add_argument("--once", action="store_true", help="process one queued submission then exit")
    s.set_defaults(fn=_cmd_creative)
    s = sub.add_parser("download", help="download a public Google Drive file or folder into a local folder")
    s.add_argument("url"); s.add_argument("dest"); s.set_defaults(fn=_cmd_download)
    sub.add_parser("doctor", help="check the environment").set_defaults(fn=_cmd_doctor)
    s = sub.add_parser("scout", help="interactive: ask, confirm, run"); s.add_argument("text"); s.set_defaults(fn=_cmd_scout)
    s = sub.add_parser("ask", help="one non-interactive compile turn"); s.add_argument("text")
    s.add_argument("--intent", type=int); s.set_defaults(fn=_cmd_ask)
    s = sub.add_parser("go", help="run a confirmed intent"); s.add_argument("intent_id", type=int); s.set_defaults(fn=_cmd_go)
    s = sub.add_parser("resume", help="re-run from a stage (e.g. --set cost_cap_usd=3)")
    s.add_argument("run_id", type=int); s.add_argument("--from", dest="from_stage", required=True)
    s.add_argument("--set", action="append", default=[], metavar="k=v"); s.set_defaults(fn=_cmd_resume)
    s = sub.add_parser("show", help="show a run or a project's shot list")
    s.add_argument("what", choices=["run", "project"]); s.add_argument("id", type=int); s.set_defaults(fn=_cmd_show)
    s = sub.add_parser("grab", help="store reels by URL: data, metric snapshot, video, analysis")
    s.add_argument("urls", nargs="+", metavar="URL")
    who = s.add_mutually_exclusive_group()
    who.add_argument("--mine", action="store_true", help="the post is ours (marks the account ours)")
    who.add_argument("--friend", action="store_true", help="the post is a friend's")
    s.add_argument("--refetch", action="store_true", help="download the video again even if one is stored")
    s.set_defaults(fn=_cmd_grab)
    s = sub.add_parser("node", help="list, inspect and run single nodes").add_subparsers(dest="sub", required=True)
    s.add_parser("list", help="all nodes").set_defaults(fn=_cmd_node)
    n = s.add_parser("show", help="one node, with its params schema"); n.add_argument("name"); n.set_defaults(fn=_cmd_node)
    n = s.add_parser("usage", help="which nodes ran, how often, for which projects; and which never ran")
    n.add_argument("--since", metavar="YYYY-MM-DD"); n.add_argument("--project", help="substring of a project title")
    n.set_defaults(fn=_cmd_node)
    n = s.add_parser("run", help="run one node: --in port=ref|path --set k=v")
    n.add_argument("name"); n.add_argument("--in", dest="inputs", action="append", default=[], metavar="port=ref|path")
    n.add_argument("--set", action="append", default=[], metavar="k=v")
    n.add_argument("--no-cache", action="store_true", help="do not reuse cached results")
    n.add_argument("--detach", action="store_true", help="run in the background, print the run id"); n.set_defaults(fn=_cmd_node)
    s = sub.add_parser("chain", help="run and inspect chains of nodes").add_subparsers(dest="sub", required=True)
    n = s.add_parser("run", help="run a chain JSON file (or - for stdin)"); n.add_argument("file")
    n.add_argument("--no-cache", action="store_true", help="do not reuse cached results")
    n.add_argument("--detach", action="store_true", help="run in the background, print the run id"); n.set_defaults(fn=_cmd_chain)
    n = s.add_parser("show", help="steps and final outputs of a chain run"); n.add_argument("run_id", type=int)
    n.set_defaults(fn=_cmd_chain)
    n = s.add_parser("exec", help=argparse.SUPPRESS); n.add_argument("run_id", type=int); n.set_defaults(fn=_cmd_chain)
    s = sub.add_parser("db", help="database helpers").add_subparsers(dest="sub", required=True).add_parser("sql")
    s.add_argument("query"); s.set_defaults(fn=_cmd_sql)
    s = sub.add_parser("larp", help="frame any mundane task as a professional moment; optionally render it on media")
    s.add_argument("task", help='e.g. "drank an iced matcha next to nvtop"')
    media_in = s.add_mutually_exclusive_group()
    media_in.add_argument("--image", metavar="PATH|SHA", help="render the chosen line on this photo")
    media_in.add_argument("--video", metavar="PATH|SHA", help="render the chosen line on this clip")
    s.add_argument("--pick", type=int, help="which framing to render (default: the model's best)")
    s.add_argument("--engine", choices=["remote", "local"], default="remote", help="local = on-box model, $0")
    s.add_argument("--register", action="append", metavar="NAME",
                   help="ask for specific registers (repeatable), e.g. linkedin_announcement, earnings_call")
    s.set_defaults(fn=_cmd_larp)
    s = sub.add_parser("slop", help="GitHub slop machine: public repos as scrollable 4:5 card sets")
    sl = s.add_subparsers(dest="sub", required=True)
    n = sl.add_parser("next", help="pick, script and render N repos")
    n.add_argument("-n", type=int, default=5)
    n.add_argument("--engine", choices=["local", "remote"], default="local", help="who writes the voice lines")
    n.add_argument("--loop", action="store_true", help="keep going forever, pausing 20 s between repos")
    n = sl.add_parser("pick", help="pick one repo and print its dossier (the agent skill path)")
    n.add_argument("--repo", metavar="OWNER/NAME")
    n = sl.add_parser("render", help="render an agent-written script.json for a picked dossier")
    n.add_argument("dossier", help="owner/name that `slop pick` saved, a dossier JSON file, or a blob sha")
    n.add_argument("--script", required=True, metavar="FILE")
    for name in ("feed", "serve"):
        n = sl.add_parser(name, help="serve the endless feed page on 127.0.0.1")
        n.add_argument("--port", type=int, default=8765)
    s.set_defaults(fn=_cmd_slop)
    s = sub.add_parser("picmerge", help="2048 with pictures: a bot plays an ordered picture series, rendered to video")
    s.add_argument("--series", default="smiley", metavar="smiley|DIR", help="built-in smiley or a folder of ordered images")
    s.add_argument("--levels", type=int, default=11)
    s.add_argument("--n", type=int, default=4, help="board size")
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--seconds", type=float, default=7.0)
    s.add_argument("--max-steps", type=int, default=5000)
    s.add_argument("--tries", type=int, default=20, help="retry seed+1, ... if the bot does not reach the top level")
    s.add_argument("--ramp", action="store_true", help="animate the first moves, then skip through the rest")
    s.add_argument("--out", metavar="DIR", help="default: data/picmerge/<date>/")
    s.set_defaults(fn=_cmd_picmerge)
    s = sub.add_parser("dottitle", help="a title made of dots that fills its box (WxH) on the limiting side, to a PNG")
    s.add_argument("text")
    s.add_argument("--out", required=True)
    s.add_argument("--box", default="992x152", help="WxH px the ink fills (height or width, whichever limits first)")
    s.add_argument("--colour", default="#ffffff")
    s.add_argument("--dot", type=float, default=0.8, help="dot diameter / pitch, 0.2..1")
    s.add_argument("--letter-spacing", type=int, default=1, help="blank dot columns between letters")
    s.add_argument("--word-gap", type=int, default=3, help="blank dot columns for a space")
    s.add_argument("--align", choices=["left", "center", "right"], default="center")
    s.add_argument("--shape", choices=["round", "square"], default="round")
    s.add_argument("--background", help="fill colour behind the dots (default transparent)")
    s.set_defaults(fn=_cmd_dottitle)
    s = sub.add_parser("photobash", help="collage: layer photos with masks, blends and art effects; realistic: "
                       "photobash cutout|scene|check|bench|example (docs/production/photobash.md)")
    s.add_argument("images", nargs="+", help="collage: photos (the first is the base unless --spec says otherwise). "
                   "Realistic: an action (cutout IMAGE, scene SPEC, check SPEC, bench, example) and its target")
    s.add_argument("--out", help="output picture/clip/folder; <out>.json keeps the resolved spec or report")
    s.add_argument("--model", default="birefnet-lite", help="cutout: birefnet-lite, birefnet, object, person or "
                   "text:<what>")
    s.add_argument("--no-sheet", action="store_true", help="check: skip the before/after sheet")
    s.add_argument("--spec", help="spec JSON; without it a plan is drawn from --style and --seed")
    s.add_argument("--style", default="film", choices=["dream", "noir", "print", "glitch", "film"])
    s.add_argument("--seed", type=int, default=0)
    s.add_argument("--size", default="1080x1350", help="WxH (4:5 feed default)")
    s.set_defaults(fn=_cmd_photobash)
    s = sub.add_parser("readme", help="README presentation assets in one identity: hero banner with the proof number, "
                                      "nested architecture SVG, curve and terminal GIFs, contact sheet "
                                      "(docs/production/readme-kit.md)")
    s.add_argument("action", choices=["build", "shot", "sheet", "example"])
    s.add_argument("target", nargs="*", help="build: readme.json; shot: README.md; sheet: images")
    s.add_argument("--only", help="build: comma list of hero,diagram,curve,term")
    s.add_argument("--out", help="sheet: output JPEG; shot: folder"); s.set_defaults(fn=_cmd_readme)
    s = sub.add_parser("recolor", help="pull a palette from any picture and regrade a photo/video into it; "
                       "`reel` renders the palette-pull demo reel (docs/production/recolor.md)")
    s.add_argument("action", choices=["palette", "image", "video", "reel", "example"])
    s.add_argument("src", nargs="?", help="picture (palette), photo (image), clip (video) or spec.json (reel)")
    s.add_argument("out", nargs="?", help="output file; reel: .mp4 (default out/reel.mp4 beside the spec)")
    s.add_argument("--ref", help="picture to pull the palette from")
    s.add_argument("--colors", metavar="#hex,#hex,...", help="fixed palette instead of --ref")
    s.add_argument("-k", type=int, default=5, help="palette size")
    s.add_argument("--strength", type=float, default=1.0)
    s.add_argument("--keep-luma", type=float, default=0.45, help="0 = lightness from the palette, 1 = source's")
    s.add_argument("--keep-chroma", type=float, default=0.25, help="share of the source's own colour kept")
    s.add_argument("--at", metavar="S,S,...", help="reel: write stills at these seconds instead of the video")
    s.add_argument("--cube", help="video: also keep the 33^3 .cube LUT here")
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=_cmd_recolor)
    s = sub.add_parser("darkroom", help="raw photos into primes and crops, by hand or by agent: open, edits, new, "
                       "set, preview, check, prime, crop, origin, undo (docs/production/darkroom.md)")
    s.add_argument("action", choices=list(service.DARKROOM_ACTIONS) + ["serve", "setup"])
    s.add_argument("photo", nargs="?", help="the original (raw or JPEG), or a folder for `serve`")
    s.add_argument("--name", default="main", help="which edit of the photo")
    s.add_argument("--folder", help="the shoot: default is the photo's own folder (or its parent, out of gem/top/...)")
    s.add_argument("--set", dest="changes", action="append", metavar="KEY=VALUE",
                   help="`set`: a slider or path, e.g. exposure=0.4 or mask.sky.exposure=+=0.3 (repeat)")
    s.add_argument("--force", action="store_true", help="`set`: change a slider a person locked")
    s.add_argument("--by", choices=["agent", "person", "auto", "import"], default="agent")
    s.add_argument("--why", default="", help="what this version is for")
    s.add_argument("--ratio", help="`crop`: 4x5, 1x1, 9x16, ... or WxH")
    s.add_argument("--at", metavar="X,Y", help="`crop`: where to place it, 0..1 (default centred)")
    s.add_argument("--zoom", type=float, default=1.0, help="`crop`: go in tighter than the largest box")
    s.add_argument("--crop-name", dest="crop_name", help="`crop`: name to save it under (default the ratio)")
    s.add_argument("--long", type=int, help="`preview`/`crop`: longest side in pixels")
    s.add_argument("--out", help="`preview`: where to write the JPEG")
    s.add_argument("--path", help="`origin`: the prime or crop file to read")
    s.add_argument("--to", type=int, help="`undo`: which version (default: the one before)")
    s.add_argument("--host", default="127.0.0.1", help="`serve`")
    s.add_argument("--port", type=int, default=8791, help="`serve`")
    s.set_defaults(fn=_cmd_darkroom)
    s = sub.add_parser("wrapped", help="Wrapped-style story cards (any picture, any text) as PNG or a looping video")
    s.add_argument("spec", nargs="?", metavar="SPEC.json", help="one card or a list; see --example")
    s.add_argument("--example", metavar="profile|stats|songs|artist", help="print a starter spec and exit")
    s.add_argument("--video", action="store_true", help="also write a seamless .mp4 loop (the gradient drifts)")
    s.add_argument("--seconds", type=float, default=6.0)
    s.add_argument("--post", action="store_true", help="also write a 4:5 feed version of each card (-post.png)")
    s.add_argument("--out", metavar="DIR", help="default: out/ beside the spec")
    s.set_defaults(fn=_cmd_wrapped)
    s = sub.add_parser("sponge", help="soak up inspo (reel links, screenshots, Drive folders): 1 fps sheets, a cheap "
                       "card per item (idea, aesthetic, edit, remake, audience, gaps), a capability backlog")
    s.add_argument("action", choices=["add", "run", "show", "rollup", "check"])
    s.add_argument("sources", nargs="*", help="add: files, folders or reel URLs; check: SOURCE OURS (transformed enough?)")
    s.add_argument("--id", action="append", help="run/show: only these item ids (repeat)")
    s.add_argument("--tag", default="")
    s.add_argument("--deep", action="store_true", help="add: give these the full two-pass study (5+ fps)")
    s.add_argument("--note", default="", help="add: what Muk said about it")
    s.add_argument("--max-usd", type=float, default=1.0, help="run: spend cap for this run (max 5)")
    s.add_argument("--engine", choices=["auto", "flash", "intern"], default="auto",
                   help="run: intern = free, text-only from prior notes; auto picks intern where notes exist")
    s.add_argument("--notes", action="append", help="run: folders with hand-written index .md files to cite")
    s.add_argument("--no-words", action="store_true", help="run: skip the transcript")
    s.add_argument("--limit", type=int)
    s.add_argument("--redo", action="store_true", help="run: re-card done items; rollup: re-cluster gaps (intern)")
    s.set_defaults(fn=_cmd_sponge)
    s = sub.add_parser("corpus", help="standing niche corpus: Apify pulls, one fixed schema per post (local intern), "
                       "format medians with n, scatter page, ledger priors, agent-hours counter")
    s.add_argument("action", choices=["pull", "resnap", "work", "rank", "page", "status", "prior"])
    s.add_argument("format", nargs="?", help="prior: the format name")
    s.add_argument("--niche")
    s.add_argument("--force", action="store_true", help="pull: ignore every_hours")
    s.add_argument("--lane", choices=["prep", "extract"], default="extract", help="work: which lane")
    s.add_argument("--forever", action="store_true", help="work: keep going, sleep when idle")
    s.add_argument("--limit", type=int)
    s.add_argument("--out", help="page: output file")
    s.add_argument("--export", help="rank: also copy top-decile cards to this folder")
    s.set_defaults(fn=_cmd_corpus)
    s = sub.add_parser("illustrate", help="a talking clip -> a picture for every named thing (collected), one-word "
                       "captions, varied layouts (card/stack/band/full/split/pip/credit)")
    s.add_argument("action", choices=["draft", "fill", "render", "run"])
    s.add_argument("target", help="the talking clip (draft/run) or its plan.json (fill/render/run)")
    s.add_argument("--out", metavar="DIR", help="work folder; default <clip>-illustrate/ beside the clip")
    s.add_argument("--context", default="", help="draft: what the video is for")
    s.add_argument("--handle", default="", help="draft: end card handle, e.g. @muk")
    s.add_argument("--music", help="draft: a music bed, ducked under the voice")
    s.add_argument("--preview", action="store_true", help="render at half size, fast")
    s.add_argument("--look", choices=["default", "explainer"], default="default",
                   help="explainer: pictures above the head, equations, yellow keyword titles, bold sans captions")
    s.add_argument("--tiers", help="comma-separated tier board rows, top first (adds a tier board that fills in)")
    s.add_argument("--cta", default="", help='end line, e.g. \'Comment "MATH"\' (quoted part in yellow)')
    s.set_defaults(fn=_cmd_illustrate)
    s = sub.add_parser("collect", help="collect pictures for an edit: free image search, ranked, with provenance; "
                       "--shot URL screenshots a page")
    s.add_argument("queries", nargs="*", help="one search per argument, e.g. 'NeXT cube logo'")
    s.add_argument("-n", type=int, default=4, help="pictures to keep per query")
    s.add_argument("--kind", choices=["photo", "logo", "screenshot"], default="photo")
    s.add_argument("--shot", action="append", metavar="URL", help="screenshot this page (repeat)")
    s.add_argument("--dark", action="store_true", help="--shot in dark mode")
    s.add_argument("--no-rank", action="store_true", help="skip the SigLIP ranking (no GPU/CPU model load)")
    s.add_argument("--out", metavar="DIR", help="default: data/collect/")
    s.set_defaults(fn=_cmd_collect)
    s = sub.add_parser("board", help="board carousel slides: title in the middle, tilted cards with captions around it")
    s.add_argument("spec", nargs="?", metavar="DECK.json", help="a deck; see --example")
    s.add_argument("--example", metavar="elegant|chaos|y2k|techpunk|swiss|win98", help="print a starter deck and exit")
    s.add_argument("--style", choices=["elegant", "chaos", "y2k", "techpunk", "swiss", "win98"], help="re-render the deck in this look")
    s.add_argument("--out", metavar="DIR", help="default: out/ beside the deck")
    s.set_defaults(fn=_cmd_board)
    s = sub.add_parser("stills", help="movie stills: flexible subtitles, frames, Y2K overlays and film looks "
                                      "(AUT-614)").add_subparsers(dest="sub", required=True)
    n = s.add_parser("example", help="a starter spec (canvas + bars + dialogue + premise + one look); "
                                     "--preset list shows every preset name")
    n.add_argument("--preset", action="extend", nargs="+", default=None,
                   help="'list' prints every text/frame/look preset name; several tokens per flag, or repeat the flag")
    n.set_defaults(fn=_cmd_stills)
    n = s.add_parser("render", help="render a spec: one PNG per slide, sheet.jpg and check.json")
    n.add_argument("spec", metavar="SPEC.json")
    n.add_argument("--out", help="default: out/ beside the spec")
    n.add_argument("--script", help="approved subtitle lines (text file); slide text that differs fails. A deliberate "
                                    "change is a row `old => new :: reason`")
    n.add_argument("--preset", action="extend", nargs="+", default=None, metavar="KIND/NAME",
                   help="patch the set-level defaults, e.g. frame/white look/vhs-tape text/yellow-narrow "
                        "(several tokens per flag, or repeat the flag)")
    n.set_defaults(fn=_cmd_stills)
    n = s.add_parser("check", help="re-run the measured check: SPEC (full render) or an already-rendered OUT dir")
    n.add_argument("spec", metavar="SPEC.json|OUT_DIR")
    n.add_argument("--out", help="default: out/ beside the spec")
    n.add_argument("--script", help="approved subtitle lines (see render --script)")
    n.add_argument("--preset", action="extend", nargs="+", default=None, metavar="KIND/NAME")
    n.set_defaults(fn=_cmd_stills)
    n = s.add_parser("carousel", help="finished carousel folder (any tool): same size, at least 1080 wide; "
                                      "writes edges.jpg for the per-slide edge check")
    n.add_argument("spec", metavar="FOLDER")
    n.add_argument("--out", help="edges sheet path (default: edges.jpg in the folder)")
    n.set_defaults(fn=_cmd_stills)
    s = sub.add_parser("inspire", help="tear down stored posts and write an actionable report (what to film/build)")
    s.add_argument("ids", nargs="*", type=int, metavar="CONTENT_ID", help="default: every stored post with media")
    s.add_argument("--since", metavar="YYYY-MM-DD", help="only posts observed (grabbed) since this date")
    s.add_argument("--relation", choices=["ours", "friend", "external"]); s.set_defaults(fn=_cmd_inspire)
    s = sub.add_parser("breakdown", help="measured shot-by-shot breakdown of a reel as a VIDEO.md package; with "
                       "--golden, a measured pass/warn/fail compare against the golden (CPU, no model); a picture "
                       "path instead of a video needs --golden and runs the still compare (element positions, "
                       "sizes, colours, missing/extra pieces, texture density)")
    s.add_argument("video", help="a reel, or a picture (png/jpg/webp/bmp) to measure against --golden")
    s.add_argument("-o", "--out", help="package folder, or the compare .md file")
    s.add_argument("--layout", choices=["full", "codesweat"], default="full",
                   help="regions to track; codesweat = the G1 stack (top / band / face)")
    s.add_argument("--full", action="store_true", help="measure every frame at the native rate (dips, jump cuts, "
                   "overlays, reused footage, cadence) and write a LEDGER.md package")
    s.add_argument("--golden", metavar="MP4", help="compare VIDEO against this golden instead of writing a package; also writes a synced "
                   "side-by-side .mp4 beside the .md")
    s.set_defaults(fn=_cmd_breakdown)
    s = sub.add_parser("study", help="the standard two-pass reel study: a Gemini video model watches the reel with "
                       "sound at 10+ fps (frame strip), every frame is measured, the two are reconciled with "
                       "close-look sheets (STUDY.md per reel)")
    s.add_argument("targets", nargs="+", help="reel URLs or video files")
    s.add_argument("-o", "--out", help="studies folder (default data/studies; one subfolder per reel)")
    s.add_argument("--context", default="", help="what the reel is to you, passed to the model as data")
    s.add_argument("--fps", type=float, default=10.0, help="pass-1 sampling rate of the reel (default 10)")
    s.add_argument("--model", help="gateway model (default `study`, the Flash tier through the gateway route)")
    s.add_argument("--pro", action="store_true", help="pass 1 on the Pro tier (`study-pro`, gemini-4-carbon, ~5x the cost): when "
                   "the inside of a clip to copy matters or Flash missed something the ledger shows")
    s.add_argument("--max-usd", type=float, help="cap per study (default the cost cap, US$1)")
    s.add_argument("--confirm-over-5", action="store_true", help="allow a cap over US$5 (Muk said yes)")
    s.add_argument("--no-watch", action="store_true", help="skip pass 1 (no model, no cost)")
    s.add_argument("--no-sheets", action="store_true", help="skip the close-look sheets")
    s.set_defaults(fn=_cmd_study)
    s = sub.add_parser("cut", help="footage reels (the dayinlife shape): scan a footage tree, pace and exposure-match "
                       "an edit.json, pre-cut private screens, render captioned cards, add key clicks "
                       "(docs/production/footage.md)")
    s.add_argument("action", choices=["scan", "pace", "match", "screens", "render", "audio", "needs", "steady",
                                          "looks", "fx", "beats", "listen", "grid", "legible", "stack", "sharpest", "count"])
    s.add_argument("target", help="the footage folder (scan), a clip (steady, looks, fx), a reel (listen), a beats "
                   "spec (beats), a song or reel (grid), a captioned video (legible) or the edit.json (everything else)")
    s.add_argument("--footage", help="raw clips folder (default <project>/broll)")
    s.add_argument("--work", help="work folder: pre/, luts/, render cache (default the edit's folder)")
    s.add_argument("-o", "--out", help="outputs folder (default <project>/outputs/<version>); scan: the cache json")
    s.add_argument("--only", type=int, nargs="*", help="render: just these card numbers, reuse the rest")
    s.add_argument("--fit", action="store_true", help="pace: tighten cards to read time + slack (rewrites the edit)")
    s.add_argument("--slack", type=float, default=0.7)
    s.add_argument("--keep", type=int, nargs="*", help="pace --fit / match: leave these cards alone")
    s.add_argument("--target-luma", type=float, default=105.0, help="match: mean luma to aim for (0-255)")
    s.add_argument("--src", help="audio: the rendered cut; grid: a reel whose cuts to check against the grid"); s.add_argument("--dst", help="audio / steady: the output file")
    s.add_argument("--clicks", type=float, default=-3.0, help="audio: key click peak in dBFS")
    s.add_argument("--tz", default="America/Toronto", help="scan: the zone the footage was shot in")
    s.add_argument("--search", action="store_true", help="needs: search the indexed footage (SigLIP; take the GPU lock)")
    s.add_argument("--strength", type=float, default=0.85, help="steady: share of a fast exposure swing to remove")
    s.add_argument("--stack", help="looks: comma-separated preset names; fx: a preset or a JSON list of vfx steps")
    s.add_argument("--at", type=float, default=0.0, help="looks / fx: start time in the clip (s); grid: where the bed starts in the song")
    s.add_argument("--dur", type=float, help="looks / fx / grid: seconds to process (looks default 3, fx and grid the rest)")
    s.add_argument("--ref", help="listen: the source the music bed was cut from; legible: the render without captions")
    s.add_argument("--ref-in", type=float, default=0.0, help="listen: where in --ref the bed starts (s)")
    s.add_argument("--no-pin", metavar="WHY", help="beats: render a kind=trend project that has no pin/pin.json "
                   "(the reason is logged in reel.json)")
    s.add_argument("--over-cap", metavar="REASON", help="beats: render past the project's 3-version cap (reel.json); "
                   "give Muk's reason, it is recorded")
    s.set_defaults(fn=_cmd_cut)
    s = sub.add_parser("trend", help="trend reels: pin the refs' timing, drop, clips and taste questions before "
                       "cutting, then build v1 on the refs' timeline (3-version cap; docs/playbooks/trend.md)")
    s.add_argument("action", choices=["pin", "build", "v1"])
    s.add_argument("project", help="the reel's project folder (pin/, reel.json, work/, outputs/ go in it)")
    s.add_argument("--ref", action="append", default=[], help="pin: a trend example, URL or file (repeat)")
    s.add_argument("--clip", action="append", default=[], help="pin: an input clip, in timeline order (repeat)")
    s.add_argument("--bed", help="pin: the audio bed (default the first ref's audio)")
    s.add_argument("--over-cap", metavar="REASON", help="build: render past the 3-version cap with Muk's reason")
    s.set_defaults(fn=_cmd_trend)
    s = sub.add_parser("dayx", help="'day X of making Y': multi-device recordings (voice, iPad, face cam, laptop) in "
                       "one day folder -> synced, editorially cut 9:16 reel with re-take requests "
                       "(docs/production/dayx.md)")
    s.add_argument("action", choices=list(service.DAYX_ACTIONS))
    s.add_argument("target", help="the day folder, or its Drive path making-<y>/day-<NN>")
    s.add_argument("--force", action="store_true", help="sync: redo files that already have offsets")
    s.add_argument("--no-llm", action="store_true", help="cut: keep every clean line in order (no model)")
    s.add_argument("--fresh", action="store_true", help="cut: re-plan instead of keeping dayx_plan.json")
    s.add_argument("--search", action="store_true", help="source: search Muk's indexed footage (GPU lock)")
    s.add_argument("--max-usd", type=float, help="cut: model budget (default the cost cap, US$1)")
    s.add_argument("--seconds", default="30-60", help="cut: target speech length, lo-hi seconds")
    s.add_argument("--hook", help="rig: the hook caption for beat 1 (from the episode brief)")
    s.set_defaults(fn=_cmd_dayx)
    s = sub.add_parser("series", help="a Day N series cut: review (hook, length, safe-area captions, banner/chip, "
                                      "strict receipts + leak; non-zero on a strict failure) or pack (ready-to-post)")
    s.add_argument("action", choices=list(service.SERIES_ACTIONS))
    s.add_argument("cut", help="the cut (.mp4); its render plan and session files sit beside it")
    s.add_argument("--ep", type=int, help="episode number (default: the plan's day)")
    s.add_argument("--target", help="review: target length lo-hi seconds (default series.json or 25-45)")
    s.add_argument("--no-llm", action="store_true", help="no cheap-model notes or hook drafts")
    s.add_argument("--keyword", help="pack: the comment keyword (default series.json)")
    s.set_defaults(fn=_cmd_series)
    s = sub.add_parser("demo", help="record a real local site as a polished demo (cursor, typing, camera, "
                                    "virtual clock: no dropped frames or slow pages on screen)")
    s.add_argument("action", choices=["record", "compose", "check"])
    s.add_argument("target", help="record: demo script (YAML/JSON); compose: a .take folder; check: an .mp4")
    s.add_argument("out", nargs="?", help="the .mp4 to write (record, compose)")
    s.add_argument("--camera", help='JSON camera options, e.g. \'{"max_zoom": 2.2, "lead": 0.7}\'')
    s.add_argument("--no-audio", action="store_true", help="no keystroke/click audio track")
    s.set_defaults(fn=_cmd_demo)
    s = sub.add_parser("worksim", help="codesweat: fake draw.io build with a scripted cursor, pan/zoom camera "
                                       "and synced keystrokes (the released ER reel's engine)")
    s.add_argument("action", choices=["render", "still", "reel", "layout"]); s.add_argument("spec")
    s.add_argument("out", help="render/still: a file; reel: a folder (blank.mp4, preview.mp4, top.mp4, keys.wav)")
    s.add_argument("--caption", help="reel: preliminary caption burned into preview.mp4 (\\n for a line break)")
    s.add_argument("--seconds", type=float, default=14.0)
    s.add_argument("--start", type=float, default=0.0, help="sim seconds of empty canvas to skip")
    s.add_argument("--tail", type=float, default=2.2, help="video seconds for the closing zoom-out reveal")
    s.add_argument("--at", type=float, default=0.6, help="still: fraction of the build")
    s.add_argument("--keys", metavar="WAV", help="render: also write keystroke audio locked to the video")
    s.add_argument("--synth-keys", action="store_true", help="synthesise keys instead of Muk's typing recording")
    s.set_defaults(fn=_cmd_worksim)
    s = sub.add_parser("history", help="Muk's past words to Wonhee: show (pull up turns), mine (cheap digests), "
                                       "distill (analyst rewrites docs/taste/LEARNED.md)")
    s.add_argument("action", choices=["show", "mine", "distill"])
    s.add_argument("--grep", help="show: regex over Muk's words and the agent excerpt before them")
    s.add_argument("--limit", type=int, default=40)
    s.add_argument("--max-usd", type=float, default=1.0, help="spend cap for this run (over $5 needs Muk's ok)")
    s.add_argument("--dry-run", action="store_true", help="count turns and estimate cost, call nothing")
    s.add_argument("--no-paperclip", action="store_true", help="transcripts only")
    s.set_defaults(fn=_cmd_history)
    s = sub.add_parser("postgame", help="write an Instagram insights snapshot (JSON read off the 9 screenshots) into its "
                                        "post-game analysis and the registry; `postgame schema` prints the JSON shape")
    pg = s.add_subparsers(dest="pg", required=True)
    pa = pg.add_parser("add"); pa.add_argument("snapshot", help="path to the JSON, or the JSON text")
    pa.add_argument("--pga", help="PGA file (default docs/postgame/<slug>.md)")
    pa.add_argument("--dry-run", action="store_true", help="print the section, write nothing")
    pa.add_argument("--force", action="store_true", help="write even when the consistency check warns")
    pi = pg.add_parser("ingest", help="read the screenshots with the vision model (one paid call), then write like `add`")
    pi.add_argument("slug", help="the PGA file stem, e.g. 2026-11-11-workin-on-a-weekend")
    pi.add_argument("images", nargs="+", help="the Reel insights screenshots, any order")
    pi.add_argument("--posted", required=True, metavar="YYYY-MM-DD")
    pi.add_argument("--taken", metavar="YYYY-MM-DD[ HH:MM]", help="screenshot date and phone clock (default today)")
    pi.add_argument("--clip-seconds", type=float, help="override the clip length read off the retention graph")
    pi.add_argument("--dry-run", action="store_true"); pi.add_argument("--force", action="store_true")
    pg.add_parser("schema"); s.set_defaults(fn=_cmd_postgame)
    s = sub.add_parser("ready", help="the daily ready-to-post pack on Drive (files, caption, hashtags, slot, prediction); "
                                     "never posts. `ready score ITEM SNAPSHOT` scores a prediction, `ready posted ITEM`")
    s.add_argument("action", nargs="?", default="make", choices=["make", "score", "posted"])
    s.add_argument("item", nargs="?"); s.add_argument("snapshot", nargs="?", help="score: JSON file or postgame slug")
    s.add_argument("--no-push", action="store_true", help="write the local copy only")
    s.add_argument("--repredict", action="store_true", help="append a fresh prediction row for every item")
    s.add_argument("--date", help="posted: the day it went up"); s.add_argument("--unconfirmed", action="store_true")
    s.set_defaults(fn=_cmd_ready)
    s = sub.add_parser("stage", help="Drive content/stage: one folder per reel (brief, pin, versions, review, notes) "
                                     "and BOARD.md; staging only, never renders or posts")
    sc = s.add_subparsers(dest="sc", required=True)
    sn = sc.add_parser("new", help="write stage/<slug>/brief.md for one of the four cores (+ notes.md, review.md)")
    sn.add_argument("slug"); sn.add_argument("--core", required=True, choices=["counter", "consumer", "ladder", "research"])
    sn.add_argument("--card", help="the reel card id it came from, e.g. 2026-12-19-2")
    sn.add_argument("--state", choices=["idea", "brief"], default="brief", help="idea = parked for the lead to think about")
    sc.add_parser("board", help="regenerate stage/BOARD.md (slug, core, state, next action, owner, receipts)")
    s.set_defaults(fn=_cmd_stage)
    s = sub.add_parser("card", help="content cards (the audience-block contract): `check` runs the hard gates, "
                                    "`score` writes the prediction-ledger row, `schema` prints the JSON Schema, "
                                    "`morning` drafts the day's 3 reel cards")
    cc = s.add_subparsers(dest="cc", required=True)
    cp = cc.add_parser("check"); cp.add_argument("files", nargs="+", help="card JSON files (one card, a list, or "
                                                                          "{\"cards\": [...]})")
    cs = cc.add_parser("score", help="append the card's row to data/audience/ledger.csv (no actuals = the prediction)")
    cs.add_argument("file"); cs.add_argument("--card-id")
    cs.add_argument("--posted-at", metavar="YYYY-MM-DD[ HH:MM]")
    for k in ("reach", "sends", "saves", "follows", "keyword-comments", "profile-visits"):
        cs.add_argument(f"--{k}", type=int)
    cs.add_argument("--notes"); cs.add_argument("--dry-run", action="store_true")
    cm = cc.add_parser("morning", help="3 reel cards from the hot list (X velocity, scout) and the corpus top "
                                       "decile -> data/reel-cards/<day>/ and Drive reel-cards/<day>; never posts")
    cm.add_argument("--day", metavar="YYYY-MM-DD"); cm.add_argument("--no-push", action="store_true")
    cm.add_argument("--engine", choices=["flash", "intern", "template"], default="flash",
                    help="flash (gateway Flash tier, falls back to intern, then template) | intern | template")
    cm.add_argument("--scout-db", help="default ~/.local/share/automax/scout/scout.db (read-only)")
    cc.add_parser("schema"); s.set_defaults(fn=_cmd_card)
    s = sub.add_parser("ideate", help="ideas for posts and the b-roll to film, from saved posts + your brief "
                                      "(data/brief/*.md), each tagged with where it came from")
    s.add_argument("ids", nargs="*", type=int, metavar="CONTENT_ID", help="inspiration posts (default: all stored)")
    s.add_argument("-n", type=int, default=20, help="ideas to write (3-40)")
    s.add_argument("--focus", help='steer this batch, e.g. "cafe shoot day" or "carousels only"')
    s.add_argument("--engine", choices=["remote", "local"], default="remote", help="local = on-box model, $0")
    s.add_argument("--since", metavar="YYYY-MM-DD"); s.add_argument("--relation", choices=["ours", "friend", "external"])
    s.set_defaults(fn=_cmd_ideate)
    s = sub.add_parser("vibe", help="learn a look from reference photos, get a shooting guide, and edit your photos "
                                    "toward it (no image generation)")
    s.add_argument("photos", nargs="*", help="your photos to edit (none = just profile + guide)")
    s.add_argument("--like", action="append", required=True, metavar="REF",
                   help="reference folder, image or content:<id> photo post (repeatable)")
    s.add_argument("--name", default="look", help="name of the look, e.g. kpop-night")
    s.add_argument("--engine", choices=["local", "remote"], default="local", help="who picks the edit knobs")
    s.add_argument("--no-guide", action="store_true", help="skip the shooting guide")
    s.add_argument("--guide-engine", choices=["remote", "local"], default="remote",
                   help="who writes the guide: remote ~$0.003 (default, best), local $0")
    s.add_argument("--set", action="append", metavar="KNOB=VALUE", help="force an edit knob, e.g. fisheye=0.6")
    s.set_defaults(fn=_cmd_vibe)
    s = sub.add_parser("filter", help="filters that give a vibe without copying anyone: the pack, AI-made ones "
                                      "from a description (saved for later), .cube export").add_subparsers(
        dest="sub", required=True)
    n = s.add_parser("list", help="the pack and your saved filters"); n.set_defaults(fn=_cmd_filter)
    n = s.add_parser("show", help="one filter's knobs and history"); n.add_argument("name")
    n.add_argument("--cube", metavar="FILE", help="also write its colour part as a .cube LUT (CapCut, VN, Resolve)")
    n.set_defaults(fn=_cmd_filter)
    n = s.add_parser("apply", help="apply a pack or saved filter to photos"); n.add_argument("name")
    n.add_argument("photos", nargs="+"); n.add_argument("--intensity", type=float, default=None,
                                         help="0..2 (default: your usual for this filter, else 1)")
    n.add_argument("--out", help="folder to write into"); n.set_defaults(fn=_cmd_filter)
    n = s.add_parser("make", help='make a filter from a vibe: wonhee filter make "late-summer film, a bit '
                                  'faded" --name late-summer --on a.jpg b.jpg')
    n.add_argument("description"); n.add_argument("--name", required=True)
    n.add_argument("--on", nargs="+", required=True, metavar="PHOTO", help="1-3 photos to tune it on")
    n.add_argument("--from", dest="start", metavar="FILTER", help="tweak this pack or saved filter instead")
    n.add_argument("--rounds", type=int, default=3, help="render-review-adjust rounds (default 3)")
    n.add_argument("--engine", choices=["local", "remote"], default="local", help="local = on-box model, $0")
    n.set_defaults(fn=_cmd_filter)
    n = s.add_parser("calibrate", help="measure which knobs the reviewer model can see (hidden from it if not): "
                                       "wonhee filter calibrate --on a.jpg b.jpg --n 40")
    n.add_argument("--on", nargs="+", metavar="PHOTO", help="photos to build the puzzles from (required)")
    n.add_argument("--n", type=int, default=40, help="number of puzzles (default 40)")
    n.add_argument("--engine", choices=["local", "remote"], default="local")
    n.set_defaults(fn=_cmd_filter)
    s = sub.add_parser("track", help="GPU: follow a subject through a clip (SAM 2.1): mask video + box per frame")
    s.add_argument("video"); s.add_argument("--prompt", help="what to follow, e.g. 'person', 'white plate'")
    s.add_argument("--box", help="first-frame box x1,y1,x2,y2 in source pixels, instead of --prompt")
    s.add_argument("--start", type=float, default=0.0); s.add_argument("--dur", type=float)
    s.add_argument("--out", help="output folder (default <data>/tracks/<clip>-<prompt>)")
    s.set_defaults(fn=_cmd_track)
    s = sub.add_parser("fruitface", help="CPU: a person's real eyes and mouth on an object (talking fruit), tracked "
                                         "and colour-blended, with a per-frame ledger")
    s.add_argument("face", help="mostly-still face clip"); s.add_argument("object", help="object clip")
    s.add_argument("--box", required=True, help="object box x1,y1,x2,y2 on the reference frame, 1080-wide pixels")
    s.add_argument("--ref", type=float, required=True, help="source time (s) of the reference frame in the object clip")
    s.add_argument("--obj-start", type=float, default=0.0, help="where the object window starts (s)")
    s.add_argument("--obj-dur", type=float, help="object window length (s); ping-pongs if the face clip is longer")
    s.add_argument("--obj-speed", type=float, default=1.0, help="object playback speed, 0.5 = half-speed slow motion")
    s.add_argument("--face-start", type=float, default=0.0); s.add_argument("--dur", type=float)
    s.add_argument("--params", help='JSON overrides of fruitface.Params, e.g. \'{"eye_y": 0.36, "mouth_gain": 2}\'')
    s.add_argument("--voice-pitch", type=float, metavar="SEMITONES",
                   help="raise the voice, timing kept (lips stay in sync); +9..+12 is the talking-fruit voice")
    s.add_argument("--voice-formant", choices=["preserved", "shifted"],
                   help="preserved (default): high but mouth-like; shifted: sped-up chipmunk timbre")
    s.add_argument("--voice-lufs", type=float, metavar="LUFS", help="bring the voice to this loudness, e.g. -16")
    s.add_argument("--name", default="fruitface"); s.add_argument("--out", help="output folder")
    s.set_defaults(fn=_cmd_fruitface)
    s = sub.add_parser("depth", help="depth map of a photo (Depth Anything V2); --blur for fake shallow focus")
    s.add_argument("image"); s.add_argument("--blur", type=float, default=0.0, help="lens blur strength, e.g. 1")
    s.add_argument("--focus", type=float, help="depth to keep sharp, 0 (far) .. 1 (near); default the nearest")
    s.add_argument("--out", help="output folder (default: next to the image)")
    s.set_defaults(fn=_cmd_depth)
    s = sub.add_parser("audio", help="check or clean a clip's audio on the box: denoise, peaks, -14 LUFS loudness")
    s.add_argument("file"); s.add_argument("--preset", choices=["voice", "mixed", "music"], default="voice")
    s.add_argument("--check", action="store_true", help="measure only"); s.add_argument("--out", help="write here")
    s.add_argument("--isolate", action="store_true", help="GPU: split the voice from music / street noise first")
    s.add_argument("--music-db", type=float, metavar="DB", help="with --isolate: keep the music this many dB down, e.g. -15")
    s.add_argument("--sync", metavar="RAW", help="measure only: how many ms this clip's audio trails RAW's (limit 5)")
    s.set_defaults(fn=_cmd_audio)
    s = sub.add_parser("make", help="build a reel of one kind from a short JSON spec (wonhee make list; "
                                    "wonhee make <kind> shows its keys); drafts at 540 px unless --final")
    s.add_argument("format", help="a kind from `wonhee make list`, or list")
    s.add_argument("spec", nargs="?", help="the spec JSON file (omit to read the kind's README)")
    s.add_argument("--out", help="output folder (default: <spec folder>/<kind>-out)")
    s.add_argument("--final", action="store_true", help="full 1080x1920 render instead of the draft")
    s.add_argument("--plan", action="store_true", help="timeline only: print resolved times and the ffmpeg command, "
                                                       "render nothing")
    s.set_defaults(fn=_cmd_make)
    s = sub.add_parser("caption", help="plan a native Instagram caption: text, Classic/Modern, label mode for the "
                                       "background, and where it goes; writes <stem>.slot.json and .slot.png")
    s.add_argument("file", help="the video (or a still) the caption goes over")
    s.add_argument("--text", required=True, help="the caption; \\n for a forced line break")
    s.add_argument("--style", choices=["classic", "modern"], help="default: classic for short lines, modern for long")
    s.add_argument("--mode", choices=["plain_white", "plain_black", "label_white", "label_black", "outline"],
                   help="default: chosen from the background's brightness and busyness")
    s.add_argument("--at", choices=["auto", "top", "upper", "middle", "lower"], default="auto")
    s.add_argument("--start", type=float, default=0.0); s.add_argument("--end", type=float)
    s.add_argument("--out", help="folder for the outputs (default: next to the file)")
    s.add_argument("--preview", action="store_true", help="also write a 540 px draft with the caption burned in")
    s.set_defaults(fn=_cmd_caption)
    s = sub.add_parser("beats", help="measure a sound's beats, gaps and drops (cut times from the waveform, not a "
                                     "guess); writes <stem>.beats.json and a .beats.png strip to check")
    s.add_argument("file", help="any audio or video file")
    s.add_argument("--out", help="folder for the json and png (default: next to the file)")
    s.add_argument("--window", nargs=2, type=float, metavar=("START", "END"),
                   help="seconds treated as the song, e.g. to skip a screen recording's end screen")
    s.add_argument("--bpm", type=float, help="known tempo (short clips: take it from the parent track)")
    s.set_defaults(fn=_cmd_beats)
    s = sub.add_parser("check", help="automatic checks on a render: format, black/frozen/silent stretches, "
                                     "loudness, loop seam, text in Instagram's safe zones")
    s.add_argument("file"); s.add_argument("--out", help="folder for <stem>.check.json")
    s.set_defaults(fn=_cmd_check)
    s = sub.add_parser("assure", help="assurance-pyramid checks on a cut: timeline (layer 2, the spec before render) or "
                                      "export (layer 3, the rendered file); exit 1 on FAIL (docs/production/assurance.md)")
    s.add_argument("action", choices=["timeline", "export"])
    s.add_argument("path", help="a spec / render, or a project folder (newest one)")
    s.set_defaults(fn=_cmd_assure)
    s = sub.add_parser("packet", help="the review packet for a draft: contact sheet at every cut and caption change "
                                      "plus the loop seam, checks, the viewer's read, a reply template")
    s.add_argument("file"); s.add_argument("--out", help="folder for <stem>.packet.png/.md")
    s.add_argument("--watch", action="store_true", help="also run the viewer (about $0.001)")
    s.add_argument("--intended", help="the intended joke, told to the viewer after it answers (runs it if needed)")
    s.set_defaults(fn=_cmd_packet)
    s = sub.add_parser("fx", help="editing techniques: map (catalog by status/purpose + method upgrades), why "
                                  "<technique> (its primitive chain), run <technique> <clip> --out (docs/production/"
                                  "techniques.md)").add_subparsers(dest="sub", required=True)
    n = s.add_parser("map"); n.add_argument("--purpose"); n.add_argument("--status"); n.set_defaults(fn=_cmd_fx)
    n = s.add_parser("why"); n.add_argument("technique", nargs="+"); n.set_defaults(fn=_cmd_fx)
    n = s.add_parser("run"); n.add_argument("technique"); n.add_argument("clip"); n.add_argument("--out", required=True)
    n.add_argument("--params", help="JSON, e.g. '{\"text\": \"MAX\", \"occluders\": [\"hand\"]}'")
    n.add_argument("--matte", help="matte method: sam2-track (default, GPU), birefnet, u2net")
    n.add_argument("--strength", type=float, help="stabilize_shot: 0 light .. 1 heavy (default 0.6); same as --params")
    n.set_defaults(fn=_cmd_fx)
    s = sub.add_parser("bundle", help="measure a clip's primitives once (matte per prompt, face, words, beats, "
                                      "depth), cached by content and method version")
    s.add_argument("clip"); s.add_argument("--need", default="matte", help="comma list: matte,face,words,beats,depth")
    s.add_argument("--prompt", action="append", help="what the matte follows (repeat: person, then hand)")
    s.add_argument("--method", action="append", help="primitive=method, e.g. matte=birefnet")
    s.add_argument("--force", action="store_true")
    s.set_defaults(fn=_cmd_bundle)
    s = sub.add_parser("voice", help="the owner's voice rules: check a caption against them, or show them")
    s.add_argument("action", choices=["check", "show"]); s.add_argument("text", nargs="?", default="")
    s.add_argument("--kind", default="", help="the post's kind(s), comma separated, for scoped rules")
    s.set_defaults(fn=_cmd_voice)
    s = sub.add_parser("joke", help="the joke card (joke.json) to agree before building: new, check, show")
    s.add_argument("action", choices=["new", "check", "show"]); s.add_argument("folder")
    s.add_argument("--fields", help="new: JSON of the fields already known")
    s.add_argument("--idea", help="new: start from an idea, ideas.json:N")
    s.set_defaults(fn=_cmd_joke)
    s = sub.add_parser("ideas", help="idea matrix: many joke cards for a topic, ranked against the voice rules and "
                                     "past results (paid: about $0.05-0.50)")
    s.add_argument("topic"); s.add_argument("--n", type=int, default=24); s.add_argument("--top", type=int, default=5)
    s.add_argument("--out"); s.add_argument("--model", help="OpenRouter model id (default: the configured one)")
    s.add_argument("--results", help="past posts and results (default docs/postgame/REGISTRY.md)")
    s.set_defaults(fn=_cmd_ideas)
    s = sub.add_parser("loop", help="find the window of a take whose end matches its start (a seamless Reels loop)")
    s.add_argument("file"); s.add_argument("--length", type=float, required=True, help="loop length in seconds")
    s.add_argument("--earliest", type=float, default=0.0, help="earliest in-point")
    s.add_argument("--latest", type=float, help="latest in-point")
    s.set_defaults(fn=_cmd_loop)
    s = sub.add_parser("watch", help="a cheap vision model watches a draft as a stranger would (the joke it gets, "
                                     "dead stretches, the ending, one fix); about half a cent")
    s.add_argument("file", help="the draft video")
    s.add_argument("--intended", help="the joke you meant; it is checked after the viewer says what it got")
    s.add_argument("--context", help="extra framing for the viewer, e.g. the account's niche")
    s.add_argument("--model", help="OpenRouter model id (default: gemini flash-lite)")
    s.add_argument("--out", help="folder for <stem>.watch.json (default: next to the file)")
    s.set_defaults(fn=_cmd_watch)
    s = sub.add_parser("viz", help="pictures from data: a repo's dependency graph, disk treemap, commit heatmap or "
                                   "language mix, or a WaveSim shader still; optional --then finishing")
    s.add_argument("kind", choices=["depgraph", "diskviz", "history", "wavegen"])
    s.add_argument("path", nargs="?", help="folder to draw (not used by wavegen)")
    s.add_argument("--rev", help="draw the path as of this commit or tag")
    s.add_argument("--include", nargs="+", metavar="GLOB", help="only these files (gitignore-style)")
    s.add_argument("--exclude", nargs="+", metavar="GLOB", help="leave these out, e.g. private data folders")
    s.add_argument("--focus", nargs="+", metavar="GLOB", help="depgraph: only these files and their neighbours")
    s.add_argument("--hops", type=int, help="depgraph: import steps out from --focus (default 1)")
    s.add_argument("--chart", choices=["commits", "languages"], help="history: which chart (default commits)")
    s.add_argument("--branch", help="history commits: whose history (default HEAD)")
    s.add_argument("--layout", choices=["rect", "circle"], help="diskviz layout")
    s.add_argument("--labels", action="store_true", help="diskviz: bake file names into big cells")
    s.add_argument("--theme", choices=["paper", "dark", "both"], default="paper")
    s.add_argument("--size", help="WIDTHxHEIGHT (default 1200x600)")
    s.add_argument("--title"); s.add_argument("--name", help="output file stem")
    s.add_argument("--then", metavar="STEP", help="look=<preset> | filter=<name> | cutout=<kind>[:<background>]")
    s.add_argument("--set", action="append", default=[], metavar="k=v", help="any other node param")
    s.add_argument("--out", help="folder to write into"); s.set_defaults(fn=_cmd_viz)
    s = sub.add_parser("reel", help="make a reel in a style from a talking clip: `wonhee reel clip.mp4 --style legend`; "
                                    "`wonhee reel styles` lists them")
    s.add_argument("video", help="the clip (a path), or the word `styles` to list the styles")
    s.add_argument("--style", help="legend | explainer | scrapbook | series | list | lecture")
    s.add_argument("--title"); s.add_argument("--cta", help="closing line (or the closing lines of a list)")
    s.add_argument("--items", help='comma list: list entries, scrapbook chapters or lecture theses, e.g. "a, b, c"')
    s.add_argument("--inset", action="append", metavar="IMG", help="an image that pops in over the clip (repeatable, up to 4)")
    s.add_argument("--set", action="append", default=[], metavar="k=v",
                   help="any style slot, or tighten=on|off, encoder, quality, look=<preset>, engine=remote|local, name")
    s.set_defaults(fn=_cmd_reel)
    s = sub.add_parser("publish", help="upload a finished still to a site; prints its YAML entry")
    ps = s.add_subparsers(dest="site", required=True)
    n = ps.add_parser("muksite", help="muksite's Supabase image storage (needs SUPABASE_URL, SUPABASE_SERVICE_KEY)")
    n.add_argument("image", help="ref or file"); n.add_argument("--dark", help="dark-theme twin (ref or file)")
    n.add_argument("--slug", required=True, help="project id, e.g. awork")
    n.add_argument("--name", required=True, help="file name without extension, e.g. dependency-graph")
    n.add_argument("--caption", required=True); n.add_argument("--alt", required=True)
    n.add_argument("--size", default="hero", choices=["hero", "large", "medium", "small", "wide", "tall"])
    n.add_argument("--fit", default="partial", choices=["partial", "full"])
    n.add_argument("--overwrite", action="store_true", help="replace an image already published at that path")
    n.add_argument("--yes", action="store_true", help="confirm: the image becomes public")
    n.set_defaults(fn=_cmd_publish)
    s = sub.add_parser("worker", help="warm GPU worker: keeps models loaded, runs detached chains from a queue")
    ws = s.add_subparsers(dest="sub", required=True)
    n = ws.add_parser("serve", help="run in the foreground until stopped (SIGTERM finishes the current job)")
    n.add_argument("--lane", choices=["cuda"], default="cuda")
    n.add_argument("--preload", metavar="LIST", help="comma list of whisper,mask,separate,embed to load at start")
    n.add_argument("--name", help="worker name (default host-pid)")
    n.add_argument("--max-jobs", type=int, help="exit after this many jobs")
    n.add_argument("--drain", action="store_true", help="exit when the queue is empty")
    n.set_defaults(fn=_cmd_worker)
    ws.add_parser("status", help="workers, heartbeats and the job queue").set_defaults(fn=_cmd_worker)
    s = sub.add_parser("shots", help="index footage into shots (SigLIP2) and search them by description")
    ss = s.add_subparsers(dest="sub", required=True)
    n = ss.add_parser("index", help="cut, embed and tag one video's shots"); n.add_argument("video")
    n.set_defaults(fn=_cmd_shots)
    n = ss.add_parser("search", help='best-matching shots, e.g. "bus at sunset"'); n.add_argument("query")
    n.add_argument("-k", type=int, default=8); n.set_defaults(fn=_cmd_shots)
    n = ss.add_parser("scan", help="b-roll index: list Drive content/, fetch and measure only new raw clips (CPU), "
                                   "and make contact sheets of what still needs a description")
    n.set_defaults(fn=_cmd_shots)
    n = ss.add_parser("describe", help="b-roll index: merge written descriptions (JSON file) into the index")
    n.add_argument("what", metavar="NOTES.json"); n.set_defaults(fn=_cmd_shots)
    n = ss.add_parser("find", help='b-roll index: clips and moments by words, e.g. "train window night" (no GPU)')
    n.add_argument("what", metavar="WORDS"); n.add_argument("-k", type=int, default=10)
    n.add_argument("--clear", action="store_true", help="only clips with no privacy question")
    n.set_defaults(fn=_cmd_shots)
    n = ss.add_parser("moments", help="rank the good moments in a folder of raw clips (motion, faces, sound, CLIP labels; "
                                      "CPU): moments.json, shots.json for `cut`, a contact sheet per 20")
    n.add_argument("folder"); n.add_argument("--top", type=int, default=40)
    n.add_argument("--labels", metavar="FILE", help="replace the label list: one `label` or `label | weight` per line")
    n.add_argument("-o", "--out", help="new folder for this run (default: <home>/moments/<folder>-vN)")
    n.set_defaults(fn=_cmd_shots)
    n = ss.add_parser("publish", help="b-roll index: write INDEX.md, index.json, index.csv and thumbs/ to Drive")
    n.add_argument("-o", "--out", help="folder (default ~/drive/content/broll)"); n.set_defaults(fn=_cmd_shots)
    s = sub.add_parser("export", help="copy a result (video, image, images manifest, content:<id>) into a folder")
    s.add_argument("ref", help="64-hex sha or content:<id>"); s.add_argument("dest"); s.set_defaults(fn=_cmd_export)
    s = sub.add_parser("profile", help="workload profiler (gauge): `wonhee profile doctor`, `... run <workload>`; "
                                       "see docs/profiling/GUIDE.md")
    s.add_argument("rest", nargs=argparse.REMAINDER)
    return p


def _argv(argv) -> str:
    values = list(argv if argv is not None else sys.argv[1:])
    if 'creative' in values:
        for i, value in enumerate(values):
            if value == '--data' and i + 1 < len(values):
                values[i + 1] = '[structured arguments]'
            elif value.startswith('--data='):
                values[i] = '--data=[structured arguments]'
    if 'download' in values:
        index = values.index('download')
        if index + 1 < len(values):
            values[index + 1] = '[Drive link]'
    return " ".join(values)


def _creative_error(error) -> dict:
    from wonhee.intake import DownloadError
    message = str(error.args[0] if error.args else error)
    message = re.sub(r'https?://[^\s<>"\']+', '[link]', message)
    message = re.sub(r'(?i)(resourcekey|token|secret|password|api[_-]?key)\s*[:=]\s*[^\s,;]+',
                     r'\1=[redacted]', message)
    return {'error': {'code': 'transfer_failed' if isinstance(error, DownloadError) else 'invalid_request',
                      'message': message[:300], 'retryable': bool(getattr(error, 'retryable', False))}}


def main(argv: list[str] | None = None) -> int:
    raw = list(argv if argv is not None else sys.argv[1:])
    if raw[:1] == ["profile"]:  # hand the rest to gauge untouched; wonhee's settings and env are not needed
        from gauge.cli import main as gauge_main
        return gauge_main(raw[1:] or ["--help"])
    if argv is None and raw and raw[0] not in ("-h", "--help"):  # a real command line, not a test calling main()
        from wonhee.resources import run_capped_cli
        run_capped_cli(raw)  # re-execs under a RAM cap; returns only when no cap applies
    args = _parser().parse_args(argv)
    settings = None
    try:
        envfile.load_entry_env(args.env_file)
        settings = get_settings()
        return args.fn(args, settings)
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return 130
    except ChainError as e:
        errlog.log_traceback(settings.home if settings else None, f"wonhee {_argv(argv)} (expected)")
        print(e, file=sys.stderr)
        return 2
    except (KeyError, ValueError) as e:
        errlog.log_traceback(settings.home if settings else None, f"wonhee {_argv(argv)} (expected)")
        if args.cmd == 'creative':
            failure = _creative_error(e)
            print(json.dumps(failure, ensure_ascii=False))
            print(failure['error']['message'], file=sys.stderr)
        else:
            print(e.args[0] if e.args else e, file=sys.stderr)
        return 1
    except llm.LLMError as e:
        log = errlog.log_traceback(settings.home if settings else None, f"wonhee {_argv(argv)}")
        print(f"model call failed: {errlog.one_line(e)} (details: {log})", file=sys.stderr)
        return 1
    except Exception:  # noqa: BLE001 - unexpected: log the traceback, point to it
        log = errlog.log_traceback(settings.home if settings else None, f"wonhee {_argv(argv)}")
        print(f"unexpected error — see {log}", file=sys.stderr)
        return 1
    finally:
        while _conns:
            try:
                _conns.pop().close()
            except Exception:  # noqa: BLE001 - closing must not mask the real result
                pass


if __name__ == "__main__":
    sys.exit(main())
