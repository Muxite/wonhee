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


def _cmd_account(a, settings) -> int:
    print(service.mark_account(_open(settings), a.handle, a.relation))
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


def _cmd_audio(a, settings) -> int:
    conn, deps = _open(settings), build_deps(settings)
    text = service.audio(conn, settings, deps, Path(a.file), preset=a.preset, check_only=a.check, isolate=a.isolate,
                         music_db=a.music_db,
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
    s = sub.add_parser("account", help="account bookkeeping").add_subparsers(dest="sub", required=True).add_parser("mark")
    s.add_argument("handle"); s.add_argument("relation", choices=list(service.RELATIONS)); s.set_defaults(fn=_cmd_account)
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
    s = sub.add_parser("inspire", help="tear down stored posts and write an actionable report (what to film/build)")
    s.add_argument("ids", nargs="*", type=int, metavar="CONTENT_ID", help="default: every stored post with media")
    s.add_argument("--since", metavar="YYYY-MM-DD", help="only posts observed (grabbed) since this date")
    s.add_argument("--relation", choices=["ours", "friend", "external"]); s.set_defaults(fn=_cmd_inspire)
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
    s = sub.add_parser("audio", help="check or clean a clip's audio on the box: denoise, peaks, -14 LUFS loudness")
    s.add_argument("file"); s.add_argument("--preset", choices=["voice", "mixed", "music"], default="voice")
    s.add_argument("--check", action="store_true", help="measure only"); s.add_argument("--out", help="write here")
    s.add_argument("--isolate", action="store_true", help="GPU: split the voice from music / street noise first")
    s.add_argument("--music-db", type=float, metavar="DB", help="with --isolate: keep the music this many dB down, e.g. -15")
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
    s = sub.add_parser("packet", help="the review packet for a draft: contact sheet at every cut and caption change "
                                      "plus the loop seam, checks, the viewer's read, a reply template")
    s.add_argument("file"); s.add_argument("--out", help="folder for <stem>.packet.png/.md")
    s.add_argument("--watch", action="store_true", help="also run the viewer (about $0.001)")
    s.add_argument("--intended", help="the intended joke, told to the viewer after it answers (runs it if needed)")
    s.set_defaults(fn=_cmd_packet)
    s = sub.add_parser("atlas", help="measure what is in a source: cuts, motion, still/busy stretches, faces, loop "
                                     "match, beats and drop ($0, cached by content)")
    s.add_argument("file"); s.add_argument("--out", help="folder for <stem>.atlas.json")
    s.add_argument("--no-faces", action="store_true", help="skip face tracking (faster)")
    s.add_argument("--force", action="store_true", help="measure again even if cached")
    s.set_defaults(fn=_cmd_atlas)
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
