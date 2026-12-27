"""What the CLI and the MCP server both call. Returns plain text; raises KeyError/ValueError for expected errors."""
from __future__ import annotations

import re
from pathlib import Path

from wonhee.db import queries, repo
from wonhee.fsutil import unique_dir, write_atomic, write_atomic_bytes
from wonhee.intent.compiler import CompileResult, compile_message
from wonhee.intent.schemas import ScoutRequest
from wonhee.pipeline.orchestrator import run_stages
from wonhee.pipeline.registry import GRAB_STAGES, SCOUT_STAGES, stages_for_run
from wonhee.render import render_chain, render_library, render_run, render_shotlist

RELATIONS = ("ours", "friend", "external")


def ask(conn, settings, text: str, intent_id: int | None = None) -> CompileResult:
    return compile_message(conn, settings, text, intent_id=intent_id)


def _title(request: ScoutRequest) -> str:
    return request.niche or request.trend_name or (request.reference_urls[0] if request.reference_urls else "scout")


def _stages_of_run(conn, run_id: int):
    return stages_for_run(conn, run_id)


def _next_stage(conn, run_id: int) -> str:
    stages = _stages_of_run(conn, run_id)
    for s in stages:
        row = queries.current_step(conn, run_id, s.name)
        if row is None or row["status"] not in ("ok", "weak"):
            return s.name
    return stages[-1].name


def _outcome(conn, settings, run_id: int, status: str) -> str:
    project = queries.project_of_run(conn, run_id)
    if status in ("done", "weak"):
        if project["kind"] == "chain":
            return render_chain(conn, settings, run_id)
        if project["kind"] == "library":
            return render_library(conn, project["id"], settings.media_dir)
        return render_shotlist(conn, project["id"])
    text = render_run(conn, run_id, settings.media_dir)
    stage = _next_stage(conn, run_id)
    current = conn.execute("SELECT * FROM v_current_steps WHERE run_id=? ORDER BY id", (run_id,)).fetchall()
    failed = [st for st in current if st["status"] == "failed"]
    nothing_found = any(f["code"] == "NO_CANDIDATES" for st in failed for f in queries.step_flags(conn, st["id"]))
    if status == "stopped" and not failed:
        cap = queries.run_row(conn, run_id)["cost_cap_usd"]
        hint = (f"Stopped at the cost cap (${cap:.2f}). To continue with a higher cap:\n"
                f"  wonhee resume {run_id} --from {stage} --set cost_cap_usd=<higher>")
    else:
        lines = []
        for st in failed:
            for f in queries.step_flags(conn, st["id"]):
                lines.append(f"  {st['stage']}: {queries.flag_meaning(conn, f['code'])}")
        if lines:
            lines.insert(0, "What to change:")
        if nothing_found:
            lines.append("Nothing usable turned up, so retrying the same stage will not help. Start a new scout "
                         "with a wider window or a different niche:\n  wonhee scout \"<niche>, 6 months ago\"\n"
                         f"Details: wonhee show run {run_id}")
        else:
            lines.append(f"Fix that, then retry the failed stage:\n  wonhee resume {run_id} --from {stage}\n"
                         f"Details: wonhee show run {run_id}")
        hint = "\n".join(lines)
    return f"{text}\n\n{hint}"


def _preflight(deps) -> None:
    from wonhee.pipeline.deps import Missing
    if isinstance(deps.apify, Missing):
        raise ValueError("APIFY_API_KEY is not set, and the scout cannot read Instagram without it. "
                         "Put it in .env or export it, then check with: wonhee doctor")


def go(conn, settings, deps, intent_id: int, progress=None) -> tuple[int, str]:
    row = queries.intent_row(conn, intent_id)
    if not row["confirmed_at"]:
        raise ValueError(f"intent {intent_id} is not confirmed yet — answer its questions or reply go")
    request = ScoutRequest.model_validate_json(row["compiled_json"])
    existing = conn.execute("SELECT id FROM project WHERE intent_id=? AND kind='scout' ORDER BY id LIMIT 1",
                            (intent_id,)).fetchone()
    if existing is not None:
        last = conn.execute("SELECT id, status FROM run WHERE project_id=? ORDER BY id DESC LIMIT 1",
                            (existing["id"],)).fetchone()
        if last is not None and last["status"] == "running":
            raise ValueError(f"intent {intent_id} already has run {last['id']} in progress (status running). "
                             f"Wait for it to finish, or look at it with: wonhee show run {last['id']}")
        if last is not None:
            note = f"intent {intent_id} already ran as project {existing['id']}, run {last['id']}; showing that outcome."
            return last["id"], f"{note}\n{_outcome(conn, settings, last['id'], last['status'])}"
        _preflight(deps)
        project_id = existing["id"]
    else:
        _preflight(deps)
        project_id = repo.create_project(conn, _title(request), "scout", intent_id)
    run_id = repo.start_run(conn, project_id, settings.cost_cap_usd)
    status = run_stages(conn, settings, deps, run_id, SCOUT_STAGES, progress=progress)
    return run_id, _outcome(conn, settings, run_id, status)


CHAIN_OVERRIDE_KEYS = ("no_cache", "cost_cap_usd", "force")
OVERRIDE_KEYS = ("count", "today", "cost_cap_usd", "force", "relation", "refetch", "no_cache")


def grab(conn, settings, deps, urls: list[str], relation: str = "external", progress=None,
         refetch: bool = False) -> tuple[int, str]:
    """Store reels by URL (ours, a friend's, anyone's): metadata, a metric snapshot, the video, its analysis."""
    import json

    from wonhee.intent.gaps import IG_URL
    from wonhee.intent.schemas import SCHEMA_NAME, SCHEMA_VERSION

    if relation not in RELATIONS:
        raise ValueError(f"relation must be one of {', '.join(RELATIONS)}")
    clean = [u.strip().split("?")[0] for u in urls]
    bad = [u for u in clean if not IG_URL.match(u)]
    if bad or not clean:
        raise ValueError(f"not an Instagram reel/post link: {bad[0] if bad else '(none given)'}")
    _preflight(deps)
    request = ScoutRequest(mode="from_reference", reference_urls=clean)
    intent_id = repo.create_intent(conn, "grab " + " ".join(clean), SCHEMA_NAME, SCHEMA_VERSION,
                                   json.loads(request.model_dump_json()))
    repo.confirm_intent(conn, intent_id)
    code = clean[0].rstrip("/").rsplit("/", 1)[-1]
    project_id = repo.create_project(conn, f"grab {code}" + (f" +{len(clean) - 1}" if len(clean) > 1 else ""),
                                     "library", intent_id)
    run_id = repo.start_run(conn, project_id, settings.cost_cap_usd)
    status = run_stages(conn, settings, deps, run_id, GRAB_STAGES, overrides={"relation": relation, "refetch": refetch},
                        progress=progress)
    return run_id, _outcome(conn, settings, run_id, status)


def resume(conn, settings, deps, run_id: int, from_stage: str, overrides: dict | None, progress=None) -> str:
    row = queries.run_row(conn, run_id)  # KeyError: no run N
    overrides = dict(overrides or {})
    force = bool(overrides.pop("force", False))
    if row["status"] == "running" and not force:
        raise ValueError(f"run {run_id} is in progress (status running). Wait for it to finish, or look at it "
                         f"with: wonhee show run {run_id}. If its process died, take it over with: "
                         f"wonhee resume {run_id} --from <stage> --set force=true")
    stages = _stages_of_run(conn, run_id)
    names = [s.name for s in stages]
    if from_stage not in names:
        raise ValueError(f"unknown stage {from_stage!r}; stages are {names}")
    valid = CHAIN_OVERRIDE_KEYS if queries.project_of_run(conn, run_id)["kind"] == "chain" else OVERRIDE_KEYS
    unknown = sorted(set(overrides) - set(valid))
    if unknown:
        raise ValueError(f"unknown --set key(s) {', '.join(unknown)}; valid keys: {', '.join(valid)}")
    if "cost_cap_usd" in overrides:
        raw = overrides.pop("cost_cap_usd")
        try:
            cap = float(raw)
        except (TypeError, ValueError):
            raise ValueError(f"cost_cap_usd must be a number, got {raw!r}") from None
        repo.set_run_cap(conn, run_id, cap)
    status = run_stages(conn, settings, deps, run_id, stages, start_at=from_stage, overrides=overrides,
                        progress=progress)
    return _outcome(conn, settings, run_id, status)


def show_run(conn, run_id: int, media_dir: Path | None = None) -> str:
    return render_run(conn, run_id, media_dir or Path("media"))


def show_project(conn, project_id: int, media_dir: Path | None = None) -> str:
    row = conn.execute("SELECT kind FROM project WHERE id=?", (project_id,)).fetchone()
    if row is None:
        raise KeyError(f"no project {project_id}")
    if row["kind"] == "library":
        return render_library(conn, project_id, media_dir or Path("media"))
    return render_shotlist(conn, project_id)


# ---- nodes and chains ------------------------------------------------------------------------------------------

def _mime(path: Path) -> str:
    import mimetypes
    return mimetypes.guess_type(path.name)[0] or "application/octet-stream"


def _literal_ref(conn, settings, base: str, path: Path) -> str:
    """Store a local file for a port of type `base` and return its sha."""
    from pydantic import ValidationError

    from wonhee.nodes.chain import ChainError
    from wonhee.nodes.subtitles import Subtitles, save_subs

    if base == "subtitles":
        try:
            subs = Subtitles.model_validate_json(path.read_bytes())
        except ValidationError as e:
            raise ChainError([f"{path}: not a valid subtitles JSON file ({e.error_count()} problem(s); "
                              f"want {{\"language\": ..., \"lines\": [{{id, start_ms, end_ms, text, source}}]}})"]) from None
        return save_subs(conn, settings.media_dir, subs)
    if base == "images":
        from wonhee.nodes.images import store_local
        try:
            return store_local(conn, settings.media_dir, path)
        except (ValueError, KeyError, TypeError) as e:
            raise ChainError([f"{path}: {e}"]) from None
    if base in ("video", "image"):
        return repo.save_file(conn, settings.media_dir, path, base, _mime(path))
    return repo.save_bytes(conn, settings.media_dir, path.read_bytes(), _mime(path))


def _resolve_paths(conn, settings, chain):
    """Replace local-file literals with stored refs (a copy). Anything else is left for validate to report."""
    from wonhee.nodes import registry
    from wonhee.nodes.chain import WIRE_RE
    from wonhee.nodes.types import is_literal, parse_type

    ids = {cn.id for cn in chain.nodes}
    out = chain.model_copy(deep=True)
    for cn in out.nodes:
        try:
            node = registry.get(cn.node)
        except KeyError:
            continue  # validate reports it
        for port, value in list(cn.in_.items()):
            m = WIRE_RE.match(value)
            if is_literal(value) or (m and m.group(1) in ids) or port not in node.inputs:
                continue
            path = Path(value).expanduser()
            base = parse_type(node.inputs[port])[0]
            if path.is_file() or (base == "images" and path.is_dir()):
                cn.in_[port] = _literal_ref(conn, settings, base, path)
    return out


def _missing_refs(conn, chain) -> list[str]:
    """Literal refs that point at nothing: a sha not in blob, a content id not in content_item."""
    from wonhee.nodes.types import CONTENT, SHA

    problems = []
    for cn in chain.nodes:
        for port, v in cn.in_.items():
            if SHA.match(v):
                if conn.execute("SELECT 1 FROM blob WHERE sha256=?", (v,)).fetchone() is None:
                    problems.append(f"{cn.id}: input '{port}': no such blob {v[:12]}…")
            elif (m := CONTENT.match(v)):
                if conn.execute("SELECT 1 FROM content_item WHERE id=?", (int(m.group(1)),)).fetchone() is None:
                    problems.append(f"{cn.id}: input '{port}': no content {m.group(1)}")
    return problems


def chain_run(conn, settings, deps, chain_obj, *, wait: bool = True, progress=None,
              no_cache: bool = False) -> tuple[int, str]:
    """Validate, record and run a chain. wait=False returns at once: the run goes to a live warm worker of the
    chain's lane (wonhee/worker.py) when there is one, otherwise to a detached child process."""
    from wonhee.nodes import detach, registry
    from wonhee.nodes.chain import Chain, ChainError, parse_chain, validate
    from wonhee.nodes.runner import stages_for_chain

    chain = chain_obj if isinstance(chain_obj, Chain) else parse_chain(chain_obj)
    if no_cache:
        chain = chain.model_copy(update={"no_cache": True})
    chain = _resolve_paths(conn, settings, chain)
    problems: list[str] = []
    try:
        validate(chain, registry.all_nodes())
    except ChainError as e:
        problems = list(e.problems)
    problems += _missing_refs(conn, chain)
    if problems:
        raise ChainError(problems)
    title = "→".join(cn.node for cn in chain.nodes)
    intent_id = repo.create_intent(conn, "chain " + title, "chain", 1, chain.model_dump(by_alias=True, mode="json"))
    repo.confirm_intent(conn, intent_id)
    project_id = repo.create_project(conn, title, "chain", intent_id)
    run_id = repo.start_run(conn, project_id, chain.cost_cap_usd if chain.cost_cap_usd is not None else settings.cost_cap_usd)
    if not wait:
        from wonhee import worker
        lane = worker.lane_of([cn.node for cn in chain.nodes])
        if lane and worker.live(conn, lane):
            job = worker.enqueue(conn, run_id, lane)
            return run_id, (f"run {run_id} queued as job {job} for the warm {lane} worker; check with: "
                            f"wonhee chain show {run_id} (workers: wonhee worker status)")
        log = detach.spawn(settings, run_id)
        return run_id, (f"run {run_id} started in the background; check with: wonhee chain show {run_id} "
                        f"(log: {log})")
    status = run_stages(conn, settings, deps, run_id, stages_for_chain(chain), progress=progress)
    return run_id, _outcome(conn, settings, run_id, status)


def larp(conn, settings, deps, task: str, *, image: str | None = None, video: str | None = None,
         pick: int | None = None, engine: str = "remote", registers: list[str] | None = None) -> str:
    """Frame a mundane task as professional moments; with an image or video, also render the chosen line onto it."""
    import json

    from wonhee.media import path_for

    params = {"task": task, "engine": engine, **({"registers": registers} if registers else {})}
    rid, text = node_run(conn, settings, deps, "larp", {}, params)
    step = queries.current_step(conn, rid, "larp")
    if step is None or step["status"] not in ("ok", "weak"):
        return text
    data = json.loads(path_for(settings.media_dir, queries.step_outputs(conn, step["id"])["lines"]["ref"]).read_text(encoding="utf-8"))
    fr = data["framings"]
    chosen = pick if pick is not None and 0 <= pick < len(fr) else data["best"]
    out = [f"task: {data['task']}", ""]
    for i, f in enumerate(fr):
        out.append(f"{'*' if i == chosen else ' '}{i} [{f['kind']}] {f['overlay']}")
        out.append(f"     {f['caption']}")
    out += ["", f"hashtags: {' '.join(data['hashtags'])}",
            f"render: preset={data['text_preset']} position={data['text_position']} look={data['look'] or '-'}",
            f"shot: {data['shot']}"]
    target = ("text_image", "image", image) if image else ("text_video", "video", video) if video else None
    if target:
        node, port, src = target
        tp = {"text": fr[chosen]["overlay"], "preset": data["text_preset"], "position": data["text_position"]}
        if data["look"]:
            tp["look"] = data["look"]
        _, rendered = node_run(conn, settings, deps, node, {port: src}, tp)
        out += ["", rendered]
    return "\n".join(out)


def _teardowns(conn, settings, deps, content_ids, since, relation, progress):
    """Teardowns for stored posts (cached per post). A failing post is dropped and the rest re-run.
    Returns (teardowns, metrics, failed + not reached, last run id)."""
    import json

    from wonhee.media import path_for

    if not content_ids:
        q = ["""SELECT DISTINCT l.content_id FROM v_content_latest l JOIN content_item c ON c.id=l.content_id
                WHERE (c.media_sha256 IS NOT NULL OR EXISTS (SELECT 1 FROM content_media m WHERE m.content_id=c.id))"""]
        args: list = []
        if since:
            q.append("AND l.observed_at >= ?"); args.append(since)
        if relation:
            q.append("AND l.relation = ?"); args.append(relation)
        content_ids = [r[0] for r in conn.execute(" ".join(q) + " ORDER BY 1", args)]
    if not content_ids:
        raise ValueError("no stored posts match; grab some first")
    remaining, failed, done, last_run = list(dict.fromkeys(content_ids)), [], {}, None
    while remaining:
        chain = {"nodes": [{"id": f"t{c}", "node": "teardown", "in": {"content": f"content:{c}"}} for c in remaining],
                 "cost_cap_usd": max(settings.cost_cap_usd, 0.01 * len(remaining))}
        last_run, _ = chain_run(conn, settings, deps, chain, progress=progress)
        bad = None
        for c in remaining:
            step = queries.current_step(conn, last_run, f"t{c}")
            if step is None:
                continue
            if step["status"] in ("ok", "weak"):
                ref = queries.step_outputs(conn, step["id"])["teardown"]["ref"]
                done[c] = json.loads(path_for(settings.media_dir, ref).read_text(encoding="utf-8"))
            elif step["status"] == "failed":
                bad = c
        if bad is None:
            break  # finished, or stopped at the cost cap (the report says what is missing)
        failed.append(bad)
        remaining = [c for c in remaining if c != bad and c not in done]
    tds = [done[c] for c in content_ids if c in done]
    if not tds:
        raise ValueError(f"no teardown succeeded (see wonhee chain show {last_run})")
    metrics = {r["content_id"]: dict(r) for r in conn.execute(
        f"SELECT content_id, plays, likes FROM v_content_latest WHERE content_id IN ({','.join('?' * len(tds))})",
        [t["content_id"] for t in tds])}
    skipped = [c for c in content_ids if c not in done and c not in failed]
    return tds, metrics, failed + skipped, last_run


def _run_cost(conn, run_id) -> float:
    return conn.execute("SELECT coalesce(sum(cost_usd),0) FROM step WHERE run_id=?", (run_id,)).fetchone()[0]


def inspire(conn, settings, deps, content_ids: list[int] | None = None, since: str | None = None,
            relation: str | None = None, progress=None) -> tuple[str, Path | None]:
    """Tear down stored posts (cached per post) and write one actionable report. Returns (summary, report path).

    With no ids: every post that has media, optionally only those observed since a date / of one relation.
    A post whose teardown fails is dropped and the rest re-run (finished teardowns come from the cache)."""
    import json
    from datetime import date

    from wonhee.inspire import report

    tds, metrics, missing, last_run = _teardowns(conn, settings, deps, content_ids, since, relation, progress)
    from wonhee.inspire import looks
    md = report.build(tds, metrics, missing)
    md += "\n" + looks.section(conn, settings.media_dir, [t["content_id"] for t in tds],
                               {t["content_id"]: t["summary"] for t in tds})
    out_dir = unique_dir(settings.home / "inspire", f"{date.today().isoformat()}-run{last_run}")
    write_atomic(out_dir / "report.md", md)
    write_atomic(out_dir / "teardowns.json", json.dumps(tds, ensure_ascii=False, indent=1))
    head = md.split("## Best to replicate")[0].strip()
    return (f"{head}\n\n{len(tds)} teardown(s), {len(missing)} failed or not reached; last run "
            f"{last_run} (${_run_cost(conn, last_run):.3f}). Full report: {out_dir / 'report.md'}"), out_dir / "report.md"


def ideate(conn, settings, deps, *, n: int = 20, focus: str | None = None, engine: str = "remote",
           content_ids: list[int] | None = None, since: str | None = None, relation: str | None = None,
           progress=None) -> tuple[str, Path | None]:
    """Ideas for posts to make and the b-roll to film, from inspiration teardowns and the creator's own brief
    (`<home>/brief/*.md`), kept apart so each idea's origin is known. Returns (summary, report path)."""
    import json
    from datetime import date

    from wonhee.inspire import brief as bf
    from wonhee.inspire import ideas as ix
    from wonhee.media import path_for
    from wonhee.nodes.subtitles import save_text

    tds, metrics, missing, _ = _teardowns(conn, settings, deps, content_ids, since, relation, progress)
    items = bf.load(settings.home / "brief")
    refs = {"inspiration": save_text(conn, settings.media_dir, ix.digest(tds, metrics)),
            "brief": save_text(conn, settings.media_dir, bf.render(items))}
    params = {"n": n, "engine": engine, **({"focus": focus} if focus else {})}
    rid, text = node_run(conn, settings, deps, "ideate", refs, params, progress=progress)
    step = queries.current_step(conn, rid, "ideate")
    if step is None or step["status"] not in ("ok", "weak"):
        return text, None
    data = json.loads(path_for(settings.media_dir, queries.step_outputs(conn, step["id"])["ideas"]["ref"]).read_text(encoding="utf-8"))
    flags = [f"{r['code']}: {r['detail']}" for r in conn.execute(
        "SELECT code, detail FROM step_flag WHERE step_id=? AND code IN ('UNKNOWN_REF','IDEA_COPY')", (step["id"],))]
    header = (f"Sources: {len(tds)} inspiration teardowns, {len(items)} brief items "
              f"({', '.join(sorted({i.source for i in items})) or 'no brief files'}). Run {rid}, "
              f"${_run_cost(conn, rid):.3f}, engine {engine}." + (f" Focus: {focus}." if focus else ""))
    if flags:
        header += "\n\nDropped by checks:\n" + "\n".join(f"- {f}" for f in flags)
    md = ix.report(data, {t["content_id"]: t["summary"] for t in tds}, {i.id: i.text for i in items}, header)
    out_dir = unique_dir(settings.home / "ideate", f"{date.today().isoformat()}-run{rid}")
    write_atomic(out_dir / "ideas.md", md)
    write_atomic(out_dir / "ideas.json", json.dumps(data, ensure_ascii=False, indent=1))
    head = md.split("\n## ")[0].strip()
    return f"{head}\n\nFull list: {out_dir / 'ideas.md'}", out_dir / "ideas.md"


def _step_out(conn, rid: int, node: str) -> dict[str, str] | None:
    step = queries.current_step(conn, rid, node)
    if step is None or step["status"] not in ("ok", "weak"):
        return None
    return {k: v["ref"] for k, v in queries.step_outputs(conn, step["id"]).items()}


def _ref_images(conn, settings, refs: list[str]) -> str:
    """An images manifest from folders / image files / content:<id> photo posts, in the order given."""
    from wonhee.inspire.looks import post_images
    from wonhee.nodes import images as im
    from wonhee.nodes.types import CONTENT

    items = []
    for r in refs:
        if m := CONTENT.match(r):
            paths = post_images(conn, settings.media_dir, int(m.group(1)))  # photos, else video keyframes
            if not paths:
                raise ValueError(f"{r}: no stored images or analysed keyframes (grab it first)")
            items += [im.Slide(sha=p.name) for p in paths]
        else:
            items += im.load_images(settings.media_dir, im.store_local(conn, settings.media_dir,
                                                                       Path(r).expanduser())).items
    if not items:
        raise ValueError("no reference images")
    return im.save_images(conn, settings.media_dir, im.Images(items=items))


def vibe(conn, settings, deps, refs: list[str], photos: list[Path], *, name: str = "look", engine: str = "local",
         guide: bool = True, guide_engine: str = "remote", overrides: dict | None = None,
         progress=None) -> tuple[str, Path | None]:
    """Learn a look from reference photos, write a shooting guide for it, and move each photo toward it: a vision
    model picks the edit knobs per photo (engine local = $0) and the edit itself is deterministic. Writes
    `<home>/vibe/<date>-<name>/`: the edited photos, a before/after sheet and report.md. Returns (summary, dir)."""
    import json
    from datetime import date

    import cv2
    import numpy as np

    from wonhee.edit import style
    from wonhee.media import path_for
    from wonhee.nodes.vibe import ShotGuide, VibeParams

    d = settings.media_dir
    refs_sha = _ref_images(conn, settings, refs)
    rid, text = node_run(conn, settings, deps, "style_profile", {"images": refs_sha}, {"name": name}, progress=progress)
    out = _step_out(conn, rid, "style_profile")
    if out is None:
        return text, None
    prof_sha = out["profile"]
    prof = style.Profile.model_validate_json(path_for(d, prof_sha).read_text(encoding="utf-8"))
    runs, gd = [rid], None
    if guide:
        rid, text = node_run(conn, settings, deps, "shot_guide", {"images": refs_sha, "profile": prof_sha},
                             {"engine": guide_engine}, progress=progress)
        runs.append(rid)
        if (o := _step_out(conn, rid, "shot_guide")) is not None:
            gd = ShotGuide.model_validate_json(path_for(d, o["guide"]).read_text(encoding="utf-8"))
    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")
    if not slug:
        raise ValueError(f"name {name!r} has no letters or digits to build a folder name from")
    out_dir = unique_dir(settings.home / "vibe", f"{date.today().isoformat()}-{slug}")
    rows, pairs = [], []
    for n, photo in enumerate(photos, 1):
        sha = repo.save_file(conn, d, Path(photo).expanduser(), "image", "image/jpeg")
        rid, text = node_run(conn, settings, deps, "vibe_review", {"image": sha, "profile": prof_sha},
                             {"engine": engine}, progress=progress)
        runs.append(rid)
        o = _step_out(conn, rid, "vibe_review")
        review = json.loads(path_for(d, o["review"]).read_text(encoding="utf-8")) if o else None
        skin = _skin_params(settings)  # the creator's undertone, explicit so it is in the cache key
        params = {**(review["params"] if review else VibeParams().model_dump()), **skin, **(overrides or {})}
        rid, text = node_run(conn, settings, deps, "vibe_image", {"image": sha, "profile": prof_sha}, params,
                             progress=progress)
        runs.append(rid)
        o2 = _step_out(conn, rid, "vibe_image")
        if o2 is None:
            rows.append((photo, review, params, None, text, None))
            continue
        dest = out_dir / f"{n:02d}-{Path(photo).stem}.jpg"
        dest.write_bytes(path_for(d, o2["image"]).read_bytes())
        notes = json.loads(path_for(d, o2["notes"]).read_text(encoding="utf-8")) if o2.get("notes") else None
        rows.append((photo, review, params, dest, None, notes))
        pairs.append((style.load(photo), style.load(dest)))
    if pairs:
        tiles = []
        for a, b in pairs:
            h = 600
            tiles.append(np.hstack([cv2.resize(x, (round(x.shape[1] * h / x.shape[0]), h)) for x in (a, b)]))
        w = max(t.shape[1] for t in tiles)
        sheet = np.vstack([np.pad(t, ((0, 8), (0, w - t.shape[1]), (0, 0)), constant_values=255) for t in tiles])
        cv2.imwrite(str(out_dir / "sheet.jpg"), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    cost = sum(_run_cost(conn, r) for r in runs)
    md = [f"# Look: {name}", "", f"{prof.n} reference image(s). Runs {runs[0]}-{runs[-1]}, ${cost:.3f}, "
          f"reviewer engine {engine}.", "", "## What the references share (measured)", "",
          *[f"- {h}" for h in prof.hints], "",
          f"Tone (L* 1/5/25/50/75/95/99 %): {prof.stats.lum}. Colour by band: "
          + "; ".join(f"{k} a {v.a:+.1f} b {v.b:+.1f}" for k, v in prof.stats.bands.items()) + ".", ""]
    if gd:
        md += ["## How to shoot it", "", f"**{gd.summary}**", "", f"- **Lens:** {gd.lens}",
               f"- **Camera:** {gd.camera_position}; {gd.distance}", f"- **Light:** {'; '.join(gd.light)}",
               f"- **Exposure and motion:** {gd.exposure_and_motion}", f"- **Colour:** {gd.colour}",
               f"- **Composition:** {'; '.join(gd.composition)}",
               f"- **Directing:** {'; '.join(gd.subject_direction)}",
               f"- **Places like this:** {'; '.join(gd.places_like_this)}", f"- **Avoid:** {'; '.join(gd.avoid)}",
               f"- **The edit finishes:** {gd.edit_finish}", "", "On-set checklist:", "",
               *[f"- [ ] {c}" for c in gd.checklist], ""]
    md += ["## Your photos", ""]
    for photo, review, params, dest, err, notes in rows:
        md.append(f"### {Path(photo).name}")
        if err:
            md += [f"Edit failed: {err}", ""]
            continue
        if review:
            k = review["knobs"]
            md.append(f"Fit {k['fit']}/5. {k['reason']}")
            if k["reshoot"]:
                md += ["", "Next time you shoot it:", *[f"- {x}" for x in k["reshoot"]]]
        knobs = {k: v for k, v in params.items() if v not in (0, 0.0, "none") and k not in ("ink", "paper")}
        md += ["", f"Edit: `{json.dumps(knobs)}` -> `{dest.name}`"]
        if notes and notes["mask"] != "none":
            sl = notes.get("subject_L")
            md.append(f"Mask: {notes['mask']}, policy {notes['mask_policy']}, used step **{notes['step']}**"
                      + (f" (subject brightness L* {sl[0]} -> {sl[1]})" if sl else "") + ".")
        md.append("")
    write_atomic(out_dir / "report.md", "\n".join(md))
    summary = (f"Look '{name}' from {prof.n} reference(s): {'; '.join(prof.hints)}.\n"
               f"{len(pairs)} of {len(photos)} photo(s) edited, ${cost:.3f}. Report: {out_dir / 'report.md'}")
    return summary, out_dir


def _db(x) -> str:
    return "-" if x is None else f"{x:.0f}"


def track(settings, src: Path, *, prompt: str | None = None, box: list[float] | None = None, start: float = 0.0,
          dur: float | None = None, out: Path | None = None, progress=None) -> str:
    """Follow a subject through a clip (SAM 2.1 video): mask.mp4 (white = subject) + track.json (box per frame)."""
    from wonhee.edit.track import track as run_track
    if not src.is_file():
        raise ValueError(f"no such video: {src}")
    if not prompt and not box:
        raise ValueError("track needs --prompt (what to follow) or --box (first-frame x1,y1,x2,y2)")
    out = out or settings.home / "tracks" / f"{src.stem}-{(prompt or 'box').replace(' ', '_')}"
    token = _gpu_lock("wonhee: track")
    try:
        r = run_track(src, out, prompt=prompt, box=box, start=start, dur=dur, progress=progress)
    finally:
        _gpu_release(token)
    return (f"tracked {r.frames} frames on {r.device} ({r.lost} lost)\nmask: {r.mask_video}\nboxes: {r.track_json}")


def fruitface(settings, face: Path, obj: Path, *, box: list[float], ref: float, obj_start: float = 0.0,
              obj_dur: float | None = None, obj_speed: float = 1.0, face_start: float = 0.0, dur: float | None = None,
              params: dict | None = None, out: Path | None = None, name: str = "fruitface", progress=None) -> str:
    """A person's eyes and mouth on an object (see docs/production/fruitface.md). `ref` is the source time (s) in
    the object clip of the frame `box` (x1,y1,x2,y2 at 1080-wide output pixels) was drawn on. CPU only."""
    from wonhee.edit import fruitface as ff
    for f in (face, obj):
        if not f.is_file():
            raise ValueError(f"no such video: {f}")
    if len(box) != 4:
        raise ValueError("box needs x1,y1,x2,y2")
    model = settings.home / "models" / "face_landmarker.task"
    if not model.is_file():
        raise ValueError(f"missing {model}: download https://storage.googleapis.com/mediapipe-models/face_landmarker/"
                         "face_landmarker/float16/1/face_landmarker.task there")
    p = ff.Params(**{**(params or {}), "obj_speed": obj_speed})
    out = out or settings.home / "fruitface" / f"{face.stem}-on-{obj.stem}"
    rep = ff.render(face, obj, out, model=model, box=tuple(int(v) for v in box), obj_start=obj_start, obj_dur=obj_dur,
                    ref_t=(ref - obj_start) / obj_speed, face_start=face_start, dur=dur, p=p, name=name,
                    progress=progress or (lambda m: None))
    lines = [f"rendered {rep.frames} frames (ffprobe {rep.ffprobe_frames}) into {out}",
             f"face found {rep.face_found_pct}%, object lost {rep.obj_lost_pct}%, methods {rep.obj_methods}",
             f"slip p50 {rep.slip_p50} px, p99 {rep.slip_p99} px; colour step max {rep.colour_step_max}; "
             f"alpha step max {rep.alpha_step_max}",
             f"files: {name}.mp4, {name}_sbs.mp4, {name}_ledger.csv, {name}_report.json"]
    lines += [f"FLAG {f}" for f in rep.flags]
    return "\n".join(lines)


def depth(settings, src: Path, *, blur: float = 0.0, focus: float | None = None, out: Path | None = None) -> str:
    """Depth map of a photo (Depth Anything V2 Small): <name>.depth.png (16-bit, white = near); with blur > 0
    also <name>.lens.jpg, a fake shallow depth of field focused on the nearest subject (or `focus`, 0..1)."""
    import cv2
    from wonhee.analyze import depth as dp
    im = cv2.imread(str(src))
    if im is None:
        raise ValueError(f"not an image: {src}")
    out = out or src.parent
    out.mkdir(parents=True, exist_ok=True)
    token = _gpu_lock("wonhee: depth")
    try:
        d = dp.depth(im)
    finally:
        _gpu_release(token)
    dpath = out / f"{src.stem}.depth.png"
    cv2.imwrite(str(dpath), dp.to_png16(d))
    lines = [f"depth: {dpath}"]
    if blur > 0:
        lpath = out / f"{src.stem}.lens.jpg"
        cv2.imwrite(str(lpath), dp.lens_blur(im, d, focus=focus, strength=blur), [cv2.IMWRITE_JPEG_QUALITY, 95])
        lines.append(f"lens blur: {lpath}")
    return "\n".join(lines)


def make(fmt: str, spec: dict | Path | None = None, *, out_dir: Path | None = None, final: bool = False,
         plan: bool = False, conn=None) -> str:
    """Build a reel of one kind (wonhee/formats/<fmt>) from a short spec; `fmt` "list" names the kinds, and a format
    with no spec returns its README (joke shape and keys). `fmt` "timeline" renders a raw timeline spec (edit/edl.py)."""
    import json

    from wonhee import formats

    if fmt == "list":
        return "\n".join(formats.describe(n).splitlines()[0].lstrip("# ") for n in formats.names())
    if spec is None:
        return formats.describe(fmt)
    base = None
    if isinstance(spec, (str, Path)):
        base = Path(spec).expanduser().parent
        spec = json.loads(Path(spec).expanduser().read_text(encoding="utf-8"))
    out_dir = Path(out_dir) if out_dir else (base or Path.cwd()) / f"{fmt}-out"
    if fmt == "timeline":   # a raw timeline spec: one-off layouts that are not a reel kind (yet)
        from wonhee.edit import edl

        out_dir.mkdir(parents=True, exist_ok=True)
        out = out_dir / ("timeline.mp4" if final else "timeline.draft.mp4")
        r = edl.render(spec, out, draft=not final, silent_copy=bool(spec.get("silent_copy")), base=base, plan=plan)
        if plan:   # a dry run: the resolved times and the command, nothing rendered
            return json.dumps(r, indent=1, ensure_ascii=False)
        return f"{out} ({r['duration']:.2f} s)"
    return formats.run(fmt, spec, out_dir, draft=not final)


def ideas(conn, settings, topic: str, *, n: int = 24, top: int = 5, out_dir: Path | None = None,
          model: str | None = None, results: Path | None = None) -> str:
    """The idea matrix: n joke cards for a topic across the four kinds and the formats, written by one model call and
    ranked by a second against the voice rules and past results; captions that break a voice rule are marked down by
    code. Writes ideas.json (all) and ideas.md (the best `top`). Costs about $0.05-0.50 with a strong model."""
    from wonhee import formats
    from wonhee.config import REPO_ROOT
    from wonhee.review import ideas as ix

    if model:
        settings = settings.model_copy(update={"llm_model": model})
    reg = Path(results) if results else REPO_ROOT / "docs" / "postgame" / "REGISTRY.md"
    res = reg.read_text(encoding="utf-8") if reg.exists() else None
    fm = {f: formats.describe(f).splitlines()[0].lstrip("# ") for f in formats.names()}
    out = Path(out_dir) if out_dir else settings.home / "ideas" / re.sub(r"[^a-z0-9]+", "-", topic.lower())[:40]
    got, cost = ix.matrix(conn, settings, topic, n=n, formats=fm, results=res)
    js, md = ix.write(got, out, top, topic, cost)
    lines = [f"ideas: {len(got)} for {topic!r}, ${cost:.3f} ({settings.llm_model})"
             + ("" if res else "; no results registry found, ranked without past posts")]
    for k, x in enumerate(got[:top]):
        lines.append(f"  {k}. {x['score']:.1f} [{x['kind']}/{x['format']}] {x['caption'][:90]}")
    return "\n".join(lines + [f"-> {md}", f"-> {js}"])


def voice_check(text: str, *, kind: str = "", doc: Path | None = None) -> str:
    """Check a caption against the voice rules (docs/production/voice.md): the checkable lines, by program. Prints the
    prose rules too, for whoever writes the next version. kind: the post's kind (trend, subvert, larp ...), so rules
    scoped to it apply."""
    from wonhee.review import voice

    rules = voice.load(doc or voice.DOC)
    fs = voice.lint(text, rules, scopes=tuple(k for k in kind.split(",") if k))
    if not fs:
        return f"voice: ok ({len(rules)} checkable rules)"
    worst = "FAIL" if any(f.level == "fail" for f in fs) else "WARN"
    return "\n".join([f"voice: {worst}"] + [f"  {f.level.upper()} [{f.rule}] {f.message}" for f in fs])


def joke(action: str, folder: Path, fields: dict | None = None) -> str:
    """The joke card (joke.json in a post folder), written before any build: action "new" writes it (fields fill what
    is known), "check" says what is missing or off (and runs the caption through the voice rules), "show" prints it
    for the owner. Build after the owner's OK (set "approved" to the date)."""
    from wonhee import formats
    from wonhee.review import joke as jk

    folder = Path(folder).expanduser()
    if action == "new":
        if fields and fields.get("idea"):   # "ideas.json:3": start from an idea in a matrix
            import json
            src, _, k = str(fields.pop("idea")).rpartition(":")
            picked = json.loads(Path(src).expanduser().read_text(encoding="utf-8"))["ideas"][int(k)]
            fields = {**{f: picked.get(f) for f in jk.FIELDS}, **fields}
        p = jk.new(folder, **(fields or {}))
        return f"{p}\n" + jk.render(jk.load(p))
    card = jk.load(folder)
    if action == "show":
        return jk.render(card)
    if action != "check":
        raise ValueError("action: new, check or show")
    res = jk.check(card, formats.names())
    worst = "FAIL" if any(lv == "fail" for lv, _, _ in res) else "WARN" if any(lv == "warn" for lv, _, _ in res) else "OK"
    return "\n".join([f"joke card: {worst}"] + [f"  {lv.upper()} {k}: {m}" for lv, k, m in res])


def check(src: Path, *, out_dir: Path | None = None) -> str:
    """Automatic checks on a render (format, black / frozen / silent stretches, loudness, loop seam, text inside
    Instagram's safe zones; reads <stem>.resolved.json and <stem>.slot.json if present). Writes <stem>.check.json.
    Run it on every draft before it goes to the owner; "fail" means fix before sending."""
    import json

    from wonhee.review import gates

    src = Path(src).expanduser()
    gs = gates.run_all(src)
    out = (Path(out_dir) if out_dir else src.parent) / f"{src.stem}.check.json"
    out.write_text(json.dumps(gates.to_json(gs), indent=1, ensure_ascii=False), encoding="utf-8")
    mark = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL"}
    worst = "fail" if any(g.status == "fail" for g in gs) else "warn" if any(g.status == "warn" for g in gs) else "pass"
    lines = [f"check {src.name}: {worst.upper()}"] + [f"  {mark[g.status]} {g.name}: {g.detail}" for g in gs]
    return "\n".join(lines + [f"-> {out}"])


def assure(action: str, path: Path) -> tuple[str, bool]:
    """Assurance-pyramid checks on a cut (docs/production/assurance.md). `timeline` (layer 2): the EDL spec before
    render, from numbers (assets, times, bounds, captions, canvas, must-keep ranges). `export` (layer 3): the
    rendered file (decode, length vs timeline, the review gates). PATH is a spec / render or a project folder (the
    newest one is used). Lines starting ASSURE-ASK / ASSURE-DECIDE are what the numbers can't settle; the
    assurance runner (automax services/assure) collects them. Returns (report, ok)."""
    import json

    from wonhee.review import timeline as tl

    path = Path(path).expanduser()
    if action == "timeline":
        spec_p = tl.find_spec(path)
        if spec_p is None:
            return f"no timeline spec in {path}", False
        spec = json.loads(spec_p.read_text())
        gs, asks, decides = tl.check_spec(spec, spec_p.parent)
        g = _effect_budget(spec, spec_p.parent)
        if g is not None:
            gs.append(g)
        name = spec_p.name
    elif action == "export":
        vid = tl.find_render(path)
        if vid is None:
            return f"no render in {path}", False
        gs, asks, decides = tl.check_export(vid), [], []
        name = vid.name
    else:
        raise ValueError("action: timeline or export")
    mark = {"pass": "ok  ", "warn": "WARN", "fail": "FAIL"}
    worst = "fail" if any(g.status == "fail" for g in gs) else "warn" if any(g.status == "warn" for g in gs) else "pass"
    lines = [f"assure {action} {name}: {worst.upper()}"] + [f"  {mark[g.status]} {g.name}: {g.detail}" for g in gs]
    lines += [f"ASSURE-ASK: {q}" for q in asks] + [f"ASSURE-DECIDE: {d}" for d in decides]
    return "\n".join(lines), worst != "fail"


def packet(src: Path, *, out_dir: Path | None = None, watch_too: bool = False, intended: str | None = None) -> str:
    """The review packet for a draft: a contact sheet at the timeline's events (every cut, caption on/off, and the
    loop seam as a last/first pair), the gates, the viewer's read if there is one (or a new one with watch_too, about
    $0.001), what was not checked, and a reply template. Writes <stem>.packet.png and <stem>.packet.md. Send both with
    the draft."""
    import json

    from wonhee.review import gates
    from wonhee.review import packet as pk

    src = Path(src).expanduser()
    out_dir = Path(out_dir) if out_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    gs = gates.run_all(src)
    (out_dir / f"{src.stem}.check.json").write_text(json.dumps(gates.to_json(gs), indent=1, ensure_ascii=False),
                                                     encoding="utf-8")
    worst = "fail" if any(g.status == "fail" for g in gs) else "warn" if any(g.status == "warn" for g in gs) else "pass"
    verdict = " · ".join(f"{st.upper()}: " + ", ".join(g.name for g in gs if g.status == st)
                         for st in ("fail", "warn") if any(g.status == st for g in gs)) or "PASS: all checks pass"
    dur = gates.probe(src)["duration"]
    evs = pk.events(src, dur)
    sheet = pk.sheet(src, evs, out_dir / f"{src.stem}.packet.png", f"{src.name}  ·  {dur:.2f} s", verdict)

    wj = out_dir / f"{src.stem}.watch.json"
    if not wj.exists() and src.with_name(f"{src.stem}.watch.json").exists():
        wj = src.with_name(f"{src.stem}.watch.json")   # a viewer pass already run next to the draft
    if watch_too or (intended and not wj.exists()):
        watch(src, intended=intended, out_dir=out_dir)
        wj = out_dir / f"{src.stem}.watch.json"
    view = json.loads(wj.read_text()) if wj.exists() else None

    mb = src.stat().st_size / 1e6
    md = [f"# Review: {src.name}", "", f"- draft: `{src}` ({mb:.1f} MB"
          + (f", over {pk.MAX_MB:g} MB: send the 540 px draft" if mb > pk.MAX_MB else "") + ")",
          f"- contact sheet: `{sheet}` ({len(evs)} frames: " + "; ".join(f"{e.t:.2f} s {e.why}" for e in evs) + ")",
          "", f"## Checks: {worst.upper()}", ""]
    md += [f"- {g.status.upper()} {g.name}: {g.detail}" for g in gs]
    md += ["", "## Viewer", ""]
    if view:
        md += [f"- {k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}"
               for k, v in view["answers"].items()]
        md.append(f"- ({view['model']}; its timings are pointers, the sheet's are measured)")
    else:
        md.append("- not run (`wonhee watch` or `--watch`, about $0.001)")
    md += ["", "## Not checked", "",
           "- whether the joke is funny, and whether the caption wording is in your voice",
           "- sound by ear: mix balance and whether cuts sit on the beat (the beat map measures, nobody listened)",
           "- how it looks under the real Instagram UI on a phone", "", "## Reply", "", pk.REPLY, ""]
    out = out_dir / f"{src.stem}.packet.md"
    out.write_text("\n".join(md), encoding="utf-8")
    return (f"packet {src.name}: {verdict}\n  {len(evs)} frames at timeline events"
            + ("" if src.with_name(src.stem + ".resolved.json").exists() else " (no timeline log: one a second)")
            + f"\n  viewer: {'included' if view else 'not run'}\n-> {sheet}\n-> {out}")


def loop(src: Path, length: float, *, earliest: float = 0.0, latest: float | None = None) -> str:
    """Find where a take loops best: the in-point of a `length` s window whose last frame looks like its first, with
    the picture still around both ends. Measured on pixels, no model."""
    from wonhee.analyze.loops import loop_in_take

    lp = loop_in_take(Path(src).expanduser(), length, earliest=earliest, latest=latest)
    feel = "invisible" if lp.seam < 0.02 else "slight" if lp.seam < 0.04 else "visible"
    alts = ", ".join(f"{s:.1f} s" for s, _ in lp.others) or "none"
    return (f"loop {lp.start:.2f}-{lp.end:.2f} s: seam {lp.seam:.3f} ({feel} jump), motion {lp.motion:.3f}\n"
            f"also good: {alts}\nuse it as a clip's \"in\": {lp.start:.2f} with \"out\": {lp.end:.2f}")


def watch(src: Path, *, intended: str | None = None, context: str = "", out_dir: Path | None = None,
          model: str | None = None) -> str:
    """Have a cheap vision model watch a draft as a scrolling stranger (what it sees, the joke it gets, when, dead
    stretches, the ending, one fix). With intended, it is told the intended joke only after answering, to say if the
    reel delivers it. Writes <stem>.watch.json. Timing answers are pointers to check, never measurements."""
    import json

    from wonhee.review import viewer

    src = Path(src).expanduser()
    out_dir = Path(out_dir) if out_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    r = viewer.ask(src, viewer.COLD, context=context, intended=intended, model=model or viewer.MODEL)
    out = out_dir / f"{src.stem}.watch.json"
    out.write_text(json.dumps(r, indent=1, ensure_ascii=False), encoding="utf-8")
    cost = r["usage"].get("cost")
    lines = [f"viewer ({r['model']}) on {src.name}" + (f", ${cost:.4f}" if cost else "") + ":"]
    for k, v in r["answers"].items():
        lines.append(f"  {k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}")
    lines.append("timing answers drift between runs: check them on a contact sheet")
    lines.append(f"-> {out}")
    return "\n".join(lines)


def caption(src: Path, text: str, *, style: str | None = None, mode: str | None = None, at: str = "auto",
            start: float = 0.0, end: float | None = None, out_dir: Path | None = None, preview: bool = False,
            models_dir: Path | None = None) -> str:
    """Plan a native Instagram caption over a video or image: the words, Classic or Modern, the label mode for the
    background, and the box to keep clear. Writes <stem>.slot.json and <stem>.slot.png (the frame with the preview drawn
    in the slot); with preview, also <stem>.preview.mp4 (540 px draft with the caption burned in over its span)."""
    import json
    import subprocess
    import tempfile

    import numpy as np
    from PIL import Image

    from wonhee.analyze.frames import extract_frame
    from wonhee.edit import igtext
    from wonhee.media import probe
    from wonhee.procenv import clean_env

    src = Path(src).expanduser()
    out_dir = Path(out_dir) if out_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    is_image = src.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp"}
    frames: list[np.ndarray] = []

    def load(p: Path) -> np.ndarray:
        im = Image.open(p).convert("RGB")
        return np.asarray(im.resize((1080, round(im.height * 1080 / im.width))))  # style metrics are per 1080 px

    if is_image:
        frames = [load(src)]
    else:
        dur = (probe(src).duration_ms or 0) / 1000
        a, b = start, min(end, dur) if end else dur
        with tempfile.TemporaryDirectory() as td:
            # Stop short of the end: a container's duration can run past its last video frame (screen recordings).
            for i, t in enumerate(np.linspace(a, max(a, b - 0.3), 6)):
                try:
                    frames.append(load(extract_frame(src, int(t * 1000), Path(td) / f"{i}.jpg")))
                except (RuntimeError, subprocess.CalledProcessError):
                    continue
        if not frames:
            raise RuntimeError(f"no frames could be read from {src}")
    subject = None
    if models_dir is not None:
        try:  # CPU u2net person mask (as text_behind uses); placement still works without it, just blind to faces
            from wonhee.edit import mask as mk
            subject = [mk.subject(np.ascontiguousarray(f[..., ::-1]), models_dir, "person", 0.0) for f in frames]
        except Exception as e:  # noqa: BLE001 - a missing model must not stop a caption plan
            print(f"(person mask unavailable: {e})")
    faces = None
    if models_dir is not None and not is_image:
        try:  # face boxes across the whole span (5 fps), scaled to the 1080 px planning frame
            from wonhee.analyze import faces as fz
            found, (fw, _) = fz.track(src, models_dir, fps=5.0, start=start, end=end)
            k = 1080 / fw
            faces = [tuple(int(v * k) for v in f.box) for f in found]
        except Exception as e:  # noqa: BLE001
            print(f"(face tracking unavailable: {e})")
    slot = igtext.plan_slot(frames, text, style=style, mode=mode, at=at, start=start, end=end, subject=subject,
                            faces=faces)
    js = out_dir / f"{src.stem}.slot.json"
    write_atomic_bytes(js, json.dumps(slot.to_dict(), indent=1).encode())
    png = out_dir / f"{src.stem}.slot.png"
    igtext.slot_picture(frames[0], slot).save(png)
    lines = [f"caption slot for {src.name}: {slot.style}, {slot.mode}, {slot.why}",
             f"box (fraction of frame): x {slot.box_frac[0]:.2f}-{slot.box_frac[2]:.2f}, "
             f"y {slot.box_frac[1]:.2f}-{slot.box_frac[3]:.2f}; from {start:g} s"
             + (f" to {end:g} s" if end else " to the end"),
             "under it: " + ", ".join(f"{k} {v}" for k, v in slot.background.items()),
             "paste this text in Instagram:", *[f"  {ln}" for ln in slot.lines], f"-> {js}", f"-> {png}"]
    if preview and not is_image:
        blk = igtext.render(slot.text, slot.style, slot.mode, width=540, scale=slot.scale).image
        bp = out_dir / f"{src.stem}.slot-block.png"
        blk.save(bp)
        x, y = round(slot.box_frac[0] * 540), round(slot.box_frac[1] * 540 * slot.frame[1] / slot.frame[0])
        span = f"between(t,{start},{end})" if end else f"gte(t,{start})"
        mp4 = out_dir / f"{src.stem}.preview.mp4"
        subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(src), "-i", str(bp), "-filter_complex",
                        f"[0:v]scale=540:-2[v];[v][1:v]overlay={x}:{y}:enable='{span}'", "-c:v", "libx264",
                        "-crf", "28", "-preset", "veryfast", "-c:a", "aac", "-b:a", "96k", "-movflags", "+faststart",
                        str(mp4)], check=True, env=clean_env())
        bp.unlink(missing_ok=True)
        lines.append(f"-> {mp4}")
    return "\n".join(lines)


def beats(src: Path, *, out_dir: Path | None = None, window: tuple[float, float] | None = None,
          bpm_hint: float | None = None) -> str:
    """Measure a sound's beats, gaps and drops; write <stem>.beats.json and <stem>.beats.png (the strip to check).

    No DB: a beat map is a pure measurement of a file, cheap to redo (about 0.2 s after librosa's first-call warm-up).
    """
    import json

    from wonhee.analyze.beats import analyze_beats, load_audio, strip_png

    src = Path(src).expanduser()
    y = load_audio(src)
    bm = analyze_beats(y=y, window=window, bpm_hint=bpm_hint)
    out_dir = Path(out_dir) if out_dir else src.parent
    out_dir.mkdir(parents=True, exist_ok=True)
    js = out_dir / f"{src.stem}.beats.json"
    write_atomic_bytes(js, json.dumps(bm.to_dict(), indent=1).encode())
    png = strip_png(bm, y, out_dir / f"{src.stem}.beats.png")
    per = f"{bm.period:.4f} s" if bm.period else "n/a"
    lines = [f"{src.name}: {bm.duration:.2f} s, bpm {bm.bpm} (beat {per}), {len(bm.beats)} beats, "
             f"song body {bm.body[0]:.2f}-{bm.body[1]:.2f} s",
             "beats: " + " ".join(f"{t:.2f}" for t in bm.beats[:24]) + (" ..." if len(bm.beats) > 24 else ""),
             "gaps: " + (", ".join(f"{a:.2f}-{b:.2f}" for a, b in bm.gaps) or "none"),
             "drop candidates (best first, check them on the strip): "
             + (", ".join(f"{t:.2f} ({sc:.2f})" for t, sc in bm.drops) or "none")
             + (f"; the drop (first strong one): {bm.main_drop:.2f}" if bm.drops else ""),
             "for speech, cut on whisper word times instead; the tempo of speech means nothing",
             f"-> {js}", f"-> {png}"]
    return "\n".join(lines)


def audio(conn, settings, deps, src: Path, *, preset: str = "voice", check_only: bool = False,
          dest: Path | None = None, isolate: bool = False, music_db: float | None = None, sync_with: Path | None = None,
          progress=None) -> str:
    """Measure a clip's audio (loudness, peaks, noise) and, unless check_only, clean it with audio_clean.
    With sync_with: only say how many ms this clip's audio trails that clip's (negative: leads); no cleaning."""
    import json

    if sync_with is not None:
        from wonhee.edit import avsync
        ms = avsync.offset_ms(Path(sync_with).expanduser(), Path(src).expanduser())
        verdict = "in sync" if abs(ms) <= avsync.TOLERANCE_MS else ("late" if ms > 0 else "early")
        return f"{Path(src).name} vs {Path(sync_with).name}: audio {ms:+.1f} ms ({verdict}; limit {avsync.TOLERANCE_MS:g} ms)"

    from wonhee.media import path_for

    sha = repo.save_file(conn, settings.media_dir, Path(src).expanduser(), "video", "video/mp4")
    rid, text = node_run(conn, settings, deps, "audio_check", {"video": sha}, {}, progress=progress)
    o = _step_out(conn, rid, "audio_check")
    if o is None:
        return text
    chk = json.loads(path_for(settings.media_dir, o["report"]).read_text(encoding="utf-8"))
    s = chk["stats"]
    lines = [f"{Path(src).name}: {s['lufs']:.1f} LUFS, true peak {s['true_peak']:.1f} dBTP, range {s['lra']:.1f} LU, "
             f"speech/noise {_db(s['snr'])} dB",
             *[f"- {v}" for v in chk["verdicts"]]]
    if check_only:
        return "\n".join(lines)
    params = {"preset": preset, "isolate": isolate, **({"music_db": music_db} if music_db is not None else {})}
    rid, text = node_run(conn, settings, deps, "audio_clean", {"video": sha}, params, progress=progress)
    o = _step_out(conn, rid, "audio_clean")
    if o is None:
        return "\n".join(lines + [text])
    rep = json.loads(path_for(settings.media_dir, o["report"]).read_text(encoding="utf-8"))
    a = rep["after"]
    dest = dest or Path(src).with_name(Path(src).stem + ".clean.mp4")
    write_atomic_bytes(dest, path_for(settings.media_dir, o["video"]).read_bytes())
    lines.append(f"cleaned ({rep['denoiser']}): {a['lufs']:.1f} LUFS, true peak {a['true_peak']:.1f} dBTP, "
                 f"range {a['lra']:.1f} LU, speech/noise {_db(a['snr'])} dB, in sync {rep['sync_ms']:+.1f} ms "
                 f"(filters held {rep['delay_ms']:.1f} ms back, paid back) -> {dest}")
    return "\n".join(lines)


def _audio_ext(mime: str | None) -> str:
    m = (mime or "").lower()
    for key, ext in (("mpeg", ".mp3"), ("mp4", ".m4a"), ("aac", ".aac"), ("ogg", ".ogg"), ("opus", ".opus"),
                     ("flac", ".flac"), ("wav", ".wav")):
        if key in m:
            return ext
    return ".m4a"


def export(conn, settings, ref: str, dest: Path) -> list[Path]:
    """Copy a stored result into a folder for posting: a video or image as one file, an images manifest or a
    content:<id> photo post as 01.jpg, 02.jpg, ... Returns the written paths."""
    import shutil

    from wonhee.media import path_for
    from wonhee.nodes.images import Images
    from wonhee.nodes.types import CONTENT, SHA

    dest = Path(dest).expanduser()
    if m := CONTENT.match(ref):
        rows = conn.execute("SELECT media_sha256, kind FROM content_media WHERE content_id=? ORDER BY ord",
                            (int(m.group(1)),)).fetchall()
        files = [(r["media_sha256"], ".mp4" if r["kind"] == "video" else ".jpg") for r in rows]
        if not files:
            raise ValueError(f"{ref}: nothing stored for this post")
    elif SHA.match(ref):
        row = conn.execute("SELECT b.mime, m.kind FROM blob b LEFT JOIN media m ON m.blob_sha256=b.sha256 "
                           "WHERE b.sha256=?", (ref,)).fetchone()
        if row is None:
            raise ValueError(f"{ref}: not in the media store")
        if row["kind"] in ("video", "image", "audio"):
            files = [(ref, {"video": ".mp4", "image": ".jpg", "audio": _audio_ext(row["mime"])}[row["kind"]])]
        else:
            try:
                images = Images.model_validate_json(path_for(settings.media_dir, ref).read_bytes())
            except ValueError:
                raise ValueError(f"{ref}: not a video, image or images manifest") from None
            files = [(s.sha, ".jpg") for s in images.items]
    else:
        raise ValueError(f"{ref}: want a 64-hex sha or content:<id>")
    if dest.exists() and not dest.is_dir():
        raise ValueError(f"{dest} is a file; export wants a folder")
    for sha, _ in files:
        if not path_for(settings.media_dir, sha).is_file():
            raise ValueError(f"{ref}: stored file {sha[:12]} is missing from the media store")
    dest.mkdir(parents=True, exist_ok=True)
    out = []
    for i, (sha, ext) in enumerate(files, 1):
        p = dest / (f"{i:02d}{ext}" if len(files) > 1 else f"{sha[:12]}{ext}")
        shutil.copyfile(path_for(settings.media_dir, sha), p)
        out.append(p)
    return out


def shots_index(conn, settings, deps, src: Path, progress=None) -> str:
    """Index a video's shots for search (shot_index node): cut, embed keyframes, tag."""
    import json

    from wonhee.media import path_for

    sha = repo.save_file(conn, settings.media_dir, Path(src).expanduser(), "video", "video/mp4")
    rid, text = node_run(conn, settings, deps, "shot_index", {"video": sha}, {}, progress=progress)
    o = _step_out(conn, rid, "shot_index")
    if o is None:
        return text
    m = json.loads(path_for(settings.media_dir, o["index"]).read_text(encoding="utf-8"))
    lines = [f"{Path(src).name}: {len(m['shots'])} shots indexed ({sha[:12]})"]
    for sh in m["shots"]:
        tags = ", ".join(t for t, _ in sh["tags"])
        lines.append(f"  {sh['ord']:>3}  {sh['start_ms'] / 1000:6.1f}-{sh['end_ms'] / 1000:6.1f}s  {tags}")
    return "\n".join(lines)


def shots_search(conn, settings, query: str, k: int = 8) -> str:
    """Shots across all indexed footage, best match to a description first (cosine of SigLIP2 vectors)."""
    import numpy as np

    from wonhee.analyze import embed
    from wonhee.media import path_for

    rows = conn.execute("SELECT media_sha256, ord, start_ms, end_ms, keyframe_sha256, tags, vec FROM shot_embedding"
                        " WHERE model=?", (embed.MODEL_ID,)).fetchall()
    if not rows:
        return "no shots indexed yet; run: wonhee shots index <video>"
    mat = np.stack([np.frombuffer(r["vec"], "<f2") for r in rows]).astype(np.float32)
    q = embed.text_vecs([query])[0].astype(np.float32)
    best = np.argsort(-(mat @ q))[:k]
    out = [f"{len(rows)} shots searched for {query!r}:"]
    for i in best:
        r = rows[int(i)]
        out.append(f"  {float(mat[i] @ q):.3f}  {r['media_sha256'][:12]} shot {r['ord']} "
                   f"{r['start_ms'] / 1000:.1f}-{r['end_ms'] / 1000:.1f}s  "
                   f"{path_for(settings.media_dir, r['keyframe_sha256'])}")
    return "\n".join(out)


def shots_moments(settings, folder: Path, top: int = 40, labels: str | None = None, out: Path | None = None,
                  progress=None) -> str:
    """Rank the good moments in a folder of raw clips (engine wonhee/analyze/moments.py): moments.json, shots.json (the
    list as `cut` shots), moments.md and a contact sheet per 20 moments, in a NEW folder (`out`, or the next
    <home>/moments/<folder>-vN). CPU only; the clips are only read. Features are cached in <home>/moments/cache."""
    from wonhee.analyze import moments as mm

    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"no such folder: {folder}")
    if top < 1:
        raise ValueError("--top must be at least 1")
    root = Path(settings.home) / "moments"
    if out is None:
        n = 1
        while (root / f"{folder.name}-v{n}").exists():
            n += 1
        out = root / f"{folder.name}-v{n}"
    res = mm.find(folder, Path(out), Path(settings.home) / "models", top=top, labels_file=labels,
                  progress=progress or (lambda m: None), cache=root / "cache")
    got = res["moments"]
    lines = [f"{len(got)} moments from {folder} -> {res['out']}", f"  moments.json, shots.json, moments.md, "
             f"{len(res['sheets'])} contact sheet(s)"]
    for k, m in enumerate(got[:10], 1):
        lines.append(f"  {k:>2}. {Path(m['src']).name} {m['in']:.1f}-{m['out']:.1f}s e{m['energy']}  {m['why']}")
    if len(got) > 10:
        lines.append(f"  ... {len(got) - 10} more in moments.md")
    return "\n".join(lines)


def broll(settings, action: str, what: str = "", k: int = 10, clear: bool = False, out: str | None = None,
          progress=None) -> tuple[bool, str]:
    """The b-roll index over Drive content/ (engine wonhee/analyze/footage.py; docs/production/footage.md › The b-roll
    index). Lives in <home>/broll/: index.json (the truth), raw/ (local copies), frames/, sheets/.
    - scan: list Drive, fetch and measure the raw clips that are new, write contact sheets of undescribed ones.
    - describe WHAT=notes.json: merge written descriptions; a bad note changes nothing.
    - find WHAT=words: described clips and their best moment; never returns clips marked privacy "no".
    - publish: INDEX.md, index.json, index.csv and thumbs/ into `out` (default ~/drive/content/broll)."""
    import json
    import shutil
    import subprocess

    from wonhee.analyze import footage as fs

    home = Path(settings.home) / "broll"
    f = home / "index.json"
    index = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else None
    say = progress or (lambda m: None)

    def save() -> None:
        home.mkdir(parents=True, exist_ok=True)
        write_atomic(f, json.dumps(index, indent=1, ensure_ascii=False) + "\n")

    if action == "scan":
        conf = Path.home() / ".config" / "automax" / "rclone.conf"
        rc = ["rclone", "--config", str(conf)]
        r = subprocess.run([*rc, "lsjson", "-R", "--hash", "--files-only", BROLL_REMOTE], capture_output=True, text=True)
        if r.returncode:
            return False, f"cannot list Drive: {r.stderr.strip()[-300:]}"
        index = fs.merge_listing(index, json.loads(r.stdout))
        raw = home / "raw"
        need = [c["files"][0]["path"] for c in index["clips"].values() if not c.get("look") and not c.get("gone")
                and not any((raw / x["path"]).is_file() for x in c["files"])]
        if need:
            raw.mkdir(parents=True, exist_ok=True)
            (home / "fetch.txt").write_text("\n".join(need) + "\n", encoding="utf-8")
            say(f"fetching {len(need)} new clips")
            r = subprocess.run([*rc, "copy", BROLL_REMOTE, str(raw), "--files-from-raw", str(home / "fetch.txt"),
                                "--transfers", "6"], capture_output=True, text=True)
            if r.returncode:
                say(f"some clips did not download, rescan to retry: {r.stderr.strip()[-200:]}")
        used = fs.used_in(Path(settings.home) / "projects")
        for c in index["clips"].values():
            c["used"] = sorted({u for x in c["files"] for u in used.get(Path(x["path"]).name, [])})
        done = fs.broll_scan(index, raw, home / "frames", progress=say)
        save()
        shutil.rmtree(home / "sheets", ignore_errors=True)
        sheets = fs.contact_sheets(index, home / "frames", home / "sheets")
        live = [c for c in index["clips"].values() if not c.get("gone")]
        todo = sum(not c.get("desc") for c in live)
        bad = [f"  could not read {c['files'][0]['path']}: {c['error']}" for c in live if c.get("error")]
        return True, "\n".join([f"{len(live)} raw clips on Drive, {len(done)} measured now, {todo} without a description",
                                *bad, *([f"look at {len(sheets)} sheets in {home / 'sheets'}, write notes.json, then: "
                                         "wonhee shots describe notes.json"] if sheets else [])])
    if index is None:
        return False, "no b-roll index yet; run: wonhee shots scan"
    if action == "describe":
        try:
            done = fs.describe(index, json.loads(Path(what).expanduser().read_text(encoding="utf-8")))
        except (ValueError, KeyError, OSError) as e:
            return False, f"nothing written: {e}"
        save()
        return True, f"{len(done)} clips described; {sum(not c.get('desc') for c in index['clips'].values())} left"
    if action == "find":
        lines = []
        for score, key, m in fs.find(index, what, k=k, clear_only=clear):
            c = index["clips"][key]
            d = c["desc"]
            lines.append(f"{score:5.2f}  {c['files'][0]['path']}  ({c['duration']:.0f} s, privacy {d['privacy']})")
            lines.append(f"       {d['summary']}")
            if m:
                lines.append(f"       best: {m['in']}-{m['out']} s, {m['what']}")
        return True, "\n".join(lines) or f"nothing matches {what!r}"
    if action == "publish":
        dest = Path(out).expanduser() if out else Path.home() / "drive" / "content" / "broll"
        (dest / "thumbs").mkdir(parents=True, exist_ok=True)
        n = 0
        for key, c in index["clips"].items():
            t = dest / "thumbs" / f"{key[:8]}.jpg"
            if c.get("look") and not c.get("gone") and not t.exists():
                pages = fs.contact_sheets(index, home / "frames", home / "strip", [key], cell=160, cols=14)
                shutil.copyfile(pages[0], t)
                n += 1
        for name, text in (("INDEX.md", fs.index_md(index)), ("index.csv", fs.index_csv(index)),
                           ("index.json", json.dumps(index, indent=1, ensure_ascii=False) + "\n")):
            (dest / name).write_text(text, encoding="utf-8")
        return True, f"written to {dest}: INDEX.md, index.json, index.csv, {n} new thumbs"
    return False, f"unknown action {action!r}"


BROLL_REMOTE = "automax-drive:content"  # Drive content/, read here; written only through the mount by `publish`


def node_run(conn, settings, deps, node: str, inputs: dict | None = None, params: dict | None = None,
             wait: bool = True, progress=None, no_cache: bool = False) -> tuple[int, str]:
    """One node as a one-node chain."""
    from wonhee.nodes import registry
    from wonhee.nodes.chain import parse_chain

    registry.get(node)  # KeyError listing the known nodes
    chain = parse_chain([{"id": node, "node": node, "in": dict(inputs or {}), "params": dict(params or {})}])
    return chain_run(conn, settings, deps, chain, wait=wait, progress=progress, no_cache=no_cache)


def chain_exec(conn, settings, deps, run_id: int, progress=None) -> str:
    """The detached child's entry: finish a chain run. No-op when done; ignores the 'running' guard (the
    run was created as running by the parent, and this process is the one meant to execute it)."""
    row = queries.run_row(conn, run_id)
    if queries.project_of_run(conn, run_id)["kind"] != "chain":
        raise ValueError(f"run {run_id} is not a chain run")
    if row["status"] in ("done", "weak"):
        return _outcome(conn, settings, run_id, row["status"])
    if conn.execute("SELECT 1 FROM step WHERE run_id=? AND status='running' LIMIT 1", (run_id,)).fetchone():
        raise ValueError(f"run {run_id} has a step in progress; another process may be executing it")
    stages = _stages_of_run(conn, run_id)
    start = _next_stage(conn, run_id)
    status = run_stages(conn, settings, deps, run_id, stages, start_at=start, progress=progress)
    return _outcome(conn, settings, run_id, status)


def chain_show(conn, settings, run_id: int) -> str:
    queries.run_row(conn, run_id)
    if queries.project_of_run(conn, run_id)["kind"] != "chain":
        raise ValueError(f"run {run_id} is not a chain run; use: wonhee show run {run_id}")
    return render_chain(conn, settings, run_id)


# --- filters: the pack, AI-made filters, saved for later -------------------------------------------------------

def _filter_sheet(pairs: list[tuple], dest: Path, h: int = 360) -> None:
    import cv2
    import numpy as np
    tiles = [np.hstack([cv2.resize(x, (round(x.shape[1] * h / x.shape[0]), h)) for x in pair]) for pair in pairs]
    w = max(t.shape[1] for t in tiles)
    sheet = np.vstack([np.pad(t, ((0, 8), (0, w - t.shape[1]), (0, 0)), constant_values=255) for t in tiles])
    ok, buf = cv2.imencode(".jpg", sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
    if not ok:
        raise ValueError("could not encode the review sheet")
    write_atomic_bytes(dest, buf.tobytes())


def _skin_params(settings) -> dict:
    """The creator's skin undertone as explicit node params (so it is part of the cache key); none if unset."""
    from wonhee.intent.creator import load_creator
    try:
        s = load_creator(settings.creator_path).skin
    except Exception:  # a broken creator.yaml must not stop a filter
        return {"undertone": "none", "undertone_strength": 0.5}
    return {"undertone": s.undertone, "undertone_strength": s.strength}


def _render_filter(conn, settings, deps, shas: list[str], spec, progress=None, *, auto: float = 0.6,
                   intensity: float | None = None) -> list[str | None]:
    out = []
    params = {**spec.model_dump(), "auto": auto, **_skin_params(settings),
              **({"intensity": intensity} if intensity is not None else {})}
    for sha in shas:
        rid, _ = node_run(conn, settings, deps, "filter_image", {"image": sha}, params, progress=progress)
        o = _step_out(conn, rid, "filter_image")
        out.append(o["image"] if o else None)
    return out


def filter_make(conn, settings, deps, description: str, photos: list[Path], *, name: str, rounds: int = 3,
                engine: str = "local", start: str | None = None, auto: float = 0.6,
                progress=None) -> tuple[str, Path | None]:
    """Make (or, with `start`, tweak) a filter from a description of a vibe, tune it on your photos and save it.

    Each round renders the filter on the photos, measures them (clipping, crushed shadows, skin drift) against the
    auto-corrected source, lets the guard fix what the numbers say is broken, then a vision model scores
    before|after against the description and moves a few knobs (clamped, step-limited). The best-scoring round is
    saved as <home>/filters/<name>.json.
    Returns (summary, the folder with the round sheets and final renders)."""
    import json

    from wonhee import filterstore
    from wonhee.edit import filters as F
    from wonhee.edit import style
    from wonhee.media import path_for
    from wonhee.nodes.filter import describe

    if not photos:
        return "give at least one photo to tune the filter on (2-3 different ones is best)", None
    key = filterstore.slug(name)
    if key in F.PACK:
        return f"'{key}' is a pack filter; pick another name (e.g. my-{key})", None
    d = settings.media_dir
    shas = [repo.save_file(conn, d, Path(p).expanduser(), "image", "image/jpeg") for p in photos[:3]]
    srcs = [style.load(path_for(d, s)) for s in shas]
    norm = [F.normalize(s, auto)[0] for s in srcs]  # what the filter actually starts from
    base, change, past = None, description, ""
    if start:
        base, old = filterstore.load(settings.home, start)
        if old.get("description"):  # the goal stays the original vibe plus the change, not the change alone
            description = f"{old['description']}; then: {change}"[:300]
            tweaks = old["description"].split("; then: ")[1:][-3:]
            if tweaks:
                past = "The user's past tweaks to this filter: " + "; ".join(tweaks)
    hidden = _hidden_knobs(settings, engine)
    params = {"description": change, "engine": engine, **({"start": base.model_dump_json()} if base else {})}
    rid, text = node_run(conn, settings, deps, "filter_draft", {}, params, progress=progress)
    runs = [rid]
    o = _step_out(conn, rid, "filter_draft")
    if o is None:
        return text, None
    draft = json.loads(path_for(d, o["filter"]).read_text(encoding="utf-8"))
    spec = F.Filter(**draft["filter"])
    out_dir = filterstore.folder(settings.home) / key
    out_dir.mkdir(parents=True, exist_ok=True)
    for stale in out_dir.glob("round-*.jpg"):  # from an earlier make of this name
        stale.unlink(missing_ok=True)
    history, best = [], None
    for r in range(1, max(1, rounds) + 1):
        outs = _render_filter(conn, settings, deps, shas, spec, progress, auto=auto)
        if any(x is None for x in outs):
            return f"rendering the filter failed in round {r}", out_dir
        imgs = [style.load(path_for(d, x)) for x in outs]
        facts = [F.checks(a, b) for a, b in zip(norm, imgs)]
        fixed, guarded = F.guard(spec, facts)
        if guarded:
            spec = fixed
            outs = _render_filter(conn, settings, deps, shas, spec, progress, auto=auto)
            if any(x is None for x in outs):
                return f"rendering the filter failed in round {r} (after the guard fix)", out_dir
            imgs = [style.load(path_for(d, x)) for x in outs]
            facts = [F.checks(a, b) for a, b in zip(norm, imgs)]
        sheet = out_dir / f"round-{r}.jpg"
        _filter_sheet(list(zip(srcs, imgs)), sheet)  # left column stays the original photo
        sheet_sha = repo.save_file(conn, d, sheet, "image", "image/jpeg")
        fact_text = "; ".join(f"photo {i + 1}: {F.verdicts(f)}" for i, f in enumerate(facts))
        rid, text = node_run(conn, settings, deps, "filter_review", {"sheet": sheet_sha},
                             {"description": description, "filter": spec.model_dump_json(), "facts": fact_text,
                              "history": past[:600], "engine": engine,
                              **({"hidden": hidden} if hidden else {})}, progress=progress)
        runs.append(rid)
        o = _step_out(conn, rid, "filter_review")
        rev = json.loads(path_for(d, o["review"]).read_text(encoding="utf-8")) if o else None
        score = rev["score"] if rev else 0
        history.append({"round": r, "filter": spec.model_dump(), "score": score, "guard": guarded,
                        "verdict": rev["verdict"] if rev else text, "moves": rev["moves"] if rev else [],
                        "checks": facts})
        if best is None or score >= best[0]:
            best = (score, spec, outs, r)
        if rev is None or rev["done"] or r == rounds:
            break
        spec = F.Filter(**rev["filter"])
    score, spec, outs, best_round = best
    for i, (photo, x) in enumerate(zip(photos, outs), 1):
        write_atomic_bytes(out_dir / f"{i:02d}-{Path(photo).stem}.jpg", path_for(d, x).read_bytes())
    cost = sum(_run_cost(conn, r) for r in runs)
    rec = {"description": description, "base": draft.get("base"), "draft_moves": draft.get("moves"),
           "from": start, "engine": engine,
           "filter": spec.model_dump(), "score": score, "best_round": best_round, "rounds": history,
           "samples": [str(p) for p in photos[:3]], "cost_usd": round(cost, 4)}
    saved = filterstore.save(settings.home, key, rec)
    lines = [f"Filter '{key}' saved: {saved}", f"  {draft.get('notes', '')}".rstrip(),
             f"  base: {draft.get('base')} + {', '.join(draft.get('moves') or []) or 'no moves'}",
             f"  best round {best_round} of {len(history)}, score {score}/5, ${cost:.3f}",
             f"  knobs: {describe(spec)}"]
    if hidden:
        lines.append(f"  hidden knobs (the reviewer model could not see them in calibration): {', '.join(hidden)}")
    for h in history:
        lines.append(f"  round {h['round']}: {h['score']}/5 {h['verdict']}"
                     + (f" -> {', '.join(h['moves'])}" if h["moves"] else "")
                     + (f" [guard: {'; '.join(h['guard'])}]" if h["guard"] else ""))
    lines.append(f"  sheets and renders: {out_dir}")
    lines.append(f"  use it: wonhee filter apply {key} <photos...>   tweak: wonhee filter make \"<change>\" "
                 f"--from {key} --name {key} --on <photos...>")
    return "\n".join(lines), out_dir


def filter_apply(conn, settings, deps, name: str, photos: list[Path], *, intensity: float | None = None,
                 dest: Path | None = None, auto: float = 0.6, progress=None) -> tuple[str, Path | None]:
    """Apply a pack or saved filter to photos; writes <home>/filtered/<date>-<name>/ (or `dest`).

    No `intensity`: the median of your last 10 uses of this filter, else 1.0. A photo that fails goes in the report
    without stopping the rest; the returned folder is None when none succeeded."""
    import mimetypes
    from datetime import date, datetime, timezone

    from wonhee import filterstore
    from wonhee.media import path_for

    if intensity is not None and not 0 <= intensity <= 2:
        raise ValueError(f"intensity must be between 0 and 2, not {intensity:g}")
    spec, rec = filterstore.load(settings.home, name)
    key = filterstore.slug(rec["name"])  # the folder name comes from the slug, never from a file's own "name"
    usual = intensity is None and filterstore.usual_intensity(settings.home, key)
    if intensity is None:
        intensity = usual or 1.0
    if dest:
        out_dir = Path(dest).expanduser()
        out_dir.mkdir(parents=True, exist_ok=True)
    else:
        out_dir = unique_dir(settings.home / "filtered", f"{date.today().isoformat()}-{key}")
    params = {**spec.model_dump(), "intensity": intensity, "auto": auto, **_skin_params(settings)}
    done, failed = 0, []
    for i, photo in enumerate(photos, 1):
        try:
            src = Path(photo).expanduser()
            mime = mimetypes.guess_type(src.name)[0] or "image/jpeg"
            sha = repo.save_file(conn, settings.media_dir, src, "image", mime)
            rid, text = node_run(conn, settings, deps, "filter_image", {"image": sha}, params, progress=progress)
            o = _step_out(conn, rid, "filter_image")
            if o is None:
                failed.append(f"{photo}: {text}")
                continue
            write_atomic_bytes(out_dir / f"{i:02d}-{src.stem}.jpg",
                               path_for(settings.media_dir, o["image"]).read_bytes())
        except Exception as e:  # one bad photo (missing, unreadable, node failure) must not stop the batch
            failed.append(f"{photo}: {e}")
            continue
        done += 1
    if done:
        filterstore.log_use(settings.home, key, {"intensity": intensity, "n": done, "auto": auto,
                                                 "date": datetime.now(timezone.utc).isoformat(timespec="seconds")})
    elif not any(out_dir.iterdir()):
        out_dir.rmdir()
    how = f"{intensity:g} (your usual)" if usual else f"{intensity:g}"
    return (f"{key} ({rec['source']}) at intensity {how}: {done} of {len(photos)} photo(s)"
            + (f" -> {out_dir}" if done else "") + "".join(f"\n  failed {f}" for f in failed),
            out_dir if done else None)


VIZ_KINDS = ("depgraph", "diskviz", "history", "wavegen")


def _finish_node(settings, then: str | None) -> dict | None:
    """--then look=<preset> | filter=<saved or pack filter> | cutout=<person|object>[:<background>]."""
    if not then:
        return None
    what, _, arg = then.partition("=")
    if what == "look":
        return {"node": "look_image", "params": {"preset": arg or "moody"}}
    if what == "filter":
        from wonhee import filterstore
        spec, _rec = filterstore.load(settings.home, arg)
        return {"node": "filter_image", "params": spec.model_dump()}
    if what == "cutout":
        kind, _, back = arg.partition(":")
        return {"node": "mask_cutout", "params": {"kind": kind or "object", "background": back or "transparent"}}
    raise ValueError(f"--then takes look=<preset>, filter=<name> or cutout=<kind>[:<background>], not {then!r}")


def viz(conn, settings, deps, kind: str, path: str | None, *, themes: tuple[str, ...] = ("paper",),
        params: dict | None = None, then: str | None = None, name: str | None = None, dest: Path | None = None,
        progress=None) -> tuple[str, Path | None]:
    """Render a viz node once per theme, optionally finished by a look/filter/cutout node; writes
    <home>/viz/<date>-<name>/<name>-<theme>.png (or `dest`) and reports each image's ref for `wonhee publish`."""
    from datetime import date

    from wonhee.media import path_for

    if kind not in VIZ_KINDS:
        raise ValueError(f"viz kind must be one of {', '.join(VIZ_KINDS)}")
    finish = _finish_node(settings, then)
    stem = name or (Path(path).expanduser().resolve().name if path else kind)
    out_dir = dest or unique_dir(settings.home / "viz", f"{date.today().isoformat()}-{stem}")
    out_dir.mkdir(parents=True, exist_ok=True)
    lines, ok = [], 0
    for theme in themes:
        p = dict(params or {})
        if kind != "wavegen":
            p.update(path=path, theme=theme)
        nodes = [{"id": "render", "node": f"viz_{kind}", "in": {}, "params": p}]
        if finish:
            nodes.append({"id": "finish", "node": finish["node"], "in": {"image": "render.image"},
                          "params": finish["params"]})
        rid, text = chain_run(conn, settings, deps, nodes, progress=progress)
        o = _step_out(conn, rid, nodes[-1]["id"])
        if o is None:
            lines.append(f"{theme}: failed (run {rid})\n{text}")
            continue
        f = out_dir / f"{stem}-{theme}.png"
        f.write_bytes(path_for(settings.media_dir, o["image"]).read_bytes())
        notes = [r["detail"] for st in queries.run_steps(conn, rid) for r in queries.step_flags(conn, st["id"])
                 if r["code"] in ("VIZ_SOURCE", "VIZ_NO_EDGES")]
        lines.append(f"{theme}: {f}\n  ref {o['image']}" + "".join(f"\n  {n}" for n in notes))
        ok += 1
    return "\n".join(lines), (out_dir if ok else None)


def publish_muksite(conn, settings, deps, image: str, *, slug: str, name: str, caption: str, alt: str,
                    dark: str | None = None, size: str = "hero", fit: str = "partial",
                    overwrite: bool = False, progress=None) -> tuple[str, bool]:
    """Upload one still (plus an optional dark-theme twin) to muksite's image storage. `image`/`dark` are refs or
    local files. Returns (the YAML photos: entry or the failure, ok)."""
    from wonhee.media import path_for

    inputs = {"image": image} | ({"dark": dark} if dark else {})
    rid, text = node_run(conn, settings, deps, "publish_muksite", inputs,
                         {"slug": slug, "name": name, "caption": caption, "alt": alt, "size": size, "fit": fit,
                          "overwrite": overwrite}, progress=progress)
    o = _step_out(conn, rid, "publish_muksite")
    if o is None:
        return text, False
    return path_for(settings.media_dir, o["entry"]).read_text(encoding="utf-8"), True


def _hidden_knobs(settings, engine: str) -> list[str]:
    """Knobs the reviewer model failed to identify in `wonhee filter calibrate` (seen < 40% over >= 2 trials).
    Core knobs are never hidden and at most half of all knobs are, worst first. [] with no usable calibration."""
    from wonhee import filterstore
    from wonhee.nodes.filter import CORE, KNOBS

    model = settings.local_llm_model if engine == "local" else settings.llm_model
    cal = filterstore.calibration(settings.home, model, engine)
    if cal is None or cal.get("guessing"):
        return []
    bad = []
    for k, v in cal["knobs"].items():
        try:
            if k in KNOBS and k not in CORE and v["trials"] >= 2 and v["seen_rate"] < 0.4:
                bad.append((v["seen_rate"], k))
        except (KeyError, TypeError):
            continue
    return [k for _, k in sorted(bad)[:len(KNOBS) // 2]]


def filter_calibrate(conn, settings, deps, photos: list[Path], *, n: int = 40, engine: str = "local", seed: int = 0,
                     progress=None) -> tuple[str, Path | None]:
    """Measure which knobs the reviewer model can see: move one knob on a photo, show it before|after, ask which
    knob moved. Per knob: how often it named the knob (and range) and, when right, the direction. Writes
    <home>/filters/_calibration.json; `filter make` then hides the knobs it cannot see (seen < 40%) from the
    reviewer. Puzzles use 'some' and 'a lot' only ('a little' is too subtle to be a fair question)."""
    import json
    import random
    import tempfile
    from datetime import datetime, timezone
    from typing import get_args

    import numpy as np

    from wonhee import filterstore
    from wonhee.edit import filters as F
    from wonhee.edit import style
    from wonhee.media import path_for
    from wonhee.nodes.filter import KNOBS, RANGE_KNOBS, Move, apply_moves

    if not photos:
        return "give at least one photo to build the puzzles from (--on a.jpg b.jpg)", None
    d = settings.media_dir
    shas = [repo.save_file(conn, d, Path(p).expanduser(), "image", "image/jpeg") for p in photos]
    srcs = [style.load(path_for(d, s)) for s in shas]
    rng, colours = random.Random(seed), list(get_args(F.ColourRange))
    n = max(1, min(n, 400))
    puzzles = []
    for i in range(n):
        knob = KNOBS[i % len(KNOBS)]
        lo, hi = (0, 1) if knob in RANGE_KNOBS or knob == "mono" else F._bounds(knob)
        up_ok, down_ok = hi > 0, lo < 0
        direction = "up" if knob == "mono" or not down_ok else "down" if not up_ok else rng.choice(["up", "down"])
        puzzles.append(Move(knob=knob, direction=direction, amount=rng.choice(["some", "a lot"]),
                            range=rng.choice(colours) if knob in RANGE_KNOBS else None))
    if any(m.knob in RANGE_KNOBS for m in puzzles):  # range knobs hold their direction over -1..1
        puzzles = [m.model_copy(update={"direction": rng.choice(["up", "down"])}) if m.knob in RANGE_KNOBS else m
                   for m in puzzles]
    stats: dict[str, dict] = {}
    answers: dict[str, int] = {}
    skipped = 0
    invisible: dict[str, int] = {}
    with tempfile.TemporaryDirectory(prefix="wonhee-calib-") as tmp:
        for i, m in enumerate(puzzles):
            src = srcs[i % len(srcs)]
            spec, _ = apply_moves(F.Filter(), [m])
            sheet = Path(tmp) / f"puzzle-{i}.jpg"
            out = F.apply(src, spec, auto=0)
            if float((np.abs(out.astype(np.int16) - src).max(axis=2) > 3).mean()) < 0.002:  # nothing visibly moved:
                invisible[m.knob] = invisible.get(m.knob, 0) + 1     # not a fair question, so not asked
                continue
            _filter_sheet([(src, out)], sheet)
            sha = repo.save_file(conn, d, sheet, "image", "image/jpeg")
            rid, _ = node_run(conn, settings, deps, "filter_identify", {"sheet": sha}, {"engine": engine},
                              progress=progress)
            o = _step_out(conn, rid, "filter_identify")
            st = stats.setdefault(m.knob, {"trials": 0, "seen": 0, "dir": 0})
            if o is None:
                skipped += 1  # the model failed to answer: not a trial
                continue
            a = json.loads(path_for(d, o["answer"]).read_text(encoding="utf-8"))
            st["trials"] += 1
            answers[str(a.get("knob"))] = answers.get(str(a.get("knob")), 0) + 1
            seen = a.get("knob") == m.knob and (m.knob not in RANGE_KNOBS or a.get("range") == m.range)
            st["seen"] += seen
            st["dir"] += seen and a.get("direction") == m.direction
    model = settings.local_llm_model if engine == "local" else settings.llm_model
    # a model that names the same knob for most puzzles scores 100% on that knob by luck and 0% on the rest:
    # that measures its habit, not its eyes, so such a run hides nothing
    guess = bool(answers) and max(answers.values()) > 0.5 * sum(answers.values())
    knobs = {k: {"trials": v["trials"], "seen_rate": round(v["seen"] / v["trials"], 3) if v["trials"] else 0.0,
                 "direction_rate": round(v["dir"] / v["seen"], 3) if v["seen"] else 0.0}
             for k, v in stats.items() if v["trials"]}
    if not knobs:
        return f"the model answered none of the {n} puzzles ({skipped} failed); nothing saved", None
    path = write_atomic(filterstore.folder(settings.home) / "_calibration.json", json.dumps(
        {"model": model, "engine": engine, "n": n, "date": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "knobs": knobs, "answers": answers, "guessing": guess}, indent=1))
    hidden = _hidden_knobs(settings, engine)
    lines = [f"Reviewer calibration for {model} ({engine}), {n} puzzles on {len(photos)} photo(s)"
             + (f", {skipped} unanswered" if skipped else ""),
             f"  {'knob':<16}{'trials':>7}{'seen':>7}{'dir':>7}"]
    for k, v in sorted(knobs.items(), key=lambda kv: (kv[1]["seen_rate"], kv[0])):
        lines.append(f"  {k:<16}{v['trials']:>7}{v['seen_rate']:>7.0%}{v['direction_rate']:>7.0%}")
    if guess:
        top = max(answers, key=answers.get)
        lines.append(f"  the model named '{top}' for {answers[top] / sum(answers.values()):.0%} of puzzles: it is "
                     "guessing, not seeing, so nothing is hidden")
    lines.append(f"  hidden from the reviewer next time: {', '.join(hidden) or 'none'}"
                 " (seen < 40% over >= 2 trials; exposure, contrast, temperature and saturation are never hidden)")
    if invisible:
        lines.append(f"  not asked (no visible change from a neutral filter): {', '.join(sorted(invisible))}")
    lines.append("  'a little' moves are not asked: too subtle to be a fair question")
    lines.append(f"  saved: {path}")
    return "\n".join(lines), path


def filter_list(settings) -> str:
    from wonhee import filterstore
    from wonhee.edit.filters import PACK
    lines = ["Pack:"] + [f"  {k:13} {d}" for k, (d, _) in PACK.items()]
    mine = filterstore.saved(settings.home)
    lines.append("Yours:" if mine else "Yours: none yet (wonhee filter make \"<a vibe>\" --name <name> --on <photos>)")
    lines += [f"  {r['name']:13} {r.get('description', '')}  [{r.get('score', '?')}/5, {r.get('updated', '')[:10]}]"
              + (" (shadowed by pack: the pack filter wins; rename the file)" if r["name"] in PACK else "")
              for r in mine]
    return "\n".join(lines)


def filter_show(settings, name: str, cube: Path | None = None) -> str:
    """One filter's knobs and history; with `cube`, also write its colour part as a .cube LUT (phone / video
    editors: CapCut, VN, Lightroom, Resolve). Glow, grain and other spatial effects are not in a LUT."""
    from wonhee import filterstore
    from wonhee.edit import filters as F
    from wonhee.nodes.filter import describe
    spec, rec = filterstore.load(settings.home, name)
    lines = [f"{rec['name']} ({rec['source']}): {rec.get('description', '')}", f"  knobs: {describe(spec)}"]
    if rec.get("dropped"):
        lines.append(f"  ignored unknown keys in the saved file: {', '.join(rec['dropped'])}")
    for h in rec.get("rounds", []):
        lines.append(f"  round {h['round']}: {h['score']}/5 {h['verdict']}")
    if cube:
        cube = Path(cube).expanduser()
        write_atomic(cube, F.cube(spec, title=rec["name"]))
        skipped = [k for k in ("clarity", "sharpen", "glow", "bloom", "halation", "light_leak", "aberration",
                               "vignette", "grain") if getattr(spec, k)]
        lines.append(f"  LUT written: {cube}" + (f" (not in a LUT: {', '.join(skipped)})" if skipped else ""))
        lines.append("  also not in the LUT: the correct-first step (auto exposure / white balance) and skin "
                     "undertone are per photo; in an editor, fix exposure and white balance by eye first")
    return "\n".join(lines)


# --- GitHub slop machine (docs/specs/2026-10-20-github-slop-design.md) -----------------------------------------


def _slop_dir(settings) -> Path:
    return settings.home / "slop"


def _slop_chain(engine: str) -> list[dict]:
    import json

    from wonhee.config import REPO_ROOT

    nodes = json.loads((REPO_ROOT / "docs" / "chains" / "github_slop.json").read_text(encoding="utf-8"))
    for n in nodes:
        if n["node"] == "slop_script":
            n["params"] = {**n.get("params", {}), "engine": engine}
    return nodes


def _blob_text(settings, ref: str) -> str:
    from wonhee.media import path_for
    return path_for(settings.media_dir, ref).read_text(encoding="utf-8")


def _slop_write_set(conn, settings, dossier_ref: str, script_ref: str, images_ref: str) -> Path:
    """Copy one finished set to data/slop/<date>/<owner>__<name>/ and prepend it to feed.json."""
    import json
    from datetime import date

    from wonhee.clock import now_iso
    from wonhee.media import path_for
    from wonhee.nodes.images import load_images

    d, script = json.loads(_blob_text(settings, dossier_ref)), json.loads(_blob_text(settings, script_ref))
    root = _slop_dir(settings)
    out = unique_dir(root / date.today().isoformat(), d["full_name"].replace("/", "__"))
    slides = []
    for i, item in enumerate(load_images(settings.media_dir, images_ref).items, 1):
        write_atomic_bytes(out / f"{i:02d}.png", path_for(settings.media_dir, item.sha).read_bytes())
        slides.append(f"{out.relative_to(root).as_posix()}/{i:02d}.png")
    tags = " ".join(f"#{t}" for t in script["hashtags"])
    caption = f"{script['caption']}\n\n{tags}\n\nRepo: {d['url']} ({d.get('license') or 'no licence stated'})\n"
    write_atomic(out / "caption.txt", caption)
    write_atomic(out / "script.json", json.dumps(script, indent=1))
    feed_path = root / "feed.json"
    feed = json.loads(feed_path.read_text(encoding="utf-8")) if feed_path.exists() else []
    feed.insert(0, {"repo": d["full_name"], "url": d["url"], "created": now_iso(), "caption": caption,
                    "slides": slides})
    write_atomic(feed_path, json.dumps(feed, indent=1))
    slop_index(settings)
    return out


def slop_index(settings) -> Path:
    """Put the static feed page next to feed.json (data/slop/index.html)."""
    src = Path(__file__).parent / "assets" / "slop_index.html"
    return write_atomic(_slop_dir(settings) / "index.html", src.read_text(encoding="utf-8"))


def slop_pick(conn, settings, deps, repo_name: str | None = None) -> tuple[bool, str]:
    """Pick one repo and print its dossier (JSON). The dossier is also saved as data/slop/dossiers/<owner>__<name>.json
    so `slop render owner/name` can find it."""
    rid, text = node_run(conn, settings, deps, "gh_pick", {}, {"repo": repo_name} if repo_name else {})
    o = _step_out(conn, rid, "gh_pick")
    if o is None:
        return False, text
    body = _blob_text(settings, o["dossier"])
    import json
    path = write_atomic(_slop_dir(settings) / "dossiers" / (json.loads(body)["full_name"].replace("/", "__") + ".json"), body)
    return True, f"dossier: {path}\n{body}"


def _slop_dossier_ref(conn, settings, dossier: str) -> str:
    """A dossier given as a blob sha, a JSON file, or owner/name of one `slop pick` saved."""
    from wonhee.nodes.subtitles import save_text
    from wonhee.nodes.types import SHA

    if SHA.match(dossier):
        return dossier
    p = Path(dossier).expanduser()
    if not p.is_file():
        p = _slop_dir(settings) / "dossiers" / (dossier.replace("/", "__") + ".json")
    if not p.is_file():
        raise ValueError(f"no dossier {dossier!r}: give a sha, a JSON file, or an owner/name that `slop pick` saved")
    return save_text(conn, settings.media_dir, p.read_text(encoding="utf-8"))


def slop_render(conn, settings, deps, dossier: str, script_json: str, progress=None) -> tuple[bool, str]:
    """Render an agent-written script (SlopScript JSON text) for a picked dossier."""
    from wonhee.edit.slop import SlopScript
    from wonhee.nodes.subtitles import save_text

    try:
        script = SlopScript.model_validate_json(script_json)
    except ValueError as e:
        raise ValueError(f"script does not match SlopScript: {e}") from e
    dref = _slop_dossier_ref(conn, settings, dossier)
    try:
        from wonhee.edit.slop import check_numbers
        check_numbers(script, _blob_text(settings, dref))
    except ValueError as e:
        raise ValueError(f"script refused: {e}") from e
    sref = save_text(conn, settings.media_dir, script.model_dump_json(indent=1))
    rid, text = node_run(conn, settings, deps, "slop_cards", {"dossier": dref, "script": sref}, progress=progress)
    o = _step_out(conn, rid, "slop_cards")
    if o is None:
        return False, text
    out = _slop_write_set(conn, settings, dref, sref, o["images"])
    return True, f"{out}\n{(out / 'caption.txt').read_text(encoding='utf-8')}"


def _sleep(s: float) -> None:  # tests replace this
    import time
    time.sleep(s)


def _slop_prune_clones(settings, max_age_days: int = 7) -> int:
    """design: github-slop §Store (age cap): delete clones in data/slop/repos older than 7 days."""
    import shutil
    import time

    repos, n = _slop_dir(settings) / "repos", 0
    if repos.is_dir():
        for d in repos.iterdir():
            if d.is_dir() and time.time() - d.stat().st_mtime > max_age_days * 86400:
                shutil.rmtree(d, ignore_errors=True)
                n += 1
    return n


def slop_next(conn, settings, deps, n: int = 5, engine: str = "local", loop: bool = False, progress=None) -> tuple[bool, str]:
    """Pick, script and render n repos (forever with loop, pausing 20 s). A failed repo is reported and skipped;
    ok means at least one set was made."""
    lines, made, tries = [], 0, 0
    _slop_prune_clones(settings)
    while loop or (made < n and tries < 2 * n + 2):
        tries += 1
        rid, text = chain_run(conn, settings, deps, _slop_chain(engine), progress=progress)
        o, s, c = (_step_out(conn, rid, k) for k in ("pick", "script", "cards"))
        if o and s and c:
            out = _slop_write_set(conn, settings, o["dossier"], s["script"], c["images"])
            made += 1
            lines.append(str(out))
            if progress:
                progress(f"set {made}: {out}")
        else:
            lines.append(f"run {rid} failed:\n{text}")
            if progress:
                progress(f"run {rid} failed")
        if loop:
            _sleep(20)
    return made > 0, "\n".join(lines)


def slop_servable(url_path: str) -> bool:
    """design: github-slop §Surfaces (serve): index.html, feed.json and dated set folders only. The path is
    decoded and slash-collapsed before the check, so //repos and %2Frepos cannot slip past."""
    import re
    from urllib.parse import unquote

    p = unquote(re.split(r"[?#]", url_path, maxsplit=1)[0])  # not urlsplit: it reads //repos as a host
    if "\\" in p or "\x00" in p:
        return False
    parts = [x for x in re.sub(r"/+", "/", p).split("/") if x]
    if any(x in (".", "..") for x in parts):
        return False
    if not parts:
        return True
    if parts == ["index.html"] or parts == ["feed.json"]:
        return True
    return bool(re.fullmatch(r"\d{4}-\d{2}-\d{2}", parts[0]))


def slop_serve(settings, port: int = 8765):
    """The feed page over http on 127.0.0.1 only (the page fetches feed.json, which file:// blocks). Blocks."""
    import functools
    import http.server

    root = _slop_dir(settings)
    root.mkdir(parents=True, exist_ok=True)
    slop_index(settings)

    class Handler(http.server.SimpleHTTPRequestHandler):
        def send_head(self):  # clones and dossiers sit in the same folder; only the page and the sets are served
            if not slop_servable(self.path):
                self.send_error(404)
                return None
            return super().send_head()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", port), functools.partial(Handler, directory=str(root)))
    return server


# ---- reels (docs/specs/2026-10-20-reel-styles-design.md §6) ------------------------------------------------------

REEL_RESERVED = ("tighten", "encoder", "quality", "engine", "look", "name", "seed")


def reel_styles() -> str:
    """The styles `wonhee reel` can make, one line each (a style is a compose_video template with a `reel` entry)."""
    from wonhee.edit import compose as C

    rows = [(t["name"], t["reel"]["summary"]) for t in C.list_templates() if t.get("reel")]
    w = max(len(n) for n, _ in rows)
    return "\n".join(f"{n.ljust(w)}  {summary}" for n, summary in rows)


def _reel_template(style: str) -> dict:
    from wonhee.edit import compose as C

    styles = {t["name"]: t for t in C.list_templates() if t.get("reel")}
    if style not in styles:
        raise ValueError(f"unknown reel style '{style}'; known: {', '.join(styles)}")
    return styles[style]


def _lecture_task(title: str | None, words) -> str:
    """What larp is asked to frame for the lecture slots: the title if given, else what the speaker says."""
    if title:
        return title
    said = " ".join(w.text for w in words)[:240].strip()
    return f"a short clip in which the speaker says: {said}" if said else "a short clip of an ordinary morning"


def reel(conn, settings, deps, video: str | Path, style: str, *, title: str | None = None, cta: str | None = None,
         items: list[str] | None = None, insets: list[str | Path] | None = None, overrides: dict | None = None,
         progress=None) -> str:
    """Make a reel: speech_subs, then compose_video with the style's template (one chain, so the words, slots and
    encode are recorded and cached). The style's text slots come from --title/--cta/--items, its times from the spoken
    words (edit/reel_slots.py); `overrides` (--set) sets any slot, plus tighten/encoder/quality/engine/look/name (the
    look is applied inside compose_video's one encode). With style 'lecture' and no lecture slots given, the larp
    `lecture` register (engine local unless engine=remote) writes them. Writes <home>/reels/<date>/<name>/<name>.mp4
    and report.md; returns the text with the path."""
    import json
    from datetime import date

    from wonhee import media
    from wonhee.edit import reel_slots as RS
    from wonhee.nodes.images import Images, Slide, save_images
    from wonhee.nodes.subtitles import line_words, load_subs

    tpl = _reel_template(style)
    opts = dict(overrides or {})
    if isinstance(opts.get("tighten"), str):  # --set tighten=off|on
        opts["tighten"] = {"off": False, "false": False, "no": False, "on": True, "true": True, "yes": True}.get(opts["tighten"].lower())
        if opts["tighten"] is None:
            raise ValueError("tighten takes on, off or {\"min_pause_ms\": ..., \"keep_ms\": ...}")
    unknown = [k for k in opts if k not in tpl["slots"] and k not in REEL_RESERVED]
    if unknown:
        raise ValueError(f"style '{style}' has no slot(s) {sorted(unknown)}; slots: {', '.join(tpl['slots'])}; "
                         f"also: {', '.join(REEL_RESERVED)}")
    src = None if re.fullmatch(r"[0-9a-f]{64}", str(video)) else Path(video).expanduser()
    if src is not None and not src.is_file():
        raise ValueError(f"{video}: no such video")
    sha = repo.save_file(conn, settings.media_dir, src, "video", _mime(src)) if src else str(video)
    info = media.probe(media.path_for(settings.media_dir, sha))
    if not info.duration_ms:
        raise ValueError("cannot read the video's duration")
    needs_words = tpl['reel'].get('words', True)
    words = []
    if needs_words:
        rid, text = chain_run(conn, settings, deps, [{"id": "s", "node": "speech_subs", "in": {"video": sha}}], progress=progress)
        so = _step_out(conn, rid, "s")
        if so is None:
            return text
        words = [w for ln in load_subs(settings.media_dir, so["subtitles"]).lines for w in line_words(ln)[0]]
    lecture = None
    if style == "lecture":
        # theses/footnotes given as --set thesis_N / footnote_N (or --items) go through the timing code like the model's
        # would, so they get phrase-gap times and footnote markers; the explicit text wins over the larp writer's
        given: dict = {k: opts.pop(k) for k in ("subtitle", "citation") if k in opts}
        theses = list(items or []) or [opts.pop(f"thesis_{k}") for k in range(1, 5) if f"thesis_{k}" in opts]
        feet = [opts.pop(f"footnote_{k}") for k in range(1, 4) if f"footnote_{k}" in opts]
        if theses:
            given["theses"] = [str(t) for t in theses]
        if feet:
            given["footnotes"] = [str(t) for t in feet]
        lecture = given
        if not (given.get("theses") and given.get("subtitle")):
            lrid, ltext = node_run(conn, settings, deps, "larp", {}, {"task": _lecture_task(title, words), "registers": ["lecture"],
                                                                       "engine": opts.get("engine", "local")}, progress=progress)
            lo = _step_out(conn, lrid, "larp")
            if lo is None:
                return ltext
            written = json.loads(media.path_for(settings.media_dir, lo["lines"]).read_text(encoding="utf-8"))["lecture"]
            lecture = {**written, **given}
    slots, notes = RS.fill_slots(style, tpl["slots"], words, info.duration_ms, title=None if title is None else str(title),
                                 cta=cta, items=None if style == "lecture" else items, n_insets=len(insets or []), lecture=lecture)
    slots.update({k: v for k, v in opts.items() if k in tpl["slots"]})
    params: dict = {"template": style, "slots": slots}
    if not needs_words:
        params["encoder"] = "x264"
    for k in ("tighten", "encoder", "quality", "seed", "look"):
        if k in opts:
            params[k] = opts[k]
    comp_in = {"video": sha}
    if needs_words:
        comp_in["subtitles"] = "s.subtitles"
    if insets:
        paths = [Path(p).expanduser() for p in insets]
        for p in paths:
            if not p.is_file():
                raise ValueError(f"{p}: no such image")
        comp_in["images"] = save_images(conn, settings.media_dir, Images(items=[
            Slide(sha=repo.save_file(conn, settings.media_dir, p, "image", _mime(p))) for p in paths]))
    nodes = ([{"id": "s", "node": "speech_subs", "in": {"video": sha}}] if needs_words else [])
    nodes.append({"id": "v", "node": "compose_video", "in": comp_in, "params": params})
    rid, text = chain_run(conn, settings, deps, nodes, progress=progress)
    vo = _step_out(conn, rid, "v")
    if vo is None:
        return text
    stem = str(opts.get("name") or (src.stem if src else sha[:8]))
    out_dir = unique_dir(settings.home / "reels" / date.today().isoformat(), f"{stem}-{style}")
    mp4 = out_dir / f"{out_dir.name}.mp4"
    write_atomic_bytes(mp4, media.path_for(settings.media_dir, vo["video"]).read_bytes())
    step = queries.current_step(conn, rid, "v")
    flags = [(r["code"], r["detail"]) for r in queries.step_flags(conn, step["id"])] if step else []
    trimmed = next((float(m.group(1)) for c, d in flags if c == "PAUSES_TRIMMED" and (m := re.search(r"removed ([\d.]+) s", d or ""))), 0.0)
    eff_t = params.get("tighten", tpl["params"].get("tighten"))
    eff_t = "off" if eff_t in (None, False) else (eff_t if isinstance(eff_t, dict) else {"min_pause_ms": 250, "keep_ms": 80})
    timed = {**{k: v["default"] for k, v in tpl["slots"].items() if isinstance(v.get("default"), dict) and "in_ms" in v["default"]},
             **{k: v for k, v in slots.items() if isinstance(v, dict) and "in_ms" in v}}

    def cut(text: str, n: int = 160) -> str:
        return text if len(text) <= n else text[:n - 1] + "…"

    def ms(v) -> str:
        return "never" if v >= RS.NEVER_MS else str(v)

    report = [f"# reel: {stem} ({style})", "", f"- style: {style}", f"- source: {src or sha} ({info.duration_ms / 1000:.1f} s)",
              f"- seconds trimmed: {trimmed:.2f}", f"- run: {rid}", f"- video: {mp4.name}",
              "- effective params: " + json.dumps({"tighten": eff_t, "encoder": params.get("encoder", "auto"),
                                                    "quality": params.get("quality", 20), "look": params.get("look")}),
              "- flags: " + ("; ".join(f"{c}" + (f" ({d})" if d else "") for c, d in flags) or "none"),
              *[f"- note: {n}" for n in notes], "", "## slots", "",
              *[f"- {k}: {cut(json.dumps(v, ensure_ascii=False))}" for k, v in slots.items()
                if not (isinstance(v, dict) and "in_ms" in v)], "", "## timed slots (source ms)", "",
              "| slot | in_ms | out_ms |", "|---|---|---|",
              *[f"| {k} | {ms(v['in_ms'])} | {'end' if v.get('out_ms') is None else v['out_ms']} |" for k, v in sorted(timed.items())]]
    write_atomic(out_dir / "report.md", "\n".join(report) + "\n")
    return "\n".join([f"{mp4}", f"style {style}, {info.duration_ms / 1000:.1f} s in, {trimmed:.1f} s of pauses trimmed",
                      *[f"note: {n}" for n in notes], *[f"flag {c}: {d}" for c, d in flags], f"report: {out_dir / 'report.md'}"])

# Creative actions return typed receipts shared by CLI, MCP and the trusted transport adapter.
from wonhee.creative import (  # noqa: E402,F401
    project_create as creative_project_create, project_select as creative_project_select,
    project_show as creative_project_show, project_status as creative_project_status, project_brief_save as creative_project_brief_save, inbox_add, inbox_list, media_info,
    idea_save, idea_list, idea_update, memory_remember, memory_query, memory_correct,
    memory_forget, memory_export, memory_reindex, make_submit, make_show, outbox_add, outbox_list,
    delivery_show, delivery_retry, health as creative_health, contract, post_create, post_slot_set, post_status,
    stagecraft_schema, stagecraft_benchmarks, stagecraft_dataset, stagecraft_dataset_complete, stagecraft_list, stagecraft_build, stagecraft_submit, stagecraft_show, stagecraft_review, stagecraft_retry, stagecraft_complete,
)


def drive_download(conn, settings, deps, url: str, dest: Path) -> dict:
    """Download a public Drive file or folder and return its stored manifest."""
    import json
    from wonhee import media
    run_id, text = node_run(conn, settings, deps, 'drive_download', {}, {'url': url, 'dest': str(dest)})
    outputs = _step_out(conn, run_id, 'drive_download')
    if not outputs:
        from wonhee.intake import DownloadError
        step = queries.current_step(conn, run_id, 'drive_download')
        for artifact in queries.step_artifacts(conn, step['id']) if step else []:
            if artifact['role'] == 'error':
                try:
                    error = json.loads(media.path_for(settings.media_dir, artifact['blob_sha256']).read_text())
                except json.JSONDecodeError:
                    continue
                if isinstance(error, dict) and error.get('kind') == 'drive_error':
                    raise DownloadError(error['message'], retryable=error['retryable'])
        raise ValueError(text)
    result = json.loads(media.path_for(settings.media_dir, outputs['manifest']).read_text())
    return {**result, 'run_id': run_id, 'manifest_ref': outputs['manifest']}


def postgame_add(snapshot: str, pga: str | None = None, dry_run: bool = False, force: bool = False) -> str:
    """Write one owner-reported Instagram insights snapshot (a JSON path or the JSON text) into its PGA and the registry."""
    from pathlib import Path
    from wonhee import postgame
    return postgame.add(snapshot, pga=Path(pga) if pga else None, write=not dry_run, force=force)


def postgame_ingest(conn, settings, images: list[str], slug: str, posted: str, taken: str | None = None,
                    clip_seconds: float | None = None, dry_run: bool = False, force: bool = False) -> str:
    """Screenshots in, PGA numbers out: the `postgame_read` node reads them (one paid vision call, cached by content),
    then plain code checks the numbers and writes like postgame_add."""
    import json
    from pathlib import Path

    from wonhee import postgame
    from wonhee.media import path_for

    paths = [Path(i).expanduser().resolve() for i in images]
    if missing := [str(p) for p in paths if not p.is_file()]:
        raise FileNotFoundError(f"screenshot not found: {', '.join(missing)}")
    listing = settings.home / "postgame" / "inbox" / f"_{slug}-screenshots.json"
    listing.parent.mkdir(parents=True, exist_ok=True)
    listing.write_text(json.dumps([str(p) for p in paths]))
    run_id, text = node_run(conn, settings, None, "postgame_read", {"images": str(listing)})
    if queries.run_row(conn, run_id)["status"] not in ("done", "weak"):
        raise ValueError(f"reading the screenshots failed (run {run_id}):\n{text}")
    step = [st for st in queries.run_steps(conn, run_id) if st["status"] in ("ok", "weak")][-1]
    reading = path_for(settings.media_dir, queries.step_outputs(conn, step["id"])["reading"]["ref"]).read_text()
    snap = postgame.snapshot_from_reading(reading, slug=slug, posted=posted, taken=taken, clip_seconds=clip_seconds)
    keep = postgame.keep_reading(snap)
    out = postgame.commit(snap, write=not dry_run, force=force)
    return f"read {len(paths)} screenshots (run {run_id}); reading kept in {keep}\n{out}\n{postgame.TRAIT_PROMPT}"


def card_check(paths: list[str]) -> tuple[str, bool]:
    """Run the audience-block contract's gates on content card files (docs/audience/README.md § 7)."""
    from wonhee import audience_card
    return audience_card.check(paths)


def card_schema() -> str:
    """The content card's JSON Schema 2020-12."""
    import json
    from wonhee import audience_card
    return json.dumps(audience_card.json_schema(), indent=1)


def card_score(settings, path: str, card_id: str | None = None, posted_at: str = "", reach: int | None = None,
               sends: int | None = None, saves: int | None = None, follows: int | None = None,
               keyword_comments: int | None = None, profile_visits: int | None = None, notes: str = "",
               dry_run: bool = False) -> str:
    """Write the card's prediction-ledger row (data/audience/ledger.csv): before posting it records the prediction,
    after it scores the target signal only. Refuses a card that fails its gates."""
    import json
    from pathlib import Path
    from wonhee import audience_card as ac
    cards = ac.load(Path(path))
    if card_id:
        cards = [c for c in cards if c.get("card_id") == card_id]
    if len(cards) != 1:
        raise ValueError(f"{path}: need exactly one card, found {len(cards)} (pass card_id)")
    if why := ac.gates(cards[0]):
        raise ValueError("card fails its gates: " + "; ".join(why))
    row = ac.ledger_row(ac.ContentCard.model_validate(cards[0]), posted_at, reach, sends, saves, follows,
                        keyword_comments, profile_visits, notes)
    ledger = settings.home / "audience" / "ledger.csv"
    if not dry_run:
        ac.append_ledger(ledger, row)
    unit = ac.SIGNAL_UNITS[row["target_signal"]]
    head = "would write" if dry_run else f"wrote {ledger}"
    return f"{head}\n{json.dumps(row)}\ntarget unit: {unit}"


def stage_new(settings, slug: str, core: str, card: str = "", state: str = "brief") -> str:
    """Write Drive content/stage/<slug>/ (brief.md template for one of the four cores, notes.md, review.md), then
    regenerate BOARD.md. Staging only: nothing renders (DESIGN Stage 6 "Stage")."""
    from wonhee import stage as st
    d = st.new(settings.drive_content / "stage", slug, core, card=card, state=state)
    b = stage_board(settings)
    return f"wrote {d}/brief.md (+ notes.md, review.md)\n{b}"


def stage_board(settings) -> str:
    """Regenerate Drive content/stage/BOARD.md from each reel's brief.md and the evidence on disk."""
    from wonhee import stage as st
    root = settings.drive_content / "stage"
    if not root.is_dir():
        raise FileNotFoundError(f"no stage folder at {root}")
    path = st.write_board(root, projects=settings.home / "projects",
                          catalog=settings.home / "audience" / "ready-catalog.json")
    return f"wrote {path}"


def ready(settings, *, push: bool = True, repredict: bool = False, now=None, pusher=None) -> str:
    """The daily ready-to-post pack (DESIGN Stage 6 "Ready pack"). Never posts: writes README.md + index.json locally
    and pushes them to Drive content/ready-to-post/<date>/ through scripts/drive_safe.py."""
    from datetime import datetime, timezone
    from wonhee import ready as rd
    now = now or datetime.now(timezone.utc)
    aud = settings.home / "audience"
    cat_path = aud / "ready-catalog.json"
    if not cat_path.is_file():
        raise FileNotFoundError(f"no catalog at {cat_path} (see docs/production/ready.md)")
    pack = rd.build(rd.load_catalog(cat_path), content=settings.drive_content, projects=settings.home / "projects",
                    predictions=aud / "predictions.csv", now=now, repredict=repredict, unlisted_since="2026-12-")
    local = rd.write_pack(pack, aud / "ready" / pack["date"])
    lines = [f"pack {pack['date']}: {sum('slot' in i for i in pack['items'])} slotted, "
             f"{len(pack['not_slotted'])} not slotted, {len(pack['unlisted'])} unlisted; local {local}"]
    for i in pack["items"]:
        if "slot" in i:
            p = i["prediction"]
            lines.append(f"  {i['slot']['local']}  {i['id']}: {p['views_point']} views ({p['views_low']}-"
                         f"{p['views_high']}), {p['follows_per_1k_point']} follows/1K, n={p['basis_n']}")
        else:
            lines.append(f"  skipped {i['id']}: {i['skipped']}")
    if push:
        lines.append((pusher or _drive_push_pack)(settings, local, f"{rd.DRIVE_DIR}/{pack['date']}", now))
    return "\n".join(lines)


def _drive_push_pack(settings, local, dest: str, now) -> str:
    """drive_safe push --new-project; the same day again goes under <date>/outputs/r-<HHMM> (never overwrites)."""
    import os
    import subprocess
    import sys
    script = Path(__file__).resolve().parents[1] / "scripts" / "drive_safe.py"
    env = {**os.environ, "WONHEE_HOME": str(settings.home)}
    run = lambda *a: subprocess.run([sys.executable, str(script), "push", *a], capture_output=True, text=True,  # noqa: E731
                                    env=env)
    r = run("--new-project", str(local), dest)
    if r.returncode and "already exists" in r.stderr:
        dest = f"{dest}/outputs/r-{now.strftime('%H%M')}"
        r = run(str(local), dest)
    return (f"drive: content/{dest}" if r.returncode == 0 else f"drive push failed: {r.stderr.strip()[-300:]}")


def ready_score(settings, item: str, snapshot: str) -> str:
    """Score an item's prediction from a postgame snapshot: a JSON path or text, or a postgame slug (newest snapshot)."""
    import json
    from wonhee import postgame, ready as rd
    if not snapshot.lstrip().startswith("{") and not Path(snapshot).is_file():
        snaps = postgame.history(snapshot, settings.home / "postgame")
        if not snaps:
            raise FileNotFoundError(f"no snapshot file or postgame slug {snapshot!r}")
        snap = snaps[-1]
    else:
        snap = postgame.load(snapshot)
    row = rd.score(settings.home / "audience" / "predictions.csv", item, snap)
    return json.dumps(row)


def ready_posted(settings, item: str, posted: str, confirmed: bool = True) -> str:
    """Mark a catalog item posted (or reported posted, unconfirmed) so the next pack drops it."""
    from wonhee import ready as rd
    path = settings.home / "audience" / "ready-catalog.json"
    cat = rd.load_catalog(path)
    hit = [i for i in cat.items if i.id == item]
    if not hit:
        raise ValueError(f"{item!r} not in {path}")
    hit[0].status, hit[0].posted = ("posted" if confirmed else "reported_posted"), posted
    rd.save_catalog(cat, path)
    return f"{item}: {hit[0].status} {posted}"


def postgame_schema() -> str:
    import json
    from wonhee import postgame
    return json.dumps(postgame.SCHEMA_EXAMPLE, indent=1)


def picmerge(settings, *, series: str = "smiley", levels: int = 11, n: int = 4, seed: int = 0, max_steps: int = 5000,
             tries: int = 20, seconds: float = 7.0, out: str | None = None, ramp: bool = False) -> tuple[bool, str]:
    """Picmerge: a bot plays 2048 with pictures to the top level, then the replay is rendered to video.

    series is "smiley" or a folder of ordered images. Writes picmerge-<seed>.mp4 and game.json (the move log) into `out`
    (default data/picmerge/<date>/). ok is False when the bot did not reach the top level; the video is still written."""
    import datetime
    import json

    from wonhee.edit.picmerge import play, render
    from wonhee.edit.picmerge.series import from_dir, smiley

    pics = smiley(levels) if series == "smiley" else from_dir(series, levels)
    game = play(seed=seed, n=n, levels=levels, max_steps=max_steps, tries=tries)
    dst = Path(out) if out else settings.home / "picmerge" / datetime.date.today().isoformat()
    dst.mkdir(parents=True, exist_ok=True)
    mp4 = dst / f"picmerge-{game.seed}.mp4"
    info = render(game, pics, str(mp4), seconds=seconds, ramp=ramp)
    write_atomic(dst / "game.json", json.dumps({
        "seed": game.seed, "n": game.n, "levels": game.levels, "series": series, "steps": game.steps,
        "reached": game.reached, "start": game.start.tolist(), "moves": game.moves,
        "spawns": [list(s) for s in game.spawns], "video": info}))
    return game.reached, f"reached={game.reached} steps={game.steps} seed={game.seed} -> {mp4}"


WRAPPED_EXAMPLES = {
    "profile": {"template": "profile", "image": "meme.jpg", "accent": "green", "seed": 0,
                "fields": {"left": ["Listening Age", "37"], "right": ["Sound Status", "It's Complicated"],
                           "wide": ["Listening Place", "A parking lot after midnight"]},
                "captions": [{"text": "Tf is ts bruh"}]},
    "stats": {"template": "stats", "image": "meme.jpg", "accent": "pink", "seed": 0,
              "fields": {"left_list": ["Top Artists", ["Artist One", "Artist Two", "Artist Three", "Artist Four",
                                                        "Artist Five"]],
                         "right_list": ["Top Songs", ["Song One", "Song Two", "Song Three",
                                                      "Song Four", "A Song With A Very Long Title"]],
                         "left": ["Minutes Listened", "12,345"], "right": ["Top Genre", "Pop"]},
              "captions": []},
    "songs": {"template": "songs", "seed": 0,
              "fields": {"title": ["My Top Songs"],
                         "items": [["Song One", "Artist One", "cover1.jpg"], ["Song Two", "Artist Two", None],
                                   ["A Song With A Longer Title", "Artist Three", None],
                                   ["SONG FOUR", "Artist Four", None], ["Song Five", "Artist Five", None]]}},
    "artist": {"template": "artist", "image": "meme.jpg", "seed": 0,
               "fields": {"title": ["My Top Artist"], "name": ["ARTIST NAME"],
                          "stats": [["TOP FAN %", "0.5%", ""], ["GLOBAL FAN #", "126,887", "TIED"]],
                          "side": ["1ST TOP ARTIST", "741"], "year": ["2026WRAPPED"]}},
}


def wrapped(settings, spec: str | None = None, *, example: str | None = None, video: bool = False,
            seconds: float = 6.0, out: str | None = None, post: bool = False) -> tuple[bool, str]:
    """Wrapped-style story cards from a JSON spec (one card or a list). Writes <stem>[-i].png, plus .mp4 loops with
    `video` and 4:5 feed versions (<stem>[-i]-post.png) with `post`, into `out` (default: out/ beside the spec). `example` returns a starter spec instead of rendering.
    A relative image path is read relative to the spec file first, then the working directory."""
    import json

    from pydantic import ValidationError

    from wonhee.edit import wrapped as wr

    if example:
        if example not in WRAPPED_EXAMPLES:
            return False, f"no example '{example}'; known: {', '.join(WRAPPED_EXAMPLES)}"
        return True, json.dumps(WRAPPED_EXAMPLES[example], indent=1)
    if not spec:
        return False, "give a spec file (or --example profile|stats for a starter)"
    src = Path(spec)
    raw = json.loads(src.read_text(encoding="utf-8"))
    items = raw if isinstance(raw, list) else [raw]
    try:
        cards = [wr.Card(**c) for c in items]
    except ValidationError as e:
        return False, f"bad spec: {e}"
    for c in cards:
        c.resolve(src.parent)
        missing = [p for p in c.image_paths() if not Path(p).exists()]
        if missing:
            return False, f"image not found: {', '.join(missing)}"
    dst = Path(out) if out else src.parent / "out"  # a set folder keeps its specs, assets/ and out/ together
    dst.mkdir(parents=True, exist_ok=True)
    lines = []
    for i, c in enumerate(cards):
        stem = src.stem if len(cards) == 1 else f"{src.stem}-{i + 1}"
        png = dst / f"{stem}.png"
        story = wr.render(c)
        story.save(png)
        lines.append(str(png))
        if post:
            wr.to_post(story).save(dst / f"{stem}-post.png")
            lines.append(str(dst / f"{stem}-post.png"))
        if video:
            mp4 = dst / f"{stem}.mp4"
            wr.render_video(c, mp4, seconds=seconds)
            lines.append(str(mp4))
    return True, "\n".join(lines)



def board(settings, spec: str | None = None, *, example: str | None = None, out: str | None = None,
          style: str | None = None) -> tuple[bool, str]:
    """Board carousel slides from a JSON deck (docs/specs/2026-12-15-board-carousel.md). Writes <stem>-<n>.png per
    slide, sheet.png and check.json into `out` (default: out/ beside the deck). `example` (elegant, chaos, y2k,
    techpunk, swiss, win98) returns a starter deck. `style` overrides the deck's style (re-render one deck in another look).
    Fails (False) when the measured check finds a failing slide; the PNGs are still written."""
    import json

    from pydantic import ValidationError

    from wonhee.edit import board as bd

    if example:
        ex = Path(bd.__file__).with_name("board_examples") / f"{example}.json"
        if not ex.exists():
            known = sorted(p.stem for p in ex.parent.glob("*.json"))
            return False, f"no example '{example}'; known: {', '.join(known)}"
        return True, ex.read_text(encoding="utf-8")
    if not spec:
        return False, "give a deck file (or --example elegant|chaos|y2k|techpunk|swiss|win98 for a starter)"
    src = Path(spec)
    raw = json.loads(src.read_text(encoding="utf-8"))
    if style:
        raw["style"] = style
    try:
        deck = bd.Deck(**raw)
    except ValidationError as e:
        return False, f"bad deck: {e}"
    deck.resolve(src.parent)
    missing = [p for p in deck.image_paths() if not Path(p).exists()]
    if missing:
        return False, f"image not found: {', '.join(missing)}"
    dst = Path(out) if out else src.parent / "out"
    report = bd.render_deck(deck, dst, src.stem if not style else f"{src.stem}-{style}")
    (dst / "check.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
    lines = [s["png"] for s in report["slides"]] + [report["sheet"], str(dst / "check.json")]
    for i, s in enumerate(report["slides"], 1):
        cov = "-" if s["coverage"] is None else f"{s['coverage']:.0%}"
        lines.append(f"slide {i}: ink {cov}, {s['fails']} fail(s)" + "".join(f"\n  {lv} {code}: {msg}"
                                                                          for lv, code, msg in s["issues"]))
    return report["fails"] == 0, "\n".join(lines)

def stills(settings, action: str, spec: str | None = None, *, out: str | None = None,
           preset: list[str] | None = None, script: str | None = None) -> tuple[bool, str]:
    """Movie stills (AUT-614): flexible subtitles, frames, Y2K overlays and film looks from a JSON spec.
    action: `example` (no spec needed: prints a starter set, canvas + bars + dialogue + premise + one look),
    `render` (writes one PNG per slide, sheet.jpg and check.json into `out`, default out/ beside the spec),
    `check` (same as render, or just re-summarises an already-rendered folder's check.json when `spec` is a
    directory, not a file). `preset` patches the set-level defaults before resolving (`frame/white look/vhs-tape
    text/yellow-narrow`); `wonhee stills example --preset list` lists every preset name.
    `script` (AUT-675): a text file of the approved subtitle lines; slide text that differs is a fail printing both.
    `carousel` (spec = a folder of finished slide images, any tool): every slide the same size and at least 1080 px
    wide, and writes edges.jpg (each slide's four borders enlarged) for the reviewer's per-slide edge line."""
    import json

    from pydantic import ValidationError

    from wonhee.edit import stills as st

    if action == "example":
        if preset == ["list"] or spec == "list":
            return True, json.dumps(st.presets(), indent=1)
        ex = Path(st.__file__).with_name("stills_examples") / "starter.json"
        return True, ex.read_text(encoding="utf-8")
    if action == "carousel":
        from wonhee.edit import carousel
        if not spec or not Path(spec).is_dir():
            return False, "carousel: give the folder of finished slide images"
        r = carousel.check_folder(Path(spec), Path(out) if out else None)
        lines = [f"{len(r['slides'])} slides: {', '.join(r['slides'])}", f"edges: {r['edges']}"]
        lines += [f"  {lvl} {code}: {msg}" for lvl, code, msg in r["issues"]]
        lines.append(f"total: {r['fails']} fail(s). Reviewer: open edges.jpg and write one line per slide on what "
                     "each edge cuts (a sign letter, a hand, a face, none).")
        return r["fails"] == 0, "\n".join(lines)
    if action not in ("render", "check"):
        return False, f"unknown action '{action}'; known: example, render, check, carousel"
    if not spec:
        return False, "give a spec file (wonhee stills example for a starter)"
    src = Path(spec)
    if action == "check" and src.is_dir():
        if script:
            return False, ("`check` on an already-rendered folder only re-summarises its check.json, which does "
                            "not keep each slide's text; `--script` needs the original spec file to re-render "
                            "against (`wonhee stills check SPEC.json --script ...`).")
        report = json.loads((src / "check.json").read_text(encoding="utf-8"))
        return report["fails"] == 0, _stills_report_text(report)
    if not src.exists():
        return False, f"no spec file {spec}"
    raw = json.loads(src.read_text(encoding="utf-8"))
    if preset:
        raw = st.apply_preset_args(raw, preset)
    try:
        parsed = st.StillsSpec(**raw)
    except ValidationError as e:
        return False, f"bad spec: {e}"
    parsed.resolve(src.parent)
    missing = [p for p in parsed.image_paths() if not Path(p).exists()]
    if missing:
        return False, f"photo not found: {', '.join(missing)}"
    dst = Path(out) if out else src.parent / "out"
    if script and not Path(script).exists():
        return False, f"no script file {script}"
    report = st.render_set(parsed, dst, script=Path(script).read_text(encoding="utf-8") if script else None)
    return report["fails"] == 0, _stills_report_text(report)


def _stills_report_text(report: dict) -> str:
    lines = [s["png"] for s in report["slides"]] + [report["sheet"]] + ([report["edges"]] if report.get("edges") else [])
    for i, s in enumerate(report["slides"], 1):
        lines.append(f"slide {i} ({', '.join(Path(p).name for p in s['sources'])}): "
                     f"{s['fails']} fail(s), {s['warns']} warn(s)")
        for lvl, code, msg in s["issues"]:
            lines.append(f"  {lvl} {code}: {msg}")
    lines.append(f"total: {report['fails']} fail(s), {report['warns']} warn(s)")
    return "\n".join(lines)


def history(conn, settings, action: str, grep: str | None = None, limit: int = 40, max_usd: float = 1.0,
            dry_run: bool = False, paperclip: bool = True) -> str:
    """Muk's past words to Wonhee: `show` (pull up raw turns, regex filter), `mine` (cheap digests of new turns),
    `distill` (analyst rewrites docs/taste/LEARNED.md). See wonhee/history.py."""
    from wonhee import history as h
    if action == "distill":
        return h.distill(conn, settings, max_usd=max_usd, dry_run=dry_run)
    turns = h.collect(paperclip=paperclip)
    if action == "show":
        return h.show(settings, turns, grep, limit)
    if action == "mine":
        return h.mine(conn, settings, turns, max_usd=max_usd, dry_run=dry_run)
    raise ValueError(f"unknown history action {action!r} (show, mine, distill)")


RECOLOR_EXAMPLE = {
    "clips": ["footage/take.mp4"], "clip_start": 0.0,
    "title": "Recolor", "subtitle": "Steal a palette from anything you stare at.",
    "palettes": [{"ref": "refs/flamegraph.png", "name": "Thermal throttle", "status": "k-means, k=5 · OKLab"},
                 {"ref": "refs/tmux.png", "name": "Phosphor tmux"},
                 {"colors": ["#1b1030", "#5b2a86", "#e0457b", "#ffb86b", "#fff3e0"], "name": "Hex list"}],
    "beat": 2.8, "pull": 1.1, "preroll": 0.35, "theme": "light", "loop": True, "sfx": True,
}


def dot_title(text: str, out: str, *, box: str = "992x152", colour: str = "#ffffff", dot: float = 0.8,
              letter_spacing: int = 1, word_gap: int = 3, align: str = "center", shape: str = "round",
              background: str | None = None) -> tuple[bool, str]:
    """A dotted title that fills its box (engine wonhee/edit/dottitle.py). Writes a transparent PNG of exactly the
    box size (or on `background`, a colour) and reports the ink size, dot size, pitch and which side limited it."""
    from PIL import Image
    from wonhee.edit.dottitle import render_dot_title
    try:
        bw, bh = (int(v) for v in box.lower().split("x"))
        t = render_dot_title(text, (bw, bh), colour=colour, dot=dot, letter_spacing=letter_spacing,
                             word_gap=word_gap, align=align, shape=shape)
    except ValueError as e:
        return False, f"dottitle: {e}"
    img = t.image
    if background:
        base = Image.new("RGBA", img.size, background)
        base.alpha_composite(img)
        img = base
    dest = Path(out)
    dest.parent.mkdir(parents=True, exist_ok=True)
    img.save(dest)
    iw, ih = t.ink_size
    return True, (f"dottitle: {text!r} -> {dest} ({bw}x{bh}); ink {iw}x{ih} px at {t.ink[:2]}, {t.rows}x{t.cols} dots, "
                  f"dot {t.diameter} px, pitch {t.pitch:.2f} px, limited by {t.limit}")


def photobash(images: list[str], out: str, *, spec: str | None = None, style: str = "film", seed: int = 0,
              size: str = "1080x1350") -> tuple[bool, str]:
    """Photobash several photos into one picture (engine wonhee/art/photobash.py, usage docs/production/photobash.md).
    `spec` is a JSON file (see the engine docstring); without it a seeded plan for `style` is used. Writes `out`
    (png/jpg) and the resolved spec beside it as `<out>.json`. Never publishes."""
    import json

    from wonhee.art import compose, photobash as pb

    files = [Path(i).expanduser() for i in images]
    missing = [str(f) for f in files if not f.is_file()]
    if missing:
        return False, f"photobash: not found: {', '.join(missing)}"
    try:
        w, h = (int(x) for x in size.lower().split("x"))
        sp = json.loads(Path(spec).expanduser().read_text()) if spec else pb.plan(len(files), style, seed, (w, h))
        if spec and "size" not in sp:
            sp["size"] = [w, h]
        arrs = [compose.load(str(f)) for f in files]
        img = pb.render(arrs, sp)
    except (ValueError, KeyError, OSError) as e:
        return False, f"photobash: {e}"
    dest = Path(out).expanduser()
    dest.parent.mkdir(parents=True, exist_ok=True)
    compose.save(img, str(dest))
    dest.with_name(dest.name + ".json").write_text(json.dumps({**sp, "images": [str(f) for f in files]}, indent=1))
    return True, f"photobash: {len(files)} photo(s), {len(sp.get('layers', []))} layer(s) -> {dest} (spec: {dest}.json)"


PHOTOBASH_ACTIONS = ("cutout", "scene", "check", "bench", "example")
PHOTOBASH_EXAMPLE = """# photobash scene (docs/production/photobash.md, "Realistic scenes"). Paths are relative to this file.
plate = "plate.jpg"          # the photo (or clip) the element goes into
max_side = 2048              # optional: work at this long side
seed = 0

[[layers]]
image = "element.jpg"        # any photo: the subject is cut out (or a PNG with alpha + matte = "alpha")
matte = "birefnet-lite"      # birefnet-lite | birefnet | object | person | alpha | text:<what>
wrap = 0.3                   # light wrap at the edge
occlude = false              # true: plate things nearer than the feet go in front (depth model)

[layers.place]               # foot point + ground-plane rule; or height = 0.4; or quad = [[x,y] x4]
at = [0.45, 0.9]
horizon = 0.45
real_height_m = 1.7

[layers.harmony]             # 0..1 strengths; ref = "ring" (around the element) or "plate"
wb = 0.75
tone = 0.5
saturation = 0.5
grain = 1.0
blur = 1.0

[layers.shadow]              # azimuth: where the shadow points (0 right, 90 toward camera, -90 away)
azimuth = -30
length = 0.6
cast = 0.5
contact = 0.6
"""


def _composite_env(settings, workers: int = 4):
    from wonhee.edit.composite import scene as S

    def depth_fn(im):
        from wonhee.analyze import depth as D
        return D.depth(im)
    return S.Env(settings.home / "models", settings.home / "cache" / "matte", depth_fn, workers)


def photobash_scene(settings, action: str, target: str | None = None, out: str | None = None, *,
                    model: str = "birefnet-lite", sheet: bool = True, log_trial: bool = True,
                    progress=None) -> tuple[bool, str]:
    """Realistic photobash (engine wonhee/edit/composite/, usage docs/production/photobash.md "Realistic scenes").

    cutout IMAGE --out x.png: subject cut out with a refined, decontaminated edge (RGBA png + `<out>.json` report).
    scene SPEC --out x.jpg|x.mp4: render a scene spec (JSON/TOML); a clip plate makes a clip. Report in `<out>.json`.
    check SPEC --out sheet.jpg: render naive and full, the measured checks, and a before/after sheet.
    bench [--out DIR]: the CC0 benchmark (ground-truth harmonization + scenes); logs an autoresearch trial.
    example --out spec.toml: write a commented example spec. Never publishes."""
    import json
    import time

    import cv2

    from wonhee.edit.composite import check as K, matte as Mt, scene as S, sheet as Sh
    if action not in PHOTOBASH_ACTIONS:
        return False, f"photobash: action must be one of {', '.join(PHOTOBASH_ACTIONS)}"
    if action == "example":
        dest = Path(out or "photobash.toml").expanduser()
        if dest.exists():
            return False, f"photobash: {dest} exists; pick another --out"
        dest.write_text(PHOTOBASH_EXAMPLE)
        return True, f"photobash: example spec -> {dest}"
    env = _composite_env(settings)
    try:
        if action == "cutout":
            if not target or not Path(target).expanduser().is_file():
                return False, "photobash cutout: give an image file"
            im = cv2.imread(str(Path(target).expanduser()), cv2.IMREAD_UNCHANGED)
            if im is None:
                return False, f"photobash cutout: {target} is not a readable image"
            if im.ndim == 2:
                im = cv2.cvtColor(im, cv2.COLOR_GRAY2BGR)
            t0 = time.perf_counter()
            c = Mt.cutout(im[..., :3], env.models_dir, model=model, cache_dir=env.cache_dir)
            dest = Path(out or Path(target).with_suffix(".cut.png")).expanduser()
            Mt.save_rgba(c, dest.with_suffix(".png"))
            rep = {"model": c.model, "matte": c.report, "seconds": round(time.perf_counter() - t0, 2)}
            dest.with_suffix(".png").with_name(dest.with_suffix(".png").name + ".json").write_text(json.dumps(rep, indent=1))
            m = c.report
            return True, (f"photobash cutout: {c.model}, subject {m['coverage']:.0%} of the frame, holes {m['holes']}, "
                          f"stray {m['stray_frac']}, {rep['seconds']} s -> {dest.with_suffix('.png')}")
        if action == "bench":
            from wonhee.edit.composite import bench as B
            dest = Path(out or settings.home / "photobash" / "bench" / time.strftime("%Y%m%d-%H%M%S")).expanduser()
            dest.mkdir(parents=True, exist_ok=True)
            t0 = time.perf_counter()
            stems = B.images(settings.home / "photobash" / "benchset")
            gt = B.run_gt(stems, env.models_dir, env.cache_dir, progress=progress)
            scenes = B.run_scenes(stems, env, dest, progress=progress)
            Sh.grid(sorted(dest.glob("*__*.jpg")), dest / "sheet.jpg")
            wall = round(time.perf_counter() - t0, 1)
            (dest / "results.json").write_text(json.dumps({"gt": gt, "scenes": scenes, "wall_s": wall}, indent=1))
            g = gt["summary"]
            passed = sum(r["full"]["check"]["result"] == "pass" for r in scenes)
            naive_pass = sum(r["naive"]["check"]["result"] == "pass" for r in scenes)
            if log_trial:
                from wonhee import trials
                trials.log("wonhee-photobash", "photobash bench run", "keep", metric="gt_fmse_median",
                           value=g["default"]["fmse_median"], baseline=g["before"]["fmse_median"], n=gt["n"],
                           wall_s=wall, evidence=str(dest / "results.json"),
                           note=f"scenes pass {passed}/{len(scenes)} (naive {naive_pass}/{len(scenes)})")
            return True, (f"photobash bench: ground truth n={gt['n']}: fMSE median {g['before']['fmse_median']} "
                          f"(perturbed) -> {g['default']['fmse_median']} (harmonized), Reinhard "
                          f"{g['reinhard']['fmse_median']}; scenes pass {passed}/{len(scenes)} "
                          f"(naive {naive_pass}/{len(scenes)}); {wall} s -> {dest}")
        if not target or not Path(target).expanduser().is_file():
            return False, f"photobash {action}: give a scene spec file (.toml/.json); `photobash example` writes one"
        sc, base = S.load(target)
        if action == "scene":
            dest = Path(out or Path(target).with_suffix(".jpg")).expanduser()
            plate_p = S._path(sc.plate, base, None)
            if plate_p.suffix.lower() in S.VIDEO_EXT:
                if dest.suffix.lower() not in S.VIDEO_EXT:
                    dest = dest.with_suffix(".mp4")
                rep = S.render_clip(sc, base, env, dest, progress=progress)
                dest.with_name(dest.name + ".json").write_text(json.dumps({"spec": sc.model_dump(), **rep},
                                                                           indent=1, default=str))
                return True, (f"photobash scene: {rep['frames']} frames {rep['size'][0]}x{rep['size'][1]}, "
                              f"{rep['ms_per_frame']} ms/frame -> {dest}")
            r = S.render(sc, base, env)
            dest.parent.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(dest), r.image, [cv2.IMWRITE_JPEG_QUALITY, 94])
            dest.with_name(dest.name + ".json").write_text(json.dumps(
                {"spec": sc.model_dump(), "layers": r.layers, "timings": r.timings}, indent=1, default=str))
            return True, (f"photobash scene: {len(sc.layers)} layer(s), {r.timings['total_ms'] / 1000:.1f} s -> "
                          f"{dest}\n" + K.summary([l["check"] for l in r.layers]))
        # check
        dest = Path(out or Path(target).with_suffix(".check.jpg")).expanduser()
        full = S.render(sc, base, env)
        nv = S.render(S.naive(sc), base, env)
        if sheet:
            Sh.before_after(nv.image, full.image, nv.layers[0]["check"], full.layers[0]["check"], dest,
                            title=Path(target).stem, zoom_box=Sh.zoom_for(full.layers[0], aspect=1 / 0.75))
        dest.with_name(dest.name + ".json").write_text(json.dumps(
            {"full": [l["check"] for l in full.layers], "naive": [l["check"] for l in nv.layers]}, indent=1))
        ok = all(l["check"].get("result") != "fail" for l in full.layers)
        return ok, ("photobash check (full):\n" + K.summary([l["check"] for l in full.layers]) +
                    "\nnaive paste:\n" + K.summary([l["check"] for l in nv.layers]) + f"\nsheet -> {dest}")
    except (ValueError, OSError, KeyError) as e:
        return False, f"photobash {action}: {e}"


def readme(action: str, spec: str | None = None, only: list[str] | None = None, out: str | None = None,
           images: list[str] | None = None) -> tuple[bool, str]:
    """README presentation assets (engine wonhee/edit/readme_kit.py, usage docs/production/readme-kit.md).
    `build` spec=readme.json: hero.jpg, diagram.svg, curve.gif, demo.gif next to it (`only` picks some).
    `example` prints a starter readme.json. `sheet` images=[...] out=sheet.jpg: a contact sheet. `shot` spec=README.md out=DIR: desktop + phone
    screenshots as GitHub lays it out."""
    import json

    from wonhee.edit import readme_kit as rk

    if action == "example":
        return True, json.dumps(rk.EXAMPLE, indent=2)
    if action == "shot":
        if not spec or not out:
            return False, "readme shot: needs the README path and out (a folder)"
        files = rk.shot(Path(spec).expanduser(), Path(out).expanduser())
        return True, "\n".join(str(f) for f in files)
    if action == "sheet":
        if not images or not out:
            return False, "readme sheet: needs images and out"
        p = rk.sheet([Path(i).expanduser() for i in images], Path(out).expanduser())
        return True, f"{p} ({p.stat().st_size // 1024} KB)"
    if action != "build" or not spec:
        return False, "readme: action is build (with spec), sheet (images, out) or example"
    try:
        files = rk.build(Path(spec).expanduser(), only)
    except (KeyError, TypeError, ValueError, OSError) as e:
        return False, f"readme build: {type(e).__name__}: {e}"
    return True, "\n".join(f"{f}  {f.stat().st_size // 1024} KB" for f in files)


def recolor(action: str, src: str | None = None, out: str | None = None, *, ref: str | None = None,
            colors: list[str] | None = None, k: int = 5, strength: float = 1.0, keep_luma: float = 0.45,
            keep_chroma: float = 0.25, at: list[float] | None = None, cube: str | None = None,
            seed: int = 0) -> tuple[bool, str]:
    """Palette recolor (engine wonhee/edit/recolor.py, usage docs/production/recolor.md).
    `palette` src=picture: the k colours (hex, dark to light) as JSON. `image` / `video`: regrade src into the
    palette of `ref` (or the hex `colors`) and write `out` (video: one ffmpeg lut3d pass, audio copied; `cube` also
    keeps the .cube). `reel` src=spec.json: the palette-pull demo reel to `out` (default out/reel.mp4 beside the
    spec); with `at` (seconds) it writes storyboard stills into `out` (default out/stills/) instead. `example`
    prints a starter reel spec."""
    import json

    from pydantic import ValidationError

    from wonhee.edit import recolor as rc

    if action == "example":
        return True, json.dumps(RECOLOR_EXAMPLE, indent=1, ensure_ascii=False)
    if not src or not Path(src).expanduser().exists():
        return False, f"{action}: give an existing src (got {src!r})"
    srcp = Path(src).expanduser()
    if action == "palette":
        pal = rc.extract(rc.load_rgb(srcp, 800), k, seed)
        return True, json.dumps(pal.to_json())
    if action in ("image", "video"):
        if not out:
            return False, f"{action}: give out"
        if not (ref or colors):
            return False, f"{action}: give ref (a picture) or colors (hex list)"
        if ref and not Path(ref).expanduser().exists():
            return False, f"ref not found: {ref}"
        g = rc.Grade(strength, keep_luma, keep_chroma)
        kw = dict(colors=colors, k=k, g=g, seed=seed)
        r = Path(ref).expanduser() if ref else None
        pal = (rc.recolor_image(srcp, r, out, **kw) if action == "image"
               else rc.recolor_video(srcp, r, out, cube=cube, **kw))
        return True, f"{out}\npalette {' '.join(pal.hex())}"
    if action == "reel":
        try:
            spec = rc.ReelSpec(**json.loads(srcp.read_text(encoding="utf-8")))
        except (ValidationError, json.JSONDecodeError) as e:
            return False, f"bad spec: {e}"
        try:
            if at:
                rep = rc.render_reel(spec, Path(out) if out else srcp.parent / "out" / "stills", base=srcp.parent,
                                     stills=at)
            else:
                rep = rc.render_reel(spec, Path(out) if out else srcp.parent / "out" / "reel.mp4", base=srcp.parent)
        except (FileNotFoundError, ValueError) as e:
            return False, f"reel: {e}"
        return True, json.dumps(rep, indent=1)
    return False, f"unknown recolor action {action!r} (palette, image, video, reel, example)"


def node_usage(conn, since: str | None = None, project: str | None = None) -> str:
    """Which nodes ran, how often, for which projects (step.node, migration 0029; older chain runs backfilled from
    their compiled chain). `since` = YYYY-MM-DD; `project` = a substring of the project title. Registered nodes that
    never ran are listed last. Work done by per-project scripts that call engines directly is not counted: if a
    reel needs a shared piece, call it as a node so it shows up here."""
    from wonhee.nodes import registry
    where, args = ["s.node IS NOT NULL"], []
    if since:
        where.append("s.started_at >= ?"); args.append(since)
    if project:
        where.append("p.title LIKE ?"); args.append(f"%{project}%")
    rows = conn.execute(f"""
        SELECT s.node, count(*) AS steps, count(DISTINCT s.run_id) AS runs,
               sum(s.status IN ('ok','weak')) AS ok, sum(s.status = 'failed') AS failed,
               sum(EXISTS (SELECT 1 FROM step_flag f WHERE f.step_id = s.id AND f.code = 'CACHED')) AS cached,
               max(s.started_at) AS last, group_concat(DISTINCT p.title) AS projects
        FROM step s JOIN run r ON r.id = s.run_id JOIN project p ON p.id = r.project_id
        WHERE {' AND '.join(where)} GROUP BY s.node ORDER BY last DESC""", args).fetchall()
    if not rows and not project:
        head = ["no node steps recorded" + (f" since {since}" if since else "")]
    else:
        head = [f"{'node':18} {'runs':>5} {'steps':>6} {'ok':>4} {'fail':>4} {'cached':>6}  last used   projects"]
    for r in rows:
        projs = sorted(set((r["projects"] or "").split(",")) - {""})
        shown = ", ".join(projs[:3]) + (f" +{len(projs) - 3}" if len(projs) > 3 else "")
        head.append(f"{r['node']:18} {r['runs']:>5} {r['steps']:>6} {r['ok'] or 0:>4} {r['failed'] or 0:>4} "
                    f"{r['cached'] or 0:>6}  {(r['last'] or '')[:10]:10}  {shown}")
    if not project:
        used = {r["node"] for r in rows}
        idle = sorted(set(registry.all_nodes()) - used)
        head += ["", f"never ran{' since ' + since if since else ''} ({len(idle)}): " + (", ".join(idle) or "none")]
    return "\n".join(head)


def breakdown(video: str, out: str | None = None, layout: str = "full", golden: str | None = None,
              golden_layout: str | None = None, full: bool = False) -> tuple[bool, str]:
    """Measured shot-by-shot breakdown (engine wonhee/analyze/breakdown.py; CPU, no model, about 2 s a reel).
    Without `golden`: write a VIDEO.md package for `video` into `out` (default `<video>.breakdown/`) and return its
    card. With `golden`: measure both and compare (top-half motion, spread, the half-second hook, loudness, typing
    hits, silences); write the table to `out` (a .md file; default `<video>.vs-golden.md`) and a synced side-by-side
    video beside it (same name, .mp4) to watch. ok is False when any check fails.
    `layout` is `full` or `codesweat` (the G1 stack: top / band / face). `full`: measure every frame instead of 12 fps
    (analyze/ledger.py) and write a LEDGER.md package (no golden compare).
    `video` can instead be a picture (png/jpg/webp/bmp): then `golden` is required and this runs the still compare
    (engine wonhee/analyze/stillcompare.py) instead — element positions, sizes, colours, missing/extra elements and
    texture density, with a side-by-side picture of the failing boxes. `layout` and `full` do not apply to stills."""
    from pathlib import Path

    from wonhee.analyze import breakdown as bd
    v = Path(video).expanduser()
    if not v.is_file():
        return False, f"no such file: {v}"
    from wonhee.analyze import stillcompare as sc
    if v.suffix.lower() in sc.IMAGE_SUFFIXES:
        # a picture: element-by-element measured compare (analyze/stillcompare.py), no video package
        if golden is None:
            return False, "a picture needs --golden ORIGINAL.png: there is no shot list to write for a still"
        g = Path(golden).expanduser()
        if not g.is_file():
            return False, f"no such golden: {g}"
        return sc.run(str(v), str(g), out)
    if full and golden is None:
        # every frame at native rate (analyze/ledger.py): dips, jump cuts, overlays, reuse, cadence, frame numbers
        from wonhee.analyze import ledger
        root = ledger.write(ledger.build(v), out or str(v.with_suffix("")) + ".ledger")
        return True, (root / "LEDGER.md").read_text() + f"\npackage: {root} (frames.csv has one row per frame)"
    if golden is None:
        b = bd.measure(v, layout)
        root = bd.write_package(b, out or str(v.with_suffix("")) + ".breakdown")
        return True, (root / "VIDEO.md").read_text() + f"\npackage: {root}"
    g = Path(golden).expanduser()
    if not g.is_file():
        return False, f"no such golden: {g}"
    import time
    t0 = time.monotonic()
    gb, db = bd.measure(g, golden_layout or layout), bd.measure(v, layout)
    checks = bd.compare(gb, db)
    md = bd.compare_md(gb, db, checks)
    md_path = Path(out).expanduser() if out else v.with_name(v.stem + ".vs-golden.md")
    md_path.parent.mkdir(parents=True, exist_ok=True)
    video = bd.side_by_side(g, v, md_path.with_suffix(".mp4"))
    md += f"\n\nside-by-side video: {video}"
    md_path.write_text(md + "\n")
    md += f"\nwritten: {md_path}"
    _golden_trial(v, g, checks, md_path, time.monotonic() - t0)
    return bd.verdict(checks) != "fail", md


def _golden_trial(v, g, checks, md_path, wall_s: float) -> None:
    """One `wonhee-golden` trial per compare (design: Trial ledger hooks): checks passed against the last compare
    with the same golden; kept only with no failed check. Errors only warn (trials.hook)."""
    from wonhee import trials
    trials.hook(_golden_trial_row)(v, g, checks, md_path, wall_s)


def _golden_trial_row(v, g, checks, md_path, wall_s: float) -> None:
    from wonhee import trials
    from wonhee.analyze import breakdown as bd
    key, ref = str(g.resolve()), trials.ref()
    value = sum(c.status == "pass" for c in checks)
    prev = trials.last("wonhee-golden", key)
    logged = trials.log("wonhee-golden", f"{v.name} vs golden {g.name}", "discard" if bd.verdict(checks) == "fail" else "keep",
               metric="checks_passed", value=value, baseline=prev and prev["value"], parent=prev and prev["label"],
               n=len(checks), evidence=md_path, wall_s=round(wall_s, 2), ref=ref)
    if logged:  # a parent must be a row the ledger has
        trials.remember("wonhee-golden", key, value, ref, v.name)


def study(conn, settings, targets: list[str], out: str | None = None, context: str = "", fps: float = 10.0,
          model: str | None = None, max_usd: float | None = None, confirm_over_5: bool = False,
          watch: bool = True, sheets: bool = True) -> tuple[bool, str]:
    """The standard two-pass reel study (wonhee/analyze/study.py): pass 1 a Gemini video model watches each reel with
    its sound through a frame strip at `fps` (10 by default; never the ~1 fps default sampling), pass 2 measures
    every frame (cuts, jump cuts, dips, overlays, reuse, cadence), then the two are reconciled with a close-look sheet
    per event. `targets` are reel URLs (downloaded with yt-dlp) or video files. Each study is capped at `max_usd`
    (default the cost cap, US$1); over US$5 needs `confirm_over_5`. Every model call is logged with its cost."""
    from pathlib import Path

    from wonhee.analyze import study as st
    from wonhee.analyze import watch as wt
    root = Path(out).expanduser() if out else Path(settings.home) / "studies"
    cap = settings.cost_cap_usd if max_usd is None else max_usd
    lines, ok, total = [], True, 0.0
    for t in targets:
        try:
            rec = st.run(t, root, context=context, target_fps=fps, model=model or wt.DEFAULT_MODEL, max_usd=cap,
                         confirm_over_5=confirm_over_5, watch_pass=watch, sheets=sheets,
                         log=Path(settings.home) / "logs" / "study.jsonl")
        except (st.StudyError, wt.WatchError) as e:
            ok = False
            spent = getattr(e, "usage", None)
            if spent:
                total += float(spent.get("usd") or 0.0)
                if conn is not None:
                    intent_id = repo.create_intent(conn, f"study {t}", "study", 1, {"target": t, "failed": str(e)[:200]})
                    repo.record_llm_call(conn, intent_id=intent_id, model=str(spent.get("model")),
                                         schema_name="study_watch", tokens_in=int(spent.get("tokens_in") or 0),
                                         tokens_out=int(spent.get("tokens_out") or 0),
                                         cost_usd=float(spent.get("usd") or 0.0), valid=False)
            lines.append(f"FAIL {t}: {e}" + (f" (spent US${round(float(spent.get('usd') or 0), 4)})" if spent else ""))
            continue
        u = rec["usage"]
        if conn is not None and not u.get("skipped"):
            intent_id = repo.create_intent(conn, f"study {t}", "study", 1, {"target": t, "root": rec["root"]})
            repo.record_llm_call(conn, intent_id=intent_id, model=str(u.get("model")), schema_name="study_watch",
                                 tokens_in=int(u.get("tokens_in") or 0), tokens_out=int(u.get("tokens_out") or 0),
                                 cost_usd=float(u.get("usd") or 0.0), valid=True)
        total += rec["cost_usd"]
        lg = rec["ledger"]
        both = sum(r["source"] == "both" for r in rec["events"])
        lines.append(f"{t}: {lg['frames']} frames at {lg['fps']} fps, {lg['shots']} shots, {lg['transitions']} dips, "
                     f"{lg['reuse']} reuse runs; {len(rec['events'])} events ({both} seen by both passes); "
                     f"US${rec['cost_usd']} in {rec['seconds']} s -> {rec['root']}/STUDY.md")
    lines.append(f"total US${round(total, 4)}")
    return ok, "\n".join(lines)


WORKSIM_TYPING = "data/posts/2026-11-26-er-diagram/tools/typing_raw.wav"   # Muk's real typing (lastday take)


def demo(action: str, target: str, out: str | None = None, camera: str | None = None, audio: bool = True) -> str:
    """Record a real local site as a polished demo (wonhee/demo/). action `record`: target = a demo script
    (YAML/JSON: url + steps), out = the .mp4; raw frames and take.json stay in <out>.take/ so the camera can be
    re-cut without driving the site again. `compose`: target = a .take folder, out = the .mp4, camera = JSON of
    camera options (max_zoom, margin, lead, max_pan_speed, ...). `check`: target = an .mp4; full-frame stutter
    check (freezes, jumps, camera jerk)."""
    import json as _json
    import pathlib as _pl

    from wonhee.demo import check as _check
    from wonhee.demo import compose as _compose
    from wonhee.demo import record as _record
    if action == "check":
        return _json.dumps(_check.check(target))
    if not out:
        raise ValueError("out is required for record and compose")
    cam = _json.loads(camera) if camera else None
    if action == "record":
        script = _record.load_script(target)
        take_dir = _pl.Path(out).with_suffix(".take")
        take = _record.record(script, take_dir)
        cam = {**(script.get("camera") or {}), **(cam or {})}
        _compose.compose(take_dir, out, out_size=tuple(script.get("out_size", (1920, 1080))), camera=cam, audio=audio,
                         frame=script.get("frame"))
        (take_dir / "script.json").write_text(_json.dumps(script))
        res = _check.check(out)
        hidden = sum(w for _f, w in take.stalls)
        return (f"{out}: {take.n_frames} frames ({take.n_frames / take.fps:.1f} s at {take.fps} fps), recorded in "
                f"{take.render_s:.0f} s; {len(take.stalls)} page waits hidden ({hidden:.1f} s real time); "
                f"motion check {res['verdict']} (freezes {len(res['freezes'])}, jumps {len(res['jumps'])}); "
                f"take kept in {take_dir}")
    if action == "compose":
        sp = _pl.Path(target) / "script.json"
        script = _json.loads(sp.read_text()) if sp.exists() else {}
        cam = {**(script.get("camera") or {}), **(cam or {})}
        _compose.compose(target, out, out_size=tuple(script.get("out_size", (1920, 1080))), camera=cam, audio=audio,
                         frame=script.get("frame"))
        res = _check.check(out)
        return f"{out}: motion check {res['verdict']} (freezes {len(res['freezes'])}, jumps {len(res['jumps'])})"
    raise ValueError(f"unknown demo action {action!r} (record, compose, check)")


def worksim(action: str, spec: str, out: str, seconds: float = 14.0, start: float = 0.0, tail: float = 2.2,
            at: float = 0.6, keys_out: str | None = None, rec: str | None = WORKSIM_TYPING,
            caption: str | None = None) -> str:
    """codesweatulation renders. The spec's "scene" picks the tool shown (drawio, agents, ...). action `render`:
    the top video, plus keystroke audio locked to it when keys_out is given; `still`: one frame at fraction `at`
    (a cheap check before a render); `reel`: top + keys, stacked like GOLDEN G1 (band, sped-up face, typing bed)
    into `out` (a folder) as blank.mp4 and preview.mp4 (caption burned in); `layout`: place every box of a drawio
    spec without overlaps and with fewer lines through boxes, write the placed spec to `out` (a JSON file) and
    return the old-vs-new table. Playbook: docs/playbooks/codesweat.md."""
    import json
    from pathlib import Path

    from wonhee.config import REPO_ROOT
    from wonhee.edit.worksim import keys, scene, topfx
    sp = json.loads(Path(spec).expanduser().read_text())
    drawio = scene(sp)   # the spec's scene module (drawio, agents, ...)
    if action == "still":
        total = drawio.still(sp, at, out)
        warn = "".join(f"\nWARN {w}" for w in drawio.lint(sp)) if hasattr(drawio, "lint") else ""
        return f"sim {total:.0f}s; frame at {at:.2f} -> {out}{warn}"
    if action == "reel":
        from wonhee.edit.worksim.stack import stack
        d = Path(out).expanduser(); d.mkdir(parents=True, exist_ok=True)
        top, wav = str(d / "top.mp4"), str(d / "keys.wav")
        msg = drawio.render(sp, top, seconds, start, tail)
        fx = sp.get("fx")
        target = (fx or {}).get("target", "top")
        if fx and target not in topfx.TARGETS:
            raise ValueError(f"fx.target {target!r}: use one of {topfx.TARGETS}")
        if fx and target in ("top", "both"):   # an art effect over the top from fx.start (AUT-155)
            clean = str(d / "top_clean.mp4"); Path(top).replace(clean)
            msg += "\n" + topfx.apply(clean, top, fx)
        r = rec and (Path(rec) if Path(rec).is_absolute() else REPO_ROOT / rec)
        msg += "\n" + keys.render_keys(sp, wav, seconds, start, tail, str(r) if r and r.exists() else None)
        face = str(REPO_ROOT / "data/plane/lastday/WIN_20261107_23_35_47_Pro.mp4")
        bed = REPO_ROOT / "data/lastday-project/out/lastday_v3_typing.wav"
        kw = dict(keys=wav, secs=seconds, face=face, bed=str(bed) if bed.exists() else None,
                  face_flip=bool(sp.get("face_flip", True)))
        if sp.get("face_crop"):   # override stack.FACE_CROP (x, y, w, h); default is the IG-safe mirrored framing
            kw["face_crop"] = tuple(sp["face_crop"])
        if fx and target in ("face", "both"):   # AUT-173: same effect on the face strip, its own seed, same spike times
            from wonhee.edit.worksim.stack import face_strip
            fkw = {k: kw[k] for k in ("face", "face_flip", "face_crop") if k in kw}
            raw, fxd = str(d / "face_raw.mp4"), str(d / "face_fx.mp4")
            face_strip(raw, seconds, **fkw)
            fx_face = {**fx, "seed": fx.get("seed", topfx.DEFAULTS["seed"]) + 1, "rect_seed": 1}
            msg += "\n" + topfx.apply(raw, fxd, fx_face)
            kw.update(face=fxd, face_in=0.0, face_speed=1.0, face_crop=(0, 0, 1080, 744), face_flip=False)
        msg += "\n" + stack(top, str(d / "blank.mp4"), **kw)
        if caption:   # a shell can't easily pass a newline: accept a literal backslash-n as the line break
            msg += "\n" + stack(top, str(d / "preview.mp4"), caption=caption.replace("\\n", "\n"), **kw)
        return msg
    if action == "layout":   # place every box of a drawio spec without overlaps; table of old vs new
        old = drawio.measure(sp) if all("x" in e for e in sp["entities"]) else None
        new_sp = drawio.place(sp)
        again = drawio.place(sp)
        Path(out).expanduser().write_text(json.dumps(new_sp, indent=1))
        rep = drawio.layout_report(old, drawio.measure(new_sp))
        same = [e["x"] for e in again["entities"]] == [e["x"] for e in new_sp["entities"]] and \
            [e["y"] for e in again["entities"]] == [e["y"] for e in new_sp["entities"]]
        return f"{rep}\nsame seed, same layout: {'yes' if same else 'NO'}\nwrote {out}"
    if action != "render":
        raise ValueError(f"unknown worksim action {action!r} (render, still, reel, layout)")
    msg = drawio.render(sp, out, seconds, start, tail)
    if keys_out:
        r = rec and (Path(rec) if Path(rec).is_absolute() else REPO_ROOT / rec)
        msg += "\n" + keys.render_keys(sp, keys_out, seconds, start, tail, str(r) if r and r.exists() else None)
    return msg


def cut(action: str, target: str, footage: str | None = None, work: str | None = None, out: str | None = None,
        only: list[int] | None = None, fit: bool = False, slack: float = 0.7, keep: list[int] | None = None,
        target_luma: float = 105.0, src: str | None = None, dst: str | None = None, clicks_db: float = -3.0,
        tz: str = "America/Toronto", search: bool = False, strength: float = 0.85, stack: str | None = None,
        at: float = 0.0, dur: float | None = None, ref: str | None = None, ref_in: float = 0.0,
        no_pin: str | None = None, over_cap: str | None = None) -> tuple[bool, str]:
    """The footage-reel toolkit (engine wonhee/edit/cut.py; docs/production/footage.md). Actions:
    - scan TARGET=footage dir: measured table of every clip in the tree, nested folders included, outputs/ skipped;
      cached in `out` (default <dir>/footage.json) so a rescan reads only new clips.
    - pace TARGET=edit.json: the read-time gate per card; with fit, tighten cards to read time + slack by speeding
      the whole shot up (writes the edit back).
    - match TARGET=edit.json: measure each shot's luma and set its gamma toward target_luma (writes the edit back).
    - screens TARGET=edit.json: pre-cut the edit's private screens into <work>/pre/.
    - render TARGET=edit.json: render the cards (`only` = card numbers to redo), join, preview, contact sheet.
    - audio TARGET=edit.json: key clicks under each type-on, src -> dst (video copied).
    - steady TARGET=clip: damp phone auto-exposure swings (fast ones; slow light changes stay), src -> dst
      (default <clip>_steady.mp4); strength 1 removes a swing fully, 0.85 leaves a trace.
    - looks TARGET=clip: measure the clip and render one labelled side-by-side of the original and up to four effect
      stacks that fit it (dst, default <clip>_looks.mp4), from `at` for `dur` (default 3) seconds. `stack` = comma-
      separated preset names forces the choice. For Muk to pick from; nothing is applied.
    - fx TARGET=clip: run a vfx stack over the clip from `at` for `dur` seconds into dst (default <clip>_fx.mp4).
      `stack` = a preset name or a JSON list of steps (wonhee/edit/vfx.py). In an edit, put the stack on a shot as
      "vfx" instead; render applies it.
    - stack TARGET=spec.json: the animated photo stack (wonhee/edit/photostack.py): framed prints land one by one on a
      blurred backdrop, earlier prints piling under. Cards name a clip + `t` (seconds, null for an image, or "sharp" for
      the crispest frame), frame (polaroid / thin / bleed), entrance, width, angle, spot. Writes `dst` (default
      <spec dir>/outputs/stack.mp4); clip paths are relative to `footage` (default the spec's folder).
    - count TARGET=spec.json: a number that counts from `from` to `to`, eases out and holds (wonhee/edit/countup.py):
      prefix, suffix, decimals, thousands, optional second row (before / after) and bar, start at a time, a word
      or a beat. Writes `dst` (default <spec dir>/outputs/count.mp4) and a per-frame log, then checks the final
      value, hold, range, no-backwards, centre drift, UI zones, contrast and OCR of the last frame.
    - sharpest TARGET=clip: its `dur` (default 3) crispest frames at least 0.8 s apart, with times and scores.
    - beats TARGET=spec.json: a trend / beat-cut reel on one continuous music bed (wonhee/edit/beats.py): preview,
      blank, events.jpg (frames around every cut and dip) and plan.json into `out` (default <spec dir>/outputs/<version>).
    - grid TARGET=a song or reel: its beat grid measured from `at` for `dur` s (BPM by a least-squares line through
      the attacks, 0.5x/2x checked, kick/snare/hat hits, energy sections, the few kicks that may carry a full-frame
      impact) into `out` (default <target>.beatgrid.json). With `src` = a rendered reel whose bed starts at `at`:
      every cut against the grid, in frames (off the beat past 3).
    - legible TARGET=a captioned video, `ref` = the same render without captions: WCAG contrast of every caption
      against what is really behind it, 4 samples a second (wonhee/analyze/legible.py); fails under 3:1, warns under
      4.5:1, and names the fix (stroke or backing colour). `beats` runs it on every render and puts it in plan.json.
    - listen TARGET=a reel: is its bed one take of `ref` (from `ref_in` s)? Fails on a splice or a loop; lists speech.
    - needs TARGET=edit.json: the edit's `needs` (components a beat wants) against the footage (search=True runs the
      SigLIP shot search: hold the GPU lock), and the rest as shot requests for Muk and questions for the Muse.
    Paths default to the project layout: footage = <project>/broll, work = the edit's folder, out =
    <project>/outputs/<version>, where <project> is the folder above work/."""
    import json
    from pathlib import Path

    from wonhee.edit import cut as engine

    t = Path(target).expanduser()
    if action == "scan":
        from wonhee.analyze import footage as fs
        if not t.is_dir():
            return False, f"not a folder: {t}"
        cache_p = Path(out).expanduser() if out else t / "footage.json"
        cache = json.loads(cache_p.read_text()) if cache_p.is_file() else None
        res = fs.scan(t, cache, tz=tz, progress=lambda m: None)
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(res, indent=1))
        return True, fs.table(res) + f"\n\nwritten: {cache_p}"
    if action == "steady":
        if not t.is_file():
            return False, f"no such clip: {t}"
        d = Path(dst).expanduser() if dst else t.with_name(t.stem + "_steady.mp4")
        try:
            r = engine.steady_exposure(t, d, strength=strength)
        except engine.CutError as e:
            return False, str(e)
        return True, (f"wrote {d}\nexposure swing (worst 1 s, log luma): {r['swing_before']} -> {r['swing_after']}; "
                      f"largest correction {r['max_gain']}; {r['frames']} frames at {r['fps']} fps\n"
                      "use it in an edit as a pre-cut (copy into <work>/pre/ and set \"src\": \"pre/<name>.mp4\")")
    if action in ("looks", "fx"):
        from wonhee.config import get_settings
        from wonhee.edit import vfx
        if not t.is_file():
            return False, f"no such clip: {t}"
        models = get_settings().home / "models"
        try:
            if action == "looks":
                d = Path(dst).expanduser() if dst else t.with_name(t.stem + "_looks.mp4")
                names = [n.strip() for n in stack.split(",") if n.strip()] if stack else None
                r = vfx.propose(t, d, at, dur or 3.0, models, names)
                m = r["measure"]
                body = [f"wrote {d} (original, then {', '.join(n for n, _ in r['looks'])})",
                        f"measured: luma {m['luma']}, hot lights {m['hot']}, chroma {m['chroma']}, warm {m['warm']}, "
                        f"faces {m['faces']}, object share {m['object']}"]
                body += [f"- {n}: {why}" for n, why in r["looks"]]
                body.append("to use one: put its stack on the shot as \"vfx\" (wonhee cut fx shows a single one)")
                return True, "\n".join(body)
            if not stack:
                return False, f"fx needs a stack: a preset ({', '.join(sorted(vfx.PRESETS))}) or a JSON list of steps"
            steps = vfx.PRESETS[stack] if stack in vfx.PRESETS else json.loads(stack)
            d = Path(dst).expanduser() if dst else t.with_name(t.stem + "_fx.mp4")
            r = vfx.apply_clip(t, d, steps, at, dur, models)
            return True, f"wrote {d}: {r['frames']} frames at {r['fps']} fps, {r['mask_keys']} mask keyframes"
        except (vfx.VfxError, json.JSONDecodeError) as e:
            return False, str(e)
    if action == "sharpest":
        from wonhee.edit import photostack
        if not t.is_file():
            return False, f"no such clip: {t}"
        picks = photostack.sharpest(t, n=int(dur or 3))
        return True, "\n".join(f"{p['t']:.2f}s (frame {p['frame']}, sharpness {p['sharp']})" for p in picks)
    if action == "stack":
        from wonhee.edit import photostack
        if not t.is_file():
            return False, f"no such spec: {t}"
        d = Path(dst).expanduser() if dst else t.parent / "outputs" / "stack.mp4"
        try:
            r = photostack.render(t, d, Path(footage).expanduser() if footage else None)
        except (ValueError, KeyError, RuntimeError) as e:
            return False, str(e)
        return True, f"wrote {r['out']}: {r['frames']} frames, {r['seconds']} s; card starts (frames) {r['starts']}"
    if action == "count":
        from wonhee.edit import countup
        if not t.is_file():
            return False, f"no such spec: {t}"
        d = Path(dst).expanduser() if dst else t.parent / "outputs" / "count.mp4"
        try:
            r = countup.render(t, d, Path(footage).expanduser() if footage else None)
            v = countup.verify(r["log"])
        except (countup.CountError, KeyError, RuntimeError) as e:
            return False, str(e)
        return v["ok"], f"wrote {r['out']}: {r['frames']} frames, {r['seconds']} s, log {r['log']}\n" + countup.table(v)
    if action == "beats":
        from wonhee.edit import beats, vfx
        if not t.is_file():
            return False, f"no such spec: {t}"
        from wonhee import trend
        # a project with reel.json: the trend pin gate and the 3-version cap (wonhee/trend.py)
        proj = trend.find_project(t)
        notes: list[str] = []
        if proj is not None:
            try:
                notes = trend.gate(proj, no_pin=no_pin, over_cap=over_cap)
            except trend.TrendError as e:
                return False, str(e)
        try:
            r = beats.render(t, Path(out).expanduser() if out else None)
        except (beats.BeatsError, vfx.VfxError, json.JSONDecodeError) as e:
            return False, str(e)
        if proj is not None:
            notes.append(trend.record(proj, spec=t, out=str(Path(r["preview"]).parent), no_pin=no_pin,
                                      over_cap=over_cap))
        msg = "".join(f"{n}\n" for n in notes) + (f"wrote {r['preview']}\n      {r['blank']}\nevents sheet {r['events']} "
               f"({len(r['shots']) - 1} boundaries)\n{r['seconds']} s, {r['frames']} frames at "
               f"{r['fps']} fps; plan.json beside them\n")
        if r.get("grid"):
            g, off = r["grid"], [c for c in r["on_beat"] if not c["on_beat"]]
            msg += (f"bed: {g['bpm']:.2f} BPM, beat {g['period']:.4f} s, first beat {g['first_beat']:.3f} s after "
                    f"audio.in, grid match {g['match']:.0%}\n")
            msg += "".join(f"WARN {w}\n" for w in g["warnings"])
            msg += (f"{len(off)} of {len(r['on_beat'])} boundaries off the beat (> 3 frames): "
                    + ", ".join(f"{c['cut']:.2f} s ({c['grid_err_frames']:+.1f} f)" for c in off) + "\n"
                    if off else f"all {len(r['on_beat'])} boundaries within 3 frames of a beat or half beat\n")
        if r.get("legible"):
            from wonhee.analyze import legible
            msg += ("FAIL " if r["legible"]["verdict"] == "fail" else "") + legible.summary(r["legible"]) + "\n"
        return True, msg + "next: wonhee cut listen <blank> --ref <the bed's source>"
    if action == "legible":
        from wonhee.analyze import legible
        if not t.is_file() or not ref or not Path(ref).expanduser().is_file():
            return False, "legible needs TARGET = the captioned video and --ref = the same render without captions"
        try:
            res = legible.check_video(t, Path(ref).expanduser())
        except ValueError as e:
            return False, str(e)
        if out:
            Path(out).expanduser().write_text(json.dumps(res, indent=1) + "\n")
        return res["verdict"] != "fail", legible.summary(res) + (f"\nwrote {out}" if out else "")
    if action == "grid":
        from wonhee.analyze import beatgrid
        if not t.is_file():
            return False, f"no such file: {t}"
        try:
            g = beatgrid.measure(t, at, dur)
        except ValueError as e:
            return False, str(e)
        data = g.to_dict()
        msg = beatgrid.summary(g)
        if src:
            from wonhee.analyze.breakdown import _cuts
            shots = _cuts(Path(src).expanduser())
            from wonhee.media import probe
            fps_ = probe(Path(src).expanduser()).fps or 30.0
            rows = beatgrid.cut_errors(g, [s for s, _ in shots[1:]], fps_)
            data["cuts"] = rows
            off = [r for r in rows if not r["on_beat"]]
            msg += (f"\n{src}: {len(rows)} cuts, {len(off)} off the beat (> 3 frames at {fps_:g} fps)"
                    + "".join(f"\n  {r['cut']:.2f} s: {r['grid_err_frames']:+.1f} f from beat {r['beat']:g}"
                              + (f", {r['hit_err_frames']:+.1f} f from a {r['hit_kind']}" if "hit_kind" in r else "")
                              for r in rows))
        dst_p = Path(out).expanduser() if out else t.with_suffix(t.suffix + ".beatgrid.json")
        dst_p.write_text(json.dumps(data, indent=1) + "\n")
        return True, msg + f"\nwrote {dst_p}"
    if action == "listen":
        from wonhee.analyze import listen as ear
        if not t.is_file():
            return False, f"no such file: {t}"
        return ear.listen(t, Path(ref).expanduser() if ref else None, ref_in)
    if not t.is_file():
        return False, f"no such edit: {t}"
    edit = json.loads(t.read_text())
    work_d = Path(work).expanduser() if work else t.parent
    project = work_d.parent if work_d.name == "work" else work_d.parent.parent if work_d.parent.name == "work" \
        else work_d.parent
    paths = engine.Paths(footage=Path(footage).expanduser() if footage else project / "broll", work=work_d,
                         out=Path(out).expanduser() if out else project / "outputs" / edit.get("version", "v1"),
                         models=__import__("wonhee.config", fromlist=["get_settings"]).get_settings().home / "models")
    try:
        if action == "pace":
            lines = engine.fit(edit, slack, tuple(keep or ())) if fit else []
            if fit:
                t.write_text(json.dumps(edit, indent=1))
            rows, total = engine.pace(edit)
            body = [f"{'ok ' if r['ok'] else 'BAD'} #{r['n']} {r['time']:>8} {r['words']:2d}w {r['shots']}sh "
                    f"have {r['have']:5.2f}s need {r['need']:5.2f}s  {r['caption'][:70]}" for r in rows]
            bad = sum(not r["ok"] for r in rows)
            return bad == 0, "\n".join(lines + body + [f"total {total:.1f}s, {bad} failing card(s)"])
        if action == "match":
            lines = engine.match_exposure(edit, paths, target_luma, keep=tuple(keep or ()))
            t.write_text(json.dumps(edit, indent=1))
            return True, "\n".join(lines + [f"written: {t}"])
        if action == "screens":
            outs = engine.prep_screens(edit, paths, progress=lambda m: None)
            return True, "\n".join(str(o) for o in outs) or "no `pre` entries in the edit"
        if action == "render":
            f = engine.render(edit, paths, only, progress=lambda m: None)
            rows, total = engine.pace(edit)
            bad = [r["n"] for r in rows if not r["ok"]]
            return True, (f"rendered {f} ({total:.1f}s, {len(rows)} cards)\npreview and contact sheet beside it"
                          + (f"\nWARNING: cards {bad} fail the read-time gate (wonhee cut pace)" if bad else ""))
        if action == "needs":
            return True, engine.needs_report(edit, _shot_searcher() if search else None)
        if action == "audio":
            if not src or not dst:
                return False, "audio needs src (the rendered cut) and dst"
            o = engine.add_clicks(edit, Path(src).expanduser(), Path(dst).expanduser(), clicks_db)
            return True, f"wrote {o}"
    except engine.CutError as e:
        return False, str(e)
    return False, (f"unknown action {action!r} (scan, pace, match, screens, render, audio, needs, steady, looks, fx, "
                   "beats, listen)")


def _shot_searcher():
    """search(query, k) -> [(score, label)] over every indexed shot (SigLIP2), or None when nothing is indexed.
    The label is the source's sha prefix, the shot's span and its keyframe (as `wonhee shots search` prints it)."""
    import numpy as np

    from wonhee.analyze import embed
    from wonhee.config import get_settings
    from wonhee.db.connect import open_db
    from wonhee.media import path_for

    settings = get_settings()
    conn = open_db(settings)
    rows = conn.execute("SELECT media_sha256, start_ms, end_ms, keyframe_sha256, vec FROM shot_embedding WHERE model=?",
                        (embed.MODEL_ID,)).fetchall()
    conn.close()
    if not rows:
        return None
    mat = np.stack([np.frombuffer(r["vec"], "<f2") for r in rows]).astype(np.float32)

    def search(query, k):
        sc = mat @ embed.text_vecs([query])[0].astype(np.float32)
        return [(float(sc[i]), f"{rows[i]['media_sha256'][:12]} {rows[i]['start_ms'] / 1000:.1f}-"
                 f"{rows[i]['end_ms'] / 1000:.1f}s {path_for(settings.media_dir, rows[i]['keyframe_sha256'])}")
                for i in np.argsort(-sc)[:k]]
    return search


SERIES_ACTIONS = ("review", "pack")


def series(settings, action: str, cut: str, ep: int | None = None, target: str = "", no_llm: bool = False,
           keyword: str = "", progress=lambda m: None) -> tuple[bool, str]:
    """A Day N series cut (engine wonhee/edit/series_review.py; docs/production/dayx.md § Series review).
    review: six checks into <cut>.review.md (+ .json) beside the cut; receipts and leak are strict (ok=False on a
    strict failure), hook by 1.5 s, length, safe-area captions and banner/chip are fixes. pack: for a cut whose
    newest review passed the strict checks, a ready-to-post folder (cut, caption with hook + keyword, hashtags,
    receipts-checked hook options, review) under series.json's ready_root, or beside the cut."""
    from pathlib import Path

    from wonhee.edit import series_review as sr

    if action not in SERIES_ACTIONS:
        return False, f"unknown action {action!r} ({', '.join(SERIES_ACTIONS)})"
    c = Path(cut).expanduser()
    try:
        if action == "review":
            tgt = None
            if target:
                lo, hi = (float(x) for x in target.split("-"))
                tgt = (lo, hi)
            r = sr.review(c, ep=ep, target=tgt, notes_fn=None if no_llm else sr.model_notes, progress=progress)
            md, _ = sr.write_review(r)
            lines = [f"{r['verdict']}: {md}"] + [f"  {'ok  ' if x['ok'] else 'FAIL'} {x['name']:<12} {x['detail']}"
                                                for x in r["checks"]]
            return not r["strict_fail"], "\n".join(lines)
        reviews = sorted(c.parent.glob(f"{c.stem}.review*.json"), key=lambda p: p.stat().st_mtime)
        if not reviews:
            return False, f"no review beside {c.name}: run `wonhee series review {c}` first"
        cfg, _ = sr.find_config(c.parent)
        root = Path(cfg["ready_root"]).expanduser() if cfg.get("ready_root") else c.parent / "ready-to-post"
        tx = ""
        tp = c.parent / "dayx_transcript.json"
        if tp.is_file():
            import json
            tx = " ".join(w.get("text", "") for w in json.loads(tp.read_text()).get("segments", []))
        brief = ""
        if cfg.get("briefs") and reviews:
            import json
            ep_n = json.loads(reviews[-1].read_text())["ep"]
            bp = Path(cfg["briefs"]).expanduser() / f"ep-{ep_n:02d}" / "brief.md"
            brief = bp.read_text() if bp.is_file() else ""
        out = sr.pack(reviews[-1], root, transcript=tx, brief=brief, hook_fn=None if no_llm else sr.draft_hooks,
                      keyword=keyword)
        return True, f"pack: {out}\n" + (out / "caption.txt").read_text()
    except (sr.ReviewError, ValueError, OSError) as e:
        return False, str(e)


DAYX_ACTIONS = ("pull", "ingest", "sync", "transcribe", "cut", "angle", "source", "retakes", "render", "run",
                "deliver", "rig")


def _dayx_folder(settings, target: str) -> tuple[Path, str | None]:
    """A local day folder, or a Drive path (making-<y>/day-<NN>, relative to Muk's content folder) that is
    mirrored to <home>/projects/<same path>."""
    from pathlib import Path

    p = Path(target).expanduser()
    if p.is_dir():
        return p.resolve(), None
    if p.is_absolute():
        raise ValueError(f"no such folder: {p}")
    return Path(settings.home) / "projects" / target.strip("/"), target.strip("/")


def dayx(conn, settings, action: str, target: str, force: bool = False, no_llm: bool = False, fresh: bool = False,
         search: bool = False, max_usd: float | None = None, seconds: str = "30-60",
         progress=lambda m: None, hook: str = "") -> tuple[bool, str]:
    """The "day X of making Y" pipeline (engine wonhee/edit/dayx.py; docs/production/dayx.md). TARGET is the day
    folder (local) or its Drive path making-<y>/day-<NN> (pulled to <home>/projects/<path>). Steps, each reading
    and writing dayx_* files in the folder: ingest (which file is which device and take), sync (clap + GCC-PHAT
    offsets, drift, confidence, dayx_sync_take<N>.mp4 check mosaic), transcribe (Whisper on the voice track),
    cut (the editorial plan: LLM within max_usd, default the cost cap; no_llm = keep every clean line; fresh =
    re-plan instead of keeping dayx_plan.json and slotting recorded retakes in), angle (layout per beat), source
    (dayx_broll.md; search = Muk's indexed footage, hold the GPU lock), retakes (dayx_retakes.md), render
    (dayx_day<NN>_v1.mp4 + _preview + _contact). run = all of them in order. pull = copy the Drive folder down;
    deliver = push the outputs back into the Drive day folder under new versioned names. rig = a studio-rig session
    folder (term*.cast, telemetry.jsonl, board.mp4, redaction.json): leak gate, session-clock lanes, a plan on the
    SERIES.md beats and a rough 9:16 preview (dayx_rig_plan_vN.json, dayx_rig_preview_vN.mp4); hook = beat-1 caption."""
    import json
    import shutil
    import subprocess
    import sys
    import tempfile
    from pathlib import Path

    from wonhee.edit import dayx as dx

    if action not in DAYX_ACTIONS:
        return False, f"unknown action {action!r} ({', '.join(DAYX_ACTIONS)})"
    try:
        folder, drive_path = _dayx_folder(settings, target)
    except ValueError as e:
        return False, str(e)
    script = Path(__file__).resolve().parents[1] / "scripts" / "drive_safe.py"
    out: list[str] = []
    if action == "pull" or (drive_path and not folder.is_dir()):
        if not drive_path:
            return False, "pull needs a Drive path (making-<y>/day-<NN>)"
        r = subprocess.run([sys.executable, str(script), "pull", drive_path, str(folder)], capture_output=True,
                           text=True)
        if r.returncode:
            return False, r.stderr.strip() or r.stdout
        out.append(r.stdout.strip())
        if action == "pull":
            return True, "\n".join(out)
    if not folder.is_dir():
        return False, f"no such folder: {folder}"
    if action == "rig":  # a studio-rig session folder (casts + telemetry + board), engine wonhee/edit/rig.py
        from wonhee.edit import rig
        try:
            return rig.run(folder, hook=hook, progress=progress)
        except rig.RigError as e:
            return False, str(e)
    models = Path(settings.home) / "models"
    steps = (["ingest", "sync", "transcribe", "cut", "angle", "retakes", "source", "render"] if action == "run"
             else [action])
    try:
        s = dx.read_json(folder, dx.SESSION)
        if s is None and action not in ("ingest", "run", "deliver"):
            return False, "run ingest first (no dayx_session.json in the folder)"
        plan = dx.read_json(folder, dx.PLAN)
        for step in steps:
            out.append(f"== {step}")
            if step == "ingest":
                s, text = dx.ingest(folder, models, progress)
                out.append(text)
            elif step == "sync":
                out.append(dx.sync(folder, s, force, progress))
                for key in dx.sess.takes(s):
                    try:
                        out.append(f"check mosaic: {dx.mosaic(folder, s, key)}")
                    except dx.DayxError as e:
                        out.append(f"(no mosaic for take {key}: {str(e)[:200]})")
            elif step == "transcribe":
                from wonhee.analyze.speech import WhisperTranscriber
                tr = WhisperTranscriber(settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)
                token = _gpu_lock("wonhee: dayx transcribe") if settings.whisper_device == "cuda" else None
                try:
                    _, text = dx.transcribe(folder, s, tr, progress)
                finally:
                    _gpu_release(token)
                out.append(text)
            elif step == "cut":
                tj = dx.read_json(folder, dx.TRANSCRIPT)
                if tj is None:
                    return False, "\n".join(out + ["run transcribe first"])
                lines = dx.lines_of(tj)
                if plan is None or fresh:
                    lo, hi = (int(x) for x in seconds.split("-"))
                    if no_llm:
                        raw = dx.heuristic_plan(lines, s)
                        cost = 0.0
                    else:
                        from wonhee import llm
                        system, prompt = dx.plan_prompt(lines, s, (lo, hi))
                        cap = settings.cost_cap_usd if max_usd is None else max_usd
                        intent_id = repo.create_intent(conn, f"dayx cut {folder}", "dayx_plan", 1,
                                                       {"folder": str(folder), "seconds": seconds})
                        try:
                            res = llm.call_json(conn, settings, dx.DayxPlan, schema_name="dayx_plan", system=system,
                                                prompt=prompt, intent_id=intent_id, max_tokens=4000)
                        except llm.LLMError as e:
                            return False, "\n".join(out + [f"the editor model failed: {e}",
                                                             "retry, or use --no-llm for a plain cut"])
                        raw, cost = res.value.model_dump(), res.cost_usd
                        if cost > cap:
                            out.append(f"WARNING: the plan cost US${cost:.3f}, over the cap US${cap:.2f}")
                    plan = dx.build_plan(raw, lines, s)
                    plan["cost_usd"] = round(cost, 4)
                    out.append(f"plan ({plan['source']}, US${cost:.3f}): {len(plan['beats'])} beats, "
                               f"{plan['seconds']:.1f} s of speech from {sum(ln.t1 - ln.t0 for ln in lines):.1f} s")
                out += dx.apply_retakes(plan, lines)
                out += [f"#{b['n']:>2} {b['beat']:<8} {b['seconds']:5.1f}s  [{b['caption']}]  {b['text'][:80]}"
                        for b in plan["beats"]]
                out += plan.get("notes", [])
                dx.write_json(folder, dx.PLAN, plan)
            elif step in ("angle", "source", "retakes", "render"):
                if plan is None:
                    return False, "\n".join(out + ["run cut first (no dayx_plan.json)"])
                if step == "angle":
                    out += dx.angle(folder, s, plan)
                elif step == "source":
                    md = dx.source(plan, _shot_searcher() if search else None)
                    (folder / dx.BROLL).write_text(md)
                    out.append(f"b-roll list -> {folder / dx.BROLL}")
                elif step == "retakes":
                    out.append(dx.retakes(folder, s, plan))
                else:
                    if any("layout" not in b for b in plan["beats"]):
                        out += dx.angle(folder, s, plan)
                    f = dx.render(folder, s, plan, progress)
                    out.append(f"rendered {f}\npreview {f.with_name(f.stem + '_preview.mp4')}")
                dx.write_json(folder, dx.PLAN, plan)
            elif step == "deliver":
                if not drive_path:
                    m = folder.parent.name, folder.name
                    drive_path = f"{m[0]}/{m[1]}"
                files = sorted(p for p in folder.iterdir() if p.is_file() and p.name.startswith("dayx_")
                               and not p.name.startswith(("dayx_session", "dayx_transcript", "dayx_edit")))
                if not files:
                    return False, "nothing to deliver (no dayx_* outputs)"
                ls = subprocess.run([sys.executable, str(script), "ls", drive_path], capture_output=True, text=True)
                have = set(ls.stdout.split())
                v = 1
                while any(n.startswith(f"dayx_v{v}_") for n in have):
                    v += 1
                with tempfile.TemporaryDirectory() as td:
                    for p in files:
                        shutil.copy2(p, Path(td) / f"dayx_v{v}_{p.name[len('dayx_'):]}")
                    r = subprocess.run([sys.executable, str(script), "push", "--day", td, drive_path],
                                       capture_output=True, text=True)
                if r.returncode:
                    return False, "\n".join(out + [r.stderr.strip() or r.stdout])
                out.append(r.stdout.strip() + f" (as dayx_v{v}_*)")
    except (dx.DayxError, RuntimeError, json.JSONDecodeError, KeyError) as e:
        return False, "\n".join(out + [f"{type(e).__name__}: {e}"])
    return True, "\n".join(out)


def _gpu_lock(what: str) -> str | None:
    """Take the shared GPU lock when this box has one (AGENTS.md); None when there is no lock tool."""
    import os
    import re
    import subprocess
    from pathlib import Path

    tool = Path(os.environ.get("WONHEE_GPU_LOCK", "~/projects/gpu-lock")).expanduser()
    if not tool.is_file():
        return None
    r = subprocess.run([str(tool), "acquire", what, "--wait", "--ttl", "1800"], capture_output=True, text=True)
    m = re.search(r'"token":\s*"([^"]+)"', r.stdout)
    return m.group(1) if m else None


def _gpu_release(token: str | None) -> None:
    import os
    import subprocess
    from pathlib import Path
    if token:
        subprocess.run([str(Path(os.environ.get("WONHEE_GPU_LOCK", "~/projects/gpu-lock")).expanduser()), "release", f"--token={token}"], capture_output=True)


def sponge(settings, action: str, sources: list[str] | None = None, *, ids: list[str] | None = None,
           tag: str = "", deep: bool = False, note: str = "", max_usd: float = 1.0, engine: str = "auto",
           notes: list[str] | None = None, words: bool = True, limit: int | None = None, redo: bool = False,
           progress=None) -> tuple[bool, str]:
    """The sponge (wonhee/sponge.py): add inspo (files, folders, reel URLs), run (1 fps sheets + a cheap card per
    item: idea, aesthetic, edit, remake, audience, gaps), show (status table or one card), rollup (BACKLOG.md of
    capability gaps + data/brief/sponge.md for ideate). Deep items go through the standard `study` first."""
    from pathlib import Path

    from wonhee import sponge as sp

    home = Path(settings.home)
    if action == "add":
        if not sources:
            return False, "give files, folders or reel URLs"
        got = sp.add(home, sources, tag=tag, deep=deep, note=note)
        return True, f"{len(got)} item(s) in {sp.root(home) / 'items'}\n" + "\n".join(
            f"  {it['id']} {it['kind']} {it['status']}{' deep' if it.get('deep') else ''}" for it in got[:50])
    if action == "run":
        tr = None
        if words:
            from wonhee.analyze.speech import WhisperTranscriber
            w = WhisperTranscriber(settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)

            def tr(path):
                t = w.transcribe(path)
                return [{"s": x.start_ms, "e": x.end_ms, "w": x.text} for s in t.segments for x in (s.words or [])]
        rec = sp.run(home, ids=ids, max_usd=min(max_usd, 5.0), engine=engine, transcribe=tr, limit=limit,
                     redo=redo, notes_dirs=[Path(n) for n in (notes or [])], log=progress or (lambda s: None))
        roll = sp.rollup(home)
        return not rec["failed"], (f"carded {rec['carded']}, failed {len(rec['failed'])}, left {rec['left']}, "
                                   f"US${rec['usd']}\n" + "\n".join(rec["failed"][:20])
                                   + f"\nbacklog: {roll['backlog']}\nbrief: {roll['brief']}")
    if action == "rollup":
        r = sp.rollup(home, cluster=redo)
        return True, f"{r['cards']} cards, {r['gaps']} distinct gaps, US${r['usd']}\n{r['backlog']}\n{r['brief']}"
    if action == "show":
        if ids:
            out = []
            for i in ids:
                f = sp.root(home) / "items" / i / "CARD.md"
                out.append(f.read_text() if f.exists() else f"{i}: no card yet")
            return True, "\n\n".join(out)
        rows = sp.items(home)
        by = {}
        for it in rows:
            by[it["status"]] = by.get(it["status"], 0) + 1
        lines = [", ".join(f"{k} {v}" for k, v in by.items()) + f" ({len(rows)} items)"]
        for it in sorted(rows, key=lambda r: -(r.get("worth") or -1))[:60]:
            lines.append(f"  {it['id']:<40} {it['kind']:<6} {it['status']:<8} w{it.get('worth', '-')} "
                         f"{(it.get('title') or '')[:60]}")
        return True, "\n".join(lines)
    if action == "check":
        if not sources or len(sources) != 2:
            return False, "check needs two videos: SOURCE OURS"
        r = sp.transform_check(Path(sources[0]), Path(sources[1]))
        v = "PASS" if r["transformed"] else "FAIL: too close to the source (Instagram cuts reach for reposts)"
        return r["transformed"], f"{v}\nvisual reuse {r['visual_reuse']} (limit {r['limits']['visual']}), " \
                                 f"frames ours {r['our_frames']} / source {r['source_frames']}"
    return False, f"unknown action {action!r}: add, run, show, rollup, check"


def collect(settings, queries: list[str], *, out: str | None = None, n: int = 4, kind: str = "photo",
            shot: list[str] | None = None, rank: bool = True, dark: bool = False) -> tuple[bool, str]:
    """Collect pictures for an edit (wonhee/sources/collect.py): free image search (SearXNG) -> download -> drop
    small/broken/duplicates -> SigLIP rank, with provenance.json per query. `shot` takes web addresses and saves a
    screenshot of each page (the 'here is the actual site' insert)."""
    import re
    from pathlib import Path

    from wonhee.sources import collect as co

    dest = Path(out) if out else Path(settings.home) / "collect"
    lines, ok = [], True
    for q in queries:
        try:
            r = co.collect(q, dest, n=n, kind=kind, do_rank=rank)
            lines.append(f"{q}: {r['kept']}/{r['searched']} kept in {r['folder']} ({r['seconds']} s)")
            lines += [f"  {p['score']}  {p['path']}  ({p['engine']}, {p['width']}x{p['height']})"
                      for p in r["pictures"]]
            ok = ok and r["kept"] > 0
        except co.CollectError as e:
            ok = False
            lines.append(f"{q}: {e}")
    for u in shot or []:
        p = dest / "shots" / (re.sub(r"[^a-z0-9]+", "-", u.lower().split("//")[-1]).strip("-")[:60] + ".png")
        try:
            co.screenshot(u, p, dark=dark)
            lines.append(f"{u}: {p}")
        except Exception as e:  # noqa: BLE001
            ok = False
            lines.append(f"{u}: {type(e).__name__}: {str(e)[:200]}")
    return ok, "\n".join(lines)


def illustrate(settings, action: str, target: str, *, out: str | None = None, context: str = "", handle: str = "",
               preview: bool = False, music: str | None = None, look: str = "default",
               tiers: list[str] | None = None, cta: str = "", progress=None) -> tuple[bool, str]:
    """Illustrate a talking clip (wonhee/edit/illustrate.py, learned from the reel Muk picked on 2026-12-15): a
    picture for every named thing, one-word serif captions, card/stack/band/full/split/pip/credit layouts with a
    variety rule. action: draft (video -> words.json + plan.json; the free intern picks cues), fill (collect
    pictures for cues without one), render (plan.json -> mp4 + sheet + report), run (all three). look="explainer"
    (from a math explainer Muk sent): pictures float above the head, equations, yellow keyword titles, bold sans
    captions; tiers: row names for a tier board that fills in; cta: an end line like 'Comment "MATH"'."""
    import json
    from pathlib import Path

    from wonhee import illustrate_plan as ip
    from wonhee.edit import illustrate as il

    t = Path(target).expanduser().resolve()
    work = Path(out).resolve() if out else (t.parent / f"{t.stem}-illustrate" if t.suffix != ".json" else t.parent)
    work.mkdir(parents=True, exist_ok=True)
    plan_p = t if t.suffix == ".json" else work / "plan.json"
    lines: list[str] = []
    if action in ("draft", "run") and t.suffix != ".json":
        wp = work / "words.json"
        if not wp.exists():
            from wonhee.analyze.speech import WhisperTranscriber
            tr = WhisperTranscriber(settings.whisper_model, settings.whisper_device, settings.whisper_compute_type)
            tx = tr.transcribe(t.resolve())
            wp.write_text(json.dumps([{"s": x.start_ms, "e": x.end_ms, "w": x.text}
                                      for s in tx.segments for x in (s.words or [])]))
        words = json.loads(wp.read_text())
        plan = ip.draft(t.resolve(), words, context=context, handle=handle, look=look, tiers=tiers, cta=cta)
        plan.words = str(wp.resolve())
        if music:
            plan.music = str(Path(music).resolve())
        plan_p.write_text(plan.model_dump_json(indent=1, exclude_none=True))
        lines.append(f"plan: {plan_p} ({len(plan.cues)} cues: "
                     + ", ".join(f"{c.word}->{c.layout}" for c in plan.cues) + ")")
        if action == "draft":
            return True, "\n".join(lines)
    if not plan_p.exists():
        return False, f"no plan at {plan_p}: run draft first (on the video)"
    plan = il.Plan(**json.loads(plan_p.read_text())).resolve(plan_p.parent)
    if action in ("fill", "run"):
        notes = ip.fill(plan, plan_p.parent / "collect", progress=progress)
        plan_p.write_text(plan.model_dump_json(indent=1, exclude_none=True))
        lines += [f"filled: {sum(1 for c in plan.cues if c.image)}/{len(plan.cues)} cues have a picture"] + notes
        if action == "fill":
            return not notes, "\n".join(lines)
    if action in ("render", "run"):
        mp4 = plan_p.parent / ("illustrated-preview.mp4" if preview else "illustrated.mp4")
        rep = il.render(plan, mp4, preview=preview, progress=progress)
        sh = il.sheet(mp4, plan_p.parent / "sheet.jpg")
        (plan_p.parent / "report.json").write_text(json.dumps(rep, indent=1))
        lines += [f"video: {mp4}", f"sheet: {sh}", f"cues {rep['cues']}, layouts {rep['layouts']}, speaker hidden "
                  f"{rep['speaker_hidden_share']:.0%}, missing words {rep['missing']}, no picture {rep['no_image']}"]
        return not rep["missing"] and not rep["no_image"], "\n".join(lines)
    return False, f"unknown action {action!r}: draft, fill, render, run"


def corpus(settings, action: str, *, niche: str | None = None, fmt: str | None = None, force: bool = False,
           lane: str = "extract", forever: bool = False, limit: int | None = None, out: str | None = None,
           export: str | None = None, progress=None) -> tuple[bool, str]:
    """The niche corpus (wonhee/corpus): pull (Apify, on a timer), resnap (day 1/3/7 re-snapshots), work (prep = CPU lane, extract = intern lane),
    rank (format medians with n, promote new formats, priors.json, top-decile cards, the page), status (the
    counter), prior FORMAT (base rate + fresh_evidence for a content card), page (rebuild the scatter only)."""
    import json as _json
    from pathlib import Path

    from wonhee.corpus import page, pull, rank, store, worker

    home = Path(settings.home)
    log = progress or (lambda s: None)
    if action == "pull":
        return True, _json.dumps(pull.pull(home, niche, force=force, log=log), indent=1)
    if action == "resnap":
        return True, _json.dumps(pull.resnap(home, niche, log=log), indent=1)
    if action == "work":
        n = worker.run(home, lane, forever=forever, limit=limit, log=log)
        return True, f"{lane}: {n} item(s)"
    c = store.connect(home)
    if action == "rank":
        promoted = rank.promote(c)
        pri = rank.priors(home, c)
        cards = rank.cards(home, c, export=Path(export).expanduser() if export else None)
        pages = [page.build(home, n) for n in [None, *pri["niches"]]]
        lines = [f"promoted: {', '.join(promoted) or 'none'}; cards: {len(cards)}; pages: {pages[0]}"]
        for n, fm in pri["niches"].items():
            lines.append(f"\n{n}")
            for f in list(fm.values())[:15]:
                lines.append(f"  {f['format']:<22} n={f['n']:<4} median={f['median_plays']} "
                             f"x{f['median_outlier']} {f['status'] if f['ranked'] else 'not ranked'}")
        return True, "\n".join(lines)
    if action == "page":
        return True, str(page.build(home, niche, Path(out) if out else None))
    if action == "status":
        return True, _json.dumps(store.counter(c), indent=1)
    if action == "prior":
        if not fmt:
            return False, "give a format name"
        return True, _json.dumps(rank.prior_for(home, fmt, niche), indent=1)
    return False, f"unknown action {action}"


# ---------------------------------------------------------------------------------------------- fx: techniques, primitives, methods

def _effect_budget(spec: dict, base: Path):
    """The `effects` gate (review/fxbudget.py) on a timeline spec. Lives here, not in review/timeline.py, because
    that file is protected by .assure/policy.toml: a job must not edit its own checker."""
    import tempfile

    from wonhee.edit import edl
    from wonhee.review import fxbudget
    if not spec.get("effects") and not any(v.get("fx") for v in spec.get("video", [])):
        return None
    try:
        with tempfile.TemporaryDirectory() as tmp:
            res = edl.render(spec, Path(tmp) / "plan.mp4", plan=True, base=base)
    except (ValueError, KeyError, IndexError, OSError):
        res = None   # the resolve gate already failed; budget the raw times
    return fxbudget.check(spec, res)


def fx_map(purpose: str | None = None, status: str | None = None) -> str:
    """The technique catalog (wonhee/fx/catalog.toml): techniques by status and story purpose, and for each method
    upgrade (SAM 3.1, AllTracker, ...) how many techniques it would improve."""
    from wonhee.fx import catalog as cat
    return cat.map_text(cat.load(), purpose, status)


def fx_why(technique: str) -> str:
    """One technique's chain of primitives, the method that makes each, and the alternatives (with licences).
    Accepts what a person would call it ("text behind me", "app demo on phone")."""
    from wonhee.fx import catalog as cat
    return cat.why_text(cat.load(), technique)


def bundle(settings, src: Path, need: list[str], *, prompts: list[str] | None = None,
           methods: dict[str, str] | None = None, force: bool = False, progress=None) -> str:
    """Measure a clip's primitives once (matte per prompt, face, words, beats, depth), cached by content hash and
    method version under <home>/bundle. GPU methods take the shared GPU lock."""
    from wonhee.fx import bundle as bd
    src = Path(src).expanduser()
    chosen = {**bd.DEFAULT, **(methods or {})}
    gpu = any(bd.METHODS[n][chosen[n]].gpu for n in need if n in bd.METHODS and chosen.get(n) in bd.METHODS[n])
    token = _gpu_lock("wonhee: bundle " + ",".join(need)) if gpu else None
    try:
        b = bd.build(src, settings.home / "bundle", need, models_dir=settings.home / "models", prompts=prompts,
                     methods=methods, force=force, progress=progress)
    finally:
        _gpu_release(token)
    return bd.summary(b)


def fx_run(settings, technique: str, src: Path, out: Path, params: dict | None = None, *,
           matte: str | None = None, progress=None) -> str:
    """Run one hook/clarity technique (text_behind, freeze_cutout, spotlight, loupe, callout, punch_in,
    screen_insert, blur_follow) on a clip. The primitives it needs are bundled first (cached). Writes <out> and
    <out>.fx.json (the report with its checks). For text_behind pass text/preset/position/size_frac/at/colours in
    params; occluders=["hand"] holds a hand above the title. For blur_follow pass exactly one of
    box=[x,y,w,h]/faces="largest"|"all-but:largest"|"all"/prompt="laptop screen", plus style="blur"|"pixelate"|
    "solid"."""
    from wonhee.fx import run as fxrun
    rep = fxrun.run(technique, Path(src).expanduser(), Path(out).expanduser(), params, home=settings.home,
                    matte=matte, progress=progress, lock=(_gpu_lock, _gpu_release))
    return fxrun.summary(technique, Path(out), rep)


# ---------------------------------------------------------------------------------------------- morning reel cards

def cards_morning(settings, *, day: str | None = None, push: bool = True, engine: str = "flash",
                  scout_db: str | None = None, progress=None) -> tuple[bool, str]:
    """3 reel cards from the hot list (X velocity + scout) and the corpus top decile, written to
    data/reel-cards/<day>/ and pushed to Drive reel-cards/<day> (drive_safe --new-project). Nothing is posted.
    engine: intern (free, local; falls back to template if it fails) or template (no model)."""
    import json as _json
    import subprocess
    import sys
    import time
    from datetime import date, datetime
    from pathlib import Path

    from wonhee import hotlist, reel_cards as rc
    from wonhee.corpus import pull, store
    from wonhee.fsutil import write_atomic

    log = progress or (lambda s: None)
    home = Path(settings.home)
    day = day or date.today().isoformat()
    hot = hotlist.hot_list(Path(scout_db).expanduser() if scout_db else hotlist.SCOUT_DB)
    recent = rc.recent_urls(home, day)
    corpus = rc.corpus_top(home, limit=8 + len(recent))   # spares for the ones already carded
    srcs = rc.sources(hot, corpus, recent)
    c = store.connect(home)
    used, usage, err = "template", {"tokens_in": 0, "tokens_out": 0}, ""
    cards: list[dict] = []
    # flash first (gateway Flash tier, a cent or so), then the free intern, then the plain template
    order = {"flash": ["flash", "intern"], "intern": ["intern"]}.get(engine, [])
    errs: list[str] = []
    for eng in (order if srcs else []):
        est = rc.FLASH_MAX_USD if eng == "flash" else 0.0
        if not pull.cap_allows(c, est):
            errs.append(f"{eng}: monthly cap US${pull.MONTHLY_CAP_USD:g} reached")
            continue
        t0 = time.time()
        usage = {"tokens_in": 0, "tokens_out": 0, "usd": 0.0}
        fail = ""
        try:
            call = rc.call_flash if eng == "flash" else rc.call_intern
            out, usage = call(rc.SYSTEM, rc.prompt(srcs, rc.format_priors(home)))
            cards = [x for x in out.get("cards", []) if isinstance(x, dict)][:rc.N_CARDS]
            if not cards:
                fail = "no cards in reply"
        except Exception as e:  # noqa: BLE001 - fall through to the next engine
            fail = str(e)[:200]
        store.add_spend(c, f"llm:cards:{eng}", float(usage.get("usd") or 0.0),
                        usage["tokens_in"] + usage["tokens_out"],
                        f"{day} {usage['tokens_in']} in / {usage['tokens_out']} out, {time.time() - t0:.0f} s"
                        + (f", failed: {fail}" if fail else ""))
        if cards:
            used = eng
            break
        errs.append(f"{eng}: {fail}")
    err = "; ".join(errs)
    if not cards:
        cards = rc.template_cards(srcs)
        used = "template"
    cards = [rc.enforce(x, srcs) for x in cards]
    for i, x in enumerate(cards, 1):
        x["card_id"] = f"{day}-{i}"
    header = (f"{len(hot['x_hot'])} hot X posts (of {hot['x_all']} scored), {len(hot['scout'])} scout picks, "
              f"{sum(s['kind'] == 'corpus' for s in srcs)} corpus top-decile cards, {len(recent)} sources carded in the "
              f"last {rc.REPEAT_DAYS} days left out. Engine: {used}" + (f" ({err})" if err else "") + ".")
    out_dir = home / "reel-cards" / day
    out_dir.mkdir(parents=True, exist_ok=True)
    write_atomic(out_dir / "cards.md", rc.render_md(cards, day, header))
    write_atomic(out_dir / "cards.json", _json.dumps({"day": day, "engine": used, "cards": cards, "sources": srcs,
                                                       "hot_x": hot["x_hot"][:20], "scout": hot["scout"]},
                                                      ensure_ascii=False, indent=1))
    lines = [header] + [f"{x['card_id']}: {x.get('line1', '')}" for x in cards] + [f"local: {out_dir}"]
    if push and cards:
        drive = Path(__file__).resolve().parents[1] / "scripts" / "drive_safe.py"
        env = {**__import__("os").environ, "WONHEE_HOME": str(home)}
        dest = f"reel-cards/{day}"
        r = subprocess.run([sys.executable, str(drive), "push", "--new-project", str(out_dir), dest],
                           capture_output=True, text=True, timeout=600, env=env)
        if r.returncode != 0 and "already exists" in (r.stderr or r.stdout):
            # a re-run the same day: never overwrite the morning's cards, add them beside it (as `wonhee ready` does)
            dest = f"reel-cards/{day}/outputs/r-{datetime.now().strftime('%H%M')}"
            r = subprocess.run([sys.executable, str(drive), "push", str(out_dir), dest],
                               capture_output=True, text=True, timeout=600, env=env)
        lines.append(f"drive: {dest} " + ("pushed" if r.returncode == 0 else
                                          f"NOT pushed: {(r.stderr or r.stdout).strip()[-300:]}"))
    log("\n".join(lines))
    return bool(cards), "\n".join(lines)


def trend(action: str, project: str, refs: list[str] | None = None, clips: list[str] | None = None,
          bed: str | None = None, over_cap: str | None = None, progress=None) -> tuple[bool, str]:
    """Trend reels (wonhee/trend.py, docs/playbooks/trend.md). Actions:
    - pin PROJECT --ref ... --clip ...: measure once, before any cut: each ref's drop, beat, shot cuts and 5 fps
      sheet; every ref's audio aligned to the first (FFT xcorr); timing.md/json relative to the drop with the median
      consensus; a sheet and probe of every clip; taste_questions.md (all five at once); pin.json (status, hashes).
    - build (alias v1) PROJECT: a `cut beats` spec from the pin on the consensus timeline, the bed placed so the drop
      lands where the refs put it, rendered by `cut beats`; taste_questions.md next to the output. Refused without a
      pin and past the 3-version cap (reel.json) unless over_cap carries Muk's reason."""
    import json
    import shutil

    from wonhee import trend as tr
    proj = Path(project).expanduser().resolve()
    try:
        if action == "pin":
            p = tr.pin(proj, refs or [], clips or [], bed=bed, progress=progress)
            c = p["consensus"]
            lines = [f"pinned {proj / 'pin'}: {len(p['refs'])} refs, {len(p['clips'])} clips",
                     f"consensus drop at {c['drop_at']:.2f} s (spread {c['drop_spread']:.2f} s), beat {c['period']} s, "
                     f"length {c['length']:.2f} s, {sum(k['consensus'] for k in c['cuts'])} agreed cuts"]
            lines.append(f"anchor ref {c['anchor']} (best match to the others)"
                         + (f"; NOT the same recording of the sound: ref {', '.join(map(str, c['outliers']))} "
                            f"(left out of the consensus)" if c["outliers"] else ""))
            lines += [f"  ref {r['n']} {Path(r['file']).name}: drop {r['drop']} s; to ref 1 {r['offset_to_ref1']:+.3f} s "
                      f"(peak {r['xcorr_peak']}); to anchor {r['offset_to_anchor']:+.3f} s (peak {r['xcorr_peak_anchor']})"
                      for r in p["refs"]]
            lines += [f"  clip {x['n']} {Path(x['file']).name}: {x['duration']} s {x['size'][0]}x{x['size'][1]} "
                      f"{x['fps']} fps {'audio' if x['audio'] else 'NO AUDIO'}" for x in p["clips"]]
            lines.append(f"next: answer {proj / 'pin' / 'taste_questions.md'} with Muk, then wonhee trend v1 {proj}")
            return True, "\n".join(lines)
        if action in ("build", "v1"):
            notes = tr.gate(proj, over_cap=over_cap)
            n = len(tr.load_reel(proj)["versions"]) + 1
            spec, more = tr.build_spec(proj, n)
            ok, text = cut("beats", str(spec), out=str(proj / "outputs" / f"v{n}"), over_cap=over_cap)
            if ok:
                shutil.copy(proj / "pin" / "taste_questions.md", proj / "outputs" / f"v{n}" / "taste_questions.md")
                lands = json.loads(spec.read_text())["_trend"]
                more.append(f"bed in at {json.loads(spec.read_text())['audio']['in']:.3f} s: the drop lands at "
                            f"{lands['drop_lands_at']:.2f} s (refs: {lands['drop_at']:.2f} s)")
                more.append(f"taste questions: {proj / 'outputs' / f'v{n}' / 'taste_questions.md'}")
            return ok, "\n".join([*[x for x in notes if not x.startswith("OVER CAP")], f"spec {spec}", *more, text])
        return False, f"unknown trend action {action!r} (pin, build, v1)"
    except tr.TrendError as e:
        return False, str(e)


DARKROOM_ACTIONS = ("open", "edits", "new", "set", "preview", "check", "prime", "crop", "origin", "undo")


def darkroom(action: str, photo: str | None = None, *, name: str = "main", folder: str | None = None,
            changes: dict | None = None, force: bool = False, by: str = "agent", why: str = "",
            ratio: str | None = None, at: list[float] | None = None, zoom: float = 1.0, crop_name: str | None = None,
            long: int | None = None, out: str | None = None, path: str | None = None,
            to: int | None = None) -> tuple[bool, str]:
    """Raw photos into primes and crops, by hand or by agent: the same edit files the slider page (`darkroom serve`)
    reads and writes. Usage: docs/production/darkroom.md, the contract: docs/specs/2026-12-26-darkroom-design.md.

    `open` (photo): size, meta, current sliders, edit names, history, whether a Lightroom sidecar or sibling raw
      exists. `edits` (photo): every edit of this photo with its version and who touched it last.
    `new` (photo): another edit of `photo`, called `name` (default "main"); refuses to replace one that exists.
    `set` (photo): apply `changes` to the named edit's sliders and save a new version (made first if it does not
      exist). Keys: `exposure`, `mixer.orange.sat`, `grade.shadows.hue`, `curve` ("0,0;0.3,0.2;1,1"),
      `mask.sky.exposure`, `mono`, `filter`, `lens`. A value like "+=5" moves from where it is. Refused on a slider a
      person locked, unless `force`.
    `preview` (photo): render the current edit to `out` (a JPEG), at most `long` pixels on the long side.
    `check` (photo): damage against the unedited photo (`check.Finding` lines) and which sliders are further than
      Muk's own edits usually go.
    `prime` (photo): the full frame, full size, into `primes/`.
    `crop` (photo): a crop box (`ratio`, e.g. "4x5", placed at `at` 0..1 or centred, `zoom`>=1 to go in tighter),
      saved as `crop_name` (default the ratio) and exported into `crops/`.
    `origin` (path): where an exported prime or crop came from, read back out of the file itself.
    `undo` (photo): back to the version before (or `to`), as a new version.

    `folder` scopes which other edits of the same shoot a moved original can be found under; default is the
    photo's own shoot folder."""
    import json

    from wonhee.darkroom import book, export, server
    from wonhee.darkroom.recipe import Recipe

    if action not in DARKROOM_ACTIONS:
        return False, f"darkroom: action is one of {', '.join(DARKROOM_ACTIONS)}"
    if action == "origin":
        if not path:
            return False, "darkroom origin: give path (a prime or crop file)"
        o = book.origin(Path(path).expanduser())
        return (True, "\n".join(f"{k}: {v}" for k, v in o.items())) if o else (False, f"{path}: no origin recorded")
    if not photo:
        return False, f"darkroom {action}: give photo"
    p = Path(photo).expanduser().resolve()
    if not p.is_file():
        return False, f"{photo}: not a file"
    root = Path(folder).expanduser().resolve() if folder else book.shoot_of(p)
    try:
        desk = server.Desk(root)
    except NotADirectoryError as e:
        return False, str(e)
    q = {"photo": str(p.relative_to(desk.folder)) if p.is_relative_to(desk.folder) else str(p), "name": name}
    try:
        if action == "open":
            o = desk.open(q)
            e = o["edit"] or {}
            return True, json.dumps({"photo": photo, "name": name, "size": o["size"], "meta": o["meta"],
                                     "rev": e.get("rev", 0), "sliders": e.get("recipe", {}).get("sliders", {}),
                                     "crops": list(e.get("crops", {})), "names": o["names"], "stale": o["stale"],
                                     "has_raw": o["has_raw"], "lightroom": o["lightroom"],
                                     "history": o["history"]}, indent=1, default=str)
        if action == "edits":
            out_lines = []
            for f in book.edits(p, desk.folder):
                e = book.read(f)
                out_lines.append(f"{e.name}: rev {e.rev}, last touched by {e.by} at {e.at}" + (f" ({e.why})" if e.why else ""))
            return True, "\n".join(out_lines) if out_lines else f"{photo}: no edits yet"
        if action == "new":
            f = book.start(p, name, shoot=desk.folder, by=by, why=why)
            return True, f"made edit {name!r} of {photo}: {f}"
        if action == "set":
            from wonhee.darkroom.recipe import put
            f = book.path_of(p, name, desk.folder)
            e = book.read(f) if f.exists() else None
            base = e.recipe if e else Recipe()
            try:
                r = put(base, changes or {}, by=("person" if by == "person" else "agent"), force=force)
            except PermissionError as exc:
                return False, str(exc)
            if e is None:
                book.start(p, name, shoot=desk.folder, recipe=r, by=by, why=why)
                return True, f"{photo} [{name}]: rev 1, {len(r.sliders)} slider(s) set"
            e = book.save(f, e.model_copy(update={"recipe": r}), by, e.rev, why)
            return True, f"{photo} [{name}]: rev {e.rev}, {len(e.recipe.sliders)} slider(s) set"
        if action == "undo":
            f = book.path_of(p, name, desk.folder)
            if not f.exists():
                return False, f"{photo} [{name}]: no edit yet"
            e = book.undo(f, to, by)
            return True, f"{photo} [{name}]: back to rev {e.rev}"
        if action == "preview":
            if not out:
                return False, "darkroom preview: give out (a .jpg path)"
            data = desk.render(q | {"long": long or 1400})
            Path(out).expanduser().write_bytes(data)
            return True, str(Path(out).expanduser())
        if action == "check":
            c = desk.check(q | {"blame": True})
            return True, "\n".join(c["found"]) + (f"\nfurther than usual: {', '.join(c['beyond'])}" if c["beyond"] else "") \
                if (c["found"] or c["beyond"]) else "clean: no damage found, nothing further than usual"
        if action == "prime":
            f = book.path_of(p, name, desk.folder)
            if not f.exists():
                book.start(p, name, shoot=desk.folder, by=by, why=why)
            s = desk.session(p, book.read(f).recipe.lens)
            o = export.prime(s, f)
            return True, str(desk.folder / o.file)
        if action == "crop":
            f = book.path_of(p, name, desk.folder)
            if not f.exists():
                book.start(p, name, shoot=desk.folder, by=by, why=why)
            e = book.read(f)
            s = desk.session(p, e.recipe.lens)
            if not ratio:
                return False, "darkroom crop: give ratio, e.g. 4x5"
            box = book.ratio_box(s.photo.size, ratio, tuple(at) if at else (0.5, 0.5), zoom)
            cname = book.clean_name(crop_name or ratio)
            e = book.save(f, e.model_copy(update={"crops": e.crops | {cname: box}}), by, e.rev, why)
            outs = export.crops(s, f, [cname], long)
            w, h = outs[0].size
            note = (f"\nWARNING: {w}x{h} is under 1080 px wide; `long` limits the LONG side, so a portrait crop "
                    f"comes out narrower. Use long={round(1080 * max(w, h) / w)} for 1080 wide." if w < 1080 and long else "")
            return True, str(desk.folder / outs[0].file) + note
    except book.Conflict as exc:
        return False, str(exc)
    except (ValueError, FileExistsError, FileNotFoundError, PermissionError, RuntimeError, OSError) as exc:
        return False, f"{type(exc).__name__}: {exc}"
    return False, f"darkroom: not reached for {action!r}"
