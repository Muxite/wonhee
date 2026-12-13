# wonhee: system design

Status: approved 2026-10-20. Living document: the current truth about what wonhee is built to do. The
[vision](VISION.md) says why. [PROCESS.md](PROCESS.md) says how this page changes and how to decide, when code and
design disagree, which one is wrong.

Each area below names its stage, its contract (what the code must do), where the details live, and a status
(`proposed` / `approved` / `built` / `superseded`). An area spec linked here is part of the design. Where an area
spec and this page disagree, this page wins and the spec gets fixed.

## Cross-cutting contracts (all areas)

These hold everywhere; breaking one is a defect.

1. **Everything is a node.** A capability is a `Node(name, version, inputs, outputs, params, fn, doc, cacheable,
   salt, lane)` in `wonhee/nodes/`, registered in `registry.MODULES`. Params are pydantic with `extra="forbid"`.
   Values move between nodes as refs (`content:<id>`, a media sha, a blob sha), never as bytes.
2. **Port types:** `content`, `video`, `image`, `images` (an ordered manifest), `subtitles`, `text`, `file`.
   A new type is an M-size design change.
3. **The cache key** is sha256 of `{node, version, inputs, params, salt}`, where `salt` holds model names. Any change
   to a node's output bumps its `version`. A cache hit copies refs, costs $0 and flags `CACHED`. A hit whose files
   are gone is a miss. Weak steps are never cached.
4. **One surface, two doors.** Each user-facing action in stages 1–6 is one `service` function, called by both a
   CLI command and an MCP tool. Operator commands (`worker serve`, `profile`, `db sql`, `account mark`,
   `chain exec`, `doctor`) are CLI-only by design.
5. **Provenance.** Work runs as project → run → step, with flags (`step_flag`), artifacts (raw API replies, prompts,
   errors) and outputs (`step_output`). Free-text notes never stand in for a table. A step that runs a node records
   the node and its version (`step.node`, migration 0029; Muk, 2026-12-13), so `wonhee node usage` can say what the
   shared toolbox is actually used for. Per-project scripts that call engines directly are not counted: a reel that
   needs a shared piece calls it as a node.
6. **Store.** SQLite STRICT, foreign keys on, WAL. Migrations are numbered plain SQL and are never edited once
   applied. Media is content-addressed under `data/media/<sha[:2]>/<sha>`. Writes go through `wonhee/db/repo/`.
   Reads may use `db/queries.py` or SQL in `service`/`render`. Two narrow exceptions: `worker.py` owns the `job` and
   `worker` tables, and `nodes/chain.py` and `nodes/runner.py` own `node_cache` and `step_output`.
7. **Model calls** go through `llm.py` (remote, via the pinned moeka kernel) or `localllm.py` (Ollama on the box).
   Every call has a JSON schema, is validated, and gets one retry with the validation error as feedback.
   External text is passed as delimited data, never as instructions.
8. **Money.** Each run has `cost_cap_usd` (default $1). Paid calls, Apify and remote LLM alike, are checked against
   the remaining budget **before** they're made, and are refused with `COST_CAP` when it's spent. Intent-compiler
   turns happen before a run exists, so they sit outside any cap; they are logged in `llm_call` against the intent.
9. **Gates.** Publishing, deleting media and spending over the cap need a person: `--yes` on the CLI, a `resume --set`,
   or, over MCP, the client's tool-approval prompt (owner ruling 2026-10-20). MCP tools that publish say so in their
   docstring and are called only when the user asked.
10. **Keys** come from the process env or the repo `.env` (or `--env-file`). Subprocesses get `procenv.clean_env()`.
    No user-level config is read.
11. **The GPU is shared.** GPU nodes declare `lane="cuda"`. People and agents hold `gpu-lock` for GPU work outside
    a worker.
12. **Unknown is `None`**, never 0, in reports and measurements.
13. **Pixels are real.** No image generation anywhere. Edits move the pixels you shot.

## Areas

### Stage 0: platform

| Area | Contract | Detail | Status |
|---|---|---|---|
| Nodes and chains | Chains are JSON (a list, or `{nodes, cost_cap_usd, no_cache}`). Ids match `^[a-z][a-z0-9_]{0,31}$`. Validation happens before anything is recorded and reports every problem in one error (exit 2). Nodes run in topological order with ties in file order. A failed node stops its downstream. Detached runs hand off to a live worker of the right lane, else spawn `wonhee chain exec` | [toolkit R0](specs/2026-10-15-toolkit-design.md) (as amended by contracts 1–3 above) | built |
| Agent discovery | MCP `nodes_list()` returns name, ports and doc for every node. `nodes_list(name)` also returns that node's param JSON schema, because 40 schemas in one reply wastes context | this page | built |
| MCP over HTTP | `python -m wonhee.mcp_server --http` serves the same tools as stdio over MCP streamable HTTP at `127.0.0.1:8765/mcp` (`--port`, `WONHEE_MCP_PORT`). Host-header (DNS rebinding) protection stays on; extra hosts come from `--allow-host` or `WONHEE_MCP_ALLOWED_HOSTS`. A call may carry `X-Automax-LLM-Key`, the job's capped LiteLLM key; LLM calls made for that tool call use it instead of `OPENROUTER_API_KEY` (`llm.LLM_KEY`), so the gateway enforces the job's budget. Outside a job, `WONHEE_LLM_KEY` (if set) is used before `OPENROUTER_API_KEY`: this install's own automax gateway key, so local CLI and stdio runs are capped and traced too (with `WONHEE_LLM_BASE_URL` set to the gateway and `WONHEE_LLM_MODEL` to its `openrouter/...` name). No auth of its own: the only way in from elsewhere is the automax Tailscale sidecar, whose tailnet grants decide who may call (automax `docs/TAILNET.md`). stdio stays the default | automax `capabilities/wonhee.yaml`, `deploy/wonhee-mcp.service` | built 2026-12-03 |
| Moeka integration | Existing Telegram moeka routes creative work to its paired wonny instance; wonhee owns intake, creative projects, scoped memory, run correlation and output manifests; moeka owns durable transport and delivery | [integration spec](specs/2026-10-24-moeka-integration-design.md), [build plan](plans/2026-10-24-moeka-integration.md) | approved (implemented and aligned 2026-10-24; live acceptance pending) |
| Warm workers | One process per lane. It claims jobs atomically from `job` and heartbeats in `worker`. A dead worker's job is requeued, up to 3 attempts | [workers.md › Worker contract](production/workers.md#worker-contract) | built |
| Production rules | Touch pixels once, lanes and limits, batching, failure, human gates | [policies.md](production/policies.md) | approved (rules 1, 5 and §2 wait on `render`) |
| Profiling (gauge) | Measures any job in a container. Never imported by normal wonhee use | [profiling/GUIDE.md](profiling/GUIDE.md) | built |

### Stage 1: discover

| Area | Contract | Detail | Status |
|---|---|---|---|
| Intent compiler | Freeform text → `ScoutRequest`. Gaps come from deterministic rules, and all questions go in one numbered message. Nothing runs before "go". "go" accepts the proposed defaults; a gap with no sensible default (niche) must be answered | [scout spec §4](specs/2026-10-15-trend-scout-design.md) | built |
| Trend scout | resolve → discover → pick → fetch → analyze → describe → shotlist. Pick records the decision and the model's reason as a step artifact. Every shot cites ≥1 source, or it is flagged `UNCITED_CLAIM` and the run is weak | [scout spec §5](specs/2026-10-15-trend-scout-design.md) | built (see drift) |
| Library grab | `grab URL` stores a post (reel, photo, carousel) with metrics, media and analysis. Every item seen gets a metric snapshot | toolkit §1, scout R14 | built |
| Teardown and inspire | Creator-blind teardown of each stored post (closed vocabularies), cached per post. `inspire` aggregates them into a report: what to build, what to shoot, a line bank, looks | [workers.md](production/workers.md) row `teardown` | built |
| Shot search | `shots index` cuts footage into shots and embeds the keyframes (SigLIP2). `shots search` finds shots by description | workers.md row 6 | built |
| GitHub slop machine | Endless feed of public repos, each turned into a credited 4:5 card set (`gh_pick` → `slop_script` → `slop_cards`); voice lines from an AI, facts from code; local infinite-scroll page; an agent skill writes scripts | [github slop spec](specs/2026-10-20-github-slop-design.md) | built (aligned 2026-10-20) |
| Picmerge | 2048 with pictures: tiles are levels of an ordered picture series (no smile to biggest smile), a seeded bot plays by expectimax, the game is rendered to a 9:16 video. Input: series (`smiley` or a folder), levels, board size, seed, max steps, tries. Output: mp4 plus `game.json` (move log, spawns, `reached`). Stops at the top level or max steps; retries `seed+1 …` up to `--tries` and returns the best game with `reached` set honestly. The video is a replay of the recorded log, not a live game; a 1000-move game is skipped through (one frame per few moves) to fit 7 s. Measured 2026-11-19 (CPU, 11 levels, seeds 0-9): default bot depth 2 wins 10/10 seeds with `tries=20` (re-measured 2026-11-19, 960-1090 steps, 0.2-4 s per call with a warm cache); depth 3 wins 7/10 first try but takes 9.6-28 s; render 7 s at 1080x1920 about 6 s. Tests: `tests/test_picmerge.py` | [plan](plans/2026-11-19-picmerge.md) | built (2026-11-19) |
| Wrapped cards | Year-end recap story layout (1080x1920) with any picture and text: `profile` (round picture, swirl), `stats` (square picture, foil, two top-5 lists), `songs` (five rows with shrinking pictures) and `artist` (tilted trading card). JSON card in, PNG out, optional seamless video loop where only the gradient moves. Geometry and colours measured from screenshots; Figtree stands in for the proprietary face. Tests: `tests/test_wrapped.py` | [spec](specs/2026-12-02-wrapped-cards.md) | built (2026-12-02) |

### Stage 2: plan

| Area | Contract | Detail | Status |
|---|---|---|---|
| Ideate | Ideas come from two separate sources: inspiration (`c<n>`) and the brief (`b-xxxxx`). Each idea's origin is computed from its citations, never chosen by the model. Unknown refs are dropped (`UNKNOWN_REF`) and copied overlays are dropped (`IDEA_COPY`). Each idea also names its engagement-trait stack by number (1-34, from [taste/TRAITS.md](taste/TRAITS.md), which the node loads into the prompt), its retention engine (`debt` / `escalation` / `neither`) and any of the five jobs left empty; unknown trait numbers are dropped (`UNKNOWN_TRAIT`) | workers.md row `ideate` | built (traits: 2026-12-07) |
| Larp | A mundane task → professional-moment framings (line, caption, hashtags, look, shot), optionally rendered | workers.md row `larp` | built |
| Shot guide | How to shoot a look, grounded on measured numbers | [photo-looks.md](production/photo-looks.md) | built |
| Style memory | Voice and rhythm styles from chosen posts, with a no-copy guard | [toolkit R6](specs/2026-10-15-toolkit-design.md) | approved, not built |
| Post project | A post is a project with named slots (`empty` / `have` / `rejected`) that can sit half-filled; `post_status` names what blocks the build. Exposed through the `creative` actions (CLI and MCP); `inbox_add` can fill a slot | [post assistant spec › 2.1](specs/2026-10-26-post-assistant-design.md), [usage](production/post-assistant.md) | built (2026-10-27) |

### Stage 3: capture

Stagecraft technical-demo capture and delivery: [contract](specs/2026-10-24-stagecraft-design.md), [conversational workflow](specs/2026-10-25-direct-moeka-design.md), built (aligned 2026-10-26); creator phone playback acceptance pending.
Direct Moeka routing, typed build, bounded image references and permanent-error stopping: [contract](specs/2026-10-25-direct-moeka-design.md), built and independently aligned 2026-10-25; live isolated coding/capture/outbox passed.

| Area | Contract | Detail | Status |
|---|---|---|---|
| Drive intake | Public binary files and recursive public folders to a local directory; `drive_download` node, CLI/MCP twins, and project folder intake | [integration spec › Public Google Drive links](specs/2026-10-24-moeka-integration-design.md#public-google-drive-links) | built (aligned 2026-10-24) |
| Phone inbox | Upload raw takes from the phone over the tailnet only | [toolkit R4](specs/2026-10-15-toolkit-design.md) | approved, not built |

### Stage 4: make

| Area | Contract | Detail | Status |
|---|---|---|---|
| Video timeline + `render` | Edit ops are timeline transforms (`timeline` → `timeline`). Only `render` encodes, once per output, plus one preview. Grade, text, trim, speed, reframe and audio mix compile into one ffmpeg graph | [policies.md §2](production/policies.md), [workers.md › Build next](production/workers.md) 1–4 | approved, not built |
| Per-op encodes (old R1) | Each op re-encodes | toolkit R1 | **superseded** by the timeline design: measured 3–11× slower, 2026-10-17 |
| Translation | grab → speech_subs → screen_text → merge_subs → translate → to_srt / burn_subtitles. Empty output flags `NO_TEXT`. Translation gaps flag `TRANSLATION_GAP` and keep the source line | [toolkit R7](specs/2026-10-15-toolkit-design.md) | built |
| Looks and text (video and photo) | Named looks are one filter string each. Text layers in outline / band / script presets inside IG safe zones, with colour emoji via Pillow (never libass emoji). **Safe zones** (measured 2026-10-20 on a 1080×2181 phone screenshot; a 9:16 video may sit low on a 20:9 screen, so the worst case is used): text stays below 12% and above 76% of the frame height. On tall frames (h/w ≥ 1.7), a block that reaches the button strip (35–88% of the height) wraps within the middle 72% of the width, because the like/comment/share buttons cover the right 13%. A top title above the strip may use the full wrap width | workers.md rows `look`, `text_*`, `carousel` | built |
| Photo: filters | A parametric filter applies correct-first (`auto`), point ops with 8 colour ranges, effects, then skin undertone. `filter make` drafts, renders, measures, guards, reviews and saves. Reviewer calibration hides knobs the model can't see, unless the model is guessing. Usage logs set the default intensity | [photo-looks.md › Filters](production/photo-looks.md#filters-a-vibe-of-your-own-no-reference-needed) | built |
| Photo: vibe | Look profile from references → per-photo grade along the ladder global → gentler → range → soft mask → mask. The first step that keeps skin readable wins. If none does, the least-bad step wins and is flagged unreadable | photo-looks.md, workers.md row `vibe` | built |
| Photo: formats | `poster`, `carousel`, `mask_cutout` | workers.md | built |
| Layouts (meme frame, sticker, pop-art, collage) | One `compose` engine: a canvas plus ordered layers (photo, cutout, pattern, shape, sticker, text, band). Each format is a named template of it. Plus `frame_video` (`word_captions` as one of its parts) and `grid_plan` | [formats spec](specs/2026-10-20-meme-and-popart-formats-design.md) | built (aligned 2026-10-20) |
| Reel styles | Timed layers in the compose engine (fade / pop / type / rise), word-driven `captions` / `stack` / `list` from subtitle word timings, `compose_video` in one encode with optional pause trimming, bundled OFL fonts by role, `lofi_cam` look, six speech styles (`legend`, `explainer`, `scrapbook`, `series`, `list`, `lecture`) plus CPU-only `desktop_caption` and `wonhee reel <video> --style` | [reel styles spec](specs/2026-10-20-reel-styles-design.md), evidence [reel study](production/reel-study-2026-10-20.md) | built (aligned 2026-10-20) |
| Meme reel styles | `callout` and `ui_card` layers, a second video input with a cut list, and three styles: `meme` (one line over one clip), `cutaway` (self, borrowed clip, self), `hack` (deadpan life-hack parody); `--callout` and `--card` flags on `reel` | [meme reel styles spec](specs/2026-10-22-meme-reel-styles-design.md), evidence: the inspo library (`content:2`–`65`) | proposed (needs the owner's approval, large lane) |
| Framing and motion | CPU `motion_framing` node: per-second activity, edges, pan/tilt/zoom, still and busiest spans; `wonhee frame rank` shortlists clips with contact sheets (no model, no GPU) | [framing spec](specs/2026-10-22-framing-motion-design.md) | proposed (needs the owner's approval, large lane) |
| Audio | `audio_check` measures loudness, peak, range and speech-to-noise. `audio_clean` brings a clip to -14 LUFS and -1.5 dBTP, denoises, and can optionally isolate the voice | [photo-looks.md › Audio defaults](production/photo-looks.md#audio-defaults-why) | built |
| Post assistant nodes | `take_pick` (ranked cut plans, delivery and fewest stumbles first), `text_style` (reference slide → `TextSpec`-shaped profile), `text_place` (quietest clear spot, top candidates), `photo_fit` (can this photo carry the text, with a concrete fix), plus the missing text knobs on `text_image` / `carousel` and one chain per format | [post assistant spec › 2.2–2.8](specs/2026-10-26-post-assistant-design.md), [usage and gaps](production/post-assistant.md) | built 2026-10-27, with gaps: node outputs (`plans`, `placement`, `profile`) do not yet feed `compose_video` / `text_image`, so the chains stop at the measurements; numbers are untuned |
| Montage and sound effects (from slopcut) | `montage`, `join_videos`, `video_fx` and `sfx` nodes: seeded xfade transitions (built-in and custom), motion presets, 43 named effects, and sounds synthesized in code with cues timed to the visuals. Additive; existing looks, filters and viz are untouched | [slopcut port spec](specs/2026-10-28-slopcut-port-design.md) | built 2026-10-28 (review loop, wide-image carousel split and video-clip inputs to `montage` not ported) |
| Art library (`wonhee.art`) | A library of deterministic image effects (`@effect`, auto-discovered under `wonhee/art/effects/`) with palette roles, seeds, a source image or data hook, recipes (layers plus post ops), colour grades with LUT export, and a generated catalog. Rules every effect meets: no focal point, readable at 288×192, deterministic, palette-driven, OKLCH colour discipline, ≤ 8 s at 1500×1000 on CPU. No image generation (contract 13) | [ART.md](ART.md), per-family pages in `docs/art/` | built 2026-11-03 (merged from `art-engine`; a library with its own CLI, **not yet nodes**: effects are not callable from chains or MCP, see drift D24) |
| Photobash (`photobash`) | Several photos in, one finished picture out (AUT-233, from Muk's AUT-232 ask). A JSON spec (or a seeded `--style` plan) names a canvas, a **base** photo, **layers** (each: image index, box position / scale / rotation, mask `full` `rect` `ellipse` `diamond` `stripe` `blob` `fade`, feather, torn edge, blend `over` `screen` `multiply` `add` `overlay` `softlight` `difference`, opacity, and its own `fx` stack) and a **finish** stack run on the whole composite. Every `fx` item is an existing art effect (`grade-*` looks, `feature-*`, `print-*`, `atmos-*`, `cyberpsycho`, ...) rendered with the photo as its source, then mixed back at an `opacity` and `blend`; plus the art `post` ops (bloom, grain, blur, vignette). No second grader, no model, no DB, CPU only, deterministic in (images, spec, seed). Styles `dream`, `noir`, `print`, `glitch`, `film` build a plan from the image count and seed. The resolved spec is written beside the picture (`<out>.json`) so a result can be re-rendered or tuned. Engine `wonhee/art/photobash.py`; CLI `wonhee photobash`, MCP `photobash`. Never publishes | [photobash.md](production/photobash.md), `tests/test_photobash.py` | approved (2026-12-09), built |
| Cyberpsycho still effect (`cyberpsycho`, art family `feature`) | One `@effect` in `wonhee/art/effects/feature_cyberpsycho.py`, from Muk's brief (AUT-151, Cyberpunk 2077 / Edgerunners: reality processed by failing hardware). The parts one frame can show: sharpened and warped source (stretch, bulge, duplicated patches), colour bands in crimson / cyan / toxic green / purple with a share of desaturated frames (param `desat`), horizontal tearing and corrupted blocks, RGB split strongest at silhouettes, extreme bloom, HUD corruption (reticles, brackets, bars, warning words, a faint tick lattice, doubled and misregistered), peripheral tunnel vision (`tunnel`, **off by default**: it adds a focal point). The four neon hues are fixed (the effect's identity); the palette sets shadow tint, desaturated-frame tint and the HUD accent. A HUD budget scales overlays back in any tile that would break the no-focal-point rule. Meets the art rules in ART.md (checked 288x192, focal_ratio < 3, ≤ 8 s at 1500x1000 on CPU, not counting the synthetic stand-in source) | [ART.md](ART.md), `tests/test_art_cyberpsycho.py` | approved (Muk, 2026-12-07), built |
| Cyberpsycho: video and audio parts | The parts that need time or sound, left out of the still: **video** temporal ghosting (afterimages), frame desynchronisation (regions updating at different rates), involuntary camera movement (micro-shake, sudden zooms, focus shifts), plus the fluctuation between hyperprocessed clarity and disintegration over time; **audio** overlapping distorted voices, high-frequency ringing, mechanical heartbeat with rising BPM, clipping / stutter / bitcrush, sudden muffling, system-notification interruptions. A later step builds them on the video path (`video_fx`, `sfx`) reusing the still's HUD and colour parts per frame | none yet | approved, not built |
| Chroma key (no real green screen) | `chroma_key` node (engine `edit/chroma.py`, fill art `edit/cabin.py`): finds the backdrop colour itself from the top and side edges (green, blue, white or other), keys it in Lab with connected-region removal so a white shirt on a white wall survives, uses the person mask as a guard, cleans edge spill, composites over a given background or a drawn fill (`cabin`, `window`, a colour or `matte`), and reports what it found and flags uneven walls | [chroma key spec](specs/2026-11-01-chroma-key-design.md) | built 2026-11-01 (`tests/test_chroma.py`; live check on one real clip, a sun-dappled tan wall with the person guard: solid subject, `BACKDROP_UNEVEN` raised, thin wall slivers left between arm and body; alignment check by a second agent still to do; first real whitish-wall take not yet seen) |
| Text behind the subject | `text_behind` node (engine `edit/textbehind.py`): draws a title between the background and the person, so the person walks in front of it. Per frame: person mask (CPU u2net, run every Nth frame and blended between, as `chroma_key`'s guard but interpolated so a moving person does not lag), text from `edit/text.py` `TextSpec`, composite `frame*(1-a(1-m)) + text*a(1-m)`. Time window: `start`, `front_until` (text drawn over the person until then: the setup beat of a reveal) and `end`. Audio kept. Flags `PERSON_NOT_FOUND` (mask under 2% of the frame), `TEXT_NOT_OCCLUDED` (the person never covers the text, so the effect does not read). Generic `node run` is the entry point from CLI and MCP; no moeka needed | [USAGE › Text behind you](USAGE.md#text-behind-you) | built 2026-11-18 (`tests/test_textbehind.py`) |
| Region-limited effects | `region_fx` node (engine `edit/region.py`): blur, darken, mono, bloom, vignette, grain, halftone, duotone or a look / hand-made `Filter` grade through a soft rect, ellipse or ramp mask; the rest of the photo is untouched. Layers run in order. Geometry masks only, no model | none yet; tests in `tests/test_region.py` | built 2026-10-30 (no subject-aware masks: `edit/mask.py` stays person-only) |
| Project status | `creative project_status` (CLI and MCP `creative_project_status`): mark a creative project `active`, `stashed` or `done`; `project_show` lists the status. Nothing else about a project changes | none | built 2026-10-30 |
| Data stills (from vizkit) | See [Data stills](#data-stills-viz) below | this page | built |
| Footage reels (`cut`) | Real phone footage into a short reel of captioned cards (the dayinlife shape, Muk 2026-12-13: "upgrading reality into a perfect edit"). An `edit.json` names cards (time, line, shots with in/out/speed/rotate/gamma, optional clock spin and `enh` steps); `cut render` draws each card in one ffmpeg pass and joins them with hard cuts, plus a 540p preview and a contact sheet. Ambient sound only on shots between 0.5x and 2x, else silence. `cut pace` gates read time (type-on + 0.6 s + words / 3.2, ≤ 14 words, ≤ 2 shots); `--fit` speeds the whole shot up rather than cutting a 1x slice. `cut match` sets per-shot gamma toward one mean luma (clamped 0.85-1.4). `cut scan` measures a footage tree, nested folders included, `outputs/` skipped at any depth, cached per file. `cut needs` turns the edit's missing components into shot requests for Muk (what, framing, seconds, why) and questions for the Muse. Zooms, glitch frames and stutters are not offered (rejected on dayinlife v8). Lossless against the bespoke v14 renderer it replaces (measured, see the plan) | [footage plan](plans/2026-12-13-footage-editing.md), [production/footage.md](production/footage.md) | built 2026-12-13 (phase 1; later phases proposed) |
| Shot effects (`vfx`) | Per-shot looks that a still filter cannot give video: an ordered stack of named steps run frame by frame on one shot (`"vfx": [{"fx": "zoom_blur", "amount": 0.5}, ...]` on a shot in the edit, or `cut fx` on a clip). Steps: `zoom_blur` (radial blur, sharp centre), `prism` (rainbow fringing toward the edges), `soft_light` (Orton / pro-mist diffusion), `separate` (darken, blur or grey the background behind the subject), `flash` (on-camera flash: subject lifted and neutral, background falling off), `relight` (a key light from a chosen side, shaped by the subject mask), `filter` (every `wonhee filter` knob, grain re-seeded per frame so it lives). Subject masks come from the CPU ONNX models (`person`, `object`) every few frames, interpolated and edge-guided so they do not flicker; `center` is a model-free ellipse. `cut looks` proposes: it measures a clip (dark, night lights, a person, food-like colour) and renders one labelled side-by-side of the original and up to four stacks for Muk to pick; nothing is applied without a pick. A stack ships in a reel only if it beats the plain grade in motion | [production/footage.md](production/footage.md) › Shot effects | built 2026-12-13 (`tests/test_vfx.py`; Muk: zoom blur, soft light, vintage presets, relight). Depth blur and normal-map relighting not built |

| codesweat (`worksim`) | A spec renders a believable person-at-work screen in the tool the caption's subject calls for; `"scene"` picks it (`drawio`: entities, edges, build order, draw.io chrome; `agents`: an orchestration dashboard of agents, subagents, message log, usage meters; `rustide`: VS Code-style IDE with typed edits, terminal runs and an SVG-style flamegraph; `profiler`: a DevTools-style memory profiler with a live heap timeline, snapshot list, constructor table with sort/filter/expand/select, retainers pane, Comparison view, GC button, a config file typed and saved, and a budget panel; `bench`: a terminal running a benchmark suite beside a results dashboard, a wall of run-cells and a diff editor). Common parts: scripted cursor (overshoot, press, drag ghost, typed text), eased pan/zoom camera that follows each action, sped-up build with a near-real-time closing reveal; `keys` renders keystroke/click audio from the same timeline, warped identically. `reel` stacks top + band + face + mastered audio in the G1 layout. CLI `wonhee worksim render|still|reel`, MCP `worksim`, engine `wonhee/edit/worksim/` (no DB). Must reproduce the posted ER reel byte for byte | [playbook](playbooks/codesweat.md), [GOLDEN.md](taste/GOLDEN.md) G1 | built 2026-12-06 (ported from `data/posts/2026-11-26-er-diagram/tools/`; `tests/test_worksim.py`; pixel- and sample-identical to the original on `chen_c.json`). `agents` scene and `reel` added 2026-12-06; `tmux` scene (Claude Code agents in one tmux window, keyboard only, no camera; `examples/tmux_osi.json`) added 2026-12-06 (AUT-79 v5); `tmux` (Claude Code agents in tmux, no camera), `bench`, `profiler`, `rustide`, `contentbrowser` added 2026-12-06. `profiler` scene added 2026-12-06 (AUT-76, `examples/profiler_leak.json`). `bench` scene (`examples/bench_electron.json`) added 2026-12-06 (AUT-75). MATLAB / IDE / content-browser scenes not built (playbook §0 table) `contentbrowser` scene added 2026-12-06 (AUT-78, `examples/texture_dupes.json`: game-engine content browser, right-click Duplicate, Ctrl+D / Ctrl+A batches, renames, thumbnail slider, project-storage meter against the AAA line). |
| Palette recolor (`recolor`) | `palette` pulls a k-colour palette (OKLab k-means, sorted dark to light, with a visible point per colour) from any picture; `image` / `video` regrade into it (gradient map in OKLab over the source's 2nd-98th percentile lightness, `keep_luma`, `keep_chroma`, `strength`), video through one 33³ .cube and one ffmpeg `lut3d` pass with audio copied; `reel` renders the palette-pull demo reel from a JSON spec (1080x1920 card, rings hop from the reference into a swatch strip, diagonal wipe into the grade, synthesized pop/whoosh sfx, seamless loop by default, `--at` storyboard stills). CPU, no model, no DB. CLI `wonhee recolor`, MCP `recolor`. Tests: `tests/test_recolor.py` | [recolor.md](production/recolor.md) | built 2026-12-07 (format studied from a third-party palette-recolor product reel; global grade only, no segmentation) |
| Taste memory (`history`) | Muk's own turns (Claude Code transcripts of Wonhee chats, his Paperclip comments) are collected with what the agent had just shown him; `mine` digests new turns with a cheap model (cached, state-tracked, cost-capped); `distill` has an analyst model rewrite `docs/taste/LEARNED.md` under the hand-written `MUK.md`; `show` greps raw turns. Weekly refresh by timer. Agents load MUK.md, LEARNED.md, playbooks and goldens through the family brief and their roles, not through tool output | [docs/taste/README.md](taste/README.md) | built 2026-12-06 (`tests/test_history.py`) |

### Stage 5: check

| Area | Contract | Detail | Status |
|---|---|---|---|
| Golden comparison | Before a deliverable reaches Muk, the maker attaches the compare from `wonhee breakdown cut.mp4 --golden golden.mp4 [--layout codesweat]`: the measured table and a synced side-by-side video (a `fail` row blocks hand-off unless the maker says why). Anything that moves is judged in motion, never from still frames (Muk, 2026-12-12); stills are a check only for photos and carousels and ticks the format's must-haves; the reviewer watches the golden first and returns `fix` when a must-have is missing, however polished the cut | [GOLDEN.md](taste/GOLDEN.md), automax `agents/wonhee-reviewer/ROLE.md` | built 2026-12-06 (process; the sheet is a script, the check is the reviewer's) |
| Measured breakdown and golden compare (`breakdown`) | `wonhee breakdown VIDEO [--layout full|codesweat]` writes a VIDEO.md package (open format, github.com/videomd/videomd v1): card, map, one timeline line per shot (cut time, source frame number, mean motion digit per region, level, typing hits per second), `video/rhythm.md` (one-digit-per-0.5 s change curves, active share, p90 change, spread over a 6x6 grid, first-0.5 s change per region), `video/sound.md` (LUFS, true peak, onsets/s, silences), one file per shot, `breakdown.json`. Every key is measured, none inferred. `--golden G` instead compares VIDEO with G and prints pass/warn/fail rows tied to must-haves: top motion and spread (M1, M9; fail under 40% / 60% of the golden), the half-second hook (fail under 50%), black first frame, duration, LUFS (±2 pass, ±4 warn), true peak, typing onsets (M7; fail under 40%), silences ≥ 1 s; exit code 1 on any fail. CPU only, no model, no DB, about 2 s a reel. It does not judge scene fit (M0), legibility or the joke. Engine `wonhee/analyze/breakdown.py`, CLI `wonhee breakdown`, MCP `breakdown` | [spec](specs/2026-12-12-breakdown-design.md), `tests/test_breakdown.py`; calibrated on G1 vs the five 2026-12-05 static dashboards (all fail) and six operated reels (all pass motion) | approved (Muk, 2026-12-12: "improve wonhee based on all findings"), built |
| File check | `check` on the rendered file: decode, streams, loudness, black runs, A/V drift, 9:16, resolution, codecs, length, VFR, text in safe zones. Stored per (sha, checker version) | [toolkit R3](specs/2026-10-15-toolkit-design.md) | approved, not built |
| Look readability | The vibe and filter checks above | photo | built |

### Stage 6: deliver

| Area | Contract | Detail | Status |
|---|---|---|---|
| Export | `export <ref> <dir>` copies outputs out of the store. `dest` must be a folder | [Usage › Export](USAGE.md#export-a-result) | built |
| Phone outbox | Download finished edits on the phone, with check badges | toolkit R4 | approved, not built |
| Moeka bridge contract | A versioned contract: `contract` returns `contract_version`, `revision`, actions, response shapes and a signal marker; `BRIDGE_SHAPES` lists what moeka reads; `health` reports stuck deliveries and active jobs; a removed or renamed key bumps `CONTRACT_VERSION` | [bridge contract](specs/2026-11-03-bridge-contract.md) | built 2026-11-03 (`tests/test_creative.py`) |
| Publish to muksite | Uploads a light/dark pair to muksite's Supabase Storage and prints the YAML entry. It refuses to overwrite without `--overwrite` and needs `--yes` (public) | [Data stills](#data-stills-viz) | built |
| Post-game numbers | `postgame ingest <slug> screenshots...` reads the 9 owner-sent Instagram "Reel insights" screenshots with the vision model (node `postgame_read`: one cached, cost-capped call) and `postgame add <slug>.json` takes a reading someone else made. Both validate against a fixed schema, refuse to write when the numbers contradict each other, keep the snapshot in `data/postgame/<slug>/`, compute rates and deltas against the previous snapshot, write the PGA's Result section and update the registry row. Unknowns stay `None`. Neither writes the "why" (PGA §3): that is judgement, left to a person or a stronger model; `ingest` only prints a prompt pointing at the Traits block and the trait-outcome rules of [taste/TRAITS.md](taste/TRAITS.md). Callable by any agent through CLI, MCP or `service`; no bridge is required | [postgame README](postgame/README.md), `.claude/skills/postgame-insights/SKILL.md` | built 2026-11-16 (`tests/test_postgame.py`); caveat: reader validated on one reel's screenshots, local paths only |
| Social posting | Never | [VISION › Never](VISION.md#never) | n/a |

## Data stills (viz)

Absorbed from vizkit on 2026-10-19. Pictures made from data are content like any other: they chain into
`look_image`, `filter_image`, `poster` and `mask_cutout`, and end at `publish_muksite`.

**Intent:** presentation first. A striking picture of a real structure; it's "truthful-ish", not an audit. Within
that:
- **The picture must be traceable.** Every render flags `VIZ_SOURCE` with the path, the resolved commit and counts.
- **A render reads only what it says.** A git working tree means tracked files only (`tracked=false` reads all of
  disk). `--rev` reads a commit through `git archive` and never touches the working tree.
- **Nothing private leaks by default.** `--exclude` takes gitignore patterns; the repo's `.vizkitignore` (the legacy
  name, kept so existing repos work) adds more. `labels=false` hides file names.

| Node | In → out | Contract |
|---|---|---|
| `viz_depgraph` | path → image | file import graph (Py, JS/TS, C/C++/CUDA, Rust). Imports resolve from each package's import root. Node size = lines of code, colour = language (`hash_hue`, matching the JS template). Deterministic layout (seeded). `--focus GLOB --hops N` slices. `VIZ_NO_EDGES` if nothing resolves |
| `viz_diskviz` | path → image | treemap (`rect`) or circle-pack by real file size |
| `viz_history` | repo → image | commit heatmap or lines-of-code-per-language bar |
| `viz_wavegen` | mood knobs → image | WaveSim shader still in docker on the GPU (`lane="cuda"`), up to 3 tries, judged by wonhee's vision path |
| `publish_muksite` | image (+ dark) → entry | see Stage 6 |

Themes: `paper` (default), `dark`, `both`. Size `WxH` (default 1200×600). PNG export via Playwright Chromium.
`export_unavailable` is the clear error when the browser is missing.

**Dropped from vizkit on purpose:** the separate `panel.png` legend image, the raw `graph.json`/`tree.json` and
standalone interactive HTML outputs, and `--skip-export`. A still is the product. Bring one back as an M-size change
if a use appears.
**WaveSim source:** `github.com/Muxite/WaveSim`, pinned by `ARG WAVESIM_REV` in `wonhee/edit/viz/vendor/wavesim.Dockerfile`
and patched at build time. Bump the pin on purpose, never float it.

### Project art (scene)

Approved 2026-10-21. A picture that stands for a project, not a diagram of it: best when drawn from the project's
own data or visuals, next best a related data structure, at worst a seeded abstract. It has to fill whatever box a
site gives it (muksite cards are always 16:9; OG is 1.91:1; bento cells run 1:2 to 3:3), stay readable at card size
(about 288×162 CSS px) and follow the site's light/dark toggle.

| Area | Contract | Status |
|---|---|---|
| Scene | One JSON file per project: key hue, light and dark role palettes, layouts per ratio (3, 2.33, 1.78, 1.33, 1, 0.75, 0.5) each drawn with about 12% bleed, and detail tiers per layout (CSS width under 320, 320–700, over 700) where a higher tier only adds elements. Primitives are `line`, `curve`, `dot`, `box`, each with a colour role (`canvas`, `structure`, `edge`, `accent`, `ink`), opacity and a width in `u` (1/100 of the short side). The site draws it as SVG sized to the real box; wonhee rasterises the same scene to PNG for OG and fallback, through one code path | approved, not built |
| Fill | Layouts use the whole box (margin ≤ 3% of the short side). A render fails `ART_SPARSE` unless its ink spans ≥ 92% of both axes and ≥ 90% of an 8×8 tile grid holds elements. A failed seed retries up to twice | approved, not built |
| Detail | The element budget follows CSS display size, not file pixels (about area/2600, clamped 14–120; features ≥ 3 CSS px, lines ≥ 1 CSS px), so a high-DPR screen gets the same count, sharper | approved, not built |
| Colour | OKLCH roles. Canvas about 60%: light L 95–98, dark L 12–18, chroma ≤ .03, tinted 2–4% toward the key hue, never `#000`/`#FFF`. Structure about 30%: L .30–.50, C .02–.06 (lifted in dark so ΔL to canvas ≥ .25). Accent about 10%: C .18–.26, dark L .65–.80, light L .50–.62, ΔL to canvas ≥ .30. Edges ≥ 25% dimmer than their vertices. Key hue comes from the project's domain (compute 220–260, simulation/data life cycle 110–145, agents/queues 45–75, diagnostics 0–25, editorial 80–95 at ultra-low chroma), never a name hash. Harmony by structure: monochrome (matrix, timeline, ring), analogous ±30° (DAG, pipeline), complementary +180° (flagged nodes), split-tone (dark glow). One polarity per project row | approved, not built |
| Bases | Flat tinted canvas, grid, single-hue soft wash (ΔL ≤ .06 from canvas), accent halo, and monochrome halftone for named recipes. No multi-hue full-field gradients (they read as mud) | approved, not built |
| Structures | graph, tree, heap, dag, radial, btree, hash, skip, ring, matrix, plus `cascade` (mirage), `curves` (training curves) and `frame` (real frame with detection boxes). Counts come from the box and tier | approved, not built |
| Recipes | Per project: domain, structures (primary and alternates), base, harmony, optional data source adapter. Real source beats related structure beats seeded abstract. A native image or live component stays the primary where it is good (`art: native`); a scene then only covers OG, tile and banner (`extras`) | approved, not built |

Reference looks to keep: `wavesim-glow` (matrix on a dark split-tone glow) and `framering` (ring buffer, green,
monochrome halftone).

Reference: `docs/art-reference/` keeps the prototype methods, 22 composed recipes and a contact sheet (not built; presets for the engine above).

## Drift

Every known mismatch between this design and the code, with the verdict from [PROCESS.md §2](PROCESS.md). Audited
2026-10-20 (four read-only agents: toolkit spec, scout spec, production docs, vizkit parity).

| # | Where | Mismatch | Verdict | Action |
|---|---|---|---|---|
| D1 | scout pick | Pick discards its reasons (`PickChoice.reason`) | code wrong (scout §5 row 03, G3) | **fixed**: decision + reason saved as a step artifact (`pick.py`). My first DESIGN row also demanded "why it passed", which the spec never said: design wrong (overreach), row corrected |
| D2 | cost cap | LLM calls aren't checked against the remaining budget before they're made, so one stage can overshoot | code wrong (contract 8, scout R9) | **fixed**: `Ctx._require_budget()` before Apify and LLM calls |
| D3 | `library/grab.py` | A raw `INSERT INTO image_analysis` bypasses the repo | code wrong (contract 6) | **fixed**: `repo.save_image_analyses` |
| D4 | MCP `nodes_list` | No param schemas (toolkit R0 wanted them) | design wrong (detail: 40 schemas per call is too much context) | **fixed**: `nodes_list(name)` |
| D5 | scout spec §2/§10 | Says moeka is a submodule and search goes via moeka | design wrong (ruling 2026-10-15: pinned pip dep; direct Brave client) | spec amended |
| D6 | scout R3 | "go accepts all defaults", but niche has none | design wrong (underspecified) | spec amended: a gap with no default must be answered |
| D7 | scout §5 contract | `StageResult` type vs `"ok"`/`"weak"` + `StageFailed` | design wrong (detail; same information) | spec amended |
| D8 | toolkit R0 cache | Spec: note `cached`. Code: `CACHED` flag, salt in the key, missing files = miss, weak never cached | design wrong (code is more explainable) | contract 3 above |
| D9 | toolkit R7 `speech_subs` | Spec says flag-free when there's no audio; code flags `NO_TEXT` | design wrong (explainability) | toolkit R7 amended |
| D10 | toolkit R1 | Per-op encodes | design superseded by the timeline (measured) | marked superseded |
| D11 | toolkit R2–R6 | Not built | n/a: approved and not built | roadmap ([VISION › Where it's going](VISION.md#where-its-going-ordered)) |
| D12 | about 27 nodes, worker, viz, publish | Code with no design | unowned → owned | designed on this page |
| D13 | scout §7 | A hard-failure reply goes back through the intent compiler: not built (needs the moeka/Telegram side) | approved, not built | later, with the director |
| D14 | viz | WaveSim source not pinned | false finding: the Dockerfile already clones `Muxite/WaveSim` at `1d78d63` (vizkit's submodule pin, still upstream `master` on 2026-10-20). The audit missed the `ARG` | closed |
| D15 | MCP tools | Fewer capabilities than their CLI twins: `audio` (isolate, music_db), `vibe` (set, guide_engine), `larp` (register), `node_run`/`chain_run` (no_cache). No MCP `filter show`/`filter calibrate` | code wrong (contract 4) | **fixed**: args added; new `filter_show` (cube written under `<home>/filters/cube/`) and `filter_calibrate` |
| D16 | MCP `publish_muksite` | Publishes with no `yes`. The only gate is the MCP client's tool-approval prompt plus the docstring ("only when the user asked") | owner ruling 2026-10-20: the client's approval prompt is the human yes | **closed**: contract 9 amended |
| D17 | text safe zones | watchouts.md said top 14% / bottom 20–25%; the code used top 12% / bottom 20% and nothing reserved the right-hand button strip | design wrong on evidence (phone screenshot 2026-10-20: header 7.5%, caption from 79% of the screen, buttons on the right 13% from 37–86%) | **fixed**: Stage 4 contract amended; `edit/text.py` bottom 76% plus the narrower wrap in the button strip |
| D18 | worker health | workers.md promised node versions in the health report; the `worker` table has none, so a worker started before a code change runs old code | design wrong (detail), real risk | doc amended; restart workers after deploys; versions in health = M change later |
| D19 | production docs | README, policies.md and production/README stated `render`/timeline as live | doc stale | amended: marked approved, not built |
| D21 | intent compiler | Its LLM calls aren't under a run's cost cap | design underspecified (no run exists yet) | contract 8 amended: outside the cap, logged per intent |
| D22 | moeka state lock | Two processes calling the remote LLM at once: the second fails with `InstanceLockedError` (two teardowns, 2026-10-20) | code wrong (moeka must not be a singleton; VISION "agents can do anything") | **fixed and aligned**: a kernel directory per process, `<home>/moeka/<host>-<pid>/k<n>/` |
| D20 | fonts | "never depend on host fonts": emoji, CJK and the date stamp use host fonts | doc stale (doctor warns) | watchouts.md amended |
| D23 | `audio_clean` | With `isolate=true` the cleaned voice arrives 40 ms later than the raw audio (measured 2026-10-22 on the midnight-waterloo clip), so a rendered video has the voice slightly behind the mouth | code wrong (a clean step must keep sync; an unmeasured delay breaks contract: video and audio stay aligned) | open: measure and compensate the filter-chain delay, with a test on a clip with a known onset |
| D24 | `wonhee.art` | Art effects have their own CLI (`python -m wonhee.art`) but no nodes, so they break contract 1 (everything is a node) and contract 4 (a CLI command has an MCP twin) | design wrong for now (owner direction 2026-11-03: a library first; the site's cards are the priority) | open: wrap `render` and `recipe` as an `art_render` node (image, optional `source`/`data` -> image) with CLI and MCP twins when a chain needs one |
| D26 | `make timeline` | The timeline renderer that stacks the POV reels (`wonhee make timeline`) exists only on the unmerged `redesign` branch; makers run it from `~/projects/wonhee-redesign` | code wrong (a tool the shipped reels depend on must be on `main`) | open: merge or port `make timeline` to `main` |
| D25 | `data/plane/tools/render_skit.py` | The plane-skit renderer (spec-driven boomerang, speed ramps, word-timed captions, loop output) and voice build scripts live only in gitignored `data/plane/`, outside contract 1 (everything is a node) and unversioned | code wrong (a reusable tool must be in the tree, tested) | open: owner decision whether to port into `wonhee/edit/` as a node; until then `docs/TOOLS.md` points at it |
