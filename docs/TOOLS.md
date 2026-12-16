# Find the tool (index of what wonhee already does)

Read this before building anything. Most things you want already exist: a CLI command, an MCP tool, a node or an
engine function. This page says which, and where the code lives. It points at the deeper docs and does not repeat them.
To list live capability: `uv run wonhee --help`, `uv run wonhee node list` (and `node usage` for what actually runs), `uv run python -m wonhee.art list`.

## Get a video or post from the internet, and analyse it

| You want | Run | Code | Notes |
|---|---|---|---|
| Store an Instagram reel/post by URL: metadata, metric snapshot, video file, analysis (speech, shots, on-screen text, keyframe descriptions) | `uv run wonhee grab [--mine\|--friend] <url...>` · MCP `library_grab` · node `grab` | `wonhee/library/grab.py`, `wonhee/sources/apify.py`, `wonhee/sources/fetch.py` | Metadata through Apify (`apify/instagram-scraper`, needs `APIFY_API_KEY` in `.env`, paid per call). The video is fetched from the signed Instagram CDN link, with `yt-dlp` as fallback. Strip `?obrf=...` tracking from URLs. `--mine` marks the account ours. `--refetch` re-downloads. Stored under `data/media/<hash>`, row in `content_item`; run `uv run wonhee show run <id>` to see the output again. |
| Tear down stored posts into a "what to film / what to build" report | `uv run wonhee inspire [ids] [--relation ours\|friend\|external] [--since DATE]` · MCP `inspire` · node `teardown` | `wonhee/inspire/`, `wonhee/nodes/teardown.py` | Reports land in `data/inspire/<date>-run<N>/`. |
| Ideas for posts plus the b-roll to film, from saved posts and `data/brief/*.md` | `uv run wonhee ideate [-n 20] [--focus ...]` | `wonhee/inspire/ideas.py` | Each idea cites its sources. |
| Subtitles, on-screen text, translation of a stored reel | chain `docs/chains/translate_reel.json`; nodes `speech_subs`, `screen_text`, `translate`, `burn_subtitles` | `wonhee/nodes/subs.py`, `analyze/speech.py` | See USAGE › Nodes and chains. |
| Look at footage | node `contact_sheet` (timestamped real frames, CPU) | `wonhee/analyze/contact.py` | Do this before trusting any event time you guessed. |
| Search your own footage by description | `uv run wonhee shots index <video>` then `shots search "bus at sunset"` | `wonhee/analyze/shots.py` (SigLIP2, GPU) | Take the GPU lock. |
| Instagram insights screenshots into a post-game analysis (numbers, rates, deltas, registry row) | `uv run wonhee postgame ingest <slug> shots... --posted DATE` (wonhee reads them; one ~$0.005 vision call, cached) or `postgame add file.json` (caller read them; `postgame schema`) · MCP `postgame_ingest` / `postgame_add` · node `postgame_read` · skill `.claude/skills/postgame-insights` | `wonhee/postgame.py`, `wonhee/nodes/postgame.py` | Refuses to write when the numbers contradict each other. Never writes PGA §3 (why it worked). No moeka needed. **Caveat:** the reader is checked on one reel's screenshots only (matched a manual read, 2026-11-16); it takes local file paths, not remote images; tabs cut off in a screenshot stay empty, not guessed. Spot-check the first few readings against the screenshots. |
| Have a vision model watch a video or listen to audio (what is happening, on-screen text, rough timeline) | moeka's `viewer` preset: `google/gemini-3.5-flash-lite` through OpenRouter, key in `/home/muk/projects/moeka/keys.env` (moeka has no direct Gemini key). Send a ~360 px copy as a `video_url` data URL, or audio as `input_audio`, with a fixed JSON question list; about $0.005 a clip | `data/stash/larp-drive/watch.py` (raw answers in `gemini/`) | Trust it for what and why, never for when: its timestamps drift between runs and it invents scenes. Get cut times with ffmpeg scene detection (`select='gt(scene,0.25)'`) and check them on a `contact_sheet`. moeka's own `view_media` samples 8 stills, so it cannot judge motion, pacing or speech. Method for picking the best take per subject (log, rubric, head-to-head, calibrate; no audio): [video-review](production/video-review.md). |
| Download a public Google Drive file or folder | `uv run wonhee download <drive-url> <dest>` · node `drive_download` | `wonhee/drive.py` | Drive only, not Instagram. |
| Scout trends from a request | `uv run wonhee scout` / `ask` / `go` | `wonhee/scout/` | Discovery by hashtag/Brave search, then fetch, analyse, shot list. |

Reference sets already grabbed and what they showed: [production/references.md](production/references.md),
[production/reel-study-2026-10-20.md](production/reel-study-2026-10-20.md). Our own results:
[production/projects/](production/projects/).

## Make or change media

| You want | Run | Code / doc |
|---|---|---|
| Follow a subject through a clip: mask video (white = subject) + box per frame, for text behind a person, a subject-only grade, a tracked blur or a sticker that follows | `uv run wonhee track clip.mp4 --prompt "person"` (or `--box x1,y1,x2,y2`) · MCP `track` | `wonhee/edit/track.py` (Grounding-DINO + SAM 2.1 video, GPU, ~12 fps at 1080p, 2.6 GB VRAM) |
| Put a person's real eyes and mouth on an object (talking fruit / mug), tracked on a handheld object clip, colour-blended, with a per-frame ledger | `uv run wonhee fruitface face.mp4 object.mp4 --box x1,y1,x2,y2 --ref 10.3 --obj-start 8.7 --obj-dur 3.3 --obj-speed 0.5` · MCP `fruitface` | `wonhee/edit/fruitface.py` (CPU: MediaPipe + OpenCV, ~2 fps at 1080x1920); how-to [production/fruitface.md](production/fruitface.md) |
| Depth map of a photo, or fake shallow depth of field | `uv run wonhee depth photo.jpg [--blur 1]` · MCP `depth` | `wonhee/analyze/depth.py` (Depth Anything V2 Small, 0.4 s warm, 0.4 GB VRAM) |
| A footage reel (the dayinlife shape): lots of raw phone clips into short captioned cards. Scan the footage tree (nested folders too), pace the cards to read time, match exposure, blur private screens, render, add key clicks, and turn missing shots into requests for Muk or the Muse | `uv run wonhee cut scan\|pace\|match\|screens\|render\|audio\|needs\|steady …` · MCP `cut` | `wonhee/edit/cut.py`, `wonhee/analyze/footage.py`; how-to [production/footage.md](production/footage.md) |
| "Day X of making Y": sync voice mic, iPad, face cam and laptop recordings by a 3-clap slate (within a frame), cut the talk down editorially, pick the angle per beat, list b-roll, write re-take requests, render a captioned 9:16 preview | `uv run wonhee dayx run making-<y>/day-<NN>` (or each step: `ingest\|sync\|transcribe\|cut\|angle\|source\|retakes\|render\|deliver`) · MCP `dayx` | `wonhee/edit/dayx.py`, `wonhee/analyze/sync.py`, `wonhee/analyze/session.py`; how-to and recording checklist [production/dayx.md](production/dayx.md) |
| A POV "me working on X" reel: a sped-up screen recording of the captioned work in the fitting tool (`scene`: `drawio` diagrams, `agents` orchestration dashboard, `profiler` memory profiler, `devtools` fixed-screen Chrome DevTools Memory + Performance monitor + Console, `rustide` IDE + terminal + flamegraph), cursor, typing, pan/zoom camera, synced keystrokes, stacked with face + band | `uv run wonhee worksim still spec.json s.png --at 0.5`, then `worksim reel spec.json OUTDIR --seconds 14 --tail 1.8 --caption "..."` (blank.mp4 + preview.mp4) · MCP `worksim` | `wonhee/edit/worksim/`, examples in `wonhee/edit/worksim/examples/`, [playbook](playbooks/codesweat.md) |
| Pull a palette from any picture and regrade a photo/clip into it; or the palette-pull demo reel (rings lift colours off a reference into a swatch strip, the clip wipes into each new grade) | `uv run wonhee recolor palette\|image\|video\|reel\|example ...` · MCP `recolor` | `wonhee/edit/recolor.py`, [production/recolor.md](production/recolor.md) |
| Per-shot effects on video: zoom blur, prism fringes, soft light, background darken/blur/grey behind a subject, on-camera flash, a key light (relight), any `filter` knob with living grain; and a proposer that measures a clip and renders the original beside four fitting looks for Muk to pick | `uv run wonhee cut looks clip.mp4 --at 1 --dur 3` · `uv run wonhee cut fx clip.mp4 --stack dreamy` · a shot's `"vfx"` stack in an edit · MCP `cut` | `wonhee/edit/vfx.py`; how-to [production/footage.md › Shot effects](production/footage.md) |
| Can every caption be read against what is behind it (light on light, a white dip, a bright window)? WCAG contrast per sampled frame, with the fix | `uv run wonhee cut legible preview.mp4 --ref blank.mp4`; automatic in every `cut beats` render (plan.json `legible`) · MCP `cut` | `wonhee/analyze/legible.py` |
| The beat grid of a song (BPM, first beat, kick/snare/hat hits, sections, the 1-3 impact kicks), and how far each cut of a reel lands from the beat | `uv run wonhee cut grid song.m4a [--at IN] [--src reel.mp4]`; in a beats spec `"beat": "auto"` · MCP `cut` | `wonhee/analyze/beatgrid.py` |
| Measure a cut against its golden (top motion, hook, loudness, typing hits: pass/warn/fail) | `uv run wonhee breakdown cut.mp4 --golden golden.mp4 --layout codesweat` · MCP `breakdown` | `wonhee/analyze/breakdown.py`, [spec](specs/2026-12-12-breakdown-design.md) |
| Break any reel (a reference, a golden, your draft) into a shot-by-shot VIDEO.md package agents read cheaply | `uv run wonhee breakdown reel.mp4 -o out/ [--layout codesweat]` | same |
| Study a reference reel (the standard procedure): Gemini watches it with sound at 10+ fps, every frame is measured, the two are reconciled with close-look sheets per event; names trend clips and reused footage | `uv run wonhee study URL_OR_FILE... [--fps 10] [--context "..."]` · MCP `study` (US$0.1-0.4 a reel) | `wonhee/analyze/study.py`, `watch.py`; [references/study-2026-12-13.md](references/study-2026-12-13.md) |
| Soak up a pile of inspo into cards (idea, aesthetic, edit, remake, audience) and a backlog of capabilities to build | `uv run wonhee sponge add PATHS_OR_URLS` · `sponge run [--max-usd 2] [--deep ID]` · `sponge rollup [--redo]` · MCP `sponge` (about 1 cent a reel, stills with notes free) | `wonhee/sponge.py`; [playbooks/sponge.md](playbooks/sponge.md) |
| Is our remake different enough from the source? | `uv run wonhee sponge check THEIRS.mp4 OURS.mp4` | `wonhee/sponge.py` `transform_check` |
| Find and download good pictures of named things, with provenance | `uv run wonhee collect "QUERY" ... [-n 4] [--shot URL]` · MCP `collect` | `wonhee/sources/collect.py` |
| Cover a talking clip with a picture for every named thing (cards, bands, splits, flashes, word captions) | `uv run wonhee illustrate run CLIP [--handle @you] [--look explainer] [--tiers "S,A,B"] [--cta 'Comment "MATH"']` (or `draft` / `fill` / `render`) · MCP `illustrate`; equations, plots, titles, tier boards, any spot/size/tilt per cue in plan.json | `wonhee/edit/illustrate.py`, `wonhee/illustrate_plan.py` |
| Measure every frame of a reel (dips with up/hold/down, jump cuts, overlays, reuse, cadence), no model | `uv run wonhee breakdown reel.mp4 --full -o out/` · MCP `breakdown(full=True)` | `wonhee/analyze/ledger.py` |
| Join clips with dips to white/black (frame-exact up/hold/down) and swap captions only under the colour, vignette over the white | node `dip_chain`; engine `wonhee.edit.montage.dipchain.render` | `edit/montage/transitions.Dip`, `DIP_PRESETS` |
| Pull up what Muk said before (his past chats and Paperclip comments) | `uv run wonhee history show --grep "caption|band"` · MCP `history` | [taste/README.md](taste/README.md) |
| A styled reel from a talking clip | `uv run wonhee reel clip.mp4 --style <name>` (`reel styles` lists them) | [production/reels.md](production/reels.md) |
| Key out a plain wall, put a backdrop behind a person | node `chroma_key` | `wonhee/edit/chroma.py`, [USAGE › Chroma key](USAGE.md#chroma-key-no-real-green-screen-needed) |
| Put a title behind the person in a video (they walk in front of the text; optional over-then-behind reveal) | `uv run wonhee node run text_behind --in video=take.mp4 --param text="..." [--param front_until=2.0]` | node `text_behind`, `wonhee/edit/textbehind.py`, [USAGE › Text behind you](USAGE.md#text-behind-you) |
| Colour grade video or photo | nodes `look`, `look_image`; `wonhee filter list\|apply\|make`; `wonhee vibe <photos> --like <refs>` | `wonhee/nodes/look.py`, `wonhee/filterstore.py`, [production/photo-looks.md](production/photo-looks.md). Filters export to .cube. |
| Clean or measure audio (-14 LUFS, denoise, voice isolation) | `uv run wonhee audio <clip> [--check] [--isolate]` | `wonhee/edit/` audio, nodes `audio_check`, `audio_clean` |
| Text/captions on photo or video | nodes `text_image`, `text_video`, `compose_video`, `burn_subtitles` | `wonhee/nodes/text.py`, `compose.py` |
| Layouts, collage, carousel, poster | nodes `compose`, `carousel`, `poster`, `grid_plan` | [USAGE › Layouts](USAGE.md#layouts-meme-frame-sticker-frame-collage-pop-art) |
| Transitions, montage, sound effects | nodes `join_videos`, `video_fx`, `montage`, `sfx` | `wonhee/nodes/montage.py` |
| A subject as a grid of text glyphs (red-on-black terminal look) with a motion smear, still or video | `uv run python -m wonhee.art render dots-glyph --source img --palette hue:18:dark:analogous`; video `uv run python -m wonhee.art.glyphvideo in.mp4 out.mp4` | `wonhee/art/glyphkit.py`, [art/dots.md](art/dots.md#glyph-grid-wonheeartglyphkitpy-effect-dots-glyph-video-python--m-wonheeartglyphvideo) |
| Image effects, backdrops, covers (200+) | `uv run python -m wonhee.art list` | [ART.md](ART.md) |
| Pictures from data (dependency graph, treemap, commit heatmap) | `uv run wonhee viz ...`, then `publish muksite` | [USAGE › viz](USAGE.md#pictures-from-data-viz-and-publishing-to-muksite) |
| A 2048 game with pictures (no smile to biggest smile) played by a bot, as a 7 s 9:16 video | `uv run wonhee picmerge [--series DIR] [--levels 11] [--seed 0] [--seconds 7]` · MCP `picmerge` | `wonhee/edit/picmerge/`; writes `data/picmerge/<date>/picmerge-<seed>.mp4` + `game.json`. The video is a replay of the bot's move log, not a human; a full game is ~1000 moves, about 10-20 s to play, and is skipped through to fit the length (`--levels 7` is a short, readable game) |
| A meme in the year-end music recap story layout (round or square picture, labels, top-5 lists, top songs with pictures, top artist card, caption label), PNG or looping video | `uv run wonhee wrapped --example profile|stats|songs|artist > card.json`, edit, then `uv run wonhee wrapped card.json [--video]` · MCP `wrapped` | `wonhee/edit/wrapped.py`, [spec](specs/2026-12-02-wrapped-cards.md); writes `out/` beside the spec; keep each set as `data/wrapped/sets/<date>-<slug>/` (specs, `assets/`, `out/`) |
| Carousel slides in the board format (big title in the middle, tilted cards with captions: photos, dark charts, code windows, chat prompt, stats panel, toggles, big numbers) in four looks: `elegant`, `chaos`, `y2k`, `techpunk`; measured layout check per slide | `uv run wonhee board --example elegant > deck.json`, edit, then `uv run wonhee board deck.json [--style chaos]` · MCP `board` | `wonhee/edit/board.py`, [playbook](playbooks/board.md); writes `out/` (PNGs, sheet.png, check.json) beside the deck |
| GitHub repo card set | `wonhee slop pick` / `slop render` | `.claude/skills/github-slop/SKILL.md` |
| Frame a mundane task as a professional moment | `uv run wonhee larp "<task>" [--video PATH]` | `wonhee/nodes/larp.py` |
| Any single node or a chain | `uv run wonhee node run <name>` / `chain run` · MCP `node_run` | [USAGE › Nodes and chains](USAGE.md#nodes-and-chains) |
| Copy a result out | `uv run wonhee export <ref> <dir>` | |

## Not in git yet (find it before you rebuild it)

Tooling under gitignored `data/` is easy to lose (the ER reel's `fake_drawio.py` / `spy_audio.py` were, until they
became `wonhee worksim`). The plane skit:

- `data/plane/tools/render_skit.py`: spec-driven short-form renderer (per-segment speed, boomerang, word-timed captions,
  `fx` list, `ig` caption style, loop-friendly output). Usage in `data/plane/RESUME.md`.
- `data/plane/tools/check_timing.py`: caption vs voice timing check.
- `data/plane/voice/` (Kokoro voice build, whisper word timing, `treat.sh`), `data/plane/PLAYBOOK.md` and `REPORT.md`
  (process lessons), `data/plane/cells/BRIEF.md` + `slot.sh` (parallel cell agents with a render cap).
- `data/lastday-project/cuts/`: `keytype.py` (synthetic loud typing audio, `keytype.py out.wav seconds [seed]`), `seam.py` (nudges hard cuts to the least visible frame pair), `build_v2.py` (terminal + webcam + caption bar, measured loudness), notes in `data/lastday-project/notes/RESUME.md`.
- `data/stash/larp-drive/build_cut_v6.py`: cut of a Story screen recording (owner's own Story, UI kept): linear stepping, jump from 3/4 back to 1/3 and replay, speed ramp, real re-encode degradation (1080 to 216 px wide). Knobs at the top of the file; v1 to v5 kept for the earlier variants. See [production/projects/2026-11-10-pretending-swe-story.md](production/projects/2026-11-10-pretending-swe-story.md) (local note).

Moving the renderer into `wonhee/edit/` as a proper node (with tests) needs an owner decision (M lane): see the drift
row in DESIGN.md.

## Rules that save time

- **Search before building**: `uv run wonhee --help`, `uv run wonhee node list`, `grep -ri <word> docs wonhee`.
- **Grabbed once means stored**: ask the DB (`wonhee inspire <id>`, `wonhee show run <id>`) before grabbing again;
  each grab is a paid Apify call.
- **GPU work holds the lock** (AGENTS.md).
- **Write the beat table first** for any short video, and ship the simplest cut first
  ([plane skit note](production/projects/2026-11-09-plane-skit.md)).
