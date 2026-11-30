# Find the tool (index of what wonhee already does)

Read this before building anything. Most things you want already exist: a CLI command, an MCP tool, a node or an
engine function. This page says which, and where the code lives. It points at the deeper docs and does not repeat them.
To list live capability: `uv run wonhee --help`, `uv run wonhee node list`, `uv run python -m wonhee.art list`.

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
| A styled reel from a talking clip | `uv run wonhee reel clip.mp4 --style <name>` (`reel styles` lists them) | [production/reels.md](production/reels.md) |
| Beat grid, pre-drop gap and drop of a sound (cut times from the waveform, never from a vision model) | `uv run wonhee beats <file> [--window A B] [--bpm N]` · MCP `beats` | `wonhee/analyze/beats.py`; writes `.beats.json` + a `.beats.png` strip to check by eye |
| Check a render before anyone watches it: 1080x1920/fps/length/codec, black (a black last frame flashes at the loop), frozen and silent stretches, loudness, loop seam, text in IG safe zones | `uv run wonhee check <video>` · MCP `check_reel` | `wonhee/review/gates.py`; thresholds from ffmpeg-skill (MIT, docs/THIRD_PARTY.md); FAIL = fix before sending |
| Write or check a caption in the owner's voice (rules mined from their corrections) | `uv run wonhee voice show` · `wonhee voice check "..." [--kind skit]` · MCP `voice_rules`, `voice_check` | [production/voice.md](production/voice.md); add each new correction there |
| Many ideas for a topic, ranked against the owner's voice and past results (the "make the best 50%" ask) | `uv run wonhee ideas "<topic>" [--n 24 --top 5 --model <id>]` · MCP `ideas` | `wonhee/review/ideas.py`; paid, about $0.01 on the default model; pick with `joke new <folder> --idea ideas.json:N` |
| Agree the joke before building (premise, twist, where it lands, footage, caption, sound) | `uv run wonhee joke new <post folder> --fields '{...}'` · `joke check` · `joke show` · MCP `joke_card` | `wonhee/review/joke.py`; build after the owner's OK (`approved`) |
| A meme, sound or reaction you used before, with the moment that matters (drop at +0.12 s) | `uv run wonhee clip list` · `clip search "arms up drop"` · `clip add <file> --name n --kind meme --anchor drop` · MCP `clip_search`, `clip_add` | `wonhee/db/repo/library.py`; files in `data/library/` (never git); in a timeline: `"lib:n"`, `"lib:n@anchor-0.12"` |
| What is in a source before cutting it: scene cuts, still and busy stretches, where the face is, whether the end matches the start, beats and drop | `uv run wonhee atlas <file> [--no-faces]` · MCP `atlas` | `wonhee/analyze/atlas.py`; $0, cached by content hash in `data/atlas/` |
| Everything the owner needs to judge a draft in one look: frames at every cut and caption change, the loop pair, checks, the viewer's read, a reply template | `uv run wonhee packet <draft> [--watch] [--intended "..."]` · MCP `review_packet` | `wonhee/review/packet.py`; send `<stem>.packet.png` + `.md` with the draft |
| Dry-run a timeline spec: resolved times + the ffmpeg command, nothing rendered | `uv run wonhee make timeline spec.json --plan` · MCP `make_reel(plan=true)` | `wonhee/edit/edl.py` |
| Where a take loops seamlessly (end frame matches start, still around the seam) | `uv run wonhee loop <video> --length 12` · MCP `loop` | `wonhee/analyze/loops.py`; pixels only; seam under ~0.02 is invisible. ER face: 0.051 -> 0.012 |
| A first-time viewer's read of a draft before it goes to the owner (the joke it gets, readability, dead stretches, the loop, one fix) | `uv run wonhee watch <draft> [--intended "..."]` · MCP `watch` | `wonhee/review/viewer.py`; gemini flash-lite, ~$0.001 for 12 s; trust what and why, check any timing on a contact sheet |
| Where a native Instagram caption goes, Classic or Modern, which label mode, plus a preview | `uv run wonhee caption <video> --text "..." [--preview]` · MCP `caption` | `wonhee/edit/igtext.py`; the owner types the text in the app; warns when the subject fills the frame |
| A whole reel of a known kind from a short spec (switch-cut to a meme; list on the beat, static or payoff) | `uv run wonhee make list` · `wonhee make <kind>` (its README) · `wonhee make <kind> spec.json [--final]` · MCP `make_reel` | `wonhee/formats/<kind>/`, renderer `wonhee/edit/edl.py`; no footage yet = placeholder cards (a storyboard) |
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
| GitHub repo card set | `wonhee slop pick` / `slop render` | `.claude/skills/github-slop/SKILL.md` |
| Frame a mundane task as a professional moment | `uv run wonhee larp "<task>" [--video PATH]` | `wonhee/nodes/larp.py` |
| Any single node or a chain | `uv run wonhee node run <name>` / `chain run` · MCP `node_run` | [USAGE › Nodes and chains](USAGE.md#nodes-and-chains) |
| Copy a result out | `uv run wonhee export <ref> <dir>` | |

## Not in git yet (find it before you rebuild it)

Tooling under gitignored `data/` is easy to lose. The plane skit:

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
