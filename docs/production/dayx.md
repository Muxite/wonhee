# "Day X of making Y": multi-device auto-edit (`wonhee dayx`)

Muk, 2026-12-13: "I will likely just be using all the devices as I explain my thoughts and what I'm doing and what
I'm making, and the editor handles the rest." He records a voice mic, an iPad screen recording, a face cam and a
laptop screen recording at once; `wonhee dayx` syncs them, cuts his talk down editorially, picks the angle for each
moment, lists extra footage, and writes re-take requests when a part is weak. Engines:
`wonhee/analyze/sync.py` (clap + GCC-PHAT), `wonhee/analyze/session.py` (devices, takes, activity),
`wonhee/edit/dayx.py` (plan, angle, retakes, compose); the cards are drawn by the `cut` engine (same captions and
look machinery as dayinlife, [footage.md](footage.md)).

## How to record (one page for Muk)

**Folder.** On Drive: `content/making-<what>/day-<NN>/` (for example `making-a-synth/day-03`). Drop the raw files in
flat. Name them `voice`, `ipad`, `face`, `laptop` with any extension (`voice.m4a`, `ipad.mov`, `face.mp4`,
`laptop.mp4`). A second take of everything: `voice-2`, `face-2`, ... Names that don't match are guessed (audio only =
voice; screen-like and 4:3 or portrait = iPad; screen-like and 16:9 = laptop; camera = face) and marked `?` for you
to check.

**Every device records sound.** iPad: Control Centre, long-press screen recording, Microphone ON. Laptop: the screen
recorder with the mic on. Face cam: normal video. Voice mic: 15-20 cm from your mouth. The sound is how the devices
get lined up, so a muted device can't be synced.

**Start (the clapper).**
1. Start all four devices (any order, any delay).
2. Where the face cam sees your hands: **three sharp claps, about one second apart** (clap - clap - clap).
3. Say **"day 3, take 1"**, wait a beat, then start talking.

**While you talk.** Use the devices as you explain: draw on the iPad when you talk about the plan, show the code
when you talk about code. Talk in short sentences. If you fluff a line, just say it again: the editor keeps the
better one. Say a punchy one-liner early (the hook) and what you're making today.

**End (optional, helps long sessions).** Three claps again before you stop the devices. Over 10 minutes this lets
Wonhee correct the clocks drifting apart.

**Framing.** Face cam at eye level, chest-up, eyes on the upper third, light in front of you (lamp or window), never
behind. Screens: the window you talk about full screen, a bigger font than usual.

**Re-takes.** `dayx_retakes.md` in the same folder says, per re-take: the exact line to say, which devices, framing,
what to show. Record it the same way but slate it **"day 3, retake 2"** (three claps first) and name the files
`retake-2-voice.m4a`, `retake-2-face.mp4`, ... Drop them in the same folder; the next run slots them in.

## Run it

```bash
uv run wonhee dayx run making-a-synth/day-03     # Drive path: pulled to data/projects/making-a-synth/day-03
uv run wonhee dayx run /path/to/day-03           # or a local folder
uv run wonhee dayx deliver making-a-synth/day-03 # push the outputs back next to the recordings (dayx_v<N>_*)
```

`run` = ingest, sync, transcribe, cut, angle, retakes, source, render. Each is also its own action (`wonhee dayx sync
<folder>`), and MCP `dayx` takes the same arguments. Outputs, all in the day folder (inputs and outputs together):

| File | What |
|---|---|
| `dayx_session.json` | every file: role, take, probe, sync offset / rate / confidence. Fix a wrong guess here: set `role` / `take` and `"fixed": true` |
| `dayx_sync_take<N>.mp4`, `dayx_sync_retake<N>.mp4` | 2x2 check of ~10 s around the claps, each device with its own waveform: the clap spikes line up when it's in sync |
| `dayx_transcript.json` | words with times, per take (voice clock) |
| `dayx_plan.json` | the edit: beats (hook, what, progress, problem, payoff, next), their lines, caption, pieces, layout and why; retakes. Edit a caption or set `"layout": "stack:ipad", "layout_fixed": true` and re-run `render` |
| `dayx_retakes.md` | the re-take sheet |
| `dayx_broll.md` | extra footage per beat: covered by your indexed footage (`--search`), else asked, plus stock search links |
| `dayx_day<NN>_v1.mp4`, `_preview.mp4`, `_contact.jpg` | the cut, 9:16, centred captions, one look |

Options: `--no-llm` (keep every clean line in order, no model), `--fresh` (re-plan; otherwise an existing plan is
kept and recorded retakes are slotted in), `--seconds 30-60` (target speech length), `--max-usd` (default the
US$1 cost cap; one plan costs about US$0.002-0.003 on the default model), `--search` (shot search over indexed
footage; hold the GPU lock), `--force` (re-sync).

## How it works

**Sync.** The voice mic is the clock. In each device's audio, a clap is a peak in the >1.5 kHz band that rises 12 dB
within 15 ms, falls 6 dB within 150 ms, and is 6 dB louder than the loudest 0.5% of the recording; three of them
0.35-1.6 s apart, evenly spaced, are the slate. The earliest such triplet in each track gives a coarse offset when
the rhythms match (±30 ms per gap), then GCC-PHAT (150 Hz-5 kHz, beta 0.8) over a 6 s window refines it to a fraction
of a millisecond. No clap: GCC-PHAT over the first 5 minutes. Drift: the end clap if both tracks have one, else an
8 s window near the end, used only when its peak is clear (peak-to-sidelobe ≥ 3). Mapping per device:
`device_t = offset + rate * voice_t`. Confidence 0-1 from the peak strength, the clap, and the two agreeing.

**Cut.** Words are split into lines at sentence ends and pauses over 0.7 s; fillers, restarts, cut-off lines,
repeats and the slate are flagged. The editor model (wonhee's LLM, `dayx_plan` schema) picks and reorders lines into
beats with an editorial caption, a `look_at` and b-roll queries, and may ask for up to 3 retakes. Inside each line,
fillers are cut out and pauses over 0.35 s closed, so a beat is a list of voice-clock pieces.

**Angle.** Per beat, from the devices that cover it: cue words (draw / write / sketch -> iPad; code / test / run /
app -> laptop), screen activity (frame-difference motion at 2 fps), face presence (YuNet on the face cam) and the
editor's `look_at`. The hook goes to the face. A screen with the face in view becomes `stack:<screen>` (screen top
at full width, at most 1000 px; face below; the caption at the seam). Also `pip:<screen>` (screen full, face
inset). A beat no device covers gets no picture and a b-roll ask.

**Retakes.** The editor's asks, plus measured ones: a story beat nobody said (hook, what, progress or problem,
payoff or next), a hook longer than 3.5 s, a beat over 14 s, fillers or restarts in a beat, the face out of frame
over half the beat, a face cam much darker or brighter than the rest of the session (a whole dark session is a note,
not a retake). At most 5 open.

**Render.** Each beat is pre-composed into one 1080x1920 clip (device trims at synced times, drift-stretched, the
voice track at about -16 LUFS with 5 ms fades at each join), then `cut` renders the cards: `match_exposure` on
cards that show the face, one look (`clean`), the caption typed on, hard cuts, preview and contact sheet.

## Measured (2026-12-13, synthetic session)

`scripts/dayx_synth.py` builds a session with known offsets from a real talking clip (Muk's midnight-waterloo raw,
44 s) and two screen recordings: three claps, the talk, an end clap; each device with its own mic colour and noise
floor, started at a different moment, the laptop's clock 800 ppm fast. `scripts/dayx_synth.py --check <folder>`
compares `dayx_session.json` with the truth:

| device | true offset | found | error | confidence |
|---|---|---|---|---|
| face | -0.6000 s | -0.6000 s | +0.01 ms | 1.00 |
| ipad | +0.3000 s | +0.3000 s | +0.02 ms | 1.00 |
| laptop (800 ppm drift) | -0.9007 s | -0.9008 s | -0.04 ms (+1.5 ms at the end) | 0.74 |

Worst error 1.5 ms = 0.05 frame at 30 fps. A recorded retake (`retake-1-voice.wav` + `retake-1-face.mp4`, its own
claps) synced at -0.3000 s against its own voice (exact) and replaced beat 1 on the next `cut`, caption kept. Sync of the four files took 5 s; the whole run on that 52 s session
(ingest 7 s, sync 5 s, Whisper 4 s, plan 15 s, render 77 s) about 2 minutes. `tests/test_dayx_sync.py` covers the
engine (offsets within 1 ms, no-clap fallback within 2 ms, drift by end clap and by window); `tests/test_dayx.py`
runs a tiny session end to end with a fake transcriber and model.

## Studio rig sessions (`dayx rig`, 2026-12-20)

For the fastest-agent series (Drive `content/stage/fastest-agent/SERIES.md`) filmed in the automax studio rig. The
day folder (`content/series/fastest-agent/day-NN/`) holds `term*.cast`, `telemetry.jsonl`, `board.mp4` + stills,
`redaction.json`, `session.json`, no camera files yet. Everything is on the session clock, not the clap.

```
uv run wonhee dayx rig ~/drive/content/series/fastest-agent/day-00-dryrun --hook "I'M 19. MY AGENT ..."
```

- **Leak gate (fails closed).** A cast is used only if `redaction.json` says `clean`, the cast is listed and has an
  empty residual, `canary-test.json` (if present) says `PASS`, and our own scan of the stream and every screen state
  finds no canary or secret shape. The board needs `board-text.txt` re-scanned clean and a measured timecode error
  <= 0.5 s. Captions taken from typed commands must also be on a gated cast's screen; refusal reasons are fixed text.
- **Sync.** Cast t=0 = the rig's measured start (not asciinema's whole-second header); a cast with no measurement or
  an error over 0.5 s is refused. Then each logged command's own text is found in the stream and its Enter is timed
  against the preexec `t`: any error over 0.5 s refuses the cast. Board frame i = t0 + i/fps.
- **Plan** (`dayx_rig_plan_vN.json`, editable): the SERIES.md s3 beats. hook (the brief's line) and intro and
  concept (the first `ask`, at 2x) on the terminal lane; receipt = the timing waterfall (or the scoreboard drawn from
  the logged row); tonight = the agents board at the overnight command.
- **Layout:** banner "Day N | fastest agent on one GPU", scoreboard chip top-right from logged `scoreboard` rows
  only (else `receipt needed`), captions centred, terminal drawn crisp at 1080 width (80 columns).
- **Measured on day-00-dryrun:** term1 cast start error 0.001 s; command Enter vs preexec max 0.001 s over 23
  commands (6 masked commands not matched); term2 refused (no sync measurement); render of the 40 s preview ~1 min.
- **Rough:** no voice, face cam or iPad lanes yet (the dryrun had none); board inserts are section crops at board
  scale (small text); the plan picks moments by command regex, not by story; no music.

## Not built yet

- Muk's real recordings: nothing has been shot this way yet. The thresholds (clap loudness, cue words, the 0.5
  face share) are from synthetic and old footage; tune on the first real day.
- B-roll is listed and searched, not inserted: the cut shows device footage only.
- Word-timed big subtitles (footage.md lesson 4) and per-piece angle changes inside a beat.
- The render is the dayinlife one (`preset slow`, CRF 16): about 2.5x real time here.

## Series review and pack (`wonhee series`, 2026-12-20)

`wonhee series review <day folder>/dayx_rig_preview_vN.mp4` checks a Day N cut and writes
`dayx_rig_preview_vN.review.md` (+ `.json`) beside it. Receipts and leak are strict (exit 1, no pack); hook,
length, safe-area captions and banner/chip are listed fixes. Numbers are receipted by the gains ledger named in
`series.json` (a row counts once `studio reveal ROW --ep N` has marked it `day N`, or when its factor/verdict
says baseline/reference), by set-named scoreboard rows in the session, by `facts` in series.json, or by a caption
that equals a logged command / `studio overnight` / `studio tomorrow` row. `wonhee series pack <cut>` then writes
the ready-to-post folder under `ready_root`. The review OCRs at 5 fps (about 1-2 min for a 40 s cut on jifan).
