# Footage reels: how to make one (the dayinlife method)

The dayinlife reel ([Instagram](https://www.instagram.com/reel/DgxfEmWoNtC/), posted 2026-12-10, v14, 50.5 s) beat
our other posts: about 5k viewers and 20 follows. Muk: "this is what we want". This page is how to make the next one
with `wonhee cut`. The plan and the phases still to build are in
[plans/2026-12-13-footage-editing.md](../plans/2026-12-13-footage-editing.md); the project that taught all of it is
`data/projects/2026-12-03-dayinlife/` (read its `STATUS.md` and `work/v8_method.md`).

## The project layout

```
data/projects/<date>-<slug>/
  STATUS.md            what it is, the current version, how to re-render (the hand-off)
  broll/               raw clips from Drive, untouched; nested folders kept as they are on Drive
  work/edit.json       THE edit (one per version: work/v15/edit.json …)
  work/pre/            screens pre-cut with blur (cut screens)
  outputs/vN/          <name>_vN.mp4, _preview.mp4, _contact.jpg, _clicks.mp4, NOTES.md
```

Drive mirrors it: footage under `content/<slug>/` (read-only to us, sub-folders allowed), renders under
`content/<slug>/outputs/vN/` and never deeper. Use `scripts/drive_safe.py` only:

```bash
scripts/drive_safe.py pull <slug> data/projects/<date>-<slug>/broll --all   # nested folders too, outputs/ skipped
scripts/drive_safe.py push data/projects/<date>-<slug>/outputs/v3 <slug>/outputs/v3
```

## The loop

1. **Scan** what was shot: `wonhee cut scan broll/` writes `broll/footage.json` and prints one row per clip in
   shooting order: real start time (Samsung names are local, Pixel names are UTC), duration, rotation, fps, mean
   luma, sharpness, change, and flags (dark, soft, very busy, dead spans). Rescans read only new clips.
2. **Script before you build** ([playbooks/storyboard.md](../playbooks/storyboard.md)): time, shot, line per
   card. The lines are editorial, not a transcript: one fact per card, Muk's own facts (never invent anything about
   his work), plain words, no hype ("Using AI to build AI to build AI" read as cringe), at most about three light jokes.
   Muk sees the script first.
3. **Find what's missing.** List each component a beat wants in `edit.json › needs` (`want`, `kind` film or
   visual, `framing`, `seconds`, `why`). `wonhee cut needs work/edit.json [--search]` says which ones the footage
   covers (SigLIP shot search; index clips with `wonhee shots index` and hold the GPU lock) and writes the rest as
   one shot request for Muk ("If you could add 1 clip of …, framed …, about 2 s, it would …") and questions for the
   Muse consultant (screen recordings, archive or licensed visuals). Send Muk the shot requests in one message.
4. **Pace.** `wonhee cut pace work/edit.json` fails any card a viewer can't read: the line must be fully up
   for 0.6 s + words / 3.2 after the type-on, ≤ 14 words, ≤ 2 shots. `--fit --slack 0.7` tightens long cards by
   speeding the whole shot up (Muk, v13: "I'd rather play a longer video made into a sped-up clip than a regular-speed
   cut out of the same longer video"). Cards run 2 to 5 s; dayinlife ended at 16 cards in 50 s.
5. **Exposure, then one look.** `wonhee cut match work/edit.json --keep <dark closer>` sets each shot's gamma toward
   the same mean luma; then ONE look for the whole reel in `style.looks` (Filter knobs as in `wonhee filter`, plus
   texture: sharpen 0.35, vignette PI/7, no grain, no bloom, which is what shipped). Dark clips get `"enh":
   ["nlmeans"]`, banded skies `"deband"`.
6. **Private screens.** Every screen with internal names gets a `pre` entry (blur rect, sigma, keeps for the one line
   that is the joke, tracked); `wonhee cut screens work/edit.json`, then use `"src": "pre/<name>.mp4"`.
7. **Render** `wonhee cut render work/edit.json` (`--only 3 7` redoes just those cards), then sound:
   `wonhee cut audio work/edit.json --src outputs/vN/x_vN.mp4 --dst outputs/vN/x_vN_clicks.mp4` (low rounded keys
   under each type-on, ambient lifted, no loudness normalisation; Muk adds music in Instagram).
8. **Check in motion** against the last good cut: `wonhee breakdown new.mp4 --golden old.mp4`, watch the
   side-by-side. Stills don't judge anything that moves.
9. **Review with Muk:** the preview, the contact sheet and the beat list (time, line, clip, speed, seconds) in one
   message with at most two questions, each with a default. Gemini persona reviews are a second opinion: check every
   claim against frames, and never let one overrule a line Muk wrote.

## Caption display (what shipped)

Figtree, the time typed first (67 px, bold) then the line (57 px), white with a soft shadow (0.9, radius 7), no box,
centred at y 520 of 1920. A soft 0.35 box only on busy or bright backgrounds (screens, sky). Type-on 0.6 s.

## Measured

- **Lossless check (2026-12-13):** the v14 edit rendered by `wonhee cut` against the delivered v14: see the plan's
  result section.
- **Reference pacing** (`wonhee breakdown`, shots / seconds): ours 22 / 50.7; references Muk sent on 2026-12-13:
  stay-home vlog 50 / 79.2, Jensen explainer 61 / 75.9, cafe clip 7 / 19.8, others 6-10 shots in 12-16 s. The long
  references cut about twice as often as we did (1.3-1.6 s a shot vs 2.3 s) and pull in outside visuals (news,
  interviews, archive), which is why `cut needs` exists.

## Subtitle management: lessons from a reference (content 123, 2026-12-13)

Muk sent [@celfstudies' Tokyo day-in-the-life](https://www.instagram.com/reel/DgPh_4EgYj-/) (5.9M plays, 18.7 s, 13
shots): "beyond what I'm expecting, but there are things to learn … intelligently spacing or editing or choosing what
is on screen at a given moment is important for comprehension." Read at 4 frames a second; what it does with words:

1. **Words have fixed homes.** A brand line ("vlog / day in my life ★") sits top-left for the whole reel; the time
   and a label sit right-aligned on the right, at the same height on every beat. The eye never searches, so it
   reads the picture and still catches every label.
2. **Labels, not sentences.** Every beat label is 1 to 3 words: "Get Ready", "Breakfast", "Train", "Shop, Shop,
   Shop", "DINNER", "Editing 🍵", "Pass Out". The time does half the work.
3. **Text is decoupled from the cut.** A label stays up for about 3 s while 2 to 4 shots cut under it (1.4 s a
   shot). "TOKYO" builds letter by letter across four shots. Because the words don't reset at each cut, the shots
   can be far faster than a sentence could be read.
4. **Spoken words are shown big, one or two at a time, timed to the voice** ("DOMAIN", "EXPANSION"), and placed
   behind the speaker so the face stays clear. Only the words that carry the line are shown.
5. **Text never covers the subject.** Corners for the running labels; behind the person for big words; the middle
   stays the picture's.
6. **The text system closes the reel:** the brand and label pair turns into "good ★ night" on the last shot.
7. Picture moves worth learning (P3): white cut-out wipes of the subject between shots, photos popping in over a
   shot, a picture framed between the fingers, a sped-up lock-off of food disappearing.

**Default stays the centred typed caption** (Muk, 2026-12-13: "center is default"); the corner layout is an option a reel picks on purpose.

What changed in the toolkit: `style.layout = "hud"` draws lesson 1 (brand line left, time and label right, inside
the IG safe zone), and the pace gate for it allows 3 words and 6 shots a card (lessons 2 and 3). Demo: the v14 cut
with corner labels, `outputs/v14-hud/` (same shots, only the words changed; compare with v14 side by side).
Still to build: word-timed big subtitles behind the speaker for talking clips (lesson 4, uses `speech_subs` word
times and the `text_behind` mask), a label that spans several cards (lesson 3 beyond one card), and the closing
transform (lesson 6).
