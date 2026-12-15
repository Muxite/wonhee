# "Every named thing gets a picture": the reel Muk picked (2026-12-15)

Source: `VID_20261215_112201_527.mp4` in Drive `images/aesth` (a screen recording of an Instagram reel by
@archieauburn about the aresluna.org UI style-guide archive). 34.5 s, 1080x1920, 30 fps, voice + music.
Muk: "this is the kind of automated editing we might want (tho we want to do better and have better variety)".

Method: Claude read 5 fps contact sheets (every 0.2 s, 172 frames, `data/projects/2026-12-15-sponge/hero/`), agy
(Gemini) watched the file with sound for the audio and pacing, faster-whisper gave the word times. agy's cut times are
~1 s coarse (it samples about 1 fps); the times below are from the 0.2 s sheets.

## Ledger (0.2 s)

| s | picture | layout | caption |
|---|---|---|---|
| 0.0-1.8 | him talking (handheld selfie, wired earbuds as mic) | **card**: a white-bordered collage of old UI screenshots over the lower 45% | hook style: bold rounded sans, pale blue with a dark outline, 2-word chunks ("this project", "assembles design") |
| 1.8-3.3 | same take | the card swaps to a scanned Apple Lisa manual page, a 2nd card **stacks** on it at 2.6 s, a 3rd at 3.0 s | "for literally all", "historical UIs" |
| 3.4-4.1 | him, no card | face | style switch: big condensed editorial serif, white, soft shadow, ~57% height, **one word at a time** ("let's", "closely") |
| 4.2-5.6 | phone footage of the UI collage on a laptop | **band**: 16:9 picture on black, slow drift | "Ares", "Luna", "UI", "collection" |
| 5.8-8.9 | handheld laptop shots of the site (dark mode), cursor scrolling the table of contents | **full**, handheld | "was just published around a week ago", "scope", "here is mindblowing" |
| 9.0-11.1 | Apple HIG page, coloured icon tiles | full, handheld push | "you've probably heard about the Apple Human Interface Guidelines" |
| 11.2-13.0 | PDF pages: bubble level, rotary-dial iPhone | full | "same", "for", "literally every UI throughout" |
| 13.0-13.8 | Windows XP guidelines page | full | "the history" |
| 13.8-14.3 | NeXT cube logo | full | "earliest", "Apple", "Lisa" |
| 14.4-15.3 | Palm OS manual ("How can a gorilla learn to fly?") | full | "BlackBerry" |
| 15.4-17.9 | Macintosh page, Nokia, Symbian pages | full | "Nokia", "and", "IBM", "operational systems all the way" |
| 18.2 | 1 white frame | flash | "contemporary" |
| 18.4-19.4 | colourful app-icon collage | **stack** of 3 pictures popping in (iOS, iPad HIG, Windows Mobile) | "iOS", "Windows", "and many" |
| 19.6-21.0 | the opening collage again | band | "more", "can", "just", "browse", "them", "inspiration" |
| 21.2-22.2 | Aqua chapter page | full | "download", "any", "the ZIP" |
| 22.4-23.2 | Nokia consistency page | band | "archives", "help you build" |
| 23.4-24.7 | a retro "Snowy" app on the laptop | full | "retro apps in the style" |
| 24.8-26.3 | him again, new outfit, new room | face | "was created by a former designer" |
| 26.4-27.1 | him + a dark panel with 3 portraits and "this guy" | **credit** | "Figma", "and", "Google" |
| 28.0-28.7 | the book *Shift Happens* held to camera | band | "Shift", "Happens", "it's completely" |
| 28.8-30.3 | him, peace sign | face | "free", "so definitely check it out" |
| 30.4-34.5 | last frame dimmed to ~35% | **end card**: Instagram glyph animating colour + handle | last word stays faint |

## What the numbers say

- The speaker is on screen ~35% of the reel. Everything else is proof: every product, company, person and book he
  names is on screen within a frame or two of the word.
- 30+ picture changes in 30 s; list runs ("Apple, Lisa, BlackBerry, Nokia, IBM") cut every 0.4-0.8 s, explanations
  hold 1.5-2.4 s.
- Two caption styles only: the hook (sans, 2 words, over a card) and the body (serif, 1 word). No emoji, no colour
  words.
- Hard cuts. One white flash. Music bed ~118 BPM under the voice (agy), no sound effects.
- Most of the pictures are phone footage of a laptop screen, not clean screenshots: the drift and moiré are part of
  the look ("I am showing you the real thing").

## What Wonhee built from it

- `wonhee collect` (`wonhee/sources/collect.py`): free image search + page screenshots, ranked, with provenance.
- `wonhee illustrate` (`wonhee/edit/illustrate.py`, `wonhee/illustrate_plan.py`): transcript -> cues (the free intern
  picks the words) -> pictures -> card / stack / band / full / credit / flash / end card, serif one-word captions and a
  sans hook. It adds what Muk asked for: **split** and **pip** layouts, per-cue motion, and a variety rule (never the
  same layout three times running, the hook always keeps the face).

## Doing it better (agy's list, kept where it holds up)

1. Match every name to its own picture 1:1 (the reel shows Palm OS while saying "BlackBerry"). `illustrate` cues on
   the exact word, so this is the default.
2. Quiet era-matched UI sounds under a few cuts (a Mac click, an XP chime) instead of no sound effects.
3. One "wait, what?" detail zoomed in (the gorilla riddle), for comments and rewatches.
4. A clear URL/save cue in the last 2 s instead of only the handle.
5. Keep the face takes in one setup, or make the outfit change a visible joke.
