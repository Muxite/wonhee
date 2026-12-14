# Mix: the jump-cut talking head with keyword photo pops

Reel: [Dgsxtg3, founders](insta-Dgsxtg3Bgic.md). This is the shape for any Wonhee "me explaining X" reel, including
the day-X series' talking parts.

## Grammar (measured)

- **Every breath pause cut out**, with no zooms and no B-roll: 12 jump cuts in 31 s. The reel then has no pauses at
  all, so clause ends are the cuts.
- **Two text layers:** a fixed small title at the top; one-word subtitles at chin height in a muted colour.
- **Photo trios on keywords:**
  - the first photo lands 2 frames before the word, the next ones 4 frames apart;
  - each is about 26% of the width, at about 63% down, overlapping slightly;
  - they clear in one frame on the next jump cut, or after about 1.2 s, or when the next trio replaces them;
  - a soft click per photo.
- A low ambient pad under the voice.

## Wonhee recipe

1. `takes` silence cuts, or `compose_video` `tighten`: the jump cuts. Get the cut frames from
   `wonhee breakdown --full` on the cut take.
2. `speech_subs` for the word timings; `compose_video` `captions` in `word` mode for the subtitles.
3. **`word_pops`** (video, subtitles, images) with one cue per keyword: `{"word": "escalades", "images": [3, 4, 5]}`,
   and `cuts` = the jump-cut frames. Defaults are the measured ones: lead 2, stagger 4, width 0.26, y 0.63,
   max hold 1.35 s, click on.
4. Check the plan in `POPS_SNAPPED` and `POP_WORD_MISSING`, then the pops on a sheet. A pop is 1 frame: never judge it
   from a 1 fps watch.

**Validation** (`data/projects/2026-12-14-word-pops/STATUS.md`): planned from the reel's own
words and cuts, first pops are 13/13 within 3 frames of the creator's and clears are a median 3 frames off. On real
footage the ledger finds each card on its planned frame.

**Footage needed:** one take of Muk talking, and 3 photos per keyword (his own, or stills from his footage).
