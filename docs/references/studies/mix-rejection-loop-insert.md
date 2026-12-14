# Mix: the rejection loop with a B&W insert (the wake-up trend)

Reels: [silvan](wakeup-silvan-screenrec.md) (the closest; our `ref_audio` source), [103](wakeup-103-DgEUQy_RLjk.md),
[DeZOeh / ref #2](insta-DeZOeh_T2Lg.md), [DgsF31](insta-DgsF31Si6V1.md), [Df2E](insta-Df2E68tqLek.md), and the stash
cuts ([bw](wakeup-stash-bw_component.md), [wake](wakeup-stash-wake_component.md)). Six creators, one grammar. The
clip write-up for Wonhee's wake-up reel is in `data/projects/2026-12-13-wakeup-christmas/TREND_CLIP.md`.

## What every one of them does

1. **The asks are a loop.** One reaction clip (asleep, collapsing, eyes shut) is reused 3-4 times from its start,
   one quoted line per loop. The ledger proves it (`reused_clip`, err about 0.02).
2. **The caption swaps under a dip**, on its peak, on the musical phrase (about 0.9 s apart).
3. **The break:** the subject wakes on the absurd ask and hits the insert's pose (hands up, pinched fingers).
4. **The insert lands on the music's return** after a silence: 4.6 s in our `ref_audio`. It is B&W, letterboxed or
   full, a male-model fashion edit. Captions drop from here on.
5. **The payoff** is the absurd thing actually happening, with no caption.

## What varies (pick one, measured)

| creator | dip colour | up / hold / down at 30 fps | vignette | insert entry |
|---|---|---|---|---|
| silvan | black | 6 / 1 / 6 | none | fade up plus a vertical smear over 9 frames |
| 103 | white | 6-7 / 1 / 6 | none | a teaser flash before the wake, then the montage |
| DeZOeh | white, peak 230 | 5 / 3 / 5.5 | 0.615 | hard on the dip |
| DgsF31 | white, peak 250 | 6-7 / 1 / 5-6 | none | the insert twice, as a callback |
| Df2E | black | 6-7 / 1 / 6 (60 fps: 12-14 / 2 / 12-13) | none | interrupted by a self-insert and a photo stack |

## Wonhee recipe

`wonhee cut beats spec.json`: one shot per loop with the same `src`/`in`, `"out": "white"|"black"` with
`"dip": [up, hold, down]` (exact counts) and `"dip_vignette"` if wanted; the insert shot with `crop` + `fit: width` +
`bw` and `"intro_blur": {"kind": "vertical", "frames": 9}`; `caption` per shot. Or `dip_chain` (up to 3 sources,
captions swapped and checked under the dip, vignette, `caption_stroke`).

**Footage needed:** a loopable reaction take, a wake take, a pose take matching the insert, the payoff, and the clip
itself (Muk's stock in `wakeup-christmas/footage/trndsttr/` is clean).

**Common mistakes (measured on v8/v9):** dips at a third of the length (the old `[3, 3]` form renders 2/1/2), pure white
where the reference has a shaded peak, and an insert that is not on the 4.6 s return.
