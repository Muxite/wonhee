# caption_loop: one clip, one caption, graded, optionally looping

Joke shape: a single static caption over footage you already have (the lazy-genius reels, the usage-limits joke).
`wonhee make caption_loop spec.json --final` writes `<name>-preview.mp4` (caption burned in, to judge it),
`<name>-blank.mp4` (no caption: type the real one in Instagram) and `<name>-preview.slot.json` (the caption box, which
`wonhee check` tests against the app's buttons). Without `--final` it is a 540 px draft.

Spec keys (`name`, `clip`, `text` required):
- `clip`: path to the footage; `in`: start second (0).
- `text`: the caption, `\n` for forced breaks. `length`: seconds, default words / 4 + 2.
- `mode`: plain_white (default) / plain_black / label_white / label_black / outline. `style`: classic / modern.
  `scale`: pinch size (0.8). `y`: block centre as a share of the height (0.25), or `place`: top / upper / middle /
  lower to set the block's top instead.
- `grade`: none, night, dusk, wet, muted, or any ffmpeg filter chain.
- `loop`: `none` (plays `length` seconds) or `pingpong` (half of `length` forward, then the same part reversed, so the
  last frame is the first and the restart is invisible; the clip's sound is reversed with it).
- `audio`: `clip` (its own sound, high-passed at 70 Hz) or `none`. No music is generated.
  `lufs`: with `audio: clip`, normalise the sound to this loudness (default: as recorded).
- `fit_safe` (default true): shrink the caption until its text box is clear of Instagram's button areas (right 17 %,
  bottom 22 %, top 13 %, left 6 %); `false` keeps `scale` as given.
