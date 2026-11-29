# list_loop: a list on the beat, with or without the payoff

**Joke shape.** A trend sound builds to a drop; captions run through a list A, B, C, D ... one per beat unit. The viewer
expects the drop to bring a reaction on the last item X.
- **static** (post first, the plane-skit move): the drop never comes. The audio re-plays the units before the gap, the footage
  never reacts, it loops. Example: wakeup, model names while you stay asleep.
- **payoff**: the sound plays through the gap; at the drop the last item lands and the video cuts to the payoff clip (the
  black-and-white arms-up man), lined up on its anchor.

Times come from `wonhee beats` on the sound, never typed in. A *unit* is `step` tracked beats (2 for a 130 bpm
track counted the way people tap it).

**Spec** (`wonhee make list_loop spec.json`):

| key | meaning | default |
|---|---|---|
| `sound` | the trend sound (any audio or video file) | required |
| `items` | the list, one per unit; in payoff mode the last one is X | required |
| `variant` | `static` or `payoff` | `static` |
| `footage`, `footage_in` | your shot (looped to fill); omit for a placeholder card | none |
| `footage_note` | what the placeholder card says to film | "your shot" |
| `step`, `start_beat` | tracked beats per unit; tracked beat where unit 1 starts | 2, 1 |
| `sound_window` | `[start, end]` seconds that are the song (skip a screen recording's end screen) | whole file |
| `payoff`, `payoff_anchor` | payoff clip and the second in it that should land on the drop | none, 0 |
| `after_drop` | seconds after the drop before the loop point | 2.0 |
| `x_over_payoff` | show X on top of the payoff clip (off: the clips we have burn their own text in) | false |
| `style`, `mode`, `y` | caption look and height (fraction of frame) | classic, outline, 0.30 |

Writes `list_loop.json`, the draft mp4, and a `.silent.mp4` copy to post with the sound attached in the app.
