# switch_cut: your take, then the meme, on one cut

**Joke shape.** You set up a moment (thinking, snapping, turning), and at the exact beat it cuts to a well-known meme clip
doing the same thing bigger. The meme's own audio carries on after the cut; the caption stays on screen the whole time and
says what both shots show. Example: lcs-snap ("me tryna remember how to find the longest common substring", your snap
cuts to the blue-hoodie guy).

**Spec** (`wonhee make switch_cut spec.json`):

| key | meaning | default |
|---|---|---|
| `take` | your clip; omit for a placeholder card (storyboard) | none |
| `take_in` | where your part starts in your clip | 0 |
| `cut` | seconds into the reel where it switches (put it on the snap or the beat) | 2.2 |
| `take_note` | what the placeholder card says to film | "your shot" |
| `meme`, `meme_in`, `meme_out` | the meme clip and the part to use | required |
| `take_audio` | `keep` or `mute` your clip's sound before the cut | `mute` |
| `caption` | the line; `style`, `mode` optional (chosen like `wonhee caption`) | required |
| `layout` | `frame` (colour ground, caption band, footage window) or `full` | `frame` |
| `bg`, `window` | ground colour and window `[x, y, w, h]` for `frame` | `#111b1e`, `[0, 700, 1080, 962]` |

Writes `switch_cut.json` (the timeline it rendered), the draft mp4 and its `.resolved.json`.
