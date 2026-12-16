# Fruitface: a real face on an object

Muk 2026-12-15: find the eyes and mouth of a mostly-still (not fully still) face, put them on another object so it
looks like the object has a face, track the object, blend cleanly. The reference look is the talking-fruit one:
real human eyes and mouth on a real orange, tinted to the fruit, edges lost in the peel.

Engine `wonhee/edit/fruitface.py`, tests `tests/test_fruitface.py`, CLI `wonhee fruitface`, MCP `fruitface`.
CPU only (MediaPipe + OpenCV); no GPU queue needed.

## Filming

- **Face clip**: phone on a stand, face filling the middle of the frame, even light, plain wall. Head can move a
  bit (it is removed), but do not turn more than ~20 degrees or cover the mouth with a hand. Pull faces: wide eyes,
  tongue, big mouth. Blinks and eye darts carry the most life.
- **Object clip**: the object large in frame, matte and one colour if you can (an orange is ideal; a printed mug
  works but its print shows through). A slow handheld move is fine; a fast pan blurs the texture the tracker
  needs. 60 fps lets the object window play at half speed without repeated frames. Hold on the object for at least
  as long as the face clip, or the window ping-pongs.

## Run

```bash
uv pip install mediapipe matplotlib          # not in the lock yet (DESIGN D28)
# once: the landmark model (3.7 MB)
curl -L -o data/models/face_landmarker.task \
  https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task

uv run wonhee fruitface face.mp4 object.mp4 \
    --box 200,440,690,1430 --ref 10.3 \          # object box on the frame at 10.3 s, 1080-wide pixels
    --obj-start 8.7 --obj-dur 3.3 --obj-speed 0.5 \
    --params '{"eye_y": 0.36, "mouth_y": 0.70, "dx": 0.05, "track_smooth": 3.0}' \
    --name fruitface_v1 --out data/projects/<project>/renders/v1
```

Find the box: grab the reference frame scaled to 1080 wide and read the object's outline off a grid
(`ffmpeg -ss 10.3 -i object.mp4 -frames:v 1 -vf scale=1080:-2 ref.png`). The box is used three ways: GrabCut seed
for the object mask, the tracked quad, and the frame for the feature anchors (`eye_y`, `eye_gap`, `mouth_y` are
fractions of it).

## Knobs (`fruitface.Params`)

| Knob | Default | What it does |
|---|---|---|
| `eye_y`, `mouth_y` | 0.40, 0.66 | eye line and mouth centre, fraction of box height |
| `eye_gap` | 0.46 | eye centre distance, fraction of box width; sets the overall face scale |
| `eye_gain`, `mouth_gain` | 1.6, 1.8 | extra size on eyes / mouth (the cartoon look wants them big) |
| `eye_rx`, `eye_ry` | 0.80, 0.55 | eye ellipse half-axes as a fraction of eye width (lids in, brows out) |
| `mouth_pad` | 0.15 | padding around the mouth's widest extent over the clip |
| `feather` | 0.22 | edge softness, fraction of each ellipse's short axis |
| `tint`, `eye_tint` | 1.0, 0.75 | how far skin moves to the object colour (eyes less) |
| `bright_tint`, `core_tint` | 0.45, 0.35 | tint left on eye whites / teeth, and on the feature itself (iris, lips, inside of the mouth) |
| `tint_from` | median | `light` tints toward the object's light pixels only: use it on a printed or sticker-covered object, where black print otherwise drags the skin grey |
| `texture` | 0.7 | object's fine texture laid over the skin |
| `turn_hold` | 0.35 | head turn (ledger `yaw`) above which the last frontal face frame is held; 0.18 for a clip with big turns (freezes the mouth too) |
| `edge_erode` | 0.02 | keep features this far inside the object outline |
| `obj_speed`, `pingpong` | 1.0, true | object window speed; play it forward and back if the face clip is longer |
| `track_smooth` | 0.8 | One Euro min cutoff (Hz) on the object corners; 3.0 follows handheld shake better |
| `voice_pitch`, `voice_formant`, `voice_lufs` | 0, preserved, none | raise the voice by N semitones with its timing kept (rubberband), optionally loudness-normalise it (`-16`; phone face clips arrive at -33 to -36 LUFS), peak held under -1 dBFS; +12 is the talking-fruit voice for a low male voice. `preserved` keeps it mouth-like, `shifted` is the sped-up chipmunk. CLI `--voice-pitch 12 --voice-lufs -16 --voice-formant shifted` |
| `shutter` | 0 | motion blur on the features along the object's own motion (0.5 = 180-degree shutter): use it when the camera moves fast, or the face stays sharp on a blurred object |
| `dx`, `dy` | 0 | nudge the whole face, fraction of box |

## Checking a render (all frames, not stills)

Every render writes `<name>_ledger.csv`, one row per frame, and `<name>_report.json` with flags. Scan it:

```bash
python wonhee/analyze/ledgerscan.py renders/v1/fruitface_v1_ledger.csv \
  --rule slip_px:above:4 --rule obj_method:equals:hold --rule face_ok:equals:0 \
  --rule rigid_err_px:spikes:6 --rule colour_step:above:1 --rule alpha_step:above:0.05
```

| Column | Meaning | Healthy |
|---|---|---|
| `slip_px` | how far the object's own texture moved differently from our transform, t-1 to t | p50 < 1.5, p99 < 4 |
| `obj_method` | `sift` (matched to the reference), `flow` (carried), `hold` (lost) | no `hold` |
| `corner_jump_px` / `corner_accel_px` | camera speed / acceleration of the tracked box | context for slip |
| `rigid_err_px` | raw rigid landmarks vs the stabilised fit; spikes = fast head turns or big expressions | look at spikes |
| `colour_step`, `alpha_step` | frame-to-frame change of the target colour and feature area | < 1 Lab unit, < 5% |

Then watch `<name>_sbs.mp4` (face | result) end to end, and make a contact sheet
(`ffmpeg -i out.mp4 -vf "select='not(mod(n\,20))',scale=240:-1,tile=8x3" -frames:v 1 sheet.jpg`).
The report also checks that the frame count equals ffprobe's.

## What was learned on the first project (2026-12-15-fruitface)

- A homography was too free on a handheld clip: corner jitter 45 px/frame^2. Affine: 15, with median slip 0.8 px.
- Smoothing across a ping-pong reversal rounds the turn and makes the face slip there: track the window's own
  frames once, then play the transforms through the sequence.
- Per-feature colour targets get pulled by print under one eye (dark sticker -> dark eye). Use the object's
  median colour.
- Tinting dark pixels turns the inside of the mouth olive green on a yellow object. Tint fades with darkness and
  inside the feature polygon.
- Static masks in face space do not flicker; per-frame landmark polygons do.

## Busy, printed objects (v3: the MLH sticker-bombed case, 2026-12-15)

- There is no plain patch on a sticker-bombed object. Do not hunt for the calmest texture: a texture-only score
  (intern `calmspot`, project `scripts/calm_place.py`) moved the mouth onto the case's bottom edge and clipped the
  lip. Place by eye on the reference frame: eyes on the lighter top band, mouth well inside the outline.
- Cover the print, don't ghost it. Dark letters showing through a soft mouth edge read as dirt. Use a tighter
  `feather` (0.14), `texture` 0.2, `shade` 0 (the median-filtered light map keeps big letters), `tint_from`
  `light`, and a smaller mouth (`mouth_gain` 1.15) that the case can hold at every angle in the clip.
- `edge_erode` 0.05 keeps a lip from spilling past the outline when the camera looks down on the object.
- A fast camera move blurs the object; `shutter` 0.5 blurs the features with it.

## Known limits

- The object is treated as flat: on a cylinder or sphere the features do not wrap around the edge (they are cut by
  the object outline instead).
- Print on the object shows through the skin (by design: it is the object's texture) and reads as a sticker.
- Big head turns shear the features (the fit is 2D). The ledger `yaw` column finds them; `turn_hold` holds the last frontal frame, which freezes the mouth for the turn. Film the face clip without big turns.
- GrabCut needs a reasonable box; a busy background can leak into the object mask (check `obj_mask_area`).
