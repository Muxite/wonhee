# Third-party code and ideas

Code copied or ported into wonhee from other projects, with the licence that allows it. Ideas we only mimicked are
listed too, so the source is findable. Study clones live outside the repo in `~/projects/wonhee-refs/` (2026-11-30).

| wonhee file | from | what | licence |
|---|---|---|---|
| `wonhee/review/gates.py` | [kajisho5/ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) `scripts/_common/probe.py` (CONTENT_* thresholds, one-pass black/freeze/silence), `scripts/loop.py` (`_measure_seam`), `scripts/_platforms.py` (Reels safe insets) | thresholds and measuring method, re-written | MIT, Copyright (c) 2026 kajisho5 |
| `wonhee/analyze/faces.py`, face term in `wonhee/edit/igtext.py` `plan_slot` | [kurbaitaev/ghost-editor](https://github.com/kurbaitaev/ghost-editor) `scripts/face_track.py`, `scripts/lib/safezone.mjs` | face boxes over the caption's span, grown for hair and chin; worst moment counts | MIT, Copyright (c) 2026 kurbaitaev |
| `wonhee/analyze/atlas.py` `cuts` | [kajisho5/ffmpeg-skill](https://github.com/kajisho5/ffmpeg-skill) `scripts/scenes.py` | a cut is a score several times its neighbours' median, not a fixed level (method only) | MIT, Copyright (c) 2026 kajisho5 |
| `wonhee/review/packet.py` (idea only, code written fresh) | [kurbaitaev/ghost-editor](https://github.com/kurbaitaev/ghost-editor) approval sheet | frames picked at the edit's own events rather than evenly spaced | MIT, Copyright (c) 2026 kurbaitaev |
| model `data/models/face_detection_yunet_2023mar.onnx` (downloaded, not in git) | [opencv/opencv_zoo](https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet) | YuNet face detector | MIT, Copyright (c) 2020 Shiqi Yu |
| models `data/models/BiRefNet-general*.onnx` (downloaded on first use from the rembg releases, not in git) | [ZhengPeng7/BiRefNet](https://github.com/ZhengPeng7/BiRefNet) | the photobash cut-out (`edit/mask.py` kinds `birefnet-lite`, `birefnet`) | MIT, Copyright (c) 2024 ZhengPeng |
| `wonhee/edit/composite/matte.py` `foreground` (idea only, code written fresh) | Forte & Pitie, "Approximate Fast Foreground Colour Estimation", ICIP 2021 | blur-fusion foreground estimate (edge decontamination) | paper |
| `wonhee/edit/composite/color.py` `illuminant`, `illuminant_edge`, `noise_sigma`, `blur_sigma` (methods only) | Finlayson & Trezzi 2004; van de Weijer, Gevers & Gijsenij 2007; Immerkaer 1996; Zhuo & Sim 2011 | shades-of-grey and grey-edge illuminant, noise and defocus estimates | papers |
| `wonhee/fx/vendor/plane_tracker.py` (`PlaneTracker`, used by `wonhee/fx/track2d.py` `track_plane`) | [opencv/opencv](https://github.com/opencv/opencv) `samples/python/plane_tracker.py` (branch 4.x, fetched 2026-12-17) | ORB + FLANN LSH + RANSAC homography planar tracker; the demo App and sample-only imports dropped | Apache-2.0, Copyright (C) 2000-2022 Intel, OpenCV Foundation and contributors |
| `wonhee/fx/track2d.py` `track_points` (pattern only) | [opencv/opencv](https://github.com/opencv/opencv) `samples/python/lk_track.py` | pyramidal LK with a forward-backward check | Apache-2.0 |
| `wonhee/fx/ease.py` (equations only, code written fresh) | Robert Penner's easing equations | ease-in/out, back, expo, sine curves | BSD-3-Clause (the equations) |
| `wonhee/edit/vt.py` | Muk's own automax `services/studio/vt.py` (d801d6c) | the small VT100 emulator that replays a cast to screen text + colours, copied unchanged | same owner |
| bench photos `wonhee/edit/composite/benchset.json` (URLs + sha256 only; downloaded, not in git) | StockSnap via the Openverse API | 60 photos for the photobash benchmark | CC0 |
| `wonhee/darkroom/raw.py` (`setup`, `Darktable`) | [darktable-org/darktable](https://github.com/darktable-org/darktable) 5.8.0 (downloaded AppImage, hash-checked, not in git) | runs as its own process, spoken to over its MCP-style stdin/stdout interface (`darktable-mcp`); demosaic, highlight rebuild, lens correction and profiled denoise only — no wonhee code is linked into it or copied from it | GPL-3 (separate process; not linked, no code taken) |
| `wonhee/darkroom/masks.py` (`SEG_ID`) | [shi-labs/oneformer_coco_swin_large](https://huggingface.co/shi-labs/oneformer_coco_swin_large) (downloaded weights on first use, not in git) | panoptic segmentation for named masks (sky, tram, building, road, person, ...) | MIT |

## MIT licence text (applies to the rows marked MIT)

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated
documentation files (the "Software"), to deal in the Software without restriction, including without limitation the
rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit
persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the
Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE
WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR
OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
