"""Realistic photobash: cut an element out of one photo and make it look shot in another (the plate).

Why it exists: the collage photobash (`wonhee/art/photobash.py`) layers photos on purpose so the seams show. A
believable composite needs the opposite: the seam has to disappear. Each stage is its own module and a plain function
on arrays (no DB), so a node, the CLI, a bench or a bespoke reel script can call one piece alone:

- `matte`: cut-out (BiRefNet / IS-Net / U²-Net ONNX on the CPU, or SAM from a text prompt on the GPU), alpha refined
  along real edges with a guided filter, and the background colour pulled out of the fringe (blur-fusion foreground
  estimation, Forte & Pitie 2021) so no halo of the old backdrop comes along.
- `place`: foot point + height, a horizon line and real heights (the ground-plane rule), or four corners (a
  homography for a poster or a screen); warped premultiplied so the edge stays clean; optional depth ordering.
- `harmonize`: illuminant (white balance) in linear light, OKLab lightness and chroma toward the local plate ring,
  grain matched from a noise estimate, softness matched from a re-blur defocus estimate. `fit` and `apply` are split
  so a clip is graded once and stays steady frame to frame.
- `ground`: contact shadow and a cast shadow from the alpha (direction, length, softness), and light wrap.
- `scene`: the declarative spec (JSON or TOML) that wires it together for a still or a clip.
- `check`: the measured checks (harmony, halo, grain, blur, matte, overflow) with thresholds, and the before/after
  sheet. `bench`: the reproducible CC0 benchmark.

Usage: docs/production/photobash.md (section "Realistic scenes").
"""
