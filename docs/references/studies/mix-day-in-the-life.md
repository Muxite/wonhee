# Mix: the day in the life

Reels: [106, uni student](dayinlife-106-DdvUwdGNbal.md), [109, software engineer](dayinlife-109-DcHRUrMhWJl.md),
[111, trade assistant](dayinlife-111-Dck6j8puh5B.md). This is the target shape for Muk's dayinlife reel and the
day-X series (`wonhee dayx`).

## Grammar (measured)

- **Short shots in order through the day:** 1.6-2.2 s each, mixing tripod, walking selfie and hands-only shots.
- **A tiny timestamp HUD:** two lines, `HH:MM` over a lowercase task or comment, 1.8-2.5% height, top-centre (106) or
  dead centre (109, 111). One timestamp holds across 2-4 cuts, and line 2 can update 1-3 frames after the cut.
- **A hook from later in the day:** the first 2-3.4 s is a clip reused in its real place later (ledger `reused_clip`).
- **Sound carries it, not music:** 106 and 109 use room foley plus sound effects; 111 uses a sped-up track with
  4-beat shots.
- **Workarounds:** sticker collages on black where filming was not allowed (111), a blur over private screens (109).

## Wonhee recipe

- `wonhee cut` (footage reels: scan, pace, captions, HUD layout); `wonhee dayx` for the multi-device version.
- `compose_video` `type` for a typed title; `region_fx` for screen blur; `mask_cutout` + `compose` for sticker slides;
  `sfx` for synthesised hits.
- **Gaps:** a cursor-click sprite and a library of licensed meme sounds (`sfx` synthesises sounds and holds no samples).

**Footage needed:** the day itself, filmed in 2-4 s actions, plus one reaction clip worth using as the hook.
