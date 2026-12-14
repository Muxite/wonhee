# Reference studies

One file per reference reel, plus a **mix** file per format that several reels share. Each holds what was learned:
the measured numbers, how Wonhee reproduces it (node, params, footage needed), and what Gemini got wrong. The first
run and its costs are in [../study-2026-12-13.md](../study-2026-12-13.md). Study data, including sheets, ledgers and
third-party media, is in `data/projects/2026-12-13-ref-study/` and stays out of git.

## Mixes (start here)

| mix | reels | Wonhee core |
|---|---|---|
| [Rejection loop + B&W insert (wake-up trend)](mix-rejection-loop-insert.md) | silvan, 103, DeZOeh, DgsF31, Df2E, stash cuts | `cut beats` dips `[up, hold, down]`, `dip_chain` |
| [Jump-cut talking head + keyword pops](mix-talking-head-pops.md) | Dgsxtg3 | `word_pops`, `takes`, `compose_video` captions |
| [Beat-cut montage](mix-montage.md) | Df4, DfXMm (+ Df2E's stack) | `cut beats`, `print` |
| [Day in the life](mix-day-in-the-life.md) | 106, 109, 111 | `cut`, `dayx`, `compose_video` |

Standalone: [codesweat G1](codesweat-G1-er-diagram.md) (see the codesweat skill), [102 meme cutaway](wakeup-102-DZv04dShAf4.md).

## The standard procedure (Muk, 2026-12-13)

```bash
uv run wonhee study <url|file> -o data/projects/<date>-<slug>/studies [--context "..."] [--fps 10] [--pro]
```

1. **Pass 1, watch.** A Gemini video model sees a frame strip (every k-th frame for 1 s with its frame number burned in;
   10 fps of the reel or more) plus the reel with sound.
2. **Pass 2, measure.** The full-frame ledger: every frame decoded, and the count must equal ffprobe's.
3. **Reconcile.** Matching events go to `both`, with the ledger's frame. `model` or `ledger` means one pass only: open
   its close sheet.

**Rules:**

- **US$1 a job.** It refuses over US$5. A retry is never sent past the cap.
- **One study at a time.** In parallel, the gateway's in-flight reservations gave 402 errors.
- **Past a minute, `--fps 5`.** A 130 s reel cost US$1.99 at 10 fps.
- **Open every sheet** the reconcile table points to. A pop or a dip is 1-6 frames, and a 1 fps watch misses it.
- **Trust the pixels over the model.** Gemini is right about what and why, and wrong about one pixel or identity claim
  in five: a zoom that isn't there, a wrong song title, two names for one man, "clears" frames off by a second. Never
  caption a name it gives.

## Model tier (measured 2026-12-14 on DeZOeh)

| | Flash `gemini-4-hydrogen` (default) | Pro `gemini-4-carbon` (`--pro`) |
|---|---|---|
| cost | **US$0.050** | US$0.240 |
| dips seen (ledger has 6) | **6** | 5 |
| captions word for word | 4 / 4 | 4 / 4 |
| insert's internal shots | merged (7 clips in total) | 5 separate (11 clips in total) |
| caption-swap events | 0 | 3 |
| reply tokens | 4,674 | 10,044 |

Flash is the first pass. The ledger supplies the frames that Flash's thinner reply lacks. Re-run one reel with
`--pro` when the inside of a clip you will copy matters, or when Flash's account misses a structure the ledger shows.

## Adding a study

Run the procedure, then write `<reel>.md` here with the three sections: Measured (from `study.json`), How Wonhee
reproduces it, and Gemini vs the pixels. Link it from its mix. If it starts a new format, start a mix too.
