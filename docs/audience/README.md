# Audience intelligence: know who reads it, what they fear, and what reads it first

Every Wonhee agent reads this before planning, writing a caption, judging an idea or reviewing a cut. It sits beside
[MUK.md](../taste/MUK.md) (Muk's taste; it wins on taste) and [TRAITS.md](../taste/TRAITS.md) (what makes a reel spread).
This page is about the **viewer**: who they are, what moves them, and the machines that decide whether they ever see us.
Full report: claude.ai artifact "Audience intelligence department" (2026-12-15).

Muk, 2026-12-15: "dont think shallow think deep, but dont let deep thinking prevent action." The deeper we know the
reader, the bigger the advantage: stack every legal one.

## 1-2. Who watches and what they fear (private)

Our measured audience (age, gender, country, non-follower share per post) and the fear map (relief, satire,
pressure + cure, insult-challenge) are in **[AUDIENCE.md](AUDIENCE.md)**, gitignored like the PGAs: read it on jifan at
`~/projects/wonhee/docs/audience/AUDIENCE.md`. Every idea card names one segment and one fear from it.

## 3. What reads it first (the reader stack)

Nothing we make is first seen by a human. Write for every reader in order; the first one that says no ends it.

**A reel:**
1. **Integrity and originality classifiers.** Reposts, aggregated clips and watermarked content get reach cut (Reels since
   2024, photos and carousels since April 2026). A sponge remake must be transformed: our footage, our caption, our edit.
2. **A test audience of non-followers.** Instagram shows a new reel to a small unconnected batch first and widens it on
   their behaviour. Mosseri's confirmed top signals: **watch time, sends per reach, likes per reach** (likes weigh a bit
   more for followers, sends for strangers). Skip rate is in insights; it is not confirmed as a ranking signal.
3. **The human at 0.5 s** (premise on screen, no fade, no logo), **at 2.5 s** (keep or skip; our likes spike there), at
   the end (loop or leave), and after (send to whom? comment what? follow why?).

**A resume** (awork-resume, same method): ATS parser → AI screener → recruiter skim (seconds) → hiring manager. Imagine
the rubric for the role, simulate each reader, fit every one.

**A Tickora headline:** the ranker's first-sighting heat score → a skim of the top strip on a phone.

## 4. Simulate the reader before Muk sees it

Cheap agents play the reader stack and score a draft. The panel is a prediction, never a verdict: Muk and the real numbers
outrank it, and it is calibrated against every PGA.

- **Classifier pass:** is any frame reposted or watermarked? Is the caption a copy? (rule check, no model)
- **Persona pass** (Haiku or local, one call each, frames + caption + transcript): `P1` 20 y/o male CS student in South Asia,
  interview season; `P2` 24 y/o Waterloo co-op student; `P3` 29 y/o working backend dev; `P4` a 22 y/o woman in CS.
  Each answers in fixed fields: `stop_at` (0.5 s / 2.5 s / end / loop), `send_to` (who, or none), `comment` (the
  comment they'd write, or none), `follow` (why, or no), `fear_hit` (which fear from AUDIENCE.md §2, or none).
- **Rubric:** each persona scores the five TRAITS jobs (setup, hook, joke, closer, comment engine) present or absent.
- **Prediction:** write the outcome column (views band, sends, comments, follows) into the post folder before posting.
  The PGA compares it; a persona that keeps mispredicting is rewritten.

## 5. Humor goes stale; models are behind

Models learned the internet months ago. A joke format a model "knows" is probably dead. Rules:
- **Fresh evidence first.** Before writing captions for a trend, pull 3-5 posts of that format from the last 14 days
  (sponge/study the links) and quote what they actually say. No evidence, no trend claim.
- **Date every format.** Every humor format in the idea bank and sponge cards carries `seen:` dates; a format with no
  sighting in 30 days is `cooling`, 60 days `dead` unless we subvert it. "its a bit late for it" (AUT-161) should be the
  system's call, not Muk's.
- **Muk's engine:** borrowed script → absurd or too-sincere twist → insider specificity (exact numbers, real names of
  tools). Lowercase, deadpan, the number is the punchline.

## 6. Know our limits, route around them

| limit | what happens | the workaround |
|---|---|---|
| vision mislabels pixels and identity (1 in 5 claims) | invented zooms, wrong song names | `wonhee study` pass 2 ledger; never caption a name from a model |
| sparse frame sampling misses 0.2 s events | "no cuts" on a reel full of cards | frame strips or 1 fps minimum; 0.2 s slices for the reference that matters |
| culture lag | stale formats, boomer phrasing | fresh-evidence rule (§5) |
| safe, nice, generic | captions with no edge, no insult, no number | write 5 versions, keep the most specific and the most uncomfortable, let Muk cut |
| can't feel a hook | passes a slow open | measured hook (`breakdown --golden`), the 0.5 s rule, persona `stop_at` |
| no ground truth on why a post worked | stories invented after the fact | prediction before posting, PGA after, label guesses `guess:` |

## 7. The `audience` block (every idea card, sponge card, brief and PGA)

```yaml
audience:
  who: male 18-24 CS students, India + US      # segment from AUDIENCE.md §1
  fear: falling behind on AI                   # AUDIENCE.md §2 list, or none
  move: relief | satire | pressure+cure | insult-challenge | none
  hook_mechanism: borrowed schema + payoff debt  # TRAITS names
  humor_format: plane-rescue inversion, seen 2026-12-10   # dated (§5)
  signal: sends | saves | comments | watch/loop | follows  # the one it is built to win
  readers: [originality ok, test-audience hook <0.5 s, P1 sends to group chat]
  predicted: views 20-50K band, sends 1.5% of reach, follows 0.02%   # guess, checked in the PGA
```

## 8. Who does it (cheap first)

- **Scout (cheap: Flash, intern):** fresh trend evidence, 1 fps, dated sightings into the sponge cards.
- **Persona panel (Haiku / local):** §4 on every draft that has a golden or a new concept.
- **wonhee-ideas (Sonnet):** fills the `audience` block on every card, picks the move and the fear.
- **wonhee-reviewer (Gemini):** adds `audience:` to its review: which persona stops where, and the fear hit.
- **PGA (after posting):** fills real gender, country, follows, sends; scores the prediction; updates AUDIENCE.md §1.

## 9. Revive: audience capabilities Wonhee already has (don't rebuild them)

Survey 2026-12-15. Before building anything audience-shaped, extend one of these.

| capability | entry | state | reconnect it to |
|---|---|---|---|
| trend scout (hashtag + web search, `window` = throwback) | `wonhee scout / ask / go`, `wonhee/scout/` | built, idle since 2026-10-20 | the sponge loop's fresh-evidence pull (§5); a weekly run per niche |
| inspire / teardown (closed-vocabulary teardowns) | `wonhee inspire`, `nodes/teardown.py` | alive, last 2026-12-05 | add the `audience` block (§7) to every teardown |
| study + breakdown (two-pass watch, frame ledger) | `wonhee study`, `wonhee breakdown --golden` | alive, newest | analyst mode; persona panel reads its STUDY.md |
| ideate (ideas kept apart by origin, loads TRAITS) | `wonhee ideate`, `nodes/ideate.py` | light use, last 2026-12-04 | load this page; output the `audience` block |
| larp engine (LinkedIn-framing of mundane tasks) | `wonhee larp`, `nodes/larp.py` | idle since 2026-10-20 | the satire move's caption writer |
| history miner (Muk's words → LEARNED.md) | `wonhee history mine / distill` | ran once (12-06); weekly timer not installed | install `deploy/systemd/wonhee-taste.timer` |
| postgame reader (insights screenshots → PGA) | `wonhee postgame ingest`, `postgame_read` | alive, last 2026-12-06; 12+ PGAs overdue | AUDIENCE.md §1 roll-up; prediction scoring |
| grab + metric snapshots | `wonhee grab --mine`, `metric_snapshot` | alive, scraper numbers can be stale | 3 h / day 1 / day 7 checkpoints (eujin poller) |
| Gemini viewer persona | `data/projects/2026-12-03-dayinlife/work/viewer.py` (gitignored one-off) | used on dayinlife v7/v8: wrong persona (Canada/US), flat 6/10, swipe time shown to Muk as fact | the §4 panel: personas from AUDIENCE.md, fixed fields, labelled prediction |
| word_pops (keyword photo pops) | `nodes/wordpops` | built 12-14, never ran | talking-head pressure+cure format (AUDIENCE.md §2) |

Missing (no home yet): a cross-post audience roll-up, a prediction ledger with calibration, comment-text mining, a
line bank, the persona panel (§4) as a command.

## Sources for the algorithm claims (§3)

- Mosseri, Jan 2025: watch time, likes per reach, sends per reach are the top signals; via
  [Buffer](https://buffer.com/resources/instagram-algorithms/) and [dataslayer](https://www.dataslayer.ai/blog/instagram-algorithm-2025-complete-guide-for-marketers).
- Originality penalties extended to photos and carousels, April 2026:
  [PetaPixel](https://petapixel.com/2026/04/30/new-instagram-policies-target-reposted-content/),
  [Instagram](https://creators.instagram.com/blog/rewarding-original-creators-on-instagram).
- Any weighting multiplier you read on a blog (for example "sends count 3-5x a like") has no primary source: treat it as a guess.
