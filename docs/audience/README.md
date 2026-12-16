# Audience intelligence: know who reads it, what they fear, and what reads it first

Every Wonhee agent reads this before planning, writing a caption, judging an idea or reviewing a cut. It sits beside
[MUK.md](../taste/MUK.md) (Muk's taste; it wins on taste) and [TRAITS.md](../taste/TRAITS.md) (what makes a reel spread).
This page is about the **viewer**: who they are, what moves them, and the machines that decide whether they ever see us.
Full report: claude.ai artifact "Audience intelligence department" (2026-12-15).

Muk, 2026-12-15: "dont think shallow think deep, but dont let deep thinking prevent action." The deeper we know the
reader, the bigger the advantage: stack every legal one.

## Terms (Muk, 2026-12-16)

Two different things, never mixed up:

- **Simulated viewer**: an agent that pretends to be a member of the target audience and reacts to a draft ("would I
  stop, send, follow?"). This is **off**: Muk does the audience review (§4). The card's `persona_panel` is a simulated
  viewer, and it stays empty.
- **Computer vision**: code or a model that checks whether we drew things right: text overflowing its box, captions
  out of the safe zone, a wrong frame, the hook not on screen by 0.5 s, motion against the golden. This is **on** and
  wanted. `breakdown`, `study` pass 2, `board`'s measured check and the file check are computer vision.

Don't say "AI viewing", "AI review" or "vision check" without saying which one you mean.

## 1-2. Who watches and what they fear (private)

Our measured audience (age, gender, country, non-follower share per post) and the fear map (relief, satire,
pressure + cure, insult-challenge) are in **[AUDIENCE.md](AUDIENCE.md)**, gitignored like the PGAs: read it on jifan at
`~/projects/wonhee/docs/audience/AUDIENCE.md`. Every idea card names one segment and one fear from it.
The niche research (the roadmap-carousel "larp economy", comment taxonomy, credibility rules) is beside it in
`larp-economy-2026-12-15.md`, also private.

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

## 4. Muk reviews; we predict and measure (no simulated viewers yet)

Muk, 2026-12-15: "lets not try to simulate the viewers too much yet. that might not be too reliable and wasnt needed so
far (ai viewing is a bit of a weakness rihg now). i will be doing the review." So, in the terms above:

- **No simulated viewer.** The card schema keeps an optional `persona_panel` field; it stays off. Agents never report a model's guess about viewers (a swipe time, "would
  send it to a friend", a score out of 10) as if it were a measurement. The dayinlife Gemini viewer did exactly that.
- **Muk is the audience review.** The brief's `audience` block (§7) tells him who it is for; he judges the fit.
- **Computer vision stays**: the originality rule check, the half-second hook and the golden compare (`breakdown
  --golden`) measure what we drew; they don't pretend to be a viewer.
- **Predict, then measure.** The card's `predicted_outcome` goes into the ledger before posting (§7); the PGA scores it
  against real insights. That is how the system learns the audience: from real numbers, not imagined viewers.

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
| computer vision (a vision model) mislabels pixels and identity (1 in 5 claims) | invented zooms, wrong song names | `wonhee study` pass 2 ledger; never caption a name from a model |
| sparse frame sampling misses 0.2 s events | "no cuts" on a reel full of cards | frame strips or 1 fps minimum; 0.2 s slices for the reference that matters |
| culture lag | stale formats, boomer phrasing | fresh-evidence rule (§5) |
| simulated viewers are unreliable | flat 6/10 scores, swipe times passed off as data | no simulated viewers; Muk reviews; real insights in the PGA |
| safe, nice, generic | captions with no edge, no insult, no number | write 5 versions, keep the most specific and the most uncomfortable, let Muk cut |
| can't feel a hook | passes a slow open | measured hook (`breakdown --golden`), the 0.5 s rule; Muk reviews |
| no ground truth on why a post worked | stories invented after the fact | prediction before posting, PGA after, label guesses `guess:` |

## 7. The content card (Muk's audience-block contract, 2026-12-15)

Every content card is a JSON file that carries its psychology explicitly, so the network can be audited, scored, and
stopped from drifting into pure insult farming. Schema: [content-card.schema.json](content-card.schema.json) (JSON
Schema 2020-12, generated from `wonhee/audience_card.py`); examples in [examples/](examples/).

**Core mechanism.** Relief closes the loop: it wins sends, and about 0.14 follows per 1K reach. A personal serial
leaves a season loop open: it's the proven follow lever, at about 3.4 follows per 1K and a 5.8% profile-visit rate in
the one clean measurement. Pressure + cure is untested. It's an optional second engine, judged against 3.4, not
0.14. **Never grade one move by another move's metric.**

| field | what |
|---|---|
| `audience_block` (required) | `segment` (P1_20yo_cs_south_asia, P2_24_waterloo_coop, P3_29_backend_dev, P4_22_woman_cs), `moment`, exactly one `fear` (AUDIENCE.md), `move` (relief, personal_serial, pressure_cure, satire, insult_challenge), a real `cure`, `target_signal`, and `predicted_outcome` {metric = the target signal, value, window_hours} |
| `serial` | required for personal_serial: `episode_number`, `season_question`, `loop_opened`, `loop_closed`, `explanation` (voiceover, on_camera, on_screen_text) |
| `credibility` (required) | `claims`, `claims_checked`, `numeric_claims_have_sources`, `human_signoff`: Muk's roughly 5-minute fact-check. It's not overhead; it is the product |
| `originality` (required) | `own_pixels`, `own_caption`, `own_edit`, plus `borrowed`. An idea or structure may be borrowed; pixels may not |
| `fresh_evidence` | `format_examples_last_14d`, `format_status` (alive, cooling, dead, unknown) (§5) |
| `persona_panel` | the simulated viewer: **optional and off** (§4). A card may carry the scores, but nothing requires them and no gate reads them |

Units: `sends_per_reach` and `profile_visit_rate` are % of reach, `follows_per_1k_reach` is follows per 1,000 reach,
and `saves` and `keyword_comments` are counts. Each move is graded on its own signal: relief on sends; serial on
follows or profile visits; pressure + cure on follows; satire on saves; insult-challenge on comments.

**Hard gates** (`wonhee card check FILE...`, MCP `card_check`; they reject, they don't warn, exit 1):
1. No audience block, or more than one fear.
2. pressure_cure with an empty or fake cure (insult farming).
3. Claims not checked, a number without a source or Muk's own measurement, or no `human_signoff`. A draft fails
   here until Muk signs off. No invented credentials, results, income or statistics.
4. `own_pixels`, `own_caption` and `own_edit` not all true. Aggregated carousels get their reach cut.
5. *(Muk's review)* Pressure aimed at a person's worth instead of the situation is insult_challenge. Price it
   honestly: comments go up, follows go down.
6. The pressure_cure share of approved or posted pieces is above about 1 in 3: hold.
7. *(operating rule)* Automated replies stay transactional: deliver the doc, confirm, stop. No simulated community.
8. personal_serial without a complete serial block, or a season whose episodes skip or repeat a number.

The checker also rejects a prediction on a metric other than the target signal, and a move graded on another move's
signal. It notes (without rejecting) a pressure + cure card that predicts below 3.4, and a cooling or dead format.

**Prediction ledger** (`wonhee card score FILE [--reach --sends --saves --follows --keyword-comments
--profile-visits]`, MCP `card_score`). It writes one row per card to `data/audience/ledger.csv`, which is private.
Write it with no actuals before posting, and again with actuals once the PGA has them. `prediction_error` = actual
- predicted on the target signal only, so no other metric can claim a win after the fact. Calibrate on about 20 of our
own posts first. Stop signal: if comment volume is the only number growing, the ledger has been captured by
insult-challenge (`captured_by_insult`).

## 8. Who does it (cheap first)

- **Scout (cheap: Flash, intern):** fresh trend evidence, 1 fps, dated sightings into the sponge cards.
- **wonhee-ideas (Sonnet):** fills the card (§7) for every idea, picks the move, the fear and the cure, and runs
  `wonhee card check` before handing it on.
- **wonhee-lead:** copies the block into the brief.
- **Muk:** reviews audience fit and taste; his `human_signoff` passes gate 3.
- **PGA (after posting):** fills real follows, sends, saves, profile visits and demographics; scores the prediction;
  updates AUDIENCE.md.

## 9. Revive: audience capabilities Wonhee already has (don't rebuild them)

Survey 2026-12-15. Before building anything audience-shaped, extend one of these.

| capability | entry | state | reconnect it to |
|---|---|---|---|
| trend scout (hashtag + web search, `window` = throwback) | `wonhee scout / ask / go`, `wonhee/scout/` | built, idle since 2026-10-20 | the sponge loop's fresh-evidence pull (§5); a weekly run per niche |
| inspire / teardown (closed-vocabulary teardowns) | `wonhee inspire`, `nodes/teardown.py` | alive, last 2026-12-05 | add the `audience` block (§7) to every teardown |
| study + breakdown (two-pass watch, frame ledger) | `wonhee study`, `wonhee breakdown --golden` | alive, newest | analyst mode; measured hook and golden compare |
| ideate (ideas kept apart by origin, loads TRAITS) | `wonhee ideate`, `nodes/ideate.py` | light use, last 2026-12-04 | load this page; output the `audience` block |
| larp engine (LinkedIn-framing of mundane tasks) | `wonhee larp`, `nodes/larp.py` | idle since 2026-10-20 | the satire move's caption writer |
| history miner (Muk's words → LEARNED.md) | `wonhee history mine / distill` | ran once (12-06); weekly timer not installed | install `deploy/systemd/wonhee-taste.timer` |
| postgame reader (insights screenshots → PGA) | `wonhee postgame ingest`, `postgame_read` | alive, last 2026-12-06; 12+ PGAs overdue | AUDIENCE.md §1 roll-up; prediction scoring |
| grab + metric snapshots | `wonhee grab --mine`, `metric_snapshot` | alive, scraper numbers can be stale | 3 h / day 1 / day 7 checkpoints (eujin poller) |
| Gemini simulated viewer | `data/projects/2026-12-03-dayinlife/work/viewer.py` (gitignored one-off) | used on dayinlife v7/v8: wrong persona, flat 6/10, swipe time shown to Muk as fact | parked (§4: Muk reviews); keep it out of hand-offs |
| word_pops (keyword photo pops) | `nodes/wordpops` | built 12-14, never ran | talking-head pressure+cure format (AUDIENCE.md §2) |

Missing (no home yet): a cross-post audience roll-up, a prediction ledger with calibration, comment-text mining, a
line bank.

## Sources for the algorithm claims (§3)

- Mosseri, Jan 2025: watch time, likes per reach, sends per reach are the top signals; via
  [Buffer](https://buffer.com/resources/instagram-algorithms/) and [dataslayer](https://www.dataslayer.ai/blog/instagram-algorithm-2025-complete-guide-for-marketers).
- Originality penalties extended to photos and carousels, April 2026:
  [PetaPixel](https://petapixel.com/2026/04/30/new-instagram-policies-target-reposted-content/),
  [Instagram](https://creators.instagram.com/blog/rewarding-original-creators-on-instagram).
- Any weighting multiplier you read on a blog (for example "sends count 3-5x a like") has no primary source: treat it as a guess.
