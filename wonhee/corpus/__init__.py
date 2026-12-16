"""The corpus: a standing, niche-wide record of other people's posts, read into one fixed schema per post.

Stolen from the JEV demo (1,755 UGC videos, 99 creators, 11 formats, deal median 839): steal the pipeline, not the
formats. Every step is bulk structured extraction, not judgment, because the free local intern is good at filling
fixed schemas and bad at free-form analysis.

    pull     Apify (no login, no Muk account at risk), per niche, on a timer; every pull is a fresh metric snapshot
    prep     CPU lane: download, 1 fps frames, tesseract OCR, faster-whisper (CPU int8)
    extract  GPU lane: one intern call per post fills `schema.Anatomy` (hook, format, beats, CTA, caption pattern)
    rank     format clusters ranked by MEDIAN plays with n (n < 5 is never ranked), outlier ratio vs each creator's
             own median, format dating (alive / cooling / dead) -> priors.json for the prediction ledger
    page     scatter first (every post a dot), format table second, click a dot for its anatomy card, and the counter:
             agent-hours and queue depth, exact numbers
    cards    top-decile anatomy cards -> editing feedstock

Rules: no simulated viewers; metrics never go into the extraction prompt (so a label can't be chosen by views);
posts younger than MIN_AGE_DAYS are excluded from medians (their views are still growing); Apify spend is capped
per cycle (the free plan's US$5)."""
