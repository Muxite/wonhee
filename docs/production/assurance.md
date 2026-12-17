# Assurance for wonhee: checks first, a reviewer for questions, Muk for decisions

Status: built 2026-12-17 (automax D-049; design of the shared runner: automax `docs/ASSURANCE.md`).

**Value:** a cut or a code change reaches Muk with numbers attached, and with the two or three things only he can
decide, instead of a whole video to QA. Policy: [`.assure/policy.toml`](../../.assure/policy.toml) (protected).

## The pyramid for a cut

| Layer | What | How |
|---|---|---|
| 1 constrain | Footage read-only; the edit is a structured timeline (EDL v1 `cut.json`) that references assets; delivery (private export, Drive outputs) is separate from publishing (Muk's) | `scripts/drive_safe.py`, the EDL format, AGENTS.md "Muk publishes" |
| 2 timeline | Every asset exists; every time resolves; each clip stays inside its source and the cut; captions on screen >= 0.6 s, <= 4 words/s, inside the cut; 1080x1920, fps <= 60; every `must_keep` source range is in the cut; the effect budget (below) | `wonhee assure timeline cut.json` (no render) |
| 3 export | Render a draft (`wonhee make timeline cut.json`), then: decodes with no errors, length matches the timeline (+-0.15 s), review gates (format, black/frozen/silent stretches, loudness and true peak, loop seam, safe zones); final render the same | `wonhee assure export DIR` |
| 4 review | Only the questions in the spec's `review.ask`, each with timecodes: "Does the cold open make sense before the title (0-1.2 s)?" | `ASSURE-ASK` lines |
| 5 decide | Uncertain material (`uncertain: [{src, why}]`), a change to the intended message, anything marked `public` | `ASSURE-DECIDE` lines |

Spec keys the checks read (added to EDL v1, ignored by the renderer):

```json
{"must_keep": [{"src": "build.mp4", "in": 12.0, "out": 19.5, "why": "the finished build"}],
 "uncertain": [{"src": "street.mp4", "why": "a stranger's face at 3 s"}],
 "public": false,
 "review": {"ask": ["Does the cold open make sense before the title (0-1.2 s)?"], "decide": []}}
```

**Effect budget** (gate `effects`, `wonhee/review/fxbudget.py`, run by `wonhee assure timeline`; Muk 2026-12-17: "everyone can fancy edit, not
everyone has something good to say or show"). Every effect in the spec (`video[k].fx` items, which the renderer bakes
in, and top-level `effects` for ones done elsewhere) names a catalogued technique (`wonhee fx map`) and a `purpose`
(hook, clarity, emphasis, hide-a-cut, polish). Fail: unknown technique, missing or unknown purpose. Warn: a purpose the
technique is not catalogued for; anything polish-only starting in the first 2 s (the hook belongs to the content);
more than one non-editorial effect starting within ~3 s unless one carries a `why` (or the spec has `effects_why`).
Editorial techniques (J/L cut, match cut, cutaway) are cuts, not effects, and are not counted.

```json
{"video": [{"src": "talk.mp4", "in": 0, "out": 8, "fx": [{"technique": "punch_in", "purpose": "emphasis",
                                                          "emphasis": ["huge"]}]}],
 "effects": [{"technique": "callout", "purpose": "clarity", "at": 3.2, "until": 5, "why": "names the tool"}]}
```

A taste note ("make it feel less rushed") stays in the brief or `docs/taste/`: it is guidance, not a pass/fail rule.
When a reel shows a defect the checks missed, record it at the lowest layer that could have caught it
(`assure miss JOB --kind escaped --layer 2 --what "captions drift after a speed change"`) and add the fixture.

The job version of this, footage + brief -> private cut with a durable checkpoint, is automax
`services/assure/templates/cut.toml`.

## The pyramid for code

`assure plan` / `assure run` in this repo: compile and the affected tests (`.assure/affected.sh` maps changed modules
to their tests) at layer 2, the full suite under `capped` at layer 3 for important and critical tiers. Escalations:
migrations and publishing/Drive/deploy code are critical (Muk decides); pixels and audio need the live check on real
media the M lane already asks for; a node change asks the one question that matters (is it lossless against the
bespoke script it replaces?). PROCESS §3 now calls an alignment check only when the run leaves questions, the tier is
critical, or a design contract changed.

## The intern and filler work

The corpus extract lane is filler: before each item it reads the automax intern governor's `gov.json` and waits while
the governor says the model's RAM is wanted elsewhere (no governor or a stale file: it runs as before). On-demand
callers (sponge, illustrate cue picking) still reach the intern directly; it reloads on their request.
