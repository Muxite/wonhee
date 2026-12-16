# Voice: how @frictionlessmuk captions and edits sound

The owner's corrections, kept so nobody has to repeat them. Every caption-writing step reads this page first
(`wonhee voice show`, MCP `voice_rules`); every caption is checked against the rules block below before it is shown
(`wonhee voice check "..."`, MCP `voice_check`, and `wonhee joke check` on the card). **A new correction becomes a new
line here in the same session.** Quotes are the owner's words; sessions are cited by the transcript's first 8
characters. Mined 2026-11-30 from 319 owner messages in 17 sessions, the post-game analyses and the post READMEs.

## The joke

- **Shape:** an existing idea or trend, moved into CS, then an unexpected turn. "1. existing idea ... 2. CS
  modification ... 3. unexpected change (from me)" (edf794a7, 11-09). The absurd ones are "bad engineering cosplaying
  as good engineering" (a363d3d8, 11-26).
- **Broadly gettable.** "complexity hurts. simplicity wins." (edf794a7, 11-10). "we had to say reverse a linked list so
  that as many people could get it as possible" (a9efc1e5, 11-17). Don't make the viewer remember or think hard.
- **Impossible but plausible.** Real terms, made-up numbers, models that don't exist "but close enough that someone
  would either need to be confident enough or search it up" (a9efc1e5, 11-17). Not cartoonish: "airfryer is too
  much", "make it less redicilous" (a9efc1e5, 11-18).
- **Don't explain the joke.** "remove as a normal person" (73d90baf, 11-30); "we will not say (your watchin gthe users
  table rn ...), we will make it less obvious" (73d90baf, 11-30); "don't mention the 0 lines of code or 0 human
  interventions" (67705e4b, 11-18). Let the picture carry it.
- **Borrow the sound or the structure, never the joke.** "we aren't gonna copy the joke, only the slideshow effect"
  (7d050134, 11-07); "we won't do the same joke but we will use the audio" (67705e4b, 11-19).
- **One sound per project.** "we won't mix the snapping and trndsttr. they are separate" (a363d3d8, 11-29).
- Retired: GTA 6 ("no more gta6 content cuz its not that funny", a363d3d8, 11-28). "when bro calls me twin" is
  allowed (the owner used it 11-19 and 11-30; an older README ban was agent-written).

## Caption voice

- **English only.** "we will not use the Chinese words here do to the nature of our audience" (a9efc1e5, 11-18).
- **Be hyper-specific:** exact numbers, one model name in far too much detail, a real-sounding stack. "bring the
  mentions of the model specifically in way too much detail" (116beb03, 11-20); "add more specificity on that"
  (73d90baf, 11-30).
- **Larp: sincere and overconfident, never admit failure.** Report the overhead as a win: "measuring overhead but saying
  like it's a good thing is funny"; "we gotta look like we really believe this port is valuable" (67705e4b, 11-18).
- **Jargon larps are long.** Buzzwords spread evenly through the whole paragraph, loose grammar, no full stops, some
  capitals "for maximum buzzword keyword larp"; "we don't need it readable in 1 pass" (67705e4b, 11-18). Long text that
  takes more than one loop to read is the point: "this is how we get more views than viewers" (116beb03, 11-19).
- **Skits are short and snappy.** "simplify the caption where possible" (7d050134, 11-08); "simpler and snappier"
  (a363d3d8, 11-26).
- **No comment bait on reels.** "we don't need to comment bait" (a9efc1e5, 11-17, which replaced "comment-baity" from the
  same morning). A follow line on a carousel was the owner's own ask (8d5d22d4, 10-30).

## Caption look (checked by `wonhee caption` and `wonhee check`)

- Native Instagram text, Classic or Modern, one size, no italics: "clean, super neutral, all the same size,
  traditional Instagram caption" (7d050134, 11-09).
- **One static caption for the whole video,** no closer and no extra captions: "the caption is ideally static and the
  same through the entire video" (6e86f2db, 11-02); "remove closer we will have 1 caption seen throughout" (116beb03,
  11-19).
- **Roughly in the middle, never over the content:** "it should be roughly centered" (116beb03, 11-20); "put the caption
  in the middle otherwise it covers the content" (73d90baf, 11-30).
- **Big, with good wrapping:** balanced lines, no one-word last line, a forced break before a closer when there is one
  (116beb03, 11-19 and 11-20).

## Edit

- **Simple wins.** Few cuts, effects only when the effect is the joke: "simplicity wins, and the advanced editing
  wasn't needed" (edf794a7, 11-09); "excessive cutting on real world footage or selfie-type footage is detrimental"
  (8d5d22d4, 10-26).
- **When the effect is the joke:** noticeable, not jarring. "make it less fried", "make the strength lower and less
  jarring" (73d90baf, 11-30).
- **Hit the point at frame 0.** Trim standing-still lead-ins: "cut off the start if I haven't started walking yet"
  (116beb03, 11-19).
- **Short:** about 8 to 10 s; speed up rather than cut content: "let it stretch longer just speed it up so it fits in
  8s" (67705e4b, 11-19).
- **Built to loop.** A static variant must not leak motion at the end: "make sure I haven't started turning my head by
  the end" (7d050134, 11-08). Commit to one mode: fully static, or the full cycle.
- **Loop audio before the part, not from the start:** "the second you loop should be before the part starts"
  (a363d3d8, 11-28). The never-drop loop is a core strategy (a363d3d8, 11-28).
- **Comic timing is exact** and tuned by ear: "you boomeranged too early", "say in O of n 1s earlier" (7d050134, 11-09).
- **Typing is loud and runs throughout:** "make it louder and increase the keyboard sounds throughout it" (73d90baf,
  11-30). The shipped ER finals measured -9.2 to -9.6 LUFS.
- **Framing:** the subject and the content big; match the reference's framing; directions consistent ("the plane seat
  faces the same direction as I do", 7d050134, 11-08).
- Keep a post's own character over a generic rewrite: "muse advice made it worse ... the original had more character"
  (a363d3d8, 11-28).

## Kept on purpose

The plane static cut ("simplicity wins"), the turn-away / turn-toward walk with its audio, the draw.io build's own
look and speed, the Story UI in story recordings, the no-payoff loop, and the J jargon caption as written ("peak
overconfident larp").

## Rules a program checks

Kinds are passed with `--kind` (comma separated): `trend`, `subvert`, `hook_explain`, `absurd` from the joke card, plus
`skit`, `jargon`, `carousel` where they apply. One JSON object per line; `level` defaults to fail.

```rules
{"id": "english-only", "check": "script", "why": "English only; the audience reads English", "source": "a9efc1e5 11-18"}
{"id": "no-filler-qualifier", "check": "forbid", "pattern": "\\bas a (normal|regular|real) (person|human|dev|developer)\\b", "why": "a filler qualifier explains the joke", "source": "73d90baf 11-30"}
{"id": "no-meta-explainer", "check": "forbid", "pattern": "\\b(you'?re|your|ur) watch(ing|in)\\b|\\bthe gif in the comments\\b|\\bforeign key\\b", "why": "don't tell the viewer what they are looking at", "source": "73d90baf 11-30"}
{"id": "no-zero-effort-brag", "check": "forbid", "pattern": "\\b(0|zero) (lines of code|human intervention)", "why": "the owner cut these from the J caption", "source": "67705e4b 11-18"}
{"id": "explaining-bracket", "check": "forbid", "pattern": "\\((?![^)]{0,24}\\))", "level": "warn", "why": "a long bracket usually explains the joke; short asides like (1 dev account) are fine", "source": "73d90baf 11-30"}
{"id": "no-comment-bait", "check": "forbid", "pattern": "\\bcomment (below|if|your|\\w+ for)\\b|\\bfollow for\\b|\\blink in bio\\b|\\btag (a|your) friend\\b", "why": "we don't need to comment bait", "source": "a9efc1e5 11-17"}
{"id": "no-gta6", "check": "forbid", "pattern": "\\bgta ?(6|vi)\\b", "level": "warn", "why": "GTA 6 is retired: not that funny", "source": "a363d3d8 11-28"}
{"id": "skit-short", "check": "max_words", "n": 14, "scope": "skit", "level": "warn", "why": "skit captions are simple and snappy", "source": "7d050134 11-08, a363d3d8 11-26"}
{"id": "skit-one-block", "check": "max_lines", "n": 3, "scope": "skit", "level": "warn", "why": "one static caption that reads in one look", "source": "6e86f2db 11-02"}
{"id": "jargon-no-full-stop", "check": "forbid", "pattern": "\\.\\s*$", "scope": "jargon", "level": "warn", "why": "no full stops in a jargon larp", "source": "67705e4b 11-18"}
{"id": "jargon-has-numbers", "check": "require", "pattern": "\\d.*\\d.*\\d", "scope": "jargon", "level": "warn", "why": "hyper-specific: exact numbers", "source": "67705e4b 11-18"}
```
