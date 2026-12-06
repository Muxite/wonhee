# Playbook: intent first, storyboard before build

For every Wonhee piece that shows something happening: codesweat reels, day-in-the-life cuts, and the coming
X/Twitter tech-demo mock-ups ("a cool technology demo… a mock-up of a software as it's going to be used in a very short
period of time"). Read it with [MUK.md](../taste/MUK.md). It exists because effort keeps going into well-built videos
that miss what Muk meant.

> Muk, 2026-12-06: "a frequent issue … is that the agents don't necessarily understand my intent behind things … a lot
> of effort is spent building the video when it doesn't necessarily match my intent."

## 1. Extract the relationship, not the surface

Muk often explains a new piece by analogy to an old one, in few words. Write the analogy out as a proportion and solve
it by thinking about the new subject from scratch:

> "our simulated ER-diagram video renderer is to ER diagram what our next project is to agent swarm orchestration."

- **Wrong:** copy the old piece and relabel it (the ER/UML editor with agent names on the boxes). That is what
  happened on 2026-12-06.
- **Right:** ask "what does it look like for a real person to do *Y*?" For running agents: an orchestration plane,
  task tracking, issues, pull requests, git worktrees, messages arriving. The old piece gives the *feel* to copy
  (operated by a human, sped up, a reveal), not the tool.

Write it in the brief as `Relationship: <old> is to <old subject> what <new> is to <new subject>`, then the `Scene:`
line (tool, what the person visibly does, the reveal). If the relationship is not clear from his words, ask him
(§4). Do not guess and build.

## 2. Storyboard before you build

Script → storyboard → shots, like a film. Iterate on the cheap layer.

1. **Script:** the beats in order, each one line: what the viewer sees and the caption or line on screen. For a
   day-in-the-life: time, shot, line. For a codesweat reel: the actions, in order, and the reveal.
2. **Storyboard:** one still or a rough frame per beat (`wonhee worksim still`, a contact sheet, or a sketch Muk
   sends), with the timing (seconds per beat, speed-up factor) and the camera (where it pans and zooms).
3. **Shots / build:** only now write the renderer, spec or edit, and render.

Muk sees the script or storyboard (one message) before the full build whenever the concept is new. Changing a line
costs seconds; changing a render costs a run.

## 3. Simulated software: a director's mock-up, not a product

A simulated app has to *look* like real software being used by a person, with none of the bloat of real software.
It only has to work for this one clip.

- **Human rhythm, not animation.** The test is not "a nice animation" (an explainer video animates too). It is "a
  person is using this": a cursor that travels and clicks, typing with bursts and pauses, scrolling, a camera that
  follows attention. That is why the ER reel has the mouse.
- **Only what the camera sees.** Decide what features appear, for how many seconds, and build only those. Sample
  data is realistic (names, ids, numbers a real system would show) and sized to the screen time: if a log scrolls
  for 2 s at 40 rows/s, write about 80 rows, not a generator for millions.
- **Reuse is a bonus, not the goal.** Reach for an existing scene when it fits the subject. Never bend one that
  does not fit. The goal is the best clip.

## 4. Clarify before dispatch (short back-and-forth)

Before a task goes to the maker, the lead posts Muk **one message** with:
- the `Relationship:` and `Scene:` lines (or the script beats for a non-POV piece),
- the half-second hook (what is on screen at 0.0-0.5 s),
- at most two questions, each with a default ("unless you say otherwise I'll…").

His OK, a correction, or a sketch (Paperclip drawing tool) starts the build. The Scene-line OK used for POV
reels is the first instance of this loop. Silence is not an OK for a new concept. For a revision of an approved
piece, act on his words directly.

## 5. The half second

Reels and X give about half a second to earn attention. The first frame already shows the premise: the caption
band is readable, the screen is busy, the action has started. No fade-in, no logo, no empty canvas. Reviewers
check the hook at `00:00-00:01` first.

## Checklist (lead and maker)

- [ ] Muk's words verbatim; every noun and verb treated as a requirement.
- [ ] `Relationship:` line solved by thinking about the new subject, not relabelling the old one.
- [ ] `Scene:` / script beats, plus the hook, sent to Muk and OK'd (new concepts).
- [ ] Storyboard stills and timings before the full render.
- [ ] Only what is on screen is built, and the sample data is sized to screen time.
- [ ] Facts in captions checked against what Muk said (never say anything wrong about his work).
