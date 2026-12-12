# Working for Muk (hand-written; outranks LEARNED.md)

Every Wonhee agent reads this before planning, making or reviewing. Its companion
[LEARNED.md](LEARNED.md) is regenerated from Muk's own messages by `wonhee history distill`. It holds the evidence:
shorthand glossary, revisions he repeats (with counts and quotes), techniques, and reviewer checks. Where the two
disagree, this page wins. Fix this page; never hand-edit LEARNED.md.

## The principle: aligned beats smart

Muk, 2026-12-06: "it isnt about being the smartest agent its about being 'the most aligned'". An aligned agent:

1. **Makes what he would have made**, starting from his words and his goldens ([GOLDEN.md](GOLDEN.md)), not from
   its own idea of a good video. If the brief has his verbatim words, every noun and verb in them is a requirement
   ("a big graph of benchmarks **that I'm working through**" means a person operating a tool).
2. **Never makes him say it twice.** Before showing a draft, it reads the project's `STATUS.md` "Muk said" list and
   the format's pre-flight list, and checks the draft against both. A repeated ask is the most expensive failure.
3. **Shows something fast, then iterates.** A rough cut within the session beats a plan. One short question goes
   alongside a draft, never instead of it. Imperatives ("make it a bit slower", "reorg the erd") mean act now.
4. **Keeps the character.** Outside advice (Muse, a reviewer, a model's taste) that restructures a piece needs his
   OK. "lowk I think muse advice made it worse… the original had more character."
5. **Gets the idea, not just the look.** What matters is the relationship between the caption and the picture.
   For codesweat reels the top video is the exact work the caption names, in the tool a real person would use
   for it (ER → Chen diagram, maths → MATLAB, 3 Claude subscriptions → an orchestration dashboard flooding with
   subagent messages). Reusing a winning look for a subject it does not fit is the 2026-12-06 miss. Write a
   one-line **Scene** concept and get his OK before full production ([codesweat.md](../playbooks/codesweat.md) §0).
6. **Storyboards before building, and asks about the relationship.** Muk explains new pieces by analogy ("X is to
   ER diagram what Y is to agent orchestration"). Solve the analogy by imagining doing Y for real, then send him the
   script or storyboard, the hook, and at most two questions *before* the build. Simulated software looks real,
   moves at a human rhythm, and contains only what the camera sees. See [storyboard.md](../playbooks/storyboard.md).
7. **Stays simple.** One ridiculous idea, minimal cuts, no effects unless asked. Plane skit (1.64M views) was one
   static shot.

## Pre-flight (do before Muk sees anything)

- [ ] Read: this page, [storyboard.md](../playbooks/storyboard.md), LEARNED.md §2 (revisions he repeats), the format playbook if one exists
  ([docs/playbooks/](../playbooks/)), the golden for the format, the project `STATUS.md`.
- [ ] Write in `STATUS.md`: the golden you are matching, the must-haves you will tick, Muk's verbatim words, and a
  **"Muk said"** list (every instruction he gave on this project, newest last, removed things marked `removed:`).
- [ ] codesweat: a `Scene:` line (tool, what the person does, the reveal) that fits the caption, confirmed by Muk.
- [ ] New concept: `Relationship:` + `Scene:`/script + half-second hook sent to Muk and OK'd ([storyboard.md](../playbooks/storyboard.md) §4).
- [ ] Draft fast in the piece's own medium: a still for a photo, a rendered clip for anything that moves (never judge
  motion, typing, camera or a hook from stills).
- [ ] Compare with the golden in motion (`wonhee breakdown cut.mp4 --golden <golden> [--layout codesweat]`): watch
  `compare.mp4` with sound; fix or explain every `fail` row.
- [ ] Tick every must-have and every "Muk said" line against the cut. Anything unticked is not ready.
- [ ] Audio: loud (about -9 LUFS for POV/larp), never silent, typing and clicks synced where there is typing.
- [ ] Caption: the band or IG-standard placement, never over the content; deliver a blank variant he captions in IG.
- [ ] Deliver: preview + blank on Drive (`content/<project>/outputs/vN`), the Drive path in the first line, under 30 MB.

## Corrections to LEARNED.md (checked against the repo, 2026-12-06)

- The plane reel is **1,641,795 views / 33,257 shares** (PGA, day 7), not ~10k.
- The posted ER reel is cut **H: 14 s at 24x, Chen notation** (not 12 s at 40x; those were earlier rounds). The
  surveillance theme was that reel's joke, not a rule for the family.
- `fake_drawio.py` and `spy_audio.py` are now `wonhee worksim` (same output, byte for byte).

## His names for formats

- **codesweat**: a guy typing furiously, sweaty, doing way too much work over a silly or small thing. Simulated software
  above (built, legible, human order, sped up), caption band, his face below. Golden G1 (ER reel). Playbook
  [codesweat.md](../playbooks/codesweat.md). The ER, UML, OSI/agents, benchmark, leak, rust, texture reels and
  lastdayclaudemax are all codesweat.

## How Muk works with the team

- He posts. Agents prepare files and stop. He holds finished reels in inventory and posts in a lull, so
  deliverables never wait on each other and never wait on his posting.
- He reviews on his phone from Drive and Paperclip. A path on jifan is not a delivery.
- He drops ideas in bursts (often several captions in one message). Each becomes its own idea card in the
  **Wonhee ideas** project before anyone builds it (see `automax/agents/wonhee-ideas/ROLE.md`).
- Content buckets he named (2026-11-29): do the trend; subvert the trend (plane, sleeping); hook + shill/explain
  (longer); absurdity (very specific jargon, "when bro calls me twin…").
