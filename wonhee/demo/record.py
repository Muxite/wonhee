"""Record a real local site as a polished demo: a script of steps drives Chromium through Playwright, but the
video is captured frame by frame on a virtual clock, so it never shows a dropped frame or a slow backend.

How time works. The page's JS clock is Playwright's fake clock, paused; each video frame advances it by exactly
1/fps. CSS animations and transitions are paused too and their currentTime is set from the same virtual clock
(see SYNC_JS). Between two frames we wait in *real* time for whatever the page is doing (network requests, image
decode, layout) before the screenshot, so a 2 s API call shows as whatever the script says, not as 2 s of
spinner. Nothing moves on screen unless virtual time moves, so a slow machine only makes the render slower,
never the video jerkier.

The cursor and the camera are not in the page: the page gets real mouse events (hover states, clicks, focus) at
the planned positions, and compose.py draws a clean cursor and crops each frame with the camera afterwards, when
every focus point of the whole take is known (camera.plan_camera needs to see ahead to lead the eye).

Script (YAML or JSON):

    url: http://127.0.0.1:8000/
    viewport: [1280, 720]      # CSS px of the browser window
    scale: 2                   # device scale factor: frames are captured at 2x so the camera can zoom crisply
    fps: 60
    out_size: [1920, 1080]
    frame: {inset: 0.045, radius: 22}   # optional: the page as a rounded window on a gradient stage
    camera: {max_zoom: 1.8}             # optional overrides for camera.plan_camera (+ reveal, end_wide)
    seed: 7
    wpm: 75
    steps:
      - wait: 0.8
      - click: "#q"              # cursor glides there, presses, releases
      - type: "radiohead toronto"
      - click: "#go"
      - wait_for: "#results li"  # real-time wait, invisible in the video
      - look: "#results"         # camera focus without clicking
        hold: 1.5
      - scroll: 300              # px, eased
      - hover: "text=Save"
      - press: Enter
"""
from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import time

from wonhee.demo import cursor as C
from wonhee.demo import ease as E
from wonhee.demo import keystrokes as K
from wonhee.demo.camera import Focus

# Pause every Web Animation (CSS animations + transitions) and drive it from the virtual clock. An animation first
# seen at virtual time v0 gets currentTime = (now - v0) + its own currentTime when first seen, so ones that were
# already running keep their phase.
SYNC_JS = """(now) => {
  const seen = window.__wnSeen || (window.__wnSeen = new WeakMap());
  for (const a of document.getAnimations()) {
    let s = seen.get(a);
    if (s === undefined) { s = now - (a.currentTime || 0); seen.set(a, s); }
    if (a.playState !== 'paused') a.pause();
    a.currentTime = Math.max(0, now - s);
  }
}"""

# Count in-flight fetch/XHR so we can wait for them in real time between frames.
NET_JS = """() => {
  if (window.__wnNet) return; window.__wnNet = {n: 0};
  const of = window.fetch; window.fetch = (...a) => { window.__wnNet.n++;
    return of(...a).finally(() => window.__wnNet.n--); };
  const os = XMLHttpRequest.prototype.send; XMLHttpRequest.prototype.send = function (...a) {
    window.__wnNet.n++; this.addEventListener('loadend', () => window.__wnNet.n--); return os.apply(this, a); };
}"""


@dataclasses.dataclass
class Take:
    """What a recording leaves behind for compose.py: frame files and the overlay/camera inputs."""
    frames_dir: pathlib.Path
    fps: int
    size: tuple[int, int]              # captured frame size in px (viewport * scale)
    scale: float
    n_frames: int = 0
    cursor: list = dataclasses.field(default_factory=list)      # per frame: (x, y, pressed) in frame px, or None
    clicks: list = dataclasses.field(default_factory=list)      # (t, x, y) frame px
    keys: list = dataclasses.field(default_factory=list)        # (t, key) for keystroke audio
    focuses: list = dataclasses.field(default_factory=list)     # camera.Focus in frame px
    stalls: list = dataclasses.field(default_factory=list)      # (frame, real seconds waited): hidden slowness
    render_s: float = 0.0

    def to_json(self) -> str:
        d = dataclasses.asdict(self)
        d["frames_dir"] = str(self.frames_dir)
        d["focuses"] = [dataclasses.asdict(f) if dataclasses.is_dataclass(f) else f for f in self.focuses]
        return json.dumps(d)


def load_script(path) -> dict:
    p = pathlib.Path(path)
    text = p.read_text()
    if p.suffix in (".yaml", ".yml"):
        import yaml
        return yaml.safe_load(text)
    return json.loads(text)


class Recorder:
    def __init__(self, page, script: dict, frames_dir: pathlib.Path, *, max_wait: float = 15.0):
        self.page, self.s = page, script
        self.fps = int(script.get("fps", 60))
        self.scale = float(script.get("scale", 2))
        vw, vh = script.get("viewport", [1280, 720])
        self.view = (vw, vh)
        self.take = Take(frames_dir, self.fps, (int(vw * self.scale), int(vh * self.scale)), self.scale)
        self.seed = int(script.get("seed", 0))
        self.wpm = float(script.get("wpm", 75))
        self.typo_rate = float(script.get("typo_rate", 0.02))
        self.max_wait = max_wait
        self.vt = 0.0                     # virtual seconds
        self.mouse = (vw * 0.62, vh * 0.78)   # CSS px; start off to the side, like a hand resting
        self.pressed = False
        self.frame = 0
        self.step_no = 0
        self.jpeg_q = int(script.get("jpeg_quality", 92))

    # ---------------------------------------------------------------- the clock
    def _eval(self, js, arg=None):
        """page.evaluate that survives a navigation started by the last action: wait (real time) for the new
        document, then retry. A click on a link therefore shows the next page fully loaded, never a blank one."""
        for attempt in range(4):
            try:
                return self.page.evaluate(js, arg) if arg is not None else self.page.evaluate(js)
            except Exception as e:  # playwright Error; message is the only discriminator it offers
                msg = str(e)
                if "context was destroyed" not in msg and "navigation" not in msg or attempt == 3:
                    raise
                self.page.wait_for_load_state("load", timeout=self.max_wait * 1000)

    def _settle(self):
        """Real-time wait for the page to be quiet (network idle), so the next frame never shows a stall."""
        t0 = time.monotonic()
        while time.monotonic() - t0 < self.max_wait:
            n = self._eval("() => (window.__wnNet ? window.__wnNet.n : 0)")
            if not n:
                break
            time.sleep(0.01)
        waited = time.monotonic() - t0
        if waited > 0.05:
            self.take.stalls.append((self.frame, round(waited, 3)))

    def tick(self):
        """Capture one frame at the current virtual time, then advance the clock by one frame."""
        self._settle()
        self._eval(SYNC_JS, self.vt * 1000)
        path = self.take.frames_dir / f"{self.frame:06d}.jpg"
        self.page.screenshot(path=str(path), type="jpeg", quality=self.jpeg_q, caret="initial")
        x, y = self.mouse
        self.take.cursor.append((x * self.scale, y * self.scale, self.pressed))
        self.frame += 1
        self.vt = self.frame / self.fps
        # whole milliseconds that add up exactly: 16, 17, 17, 16, 17, 17 ... at 60 fps
        self.page.clock.run_for(round(self.frame * 1000 / self.fps) - round((self.frame - 1) * 1000 / self.fps))

    def hold(self, secs: float):
        for _ in range(max(0, round(secs * self.fps))):
            self.tick()

    # ---------------------------------------------------------------- geometry
    def _box(self, sel: str):
        loc = self.page.locator(sel).first
        loc.wait_for(state="visible", timeout=self.max_wait * 1000)
        b = loc.bounding_box()
        if b is None:
            raise RuntimeError(f"step {self.step_no}: {sel!r} has no box")
        return b

    def _focus(self, box, zoom=None, at=None):
        s = self.scale
        self.take.focuses.append(Focus(self.vt if at is None else at,
                                       (box["x"] * s, box["y"] * s, box["width"] * s, box["height"] * s), zoom))

    # ---------------------------------------------------------------- actions
    def move_to(self, box, *, aim: tuple[float, float] = (0.5, 0.5)):
        """Glide the cursor to a point inside box. The aim point is a little off-centre and seeded, like a hand."""
        rnd = (math.sin(self.seed * 12.9898 + self.step_no * 78.233) * 43758.5453) % 1
        ax = box["x"] + box["width"] * min(0.8, max(0.2, aim[0] + (rnd - 0.5) * 0.25))
        ay = box["y"] + box["height"] * min(0.75, max(0.25, aim[1] + (rnd - 0.5) * 0.2))
        mv = C.plan_move(self.mouse, (ax, ay), target_width=max(8.0, min(box["width"], box["height"])),
                         seed=self.seed * 1000 + self.step_no, bounds=self.view)
        if mv.duration == 0:
            return
        n = max(1, math.ceil(mv.duration * self.fps))
        for i in range(1, n + 1):
            x, y = mv.at(min(mv.duration, i / self.fps))
            self.mouse = (x, y)
            self.page.mouse.move(x, y)
            self.tick()

    def click(self, sel: str, zoom=None):
        box = self._box(sel)
        self._focus(box, zoom, at=self.vt + 0.15)
        self.move_to(box)
        self.hold(0.06 + 0.08 * ((self.seed + self.step_no) % 3) / 2)   # a beat before pressing
        self.pressed = True
        self.page.mouse.down()
        self.take.clicks.append((self.vt, self.mouse[0] * self.scale, self.mouse[1] * self.scale))
        self.hold(0.09)
        self.page.mouse.up()
        self.pressed = False
        self.tick()

    def type_text(self, text: str, sel: str | None = None):
        if sel:
            self.click(sel)
        plan = K.plan_typing(text, wpm=self.wpm, seed=self.seed * 1000 + self.step_no, typo_rate=self.typo_rate,
                             start=self.vt)
        focused = self._eval("""() => { const e = document.activeElement; if (!e || e === document.body) return null;
            const r = e.getBoundingClientRect(); return {x: r.x, y: r.y, width: r.width, height: r.height}; }""")
        if focused:
            self._focus(focused, at=self.vt)
        i = 0
        end = plan[-1].t if plan else self.vt
        while i < len(plan) or self.vt <= end:
            while i < len(plan) and plan[i].t <= self.vt + 1e-9:
                k = plan[i].key
                if len(k) == 1 and not k.isascii():
                    self.page.keyboard.insert_text(k)
                else:
                    self.page.keyboard.press(k)
                self.take.keys.append((self.vt, k))
                i += 1
            if i >= len(plan):
                break
            self.tick()
        self.tick()

    def scroll(self, dy: float, secs: float | None = None):
        secs = secs or min(1.4, 0.45 + abs(dy) / 900)
        y0 = self._eval("() => window.scrollY")
        f = E.get("in_out_cubic")
        n = max(1, round(secs * self.fps))
        for i in range(1, n + 1):
            self._eval(f"() => window.scrollTo(0, {y0 + dy * f(i / n):.2f})")
            self.tick()

    def run(self):
        steps = self.s.get("steps", [])
        self.page.mouse.move(*self.mouse)
        for i, st in enumerate(steps):
            self.step_no = i + 1
            if "wait" in st:
                self.hold(float(st["wait"]))
            elif "click" in st:
                self.click(st["click"], st.get("zoom"))
            elif "type" in st:
                self.type_text(str(st["type"]), st.get("into"))
            elif "press" in st:
                self.page.keyboard.press(st["press"])
                self.take.keys.append((self.vt, st["press"]))
                self.tick()
            elif "hover" in st:
                box = self._box(st["hover"])
                self._focus(box, st.get("zoom"), at=self.vt + 0.15)
                self.move_to(box)
            elif "look" in st:
                box = self._box(st["look"])
                self._focus(box, st.get("zoom"))
            elif "wait_for" in st:   # real-time only: the video does not see this wait
                self._box(st["wait_for"])
            elif "scroll" in st:
                self.scroll(float(st["scroll"]), st.get("secs"))
            elif "goto" in st:
                self.page.goto(st["goto"])
                self.page.evaluate(NET_JS)
            elif set(st) != {"hold"}:
                raise ValueError(f"step {i + 1}: unknown step {st}")
            if "hold" in st:
                self.hold(float(st["hold"]))
        self.hold(float(self.s.get("tail", 1.2)))
        self.take.n_frames = self.frame
        return self.take


def _launch(pw, headless=True):
    """Playwright's own browser if it is installed; else the newest Chromium already in ~/.cache/ms-playwright
    (or WONHEE_CHROMIUM), so a Playwright upgrade without `playwright install` does not stop a render."""
    import glob
    import os
    try:
        return pw.chromium.launch(headless=headless)
    except Exception:
        exe = os.environ.get("WONHEE_CHROMIUM")
        if not exe:
            found = sorted(glob.glob(os.path.expanduser("~/.cache/ms-playwright/chromium-*/chrome-linux*/chrome")))
            found = found or sorted(glob.glob(os.path.expanduser(
                "~/.cache/ms-playwright/chromium_headless_shell-*/*/chrome-headless-shell")))
            exe = found[-1] if found else None
        if not exe:
            raise
        return pw.chromium.launch(headless=headless, executable_path=exe)


def record(script: dict, frames_dir, *, headless: bool = True) -> Take:
    """Run the script against the live site and write JPEG frames + take.json into frames_dir."""
    from playwright.sync_api import sync_playwright
    frames_dir = pathlib.Path(frames_dir)
    frames_dir.mkdir(parents=True, exist_ok=True)
    vw, vh = script.get("viewport", [1280, 720])
    t0 = time.monotonic()
    with sync_playwright() as pw:
        browser = _launch(pw, headless)
        ctx = browser.new_context(viewport={"width": vw, "height": vh}, device_scale_factor=float(script.get("scale", 2)),
                                  reduced_motion="no-preference")
        ctx.add_init_script(f"({NET_JS})()")
        page = ctx.new_page()
        page.clock.install(time=0)
        page.clock.pause_at(1000)
        page.goto(script["url"])
        page.wait_for_load_state("networkidle")
        rec = Recorder(page, script, frames_dir)
        take = rec.run()
        browser.close()
    take.render_s = round(time.monotonic() - t0, 2)
    (frames_dir / "take.json").write_text(take.to_json())
    return take
