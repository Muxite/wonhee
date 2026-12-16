"""Fruitface: a real person's eyes and mouth living on an object (an orange, a mug), the talking-fruit look.

Why this shape. The face clip and the object clip are filmed apart. The face is mostly still but not fully, the
object clip is handheld. So every frame is three transforms, each estimated once and smoothed:

    face frame --S_f--> canonical face  --P_k--> object reference frame  --H_t--> object frame t

- S_f (similarity) comes from rigid MediaPipe landmarks (eye corners, nose ridge) that do not move when the person
  blinks or talks. Head drift is removed; blinks, eye darts and speech stay, because the pixels are the real frame.
- P_k places feature k (each eye, the mouth) on an anchor of the object, scaled to the object's size.
- H_t (homography) maps the object's reference frame to frame t: SIFT matches to the reference inside the object
  mask, RANSAC; when that fails, Lucas-Kanade flow from the previous frame; else hold. The four corners of the
  object box are smoothed forward and backward with a One Euro filter (zero lag, no shimmer) and H_t rebuilt.
- The feature masks are static ellipses in canonical space (eye + lids, the mouth's widest extent), feathered and
  warped. A static mask cannot flicker; the old approach of per-frame landmark polygons did.
- Blend: LAB transfer from the skin around the feature to the object's colour under it (bright eye whites and
  teeth only partly tinted), the object's own high-frequency texture laid back over the skin, then alpha over.

Every frame is written to a ledger (face found, rigid fit error, object inliers and method, corner jump, colour
step, alpha area) so motion is judged on all frames, not a few stills.
"""
from __future__ import annotations

import csv
import json
import math
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

import cv2
import numpy as np

# MediaPipe Face Mesh indices. "R" is the subject's right eye (image left).
RIGID = [33, 133, 362, 263, 168, 6, 197, 195, 5]
EYE_R = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
EYE_L = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]
LIPS = [61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185]
FEATURES = {"eye_r": EYE_R, "eye_l": EYE_L, "mouth": LIPS}


# ---------------------------------------------------------------- smoothing

def _alpha(cutoff: float, te: float) -> float:
    return 1.0 / (1.0 + (1.0 / (2 * math.pi * cutoff)) / te)


def one_euro(xs: np.ndarray, fps: float, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0,
             valid: np.ndarray | None = None) -> np.ndarray:
    """Causal One Euro filter over axis 0 of xs (T, ...). Invalid rows are skipped (te spans the gap)."""
    out = np.array(xs, dtype=np.float64, copy=True)
    valid = np.ones(len(xs), bool) if valid is None else valid
    prev = dprev = None
    last = None
    for i in range(len(xs)):
        if not valid[i]:
            continue
        x = out[i]
        if prev is None:
            prev, dprev, last = x.copy(), np.zeros_like(x), i
            continue
        te = (i - last) / fps
        dx = (x - prev) / te
        a_d = _alpha(d_cutoff, te)
        dprev = a_d * dx + (1 - a_d) * dprev
        cut = min_cutoff + beta * np.abs(dprev)
        a = 1.0 / (1.0 + (1.0 / (2 * np.pi * cut)) / te)
        prev = a * x + (1 - a) * prev
        out[i], last = prev, i
    return out


def zero_phase(xs: np.ndarray, fps: float, valid: np.ndarray | None = None, **kw) -> np.ndarray:
    """Forward and backward One Euro averaged: offline, so no lag in either direction.

    Invalid rows are filled by linear interpolation first, and both ends are padded by odd reflection (like
    scipy's filtfilt) so a steady pan does not bend toward the first or last sample.
    """
    xs = np.asarray(xs, np.float64)
    T = len(xs)
    if T < 3:
        return xs.copy()
    flat = xs.reshape(T, -1).copy()
    if valid is not None and not valid.all():
        if not valid.any():
            return xs.copy()
        idx = np.flatnonzero(valid)
        for c in range(flat.shape[1]):
            flat[:, c] = np.interp(np.arange(T), idx, flat[idx, c])
    n = min(T - 1, max(3, int(fps)))
    pad = np.concatenate([2 * flat[0] - flat[n:0:-1], flat, 2 * flat[-1] - flat[-2:-n - 2:-1]])
    f = one_euro(pad, fps, **kw)
    b = one_euro(pad[::-1], fps, **kw)[::-1]
    return ((f + b) / 2)[n:n + T].reshape(xs.shape)


# ---------------------------------------------------------------- video io

def probe(src: Path) -> tuple[int, int, float, int]:
    """Display width, height (rotation applied), fps and frame count."""
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,nb_frames:stream_side_data=rotation", "-of", "json",
                        str(src)], capture_output=True, text=True, check=True)
    s = json.loads(r.stdout)["streams"][0]
    w, h = int(s["width"]), int(s["height"])
    rot = next((abs(int(d.get("rotation", 0))) for d in s.get("side_data_list", []) if "rotation" in d), 0)
    if rot in (90, 270):
        w, h = h, w
    num, den = s["r_frame_rate"].split("/")
    return w, h, float(num) / float(den or 1), int(s.get("nb_frames") or 0)


def frames(src: Path, w: int, h: int, fps: float | None = None, start: float = 0.0, dur: float | None = None):
    """BGR frames at (w, h) from ffmpeg (autorotate on), resampled to `fps` when given."""
    vf = (f"fps={fps}," if fps else "") + f"scale={w}:{h}"
    cmd = ["ffmpeg", "-v", "error", *(["-ss", f"{start:.3f}"] if start else []), "-i", str(src),
           *(["-t", f"{dur:.3f}"] if dur else []), "-vf", vf,
           *([] if fps else ["-fps_mode", "passthrough"]),  # phone clips are VFR: no duplicated frames
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-"]
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    n = w * h * 3
    try:
        while True:
            buf = p.stdout.read(n)
            if len(buf) < n:
                break
            yield np.frombuffer(buf, np.uint8).reshape(h, w, 3).copy()
    finally:
        p.stdout.close()
        p.wait()


class Encoder:
    """H.264 yuv420p mp4 through an ffmpeg pipe, phone friendly; audio muxed from `audio` if given."""

    def __init__(self, dst: Path, w: int, h: int, fps: float, audio: Path | None = None, crf: int = 20,
                 audio_start: float = 0.0, afilter: str | None = None):
        cmd = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}",
               "-r", f"{fps}", "-i", "-"]
        if audio:
            cmd += [*(["-ss", f"{audio_start:.3f}"] if audio_start else []), "-i", str(audio), "-map", "0:v",
                    "-map", "1:a?", *(["-af", afilter] if afilter else []), "-c:a", "aac", "-b:a", "128k",
                    "-shortest"]
        cmd += ["-c:v", "libx264", "-preset", "medium", "-crf", str(crf), "-pix_fmt", "yuv420p",
                "-movflags", "+faststart", str(dst)]
        self.p = subprocess.Popen(cmd, stdin=subprocess.PIPE)

    def write(self, im: np.ndarray) -> None:
        self.p.stdin.write(np.ascontiguousarray(im).tobytes())

    def close(self) -> None:
        self.p.stdin.close()
        self.p.wait()


class JpegFrames:
    """Frames kept JPEG-encoded in RAM (~0.3 MB instead of 6 MB at 1080x1920); decoded on access."""

    def __init__(self, it, quality: int = 95):
        self.buf = [cv2.imencode(".jpg", f, [cv2.IMWRITE_JPEG_QUALITY, quality])[1] for f in it]
        self.seq = list(range(len(self.buf)))
        self._last = (None, None)

    def view(self, seq: list[int]) -> "JpegFrames":
        v = object.__new__(JpegFrames)
        v.buf, v.seq, v._last = self.buf, list(seq), (None, None)
        return v

    def __len__(self) -> int:
        return len(self.seq)

    def __getitem__(self, i: int) -> np.ndarray:
        j = self.seq[i]
        if self._last[0] != j:
            self._last = (j, cv2.imdecode(self.buf[j], cv2.IMREAD_COLOR))
        return self._last[1]


def _sequence(n: int, T: int, pingpong: bool) -> list[int] | None:
    """Indices into an n-frame window for T output frames: straight, or forward-back-forward..."""
    if n >= T:
        return list(range(T))
    if not pingpong:
        return None
    cyc = list(range(n)) + list(range(n - 2, 0, -1))
    return [cyc[i % len(cyc)] for i in range(T)]


# ---------------------------------------------------------------- face

@dataclass
class FaceTrack:
    pts: np.ndarray          # (T, 478, 2) pixels, NaN where no face
    ok: np.ndarray           # (T,) bool
    blink: np.ndarray        # (T,) mean eyeBlink blendshape, NaN where no face
    jaw: np.ndarray          # (T,) jawOpen blendshape
    fps: float
    size: tuple[int, int]    # (w, h)


def face_track(src: Path, model: Path, fps: float | None = None, start: float = 0.0,
               dur: float | None = None) -> FaceTrack:
    """MediaPipe Face Landmarker (VIDEO mode, CPU) on every frame."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    w, h, sfps, _ = probe(src)
    fps = fps or sfps
    opts = vision.FaceLandmarkerOptions(base_options=BaseOptions(model_asset_path=str(model)),
                                        running_mode=vision.RunningMode.VIDEO, num_faces=1,
                                        output_face_blendshapes=True)
    pts, ok, blink, jaw = [], [], [], []
    with vision.FaceLandmarker.create_from_options(opts) as lm:
        for i, im in enumerate(frames(src, w, h, fps if fps != sfps else None, start, dur)):
            rgb = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
            res = lm.detect_for_video(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb), int(i * 1000 / fps))
            if res.face_landmarks:
                p = np.array([[q.x * w, q.y * h] for q in res.face_landmarks[0]], np.float64)
                bs = {c.category_name: c.score for c in res.face_blendshapes[0]} if res.face_blendshapes else {}
                pts.append(p)
                ok.append(True)
                blink.append((bs.get("eyeBlinkLeft", np.nan) + bs.get("eyeBlinkRight", np.nan)) / 2)
                jaw.append(bs.get("jawOpen", np.nan))
            else:
                pts.append(np.full((478, 2), np.nan))
                ok.append(False)
                blink.append(np.nan)
                jaw.append(np.nan)
    return FaceTrack(np.array(pts), np.array(ok), np.array(blink), np.array(jaw), fps, (w, h))


def yaw(ft: FaceTrack) -> np.ndarray:
    """Head turn in [-1, 1] from how far the nose tip sits between the outer eye corners (0 = frontal); NaN
    where no face. Not an angle, but monotonic in it, and enough to gate frames the 2D fit cannot carry."""
    a = np.abs(ft.pts[:, 1, 0] - ft.pts[:, 33, 0])
    b = np.abs(ft.pts[:, 263, 0] - ft.pts[:, 1, 0])
    return (a - b) / np.maximum(a + b, 1e-6)


def face_to_canonical(ft: FaceTrack) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-frame 3x3 similarity face->canonical (canonical = median face), its fit error in px, the canonical face.

    Rigid points are smoothed zero-phase first, so the stabilised face does not shimmer; gaps hold the last fit.
    """
    ok = ft.ok
    if not ok.any():
        raise ValueError("no face found in the face clip")
    rig = ft.pts[:, RIGID, :].reshape(len(ok), -1)
    rig_s = zero_phase(np.nan_to_num(rig), ft.fps, valid=ok, min_cutoff=1.0, beta=0.05)  # follows fast turns
    canon = np.nanmedian(ft.pts[ok], axis=0)
    dst = canon[RIGID].astype(np.float32)
    S, err = np.tile(np.eye(3), (len(ok), 1, 1)), np.full(len(ok), np.nan)
    last = None
    for i in range(len(ok)):
        if not ok[i]:
            if last is not None:
                S[i] = last
            continue
        srcp = rig_s[i].reshape(-1, 2).astype(np.float32)
        M, _ = cv2.estimateAffinePartial2D(srcp, dst, method=cv2.LMEDS)
        if M is None:
            S[i] = last if last is not None else S[i]
            continue
        S[i, :2] = M
        last = S[i].copy()
        raw = ft.pts[i, RIGID].astype(np.float32)
        err[i] = float(np.mean(np.linalg.norm(cv2.transform(raw[None], M)[0] - dst, axis=1)))
    first = int(np.argmax(ok))
    S[:first] = S[first]
    return S, err, canon


# ---------------------------------------------------------------- object

@dataclass
class ObjTrack:
    H: np.ndarray            # (T, 3, 3) reference -> frame t, smoothed
    method: list[str]        # sift | flow | hold
    inliers: np.ndarray      # (T,)
    jump: np.ndarray         # (T,) max corner move vs previous frame, px, after smoothing (camera speed)
    accel: np.ndarray        # (T,) max corner acceleration, px/frame^2: jitter shows up here, a steady pan does not
    slip: np.ndarray         # (T,) median px the object's own texture moved differently from our transform, t-1->t
    resid: np.ndarray        # (T,) max distance raw vs smoothed corner, px
    mask_ref: np.ndarray     # (h, w) float 0..1, object in the reference frame
    box: tuple[int, int, int, int]
    ref: int


def object_mask(im: np.ndarray, box: tuple[int, int, int, int], iters: int = 6) -> np.ndarray:
    """GrabCut from a box: CPU, good enough for a solid object on a busy background."""
    m = np.zeros(im.shape[:2], np.uint8)
    bg, fg = np.zeros((1, 65), np.float64), np.zeros((1, 65), np.float64)
    x0, y0, x1, y1 = box
    cv2.grabCut(im, m, (x0, y0, x1 - x0, y1 - y0), bg, fg, iters, cv2.GC_INIT_WITH_RECT)
    out = np.where((m == cv2.GC_FGD) | (m == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
    n, lab, stats, _ = cv2.connectedComponentsWithStats(out)
    if n > 1:
        out = np.where(lab == 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA])), 255, 0).astype(np.uint8)
    out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (25, 25)))
    return out.astype(np.float32) / 255


def object_track(objs: list[np.ndarray], ref: int, box: tuple[int, int, int, int], fps: float,
                 mask_ref: np.ndarray | None = None, work: float = 0.5, smooth: float = 0.8,
                 model: str = "affine") -> ObjTrack:
    """Homography reference->frame for every frame (see module docstring)."""
    T = len(objs)
    h, w = objs[0].shape[:2]
    if mask_ref is None:
        mask_ref = object_mask(objs[ref], box)
    sift = cv2.SIFT_create(nfeatures=3000)
    small = lambda im: cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY), None, fx=work, fy=work,
                                  interpolation=cv2.INTER_AREA)
    mref = (cv2.resize(mask_ref, None, fx=work, fy=work) > 0.5).astype(np.uint8) * 255
    mref = cv2.dilate(mref, np.ones((9, 9), np.uint8))
    kr, dr = sift.detectAndCompute(small(objs[ref]), mref)
    matcher = cv2.BFMatcher(cv2.NORM_L2)
    Sc = np.diag([1 / work, 1 / work, 1.0])
    Sc_inv = np.linalg.inv(Sc)
    raw = np.tile(np.eye(3), (T, 1, 1))
    method, inl = ["hold"] * T, np.zeros(T, int)
    good = np.zeros(T, bool)
    prev_gray = prev_H = None
    for t in range(T):
        g = small(objs[t])
        H = None
        if t == ref:
            H, n, how = np.eye(3), len(kr), "ref"
        else:
            kt, dt = sift.detectAndCompute(g, None)
            if dt is not None and dr is not None and len(kt) > 8:
                pairs = matcher.knnMatch(dr, dt, k=2)
                m = [a for a, *b in pairs if b and a.distance < 0.75 * b[0].distance]
                if len(m) >= 12:
                    A = np.float32([kr[x.queryIdx].pt for x in m])
                    B = np.float32([kt[x.trainIdx].pt for x in m])
                    Hs, msk = _fit(A, B, model)
                    n = int(msk.sum()) if msk is not None else 0
                    if Hs is not None and n >= 15 and _sane(Hs):
                        H, how = Sc @ Hs @ Sc_inv, "sift"
            if H is None and prev_gray is not None and prev_H is not None:
                H, n, how = _flow_step(prev_gray, g, prev_H, mref, Sc, Sc_inv)
        if H is None:
            how, n = "hold", 0
            H = prev_H if prev_H is not None else np.eye(3)
        else:
            good[t] = how != "hold"
        raw[t], method[t], inl[t] = H, how, n
        prev_gray, prev_H = g, H
    x0, y0, x1, y1 = box
    quad = np.float32([[x0, y0], [x1, y0], [x1, y1], [x0, y1]])
    corners = np.array([cv2.perspectiveTransform(quad[None], raw[t])[0] for t in range(T)]).reshape(T, -1)
    sm = zero_phase(corners, fps, valid=good if good.any() else None, min_cutoff=smooth, beta=0.004)
    Hs = np.array([cv2.getPerspectiveTransform(quad, sm[t].reshape(4, 2).astype(np.float32)) for t in range(T)])
    c4 = sm.reshape(T, 4, 2)
    jump = np.r_[0, np.linalg.norm(np.diff(c4, axis=0), axis=2).max(1)]
    resid = np.linalg.norm(corners.reshape(T, 4, 2) - c4, axis=2).max(1)
    acc = np.zeros(T)
    if T >= 3:
        acc[1:-1] = np.linalg.norm(c4[2:] - 2 * c4[1:-1] + c4[:-2], axis=2).max(1)
    slip = np.full(T, np.nan)
    for t in range(1, T):
        slip[t] = _slip(small(objs[t - 1]), small(objs[t]), Sc_inv @ Hs[t - 1] @ Sc, Sc_inv @ Hs[t] @ Sc, mref) / work
    return ObjTrack(Hs, method, inl, jump, acc, slip, resid, mask_ref, box, ref)


def _slip(prev: np.ndarray, cur: np.ndarray, Hp: np.ndarray, Hc: np.ndarray, mref: np.ndarray) -> float:
    """Median distance between where flow says object points went and where our transforms put them."""
    m = cv2.warpPerspective(mref, Hp, prev.shape[::-1])
    p0 = cv2.goodFeaturesToTrack(prev, 300, 0.01, 7, mask=m)
    if p0 is None or len(p0) < 8:
        return float("nan")
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    st = st.ravel() == 1
    if st.sum() < 8:
        return float("nan")
    pred = cv2.perspectiveTransform(p0[st].reshape(1, -1, 2), Hc @ np.linalg.inv(Hp))[0]
    return float(np.median(np.linalg.norm(pred - p1[st].reshape(-1, 2), axis=1)))


def _fit(A: np.ndarray, B: np.ndarray, model: str):
    """3x3 transform A->B with RANSAC. Affine by default: on a handheld clip of a few seconds the perspective
    change is small, and a homography's extra freedom turned feature noise into 40 px corner jitter (v1 ledger)."""
    if model == "homography":
        return cv2.findHomography(A, B, cv2.RANSAC, 3.0)
    M, msk = cv2.estimateAffine2D(A, B, method=cv2.RANSAC, ransacReprojThreshold=2.0, refineIters=20)
    if M is None:
        return None, None
    return np.vstack([M, [0, 0, 1]]), msk


def _sane(H: np.ndarray) -> bool:
    """Reject flips, collapses and wild perspective from bad RANSAC fits."""
    d = np.linalg.det(H[:2, :2])
    return 0.2 < d < 5 and abs(H[2, 0]) < 2e-3 and abs(H[2, 1]) < 2e-3


def _flow_step(prev: np.ndarray, cur: np.ndarray, prev_H: np.ndarray, mref: np.ndarray, Sc, Sc_inv):
    """Carry the previous homography by Lucas-Kanade flow inside the (warped) object mask."""
    Hs_prev = Sc_inv @ prev_H @ Sc
    m = cv2.warpPerspective(mref, Hs_prev, prev.shape[::-1])
    p0 = cv2.goodFeaturesToTrack(prev, 400, 0.01, 7, mask=m)
    if p0 is None or len(p0) < 12:
        return None, 0, "hold"
    p1, st, _ = cv2.calcOpticalFlowPyrLK(prev, cur, p0, None, winSize=(21, 21), maxLevel=3)
    st = st.ravel() == 1
    if st.sum() < 12:
        return None, 0, "hold"
    D, msk = _fit(p0[st].reshape(-1, 2), p1[st].reshape(-1, 2), "affine")
    if D is None or not _sane(D):
        return None, 0, "hold"
    return Sc @ D @ Hs_prev @ Sc_inv, int(msk.sum()), "flow"


# ---------------------------------------------------------------- composite

@dataclass
class Params:
    eye_y: float = 0.40           # eye line, fraction of object box height
    eye_gap: float = 0.46         # distance between eye centres, fraction of box width
    mouth_y: float = 0.66
    eye_gain: float = 1.6         # extra scale on the eyes (1 = natural size for that eye gap)
    mouth_gain: float = 1.8
    eye_rx: float = 0.80          # eye ellipse half-width as a fraction of the eye's width
    eye_ry: float = 0.55          # half-height (covers lids, not brows)
    mouth_pad: float = 0.15       # mouth ellipse padding around its widest extent
    feather: float = 0.22         # Gaussian feather sigma as a fraction of each ellipse's short axis
    tint: float = 1.0             # 1 = skin fully moved to the object's colour
    eye_tint: float = 0.75        # eyes take less of the tint (a fully yellow eye looks sick)
    bright_tint: float = 0.45     # how much of the tint eye whites and teeth take
    core_tint: float = 0.35       # how much of the tint the feature itself takes (iris, lips, mouth inside)
    tint_from: str = "median"     # median of all object pixels | "light": median of the light ones (paper, not
                                  # print) (a sticker case's black print dragged the skin to grey, v3 c1)
    turn_hold: float = 0.35       # |yaw| above this holds the last frontal face frame (0 = never): a hard head
                                  # turn smears hair over the eyes (alt take 035353, v9)
    shade: float = 1.0            # follow the object's own light across each feature (darker toward a mug's edge)
    wrap: str = "cylinder"        # flat | cylinder (vertical axis) | sphere: bend features round the object
    wrap_r: float = 0.55          # wrap radius as a fraction of box width (0.5 = the box edge is the horizon)
    texture: float = 0.7          # object's high-frequency detail laid over the skin
    edge_erode: float = 0.02      # keep features this far (fraction of box width) inside the object's outline
    obj_speed: float = 1.0        # object window playback speed (0.5 = half-speed slow motion)
    pingpong: bool = True         # play the object window forward and back if the face clip is longer
    track_smooth: float = 0.8     # One Euro min cutoff (Hz) on the object's corners: lower = calmer, more slip
    voice_pitch: float = 0.0      # semitones to raise the face clip's voice (the talking-fruit voice: +9 to +12)
    voice_formant: str = "preserved"  # preserved: a high voice that still sounds like a mouth (rubberband keeps the
                                  # formants); shifted: the classic sped-up chipmunk timbre. Timing is kept, so
                                  # the lips stay in sync either way
    voice_lufs: float | None = None  # bring the voice to this loudness (e.g. -16); None leaves the level alone
    shutter: float = 0.0          # motion blur on the features, as a fraction of each frame's object motion: a
                                  # whipped camera blurs the case but left the face sharp and pasted on (v3 c5,
                                  # frame 59). 0.5 = a 180-degree shutter
    dx: float = 0.0               # nudge all features, fraction of box width / height
    dy: float = 0.0


def _wrap_maps(box, p: "Params", shape) -> tuple[np.ndarray, np.ndarray] | None:
    """Remap from the wrapped reference frame to the flat one: a point s along the surface from the axis shows at
    x = cx + R sin(s / R), so the flat coordinate of screen x is cx + R asin((x - cx) / R). Features squeeze toward
    the object's edge as on a real mug or orange."""
    if p.wrap == "flat":
        return None
    if p.wrap not in ("cylinder", "sphere"):
        raise ValueError(f"wrap must be flat, cylinder or sphere, not {p.wrap!r}")
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    R = p.wrap_r * (x1 - x0)
    h, w = shape
    xs, ys = np.meshgrid(np.arange(w, dtype=np.float32), np.arange(h, dtype=np.float32))
    if p.wrap == "cylinder":
        u = np.clip((xs - cx) / R, -0.999, 0.999)
        return (cx + R * np.arcsin(u)).astype(np.float32), ys
    d = np.hypot(xs - cx, ys - cy)
    u = np.clip(d / R, 0, 0.999)
    k = np.where(d > 1e-6, R * np.arcsin(u) / np.maximum(d, 1e-6), 1.0)
    return (cx + (xs - cx) * k).astype(np.float32), (cy + (ys - cy) * k).astype(np.float32)


def voice_filter(semitones: float, formant: str = "preserved", lufs: float | None = None) -> str | None:
    """ffmpeg audio filter that raises a voice by `semitones` without changing its timing (rubberband), optionally
    brings it to `lufs` integrated loudness (the phone face clips came in at -33 to -36 LUFS; reels sit near -14),
    then holds the peak under -1 dBFS (AAC overshoots a 0 dBFS peak). None when there is nothing to do."""
    if formant not in ("preserved", "shifted"):
        raise ValueError(f"voice_formant must be preserved or shifted, not {formant!r}")
    if not -24 <= semitones <= 24:
        raise ValueError(f"voice_pitch {semitones} is outside -24..24 semitones")
    if lufs is not None and not -40 <= lufs <= -5:
        raise ValueError(f"voice_lufs {lufs} is outside -40..-5")
    parts = []
    if semitones:
        parts.append(f"rubberband=pitch={2 ** (semitones / 12):.6f}:formant={formant}:pitchq=quality:transients=crisp")
    if lufs is not None:
        parts += [f"loudnorm=I={lufs}:TP=-1.5:LRA=11", "aresample=48000"]
    if not parts:
        return None
    return ",".join(parts + ["alimiter=limit=0.891:level=false"])


def motion_kernel(vx: float, vy: float) -> np.ndarray | None:
    """A normalised line kernel for a blur of (vx, vy) pixels, or None when the streak is under 1.5 px."""
    n = float(np.hypot(vx, vy))
    if n < 1.5:
        return None
    r = int(np.ceil(n / 2))
    k = np.zeros((2 * r + 1, 2 * r + 1), np.float32)
    steps = max(int(np.ceil(n)) * 2, 2)
    for i in range(steps + 1):
        f = i / steps - 0.5
        k[int(round(r + f * vy)), int(round(r + f * vx))] = 1.0
    return k / k.sum()


def tint_target(lab: np.ndarray, how: str = "median") -> np.ndarray:
    """The Lab colour skin is tinted toward, from an object's (N, 3) Lab pixels. "light" keeps only the pixels above
    the midpoint of the 10th and 90th percentile lightness, so dark print on a light sticker does not pull the skin
    grey even where the print covers most of the object."""
    if how == "light":
        lo, hi = np.percentile(lab[:, 0], [10, 90])
        lab = lab[lab[:, 0] >= (lo + hi) / 2]
    elif how != "median":
        raise ValueError(f"tint_from must be median or light, not {how!r}")
    return np.median(lab, axis=0)


def placements(canon: np.ndarray, box: tuple[int, int, int, int], p: Params) -> dict[str, np.ndarray]:
    """P_k: canonical face -> object reference frame, one 3x3 per feature."""
    x0, y0, x1, y1 = box
    bw, bh = x1 - x0, y1 - y0
    cx = x0 + bw * (0.5 + p.dx)
    c = {k: canon[idx].mean(0) for k, idx in FEATURES.items()}
    gap = float(np.linalg.norm(c["eye_l"] - c["eye_r"]))
    s = p.eye_gap * bw / gap
    tgt = {"eye_r": (cx - p.eye_gap * bw / 2, y0 + bh * (p.eye_y + p.dy)),
           "eye_l": (cx + p.eye_gap * bw / 2, y0 + bh * (p.eye_y + p.dy)),
           "mouth": (cx, y0 + bh * (p.mouth_y + p.dy))}
    out = {}
    for k in FEATURES:
        g = s * (p.mouth_gain if k == "mouth" else p.eye_gain)
        out[k] = (np.array([[1, 0, tgt[k][0]], [0, 1, tgt[k][1]], [0, 0, 1]])
                  @ np.diag([g, g, 1.0]) @ np.array([[1, 0, -c[k][0]], [0, 1, -c[k][1]], [0, 0, 1]]))
    return out


def canonical_masks(ft: FaceTrack, S: np.ndarray, canon: np.ndarray, p: Params) -> dict[str, tuple]:
    """Static ellipse (centre, axes) per feature in canonical space; the mouth covers its widest open."""
    out = {}
    for k, idx in FEATURES.items():
        if k == "mouth":
            allp = np.concatenate([cv2.transform(ft.pts[i, idx][None].astype(np.float32), S[i, :2])[0]
                                   for i in np.flatnonzero(ft.ok)])
            lo, hi = np.percentile(allp, 2, axis=0), np.percentile(allp, 98, axis=0)
            c = (lo + hi) / 2
            ax = (hi - lo) / 2 * (1 + p.mouth_pad)
        else:
            q = canon[idx]
            c = q.mean(0)
            wdt = q[:, 0].max() - q[:, 0].min()
            ax = np.array([wdt * p.eye_rx, wdt * p.eye_ry])
        out[k] = (c, ax)
    return out


def _ellipse_mask(shape, M: np.ndarray, c, ax, feather: float) -> np.ndarray:
    """Canonical ellipse mapped by M (3x3) into an image of `shape`, Gaussian-feathered (float 0..1)."""
    n = 72
    th = np.linspace(0, 2 * np.pi, n, endpoint=False)
    pts = np.stack([c[0] + ax[0] * np.cos(th), c[1] + ax[1] * np.sin(th)], 1).astype(np.float32)
    q = cv2.perspectiveTransform(pts[None], M)[0]
    m = np.zeros(shape, np.float32)
    # shrink by the feather so the 50% line sits on the ellipse edge minus a bit, then blur
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    short = max(2.0, min(np.ptp(q[:, 0]), np.ptp(q[:, 1])) / 2)
    sig = max(1.0, feather * short)
    m = cv2.erode(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(sig) + 1,) * 2))
    return cv2.GaussianBlur(m, (0, 0), sig)


def _lab_stats(lab: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    s = w.sum()
    if s < 20:
        return np.full(3, np.nan), np.full(3, np.nan)
    mu = (lab * w[..., None]).reshape(-1, 3).sum(0) / s
    sd = np.sqrt((((lab - mu) ** 2) * w[..., None]).reshape(-1, 3).sum(0) / s)
    return mu, sd


@dataclass
class RenderReport:
    frames: int
    ffprobe_frames: int | None
    face_found_pct: float
    obj_lost_pct: float
    obj_methods: dict
    corner_accel_p99: float
    corner_accel_max: float
    slip_p50: float
    slip_p99: float
    colour_step_max: float
    alpha_step_max: float
    flags: list = field(default_factory=list)


def render(face_src: Path, obj_src: Path, out_dir: Path, *, model: Path, box: tuple[int, int, int, int],
           obj_start: float = 0.0, ref_t: float | None = None, face_start: float = 0.0, dur: float | None = None,
           obj_dur: float | None = None,
           p: Params | None = None, out_w: int = 1080, name: str = "fruitface", side_by_side: bool = True,
           progress=print) -> RenderReport:
    """Render the composite (+ side-by-side and per-frame ledger) into out_dir. `box` is in output pixels of the
    reference frame: `ref_t` seconds into the object window, at the window's own playback (so with obj_speed 0.5 the
    frame at ref_t is the source frame at obj_start + ref_t * 0.5)."""
    p = p or Params()
    afilter = voice_filter(p.voice_pitch, p.voice_formant, p.voice_lufs)  # before the slow part: a bad value fails at once
    out_dir.mkdir(parents=True, exist_ok=True)
    fw, fh, ffps, _ = probe(face_src)
    ow, oh, _, _ = probe(obj_src)
    W, Hh = out_w, int(round(oh * out_w / ow / 2) * 2)
    fps = ffps
    progress("face landmarks")
    ft = face_track(face_src, model, start=face_start, dur=dur)
    T = len(ft.ok)
    dur = T / fps
    progress(f"{T} face frames, found {ft.ok.mean():.1%}")
    # the object window: `obj_speed` < 1 is slow motion (real frames from a 60 fps clip), and `pingpong` plays the
    # window forward and back when the face clip is longer than the stretch where the object is in shot
    need = obj_dur if obj_dur else dur * p.obj_speed
    base = JpegFrames(frames(obj_src, W, Hh, fps / p.obj_speed, obj_start, need + 1 / fps))
    if len(base) < 2:
        raise ValueError("object window decoded fewer than 2 frames")
    seq = _sequence(len(base), T, p.pingpong)
    if seq is None:
        raise ValueError(f"object window has {len(base)} frames for {T} face frames: lengthen it or set pingpong")
    objs = base.view(seq)
    ref = int(round((ref_t or 0) * fps))
    ref = seq[min(max(ref, 0), T - 1)]
    progress("object track")
    # track the window's own frames once, then play the transforms through the ping-pong sequence: smoothing
    # across a reversal rounded the turn and made the features slip there (v6 ledger, frames 199-201)
    ob = object_track(base, ref, box, fps, smooth=p.track_smooth)  # one window frame per output frame
    ot = ObjTrack(ob.H[seq], [ob.method[i] for i in seq], ob.inliers[seq], ob.jump[seq], ob.accel[seq],
                  ob.slip[seq], ob.resid[seq], ob.mask_ref, ob.box, ob.ref)
    S, rig_err, canon = face_to_canonical(ft)
    # light zero-phase smoothing of all landmarks, used only for the soft "core" masks: raw MediaPipe points
    # shimmer by a pixel or two, which would make the tint boundary on the lips crawl
    pts_s = zero_phase(np.nan_to_num(ft.pts.reshape(T, -1)), fps, valid=ft.ok, min_cutoff=2.0,
                       beta=0.05).reshape(ft.pts.shape)
    pts_s[~ft.ok] = np.nan
    yw = yaw(ft)
    yw_s = zero_phase(np.nan_to_num(yw), fps, valid=ft.ok, min_cutoff=1.0)
    # src[t]: which face frame frame t shows. Frames turned too far (or with no face) hold the last good one.
    good = ft.ok & ((np.abs(yw_s) <= p.turn_hold) if p.turn_hold else True)
    src_i, last = np.arange(T), None
    for t in range(T):
        if good[t]:
            last = t
        elif last is not None:
            src_i[t] = last
    if not good.any():
        raise ValueError("no frontal face frame in the face clip")
    first_good = int(np.argmax(good))
    src_i[:first_good] = first_good
    P = placements(canon, box, p)
    cm = canonical_masks(ft, S, canon, p)
    bw = box[2] - box[0]
    er = max(1, int(p.edge_erode * bw))
    objm_ref = cv2.erode(ot.mask_ref, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * er + 1,) * 2))
    objm_ref = cv2.GaussianBlur(objm_ref, (0, 0), max(1.0, er / 2))
    feat_flat = {k: _ellipse_mask((Hh, W), P[k], *cm[k], p.feather) for k in FEATURES}
    wmap = _wrap_maps(box, p, (Hh, W))
    feat_ref = feat_flat if wmap is None else {
        k: cv2.remap(m, wmap[0], wmap[1], cv2.INTER_LINEAR, borderValue=0) for k, m in feat_flat.items()}

    # each feature only touches its own box: work there, not on the whole 1080x1920 frame
    ref_box = {}
    for k, m in feat_ref.items():
        ys, xs = np.nonzero(m > 1e-3)
        ref_box[k] = np.float32([[xs.min(), ys.min()], [xs.max(), ys.min()], [xs.max(), ys.max()], [xs.min(), ys.max()]])

    # per feature, the patch of the flat (unwrapped) reference that its wrapped ROI reads from
    wroi = {}
    if wmap is not None:
        for k, q in ref_box.items():
            rx0, ry0 = np.floor(q.min(0)).astype(int)
            rx1, ry1 = np.ceil(q.max(0)).astype(int) + 1
            mx, my = wmap[0][ry0:ry1, rx0:rx1], wmap[1][ry0:ry1, rx0:rx1]
            fx0, fy0 = int(np.floor(mx.min())) - 2, int(np.floor(my.min())) - 2
            fx1, fy1 = int(np.ceil(mx.max())) + 3, int(np.ceil(my.max())) + 3
            wroi[k] = (rx0, ry0, (fx1 - fx0, fy1 - fy0), mx - fx0, my - fy0,
                       np.array([[1, 0, -fx0], [0, 1, -fy0], [0, 0, 1]], np.float64),
                       np.array([[1, 0, rx0], [0, 1, ry0], [0, 0, 1]], np.float64))

    def layer(k, src, Mface, G, sz, interp=cv2.INTER_LINEAR, core_pts=None):
        """Face pixels (or, with core_pts, the soft feature core) of feature k in the output ROI: straight through
        G @ P_k @ S_t when flat, else via the flat reference patch and the wrap remap."""
        if wmap is None:
            M = G @ P[k] @ Mface
            if core_pts is not None:
                return _core(core_pts, FEATURES[k], M, sz[::-1])
            return cv2.warpPerspective(src, M, sz, flags=interp, borderMode=cv2.BORDER_REFLECT)
        rx0, ry0, fsz, mx, my, Tf, Tr0 = wroi[k]
        Mf = Tf @ P[k] @ Mface
        flat = (_core(core_pts, FEATURES[k], Mf, fsz[::-1]) if core_pts is not None else
                cv2.warpPerspective(src, Mf, fsz, flags=interp, borderMode=cv2.BORDER_REFLECT))
        bent = cv2.remap(flat, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
        return cv2.warpPerspective(bent, G @ Tr0, sz, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)

    def roi(k, H, pad=4):
        q = cv2.perspectiveTransform(ref_box[k][None], H)[0]
        x0, y0 = np.floor(q.min(0)).astype(int) - pad
        x1, y1 = np.ceil(q.max(0)).astype(int) + pad
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, W), min(y1, Hh)
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        return x0, y0, x1, y1, np.array([[1, 0, -x0], [0, 1, -y0], [0, 0, 1]], np.float64)

    # target colour per frame: the median of the object's own pixels (labels and print under one eye must not
    # pull its tint), smoothed zero-phase so a lighting change is followed without flicker
    progress("colour stats")
    tgt = np.full((T, len(FEATURES), 3), np.nan)
    q4 = np.diag([0.25, 0.25, 1.0])
    for t in range(T):
        sm = cv2.resize(objs[t], (W // 4, Hh // 4), interpolation=cv2.INTER_AREA)
        m = cv2.warpPerspective(objm_ref, q4 @ ot.H[t], (W // 4, Hh // 4)) > 0.5  # full-res ref -> 1/4 frame
        if m.sum() < 50:
            continue
        tgt[t, :] = tint_target(cv2.cvtColor(sm, cv2.COLOR_BGR2LAB)[m].astype(np.float32), p.tint_from)
    okc = ~np.isnan(tgt).any(axis=(1, 2))
    if not okc.any():
        raise ValueError("object colour could not be sampled on any frame (object mask empty?)")
    tgt_s = zero_phase(np.nan_to_num(tgt.reshape(T, -1)), fps, valid=okc, min_cutoff=0.3).reshape(T, -1, 3)
    # source skin colour per feature from the median frame: the face clip's light is fixed
    skin = {}
    mid = int(np.flatnonzero(ft.ok)[len(np.flatnonzero(ft.ok)) // 2])
    face_mid = next(f for i, f in enumerate(frames(face_src, fw, fh, None, face_start)) if i == mid)
    for k in FEATURES:
        M = P[k] @ S[mid]
        im = cv2.warpPerspective(face_mid, M, (W, Hh))
        lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
        ring = feat_flat[k] * (1 - _core(ft.pts[mid], FEATURES[k], M, (Hh, W)))  # flat space, like M
        L = lab[..., 0]
        skinw = ring * ((L > 90) & (L < 235)).astype(np.float32)
        skin[k] = _lab_stats(lab, skinw)[0]

    progress("render")
    enc = Encoder(out_dir / f"{name}.mp4", W, Hh, fps, audio=face_src, audio_start=face_start, afilter=afilter)
    sbs = None
    if side_by_side:
        sw = int(round(fw * Hh / fh / 2) * 2)
        sbs = Encoder(out_dir / f"{name}_sbs.mp4", sw + W, Hh, fps, audio=face_src, audio_start=face_start,
                      afilter=afilter)
    # each feature's centre through the track, for the shutter: zero-phase velocity (t-1 -> t+1) / 2
    blur_v = {}
    if p.shutter > 0:
        for k, q in ref_box.items():
            c = q.mean(0)[None, None].astype(np.float32)
            pos = np.array([cv2.perspectiveTransform(c, ot.H[t])[0, 0] for t in range(T)])
            v = np.gradient(pos, axis=0) if T > 1 else np.zeros_like(pos)
            blur_v[k] = v * p.shutter
    rows = []
    prev_alpha = prev_col = None
    face_iter = frames(face_src, fw, fh, None, face_start)  # streamed: a 14 s 1080p clip is 2.5 GB as arrays
    held = {}
    for t in range(T):
        face_raw = next(face_iter, None)
        if face_raw is None:
            raise ValueError(f"face clip decoded {t} frames, landmarks had {T}")
        if good[t]:
            held = {t: face_raw}  # only the latest good frame is ever needed
        if t < first_good:
            # a turned start: decode ahead once to the first good frame
            if first_good not in held:
                held = {first_good: next(f for i, f in enumerate(frames(face_src, fw, fh, None, face_start))
                                         if i == first_good)}
        face_t = face_raw if src_i[t] == t else held[src_i[t]]
        st = src_i[t]
        obj_t = objs[t]
        acc = obj_t.astype(np.float32)
        shade_q = None
        if p.shade:
            lq = cv2.cvtColor(cv2.resize(obj_t, (W // 4, Hh // 4), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2LAB)
            kq = max(5, int(bw / 4 / 5) | 1)
            shade_q = cv2.resize(cv2.medianBlur(lq[..., 0], kq), (W, Hh), interpolation=cv2.INTER_LINEAR)
            shade_q = cv2.GaussianBlur(shade_q.astype(np.float32), (0, 0), bw / 30)
        alpha_sum = 0.0
        for j, k in enumerate(FEATURES):
            kern = motion_kernel(*blur_v[k][t]) if k in blur_v else None
            r = roi(k, ot.H[t], 4 if kern is None else 4 + kern.shape[0])
            if r is None:
                continue
            x0, y0, x1, y1, Tr = r
            sz = (x1 - x0, y1 - y0)
            G = Tr @ ot.H[t]
            im = layer(k, face_t, S[st], G, sz)
            a = cv2.warpPerspective(feat_ref[k], G, sz) * cv2.warpPerspective(objm_ref, G, sz)
            lab = cv2.cvtColor(im, cv2.COLOR_BGR2LAB).astype(np.float32)
            if not np.isnan(skin[k]).any():
                shift = (tgt_s[t, j] - skin[k]) * p.tint * (1.0 if k == "mouth" else p.eye_tint)
                L, A, B = lab[..., 0], lab[..., 1] - 128, lab[..., 2] - 128
                chroma = np.sqrt(A ** 2 + B ** 2)
                bright = np.clip((L - 135) / 45, 0, 1) * np.clip(1 - chroma / 22, 0, 1)  # eye whites, teeth
                # dark pixels (pupils, the inside of the mouth) and the feature itself (iris, lips, tongue) keep
                # most of their own colour: tinting them is what turned v5's open mouth olive green
                oL = cv2.cvtColor(obj_t[y0:y1, x0:x1], cv2.COLOR_BGR2LAB)[..., 0].astype(np.float32)
                hp = oL - cv2.GaussianBlur(oL, (0, 0), 3)
                core = (layer(k, None, S[st], G, sz, core_pts=pts_s[st]) if ft.ok[st] else
                        np.zeros(sz[::-1], np.float32))
                # the object's own light under the feature (median-filtered so print does not count), relative to
                # its median: a mug darkens toward its edges, and the eyes should too
                shade = (shade_q[y0:y1, x0:x1] - tgt_s[t, j, 0]) * p.shade if p.shade else 0.0
                dark = np.clip((L - 25) / 90, 0.1, 1)
                wcore = 1 - core * (1 - p.core_tint)
                wab = (1 - bright * (1 - p.bright_tint)) * wcore * dark
                lab[..., 0] = L + (shift[0] + shade) * (1 - 0.6 * bright) * wcore * dark
                lab[..., 1] = lab[..., 1] + shift[1] * wab
                lab[..., 2] = lab[..., 2] + shift[2] * wab
                lab[..., 0] += hp * p.texture * (1 - core)
            im2 = cv2.cvtColor(np.clip(lab, 0, 255).astype(np.uint8), cv2.COLOR_LAB2BGR).astype(np.float32)
            if kern is not None:
                # blur colour premultiplied by alpha, so the streak fades out rather than smearing a dark fringe
                ab = cv2.filter2D(a, -1, kern, borderType=cv2.BORDER_CONSTANT)
                im2 = cv2.filter2D(im2 * a[..., None], -1, kern, borderType=cv2.BORDER_CONSTANT) / \
                    np.maximum(ab, 1e-4)[..., None]
                a = ab
            sub = acc[y0:y1, x0:x1]
            acc[y0:y1, x0:x1] = sub * (1 - a[..., None]) + im2 * a[..., None]
            alpha_sum += float(a.sum())
        out = np.clip(acc, 0, 255).astype(np.uint8)
        enc.write(out)
        if sbs:
            fsm = cv2.resize(face_raw, (sw, Hh), interpolation=cv2.INTER_AREA)
            sbs.write(np.hstack([fsm, out]))
        # object mask area at quarter size: only for the ledger
        objm = cv2.warpPerspective(objm_ref, q4 @ ot.H[t],
                                   (W // 4, Hh // 4))
        alpha_tot = np.float32(alpha_sum / (W * Hh))
        area = float(alpha_tot)
        col = tgt_s[t]
        rows.append({
            "frame": t, "t": round(t / fps, 4), "face_ok": int(ft.ok[t]),
            "rigid_err_px": None if np.isnan(rig_err[t]) else round(float(rig_err[t]), 3),
            "yaw": None if np.isnan(yw[t]) else round(float(yw[t]), 3), "held_from": int(src_i[t]),
            "blink": None if np.isnan(ft.blink[t]) else round(float(ft.blink[t]), 3),
            "jaw": None if np.isnan(ft.jaw[t]) else round(float(ft.jaw[t]), 3),
            "obj_method": ot.method[t], "obj_inliers": int(ot.inliers[t]),
            "corner_jump_px": round(float(ot.jump[t]), 3),
            "corner_accel_px": round(float(ot.accel[t]), 3),
            "slip_px": None if np.isnan(ot.slip[t]) else round(float(ot.slip[t]), 3), "corner_resid_px": round(float(ot.resid[t]), 3),
            "obj_mask_area": round(float(objm.mean()), 5), "alpha_area": round(area, 5),
            "alpha_step": None if prev_alpha is None else round(abs(area - prev_alpha) / max(area, 1e-6), 4),
            "colour_step": None if prev_col is None else round(float(np.abs(col - prev_col).max()), 3),
        })
        prev_alpha, prev_col = area, col
        if t % 30 == 0:
            progress(f"frame {t}/{T}")
    enc.close()
    if sbs:
        sbs.close()
    with open(out_dir / f"{name}_ledger.csv", "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    rep = _report(rows, out_dir / f"{name}.mp4")
    (out_dir / f"{name}_report.json").write_text(json.dumps({**asdict(rep), "params": asdict(p), "box": box,
                                                             "obj_start": obj_start, "ref": ref}, indent=1))
    return rep


def _core(pts: np.ndarray, idx: list[int], M: np.ndarray, shape) -> np.ndarray:
    """Soft mask of the feature itself (eye opening, lips) mapped by M: where we keep pixels as they are."""
    if np.isnan(pts[idx]).any():
        return np.zeros(shape, np.float32)
    q = cv2.perspectiveTransform(pts[idx][None].astype(np.float32), M)[0]
    m = np.zeros(shape, np.float32)
    cv2.fillPoly(m, [np.round(q).astype(np.int32)], 1.0, lineType=cv2.LINE_AA)
    r = max(1.0, 0.06 * np.ptp(q[:, 0]))
    m = cv2.dilate(m, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * int(r) + 1,) * 2))
    return cv2.GaussianBlur(m, (0, 0), r)


def _report(rows: list[dict], video: Path) -> RenderReport:
    T = len(rows)
    jumps = np.array([r["corner_accel_px"] for r in rows])
    sl = np.array([np.nan if r["slip_px"] is None else r["slip_px"] for r in rows[1:]] or [np.nan], dtype=float)
    cs = np.array([r["colour_step"] for r in rows[1:]] or [0.0], dtype=float)
    al = np.array([r["alpha_step"] for r in rows[1:]] or [0.0], dtype=float)
    meth = {}
    for r in rows:
        meth[r["obj_method"]] = meth.get(r["obj_method"], 0) + 1
    try:
        n = int(subprocess.run(["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
                                "stream=nb_read_frames", "-of", "csv=p=0", str(video)], capture_output=True,
                               text=True).stdout.strip())
    except ValueError:
        n = None
    flags = []
    if n != T:
        flags.append(f"frame count {n} != rendered {T}")
    nheld = sum(r["held_from"] != r["frame"] for r in rows)
    if nheld:
        flags.append(f"face held on {nheld} frames (head turned past turn_hold, or no face)")
    if meth.get("hold", 0):
        flags.append(f"object held (lost) on {meth['hold']} frames")
    if float(np.nanpercentile(sl, 99)) > 4:
        flags.append("features slip against the object (p99 slip above 4 px)")
    return RenderReport(T, n, round(100 * np.mean([r["face_ok"] for r in rows]), 2),
                        round(100 * meth.get("hold", 0) / T, 2), meth, round(float(np.percentile(jumps, 99)), 3),
                        round(float(jumps.max()), 3), round(float(np.nanmedian(sl)), 3),
                        round(float(np.nanpercentile(sl, 99)), 3), round(float(np.nanmax(cs)), 3), round(float(np.nanmax(al)), 4),
                        flags)
