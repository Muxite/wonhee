import math
from dataclasses import dataclass
@dataclass(frozen=True)
class Focus:
    t: float; rect: tuple; zoom: float | None = None
ss = lambda u: 6*u**5-15*u**4+10*u**3
class CameraPath:
    def __init__(s, kf, size): s.keyframes = kf; s.W, s.H = size
    def at(s, t):
        kf = s.keyframes
        if t <= kf[0][0]: return tuple(kf[0][1:])
        if t >= kf[-1][0]: return tuple(kf[-1][1:])
        for a, b in zip(kf, kf[1:]):
            if a[0] <= t <= b[0]:
                if b[0] == a[0]: return tuple(b[1:])
                u = ss((t-a[0])/(b[0]-a[0]))
                return tuple(p+(q-p)*u for p, q in zip(a[1:], b[1:]))
    def view_rect(s, t):
        cx, cy, z = s.at(t); w, h = s.W/z, s.H/z; return (cx-w/2, cy-h/2, w, h)
def plan_camera(focuses, *, size, duration, min_zoom=1.0, max_zoom=2.5, margin=0.15, lead=0.4, max_pan_speed=0.9,
                max_zoom_speed=1.5, deadzone=0.6, min_gap=0.6):
    W, H = size
    fs = sorted(focuses, key=lambda f: f.t); merged = []
    for f in fs:
        if merged and f.t - merged[-1][-1].t < min_gap: merged[-1].append(f)
        else: merged.append([f])
    groups = []
    for g in merged:
        x0 = min(f.rect[0] for f in g); y0 = min(f.rect[1] for f in g)
        x1 = max(f.rect[0]+f.rect[2] for f in g); y1 = max(f.rect[1]+f.rect[3] for f in g)
        z = next((f.zoom for f in g if f.zoom is not None), None)
        groups.append(Focus(g[0].t, (x0, y0, x1-x0, y1-y0), z))
    def clampc(cx, cy, z):
        hw, hh = W/z/2, H/z/2
        return min(max(cx, hw), W-hw), min(max(cy, hh), H-hh)
    def target(f):
        x, y, w, h = f.rect; p = margin*max(w, h, 40); pw, ph = w+2*p, h+2*p
        z = min(max(f.zoom, min_zoom), max_zoom) if f.zoom is not None else max(min_zoom, min(max_zoom, W/pw, H/ph))
        cx, cy = clampc(x+w/2, y+h/2, z); return (cx, cy, z), (x-p, y-p, pw, ph)
    cur = (W/2, H/2, min_zoom); kf = [(0.0, *cur)]; free = 0.0
    for f in groups:
        tgt, pad = target(f)
        vw, vh = W/cur[2]*deadzone, H/cur[2]*deadzone
        dz = (cur[0]-vw/2, cur[1]-vh/2, vw, vh)
        if (pad[0] >= dz[0] and pad[1] >= dz[1] and pad[0]+pad[2] <= dz[0]+dz[2] and pad[1]+pad[3] <= dz[1]+dz[3]
                and abs(tgt[2]-cur[2]) <= 0.1*cur[2]):
            free = max(free, f.t+0.5); continue
        k = 1.875*1.02
        D = max(math.dist(cur[:2], tgt[:2])/(max_pan_speed*W)*k, abs(tgt[2]-cur[2])/max_zoom_speed*k, 0.25)
        arrive = f.t - lead/2; start = max(arrive - D, free); arrive = start + D
        start = min(start, duration); arrive = min(arrive, duration)
        if start > kf[-1][0]: kf.append((start, *cur))
        kf.append((arrive, *tgt)); cur = tgt; free = max(arrive, f.t+0.5)
    return CameraPath(kf, size)
