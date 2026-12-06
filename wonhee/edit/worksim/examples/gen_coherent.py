"""Re-lay spy26 coherently: tables grouped by domain in aligned columns, short links, and a build order that grows
outward from users one domain at a time (the camera sweeps instead of jumping).
Usage: python3 gen_coherent.py specs/spy26.json specs/spy26c.json"""
import json, sys

src, dst = sys.argv[1], sys.argv[2]
s = json.load(open(src))
E = {e["id"]: e for e in s["entities"]}
TW, HDR, ROW, GX, GY = 250, 36, 30, 150, 70
h = lambda i: HDR + ROW * len(E[i]["fields"])

# every table sits next to the table it links to, so no line crosses a table:
#   a row above: the profiles hung off users;  col 2: the users -> sessions -> page_views spine;
#   col 1: device, network and cookies (all hang off sessions or devices);  col 0: the device's fingerprints;
#   col 3: what each session records, then the over-normalised time tables
COLS = [
    ["canvas", "webgl", "audio"],
    ["fps", "devices", "ips", "geo", "sensors", "cookies", "trackers"],
    ["users", "sessions", "views", "clicks"],
    ["mouse", "keys", "clip", "replays", "timestamps", "d_year", "d_hour"],
]
ROW_ABOVE = ["shadow", "behavior", "risk", "consent", "brokers"]
for c, col in enumerate(COLS):
    y = 0
    for i in col:
        E[i]["x"], E[i]["y"] = c * (TW + GX), y
        y += h(i) + GY
body_w = len(COLS) * (TW + GX) - GX
band_w = len(ROW_ABOVE) * (TW + GX) - GX
band_h = max(h(i) for i in ROW_ABOVE)
for k, i in enumerate(ROW_ABOVE):
    E[i]["x"], E[i]["y"] = (body_w - band_w) / 2 + k * (TW + GX), -(band_h + 2 * GY)
assert sorted([i for col in COLS for i in col] + ROW_ABOVE) == sorted(E), "every table placed once"

# timestamps only links to its neighbours (users, sessions) and its dims; the cross-diagram time links go
s["edges"] = [d for d in s["edges"] if "timestamps" not in (d["a"], d["b"])
              or {d["a"], d["b"]} & {"users", "sessions", "d_year", "d_hour"} - {"timestamps"}]

# the two tables that linked to nothing now link to something
edges = s["edges"]
have = {(d["a"], d["b"]) for d in edges}
for a, b, ca, cb in [("users", "behavior", "one", "one"), ("trackers", "cookies", "one", "many")]:
    if (a, b) not in have:
        edges.append({"a": a, "b": b, "ca": ca, "cb": cb})

# build order: the core is on the canvas at t=0, then domain by domain, each table followed by its links back
pre = ["users", "sessions", "devices", "views"]   # a tight cluster in the opening frame
seq = ["shadow", "behavior", "risk", "consent", "brokers",          # who they are (above)
       "fps", "canvas", "webgl", "audio",                           # what they use (left)
       "clicks", "mouse", "keys", "clip", "replays", "sensors",     # what they do (middle-right)
       "ips", "geo", "cookies", "trackers",                         # where they are (left)
       "timestamps", "d_year", "d_hour"]                            # and when, to the second (bottom right)
assert sorted(pre + seq) == sorted(E)
order, placed, done = [], set(pre), set()
for i in seq:
    order += [["drop", i], ["fill", i]]
    placed.add(i)
    for k, d in enumerate(edges):
        if k not in done and d["a"] in placed and d["b"] in placed:
            done.add(k); order.append(["edge", k])
s.update(pre=pre, order=order, edges=edges, entities=list(E.values()))
json.dump(s, open(dst, "w"), indent=0)
print("tables", len(E), "edges", len(edges), "steps", len(order), "width", len(COLS) * (TW + GX) - GX,
      "height", max(sum(h(i) + GY for i in col) - GY for col in COLS) + band_h + 2 * GY)
