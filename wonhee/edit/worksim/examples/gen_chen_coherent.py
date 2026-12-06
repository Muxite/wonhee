"""Chen-notation ER (rectangle entity, diamond relationship, ellipse attribute, triangle ISA) on a tidy grid: the same
domains as gen_coherent.py, every relationship diamond between its two entities, attributes in fixed slots around
their entity, and a build order that grows out from users one domain at a time.
Usage: python3 gen_chen_coherent.py specs/spy26.json specs/chen_c.json"""
import json, sys

src = json.load(open(sys.argv[1])); E0 = {e["id"]: e for e in src["entities"]}
EW, EH, AW, AH, DW, DH, TWD, THD = 170, 58, 124, 46, 118, 78, 120, 96
CW, CH = 600, 400                       # grid cell (entity centre to centre)
shapes, links = {}, []

def add(i, title, shape, w, h, cx, cy, **kw):
    shapes[i] = {"id": i, "title": title, "shape": shape, "w": w, "h": h, "x": round(cx - w / 2), "y": round(cy - h / 2),
                 "fields": [], **kw}

def centre(i): s = shapes[i]; return s["x"] + s["w"] / 2, s["y"] + s["h"] / 2

def clash(cx, cy, w, h, pad=22):
    return any(not (cx + w / 2 + pad < s["x"] or s["x"] + s["w"] + pad < cx - w / 2 or cy + h / 2 + pad < s["y"]
                    or s["y"] + s["h"] + pad < cy - h / 2) for s in shapes.values())

# entities on the grid (col, row): profiles on top, users -> sessions -> page_views spine, device and network left,
# what sessions record right (an ISA hierarchy), cookies bottom left
GRID = {"shadow": (1, 0), "risk": (2, 0), "brokers": (3, 0),
        "devices": (1, 1), "users": (2, 1),
        "geo": (0, 2), "ips": (1, 2), "sessions": (2, 2), "events": (3, 2),
        "cookies": (1, 3), "views": (2, 3)}
TITLE = {"events": "behavior_events"}
for i, (c, r) in GRID.items():
    add(i, TITLE.get(i) or E0[i]["title"], "rect", EW, EH, c * CW, r * CH)
# ISA: behavior_events splits into the three things it records, in a row under it
ex, ey = centre("events")
add("isa", "ISA", "triangle", TWD, THD, ex, ey + 175)
KIDS = ["mouse", "keys", "clip"]
for k, i in enumerate(KIDS):
    add(i, E0[i]["title"], "rect", EW, EH, ex + (k - 1) * 230 + 60, ey + 360)
links += [{"a": "events", "b": "isa", "ca": "none", "cb": "none"}] + \
         [{"a": "isa", "b": i, "ca": "none", "cb": "none"} for i in KIDS]

# relationships: a diamond halfway between its two entities, verb from the schema
RELS = [("users", "sessions", "starts"), ("users", "devices", "owns"), ("devices", "sessions", "runs"),
        ("ips", "sessions", "routes"), ("geo", "ips", "locates"), ("users", "shadow", "mirrors"),
        ("users", "risk", "scores"), ("users", "brokers", "sold_in"), ("sessions", "views", "has"),
        ("sessions", "events", "records"), ("sessions", "cookies", "sets")]
dia = {}
for k, (a, b, verb) in enumerate(RELS):
    (ax, ay), (bx, by) = centre(a), centre(b)
    mx, my = (ax + bx) / 2, (ay + by) / 2
    for dx, dy in [(0, 0), (0, -60), (0, 60), (-70, 0), (70, 0), (-70, -60), (70, 60)]:
        if not clash(mx + dx, my + dy, DW, DH, 10):
            break
    rid = f"r{k}"; add(rid, verb, "diamond", DW, DH, mx + dx, my + dy); dia[(a, b)] = rid
    links += [{"a": a, "b": rid, "ca": "1", "cb": "none"}, {"a": rid, "b": b, "ca": "none", "cb": "N"}]

# attributes: the key (underlined) plus one more, in the first free slot around the entity
SLOTS = [(-175, -95), (175, -95), (-175, 95), (175, 95), (0, -120), (0, 120), (-230, 0), (230, 0), (-120, 150), (120, 150)]
ATTR = {"events": [("id", "bigint", "PK"), ("captured_at", "timestamp", "")]}
# hubs keep their attributes on the side no relationship line uses
PREF = {"users": [(235, -60), (235, 60), (175, -120)], "sessions": [(175, -100), (175, 100), (-175, 100)]}
attrs = {}
for i in list(GRID) + KIDS:
    fl = ATTR.get(i) or E0[i]["fields"]
    pick = [f for f in fl if f[2] == "PK"][:1] + [f for f in fl if f[2] not in ("PK", "FK")][:1]
    cx, cy = centre(i); attrs[i] = []
    for f in pick:
        for dx, dy in PREF.get(i, []) + (SLOTS if i not in KIDS else [(0, 105), (-150, 95), (150, 95)] + SLOTS):
            if not clash(cx + dx, cy + dy, AW, AH):
                aid = f"{i}.{f[0]}"
                add(aid, f[0] if len(f[0]) <= 13 else f[0][:12] + ".", "ellipse", AW, AH, cx + dx, cy + dy, pk=f[2] == "PK")
                links.append({"a": i, "b": aid, "ca": "none", "cb": "none"}); attrs[i].append(aid)
                break

# build order: drop an entity, its attributes, then every relationship that now has both ends
L = {(l["a"], l["b"]): k for k, l in enumerate(links)}
pre_e = ["users", "sessions"]
pre = set(pre_e) | {a for i in pre_e for a in attrs[i]} | {dia[("users", "sessions")]}
seq = ["devices", "ips", "geo",                 # what they use, where from (left)
       "shadow", "risk", "brokers",             # who they really are, and who buys it (top)
       "events", "isa", "mouse", "keys", "clip",  # everything they do (right)
       "views", "cookies"]                      # and what they look at (bottom)
order, placed, done = [], set(pre), set(k for (a, b), k in L.items() if a in pre and b in pre)
def link(a, b):
    k = L.get((a, b), L.get((b, a)))
    if k is not None and k not in done: done.add(k); order.append(["edge", k])
for i in seq:
    order.append(["drop", i]); placed.add(i)
    if i == "isa": link("events", "isa")
    if i in KIDS: link("isa", i)
    for aid in attrs.get(i, []):
        order.append(["drop", aid]); placed.add(aid); link(i, aid)
    for (a, b), rid in dia.items():
        if rid not in placed and a in placed and b in placed:
            order.append(["drop", rid]); placed.add(rid); link(a, rid); link(rid, b)
assert placed == set(shapes), set(shapes) - placed
spec = {"seed": 12, "camera": "auto", "zoom": 1.4, "layout": "split", "style": "chen", "file": "er-diagram.drawio",
        "palette": "Entity Relation", "caption": src["caption"], "entities": list(shapes.values()), "edges": links,
        "order": order, "pre": sorted(pre)}
json.dump(spec, open(sys.argv[2], "w"), indent=0)
print(len(shapes), "shapes", len(links), "links", len(pre), "pre", len(order), "steps")
