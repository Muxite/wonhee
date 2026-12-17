"""readme_kit: README assets render from a spec, stay small, and keep the identity (docs/production/readme-kit.md)."""
import json

from PIL import Image

from wonhee.edit import readme_kit as rk


def test_build_writes_every_asset_small(tmp_path):
    spec = dict(rk.EXAMPLE)
    spec["hero"] = dict(spec["hero"], size=[800, 280], effect="dots-led-wall")
    spec["curve"] = {"title": "t", "series": [{"label": "a", "values": [0.1, 0.3, 0.5]},
                                              {"label": "b", "values": [0.2, 0.6, 0.8], "hot": True}], "frames": 6}
    spec["term"] = {"steps": [{"cmd": "tool run", "out": ["ok", "score 0.9"], "hot": [1]}]}
    p = tmp_path / "readme.json"
    p.write_text(json.dumps(spec))
    files = {f.name: f for f in rk.build(p)}
    assert set(files) == {"hero.jpg", "diagram.svg", "curve.gif", "demo.gif"}
    assert all(f.stat().st_size < 500 * 1024 for f in files.values())
    assert Image.open(files["hero.jpg"]).size == (800, 280)
    assert Image.open(files["curve.gif"]).n_frames > 6


def test_diagram_legend_lists_only_used_roles_and_marks_hot():
    svg = rk.diagram(rk.EXAMPLE["diagram"])
    assert svg.startswith("<svg") and svg.endswith("</svg>")
    assert "file or report" in svg and "core logic" in svg
    assert "storage" not in svg and "outside / untrusted" not in svg
    assert rk.INK["accent"] in svg  # the hot node and edge


def test_diagram_escapes_labels():
    spec = {"zones": [{"label": "a&b", "modules": [{"label": "<m>", "nodes": [{"id": "x", "label": "1 < 2"}]}]}]}
    svg = rk.diagram(spec)
    assert "a&amp;B".lower() in svg.lower() and "&lt;m&gt;" in svg and "1 &lt; 2" in svg


def test_hero_jpeg_fits_budget(tmp_path):
    img = rk.hero(rk.Hero(title="x", value="v", proof="1 vs 2", proof_label="m", effect="dots-led-wall",
                          size=(1600, 560)))
    out = rk.save_hero(img, tmp_path / "h", max_kb=480)
    assert out.suffix == ".jpg" and out.stat().st_size <= 480 * 1024


def test_diagram_is_valid_xml_for_every_shape_and_role():
    import xml.dom.minidom
    nodes = [{"id": f"{sh}{r}", "label": "x", "shape": sh, "role": r} for sh in rk.SHAPES for r in rk.ROLES]
    svg = rk.diagram({"zones": [{"label": "z", "modules": [{"label": "m", "nodes": nodes}]}]})
    xml.dom.minidom.parseString(svg)
