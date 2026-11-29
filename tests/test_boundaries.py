"""The kit / formats boundary (reel engine redesign › 3.0): kit never imports a format; formats never import each other."""
import ast
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1] / "wonhee"
KIT = ["analyze", "edit", "library"]


def _imports(path: Path) -> set[str]:
    out = set()
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if isinstance(node, ast.Import):
            out |= {a.name for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            out.add(node.module)
    return out


def test_kit_does_not_import_formats():
    bad = [f"{p.relative_to(ROOT)} -> {m}" for k in KIT for p in (ROOT / k).rglob("*.py")
           for m in _imports(p) if m.startswith("wonhee.formats")]
    assert not bad, bad


def test_formats_do_not_import_each_other():
    fmt = ROOT / "formats"
    bad = []
    for d in [d for d in fmt.iterdir() if d.is_dir() and not d.name.startswith("__")]:
        for p in d.rglob("*.py"):
            for m in _imports(p):
                parts = m.split(".")
                if m.startswith("wonhee.formats.") and len(parts) > 2 and parts[2] != d.name:
                    bad.append(f"{p.relative_to(ROOT)} -> {m}")
    assert not bad, bad
