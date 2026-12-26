"""Run a BiRefNet mask model in a third of the memory: its big deformable convs work one strip of rows at a time.

The ONNX export writes a deformable conv as four gathers (one per bilinear corner) that hold every sample of every
output pixel at once: 64 channels x 49 samples x 256 x 256 = 784 MB each, several alive together, so one cut-out
peaked at 7 to 10 GB whatever the photo size. The conv that ends the block steps by its own kernel size, so no output
row reads another row's samples. `strip_model` copies the block once per strip of rows and joins the results: same
weights, same maths (masks differ by under 1e-5, float rounding), and less memory traffic, so it is faster too.

`strip_file` keeps the rewritten model beside the original. It is built once per machine, which needs the `onnx` package
(not a dependency; running the result does not need it). Without it cut-outs still work, with the old memory use:

    uv run --with onnx python -m wonhee.edit.onnx_strips      # both models, if they are downloaded
"""
from __future__ import annotations

import logging
import os
import shutil
from pathlib import Path

STRIP_MB = 32  # one corner's samples per strip: 32 beat 100 on time (8 s against 9 s a photo, jifan 2026-12-26)
VERSION = 1  # bump when the rewrite changes: the old file is ignored
_CUT = {"Mul_1": 4, "Mul_2": 4, "Mul_3": 4, "Mul_4": 4, "Clip": 4, "Clip_1": 4, "Clip_2": 4, "Clip_3": 4, "Mul": 2}
_ROWS = {1, 2, 3, 4, 8, 11, 14, 17, 18, 19}  # Reshape_N whose shape holds the rows second to last
_POINTS = {6, 7, 9, 10, 12, 13, 15, 16}  # ... whose third entry is samples x rows x columns
_JOIN = 20  # ... the last one: rows x kernel


def strip_model(model, strip_mb: float = STRIP_MB) -> int:
    """Rewrite the deformable convs of an exported BiRefNet in place. Returns how many were split (0 = nothing to do)."""
    import numpy as np
    import onnx
    from onnx import helper, numpy_helper

    g = model.graph
    const = {n.output[0]: numpy_helper.to_array(n.attribute[0].t) for n in g.node
             if n.op_type == "Constant" and n.attribute[0].name == "value"}
    nodes = {n.name: n for n in g.node}
    replaced: dict[str, list] = {}
    dropped: set[str] = set()
    for conv in g.node:
        if conv.op_type != "Conv" or not conv.name.endswith("/atrous_conv/Conv"):
            continue
        p = conv.name[: -len("Conv")]
        kernel = next(list(a.ints) for a in conv.attribute if a.name == "kernel_shape")
        strides = next((list(a.ints) for a in conv.attribute if a.name == "strides"), [1, 1])
        if strides != kernel:  # rows would not be independent
            continue
        _, ch, k, _, height, width = const[nodes[p + "Reshape_19"].input[1]].tolist()
        rows = max(1, int(strip_mb * 2**20 / (4 * ch * k * k * width)))
        if rows >= height:
            continue
        cut = {f"{p}{name}_output_0": axis for name, axis in _CUT.items()}
        body = _body(g.node, conv, p, cut, const)
        out = []
        parts = []
        for start in range(0, height, rows):
            n_rows = min(rows, height - start)
            tag = f"/rows{start}"
            names = {}
            for tensor, axis in cut.items():
                bounds = []
                for what, v in (("start", start), ("end", start + n_rows), ("axis", axis)):
                    bounds.append(f"{tensor}{tag}_{what}")
                    g.initializer.append(numpy_helper.from_array(np.array([v], np.int64), bounds[-1]))
                names[tensor] = tensor + tag
                out.append(helper.make_node("Slice", [tensor, *bounds], [tensor + tag], name=f"{tensor}{tag}_slice"))
            for node in body:
                copy = onnx.NodeProto()
                copy.CopyFrom(node)
                copy.name = node.name + tag
                for j, t in enumerate(node.input):
                    copy.input[j] = names.get(t, t)
                if node.op_type == "Reshape":
                    shape = const[node.input[1]].copy()
                    index = int(node.name.rsplit("_", 1)[1])
                    if index in _ROWS:
                        shape[-2] = n_rows
                    elif index in _POINTS:
                        shape[2] = k * k * n_rows * width
                    elif index == _JOIN:
                        shape[2] = n_rows * k
                    else:
                        raise ValueError(f"unexpected {node.name}")
                    copy.input[1] = f"{node.name}{tag}_shape"
                    g.initializer.append(numpy_helper.from_array(shape, copy.input[1]))
                for j, t in enumerate(node.output):
                    names[t] = copy.output[j] = t + tag
                out.append(copy)
            parts.append(names[conv.output[0]])
        out.append(helper.make_node("Concat", parts, [conv.output[0]], name=conv.name + "_rows", axis=2))
        replaced[conv.name] = out
        dropped |= {n.name for n in body}
    if replaced:
        kept = []
        for n in g.node:
            if n.name in replaced:
                kept += replaced[n.name]
            elif n.name not in dropped:
                kept.append(n)
        used = {t for n in kept for t in n.input}
        kept = [n for n in kept if n.op_type != "Constant" or n.output[0] in used]
        del g.node[:]
        g.node.extend(kept)
        del g.value_info[:]  # shapes recorded for the old nodes
    return len(replaced)


def _body(all_nodes, conv, p: str, cut: dict, const: dict) -> list:
    """The nodes from the cut tensors to the conv, in order. The padded input and its transposes stay shared."""
    shared = {f"{p}Reshape_5_output_0"}
    shared |= {n.output[0] for n in all_nodes if n.op_type == "Transpose" and n.input[0] in shared}
    need, body = {conv.output[0]}, []
    for n in reversed(all_nodes):
        if need.intersection(n.output):
            body.append(n)
            need |= {t for t in n.input if t.startswith(p) and t not in cut and t not in const and t not in shared}
    return body[::-1]


def strip_file(path: Path) -> Path:
    """The strip version of the model at `path`, built on first use. The original if it can't be built here."""
    out = path.with_name(f"{path.stem}.strips{VERSION}.onnx")
    if out.exists() and out.stat().st_mtime >= path.stat().st_mtime:
        return out
    tmp = out.with_name(f"{out.name}.{os.getpid()}.part")
    try:
        import onnx
        model = onnx.load(str(path))
        if not strip_model(model):
            return path
        onnx.save(model, str(tmp))
        shutil.copymode(path, tmp)
        tmp.replace(out)
    except (ImportError, OSError, KeyError, StopIteration, ValueError) as e:  # another export, read-only or full disk
        tmp.unlink(missing_ok=True)
        logging.getLogger(__name__).warning("cut-out model runs without strips (7 GB or more, not 3): %s; see %s", e, __name__)
        return path
    return out


if __name__ == "__main__":
    from wonhee.config import get_settings
    from wonhee.edit.mask import MODELS
    for kind in ("birefnet-lite", "birefnet"):
        if (model_file := get_settings().home / "models" / MODELS[kind].file).exists():
            print(strip_file(model_file))
