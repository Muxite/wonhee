"""A deformable conv split into strips of rows gives the same output. The graph is a small copy of the BiRefNet
export (same node names and order), random weights, no download. `onnx` is not a dependency:
`uv run --with onnx pytest tests/test_onnx_strips.py`."""
import numpy as np
import onnxruntime as ort
import pytest

from wonhee.edit import onnx_strips

onnx = pytest.importorskip("onnx")
from onnx import TensorProto, helper, numpy_helper  # noqa: E402

P = "/decoder/dec_att/aspp_deforms.2/atrous_conv/"


def deform_model(c=4, k=3, h=13, w=11, out_ch=5, stride=None):
    """The gather-based deformable conv the exporter writes: x, offsets and modulator in, one conv out."""
    rng, nodes, inits = np.random.default_rng(1), [], []

    def const(name, value):
        nodes.append(helper.make_node("Constant", [], [f"{P}{name}_c"], name=f"{P}{name}_const",
                                      value=numpy_helper.from_array(np.array(value))))
        return f"{P}{name}_c"

    def add(op, name, inputs, **kw):
        nodes.append(helper.make_node(op, inputs, [f"{P}{name}_output_0"], name=P + name, **kw))
        return f"{P}{name}_output_0"

    def reshape(i, t, shape):
        return add("Reshape", f"Reshape_{i}", [t, const(f"Reshape_{i}", np.array(shape, np.int64))])

    pad, n = k // 2, k * k
    ph, pw = h + 2 * pad, w + 2 * pad
    base = np.stack(np.meshgrid(np.arange(k), np.arange(k), indexing="ij")).reshape(2, n)
    grid = np.stack(np.meshgrid(np.arange(h), np.arange(w), indexing="ij"))
    pos = (base.T[:, :, None, None] + grid[None]).astype(np.float32)[None, None]  # 1,1,n,2,h,w
    at = add("Add", "Add", [const("base", pos), "offsets"])
    lo = add("Floor", "Floor", [at])
    cell = add("Cast", "Cast", [lo], to=TensorProto.INT64)
    frac = add("Sub", "Sub", [at, lo])

    def part(name, t, i):
        return add("Slice", name, [t, const(name + "s", np.array([i])), const(name + "e", np.array([i + 1])),
                                   const(name + "a", np.array([3]))])

    y0, x0 = part("Slice", cell, 0), part("Slice_1", cell, 1)
    y1, x1 = add("Add", "Add_1", [y0, const("one", np.array(1))]), add("Add", "Add_2", [x0, const("one2", np.array(1))])
    ys, xs = [np.array(0), np.array(ph - 1)], [np.array(0), np.array(pw - 1)]
    clip = [add("Clip", nm, [t, const(nm + "l", lim[0]), const(nm + "h", lim[1])])
            for nm, t, lim in (("Clip", y0, ys), ("Clip_1", x0, xs), ("Clip_2", y1, ys), ("Clip_3", x1, xs))]
    fy, fx = part("Slice_2", frac, 0), part("Slice_3", frac, 1)
    gy, gx = (add("Sub", nm, [const(nm + "1", np.array(1, np.float32)), t]) for nm, t in (("Sub_1", fy), ("Sub_2", fx)))
    weights = [add("Mul", f"Mul_{i}", pair) for i, pair in enumerate(((gx, gy), (fx, fy), (gx, fy), (fx, gy)), 1)]
    weights = [reshape(i, t, [1, 1, 1, n, h, w]) for i, t in enumerate(weights, 1)]
    padded = add("Pad", "Pad", ["x", const("pads", np.array([0, 0, pad, pad, 0, 0, pad, pad]))])
    padded = reshape(5, padded, [1, 1, c, ph, pw])
    corners = []
    for i, (y, x) in enumerate(((0, 1), (2, 3), (2, 1), (0, 3))):
        r = 6 + 3 * i
        points = add("Concat", f"Concat_{i}", [reshape(r, clip[y], [1, 1, n * h * w, 1]),
                                               reshape(r + 1, clip[x], [1, 1, n * h * w, 1])], axis=3)
        src = add("Transpose", f"Transpose_{2 * i}", [padded], perm=[0, 1, 3, 4, 2])
        got = add("GatherND", f"GatherND_{i}", [src, points], batch_dims=2)
        got = add("Transpose", f"Transpose_{2 * i + 1}", [got], perm=[0, 1, 3, 2])
        got = reshape(r + 2, got, [1, 1, c, n, h, w])
        corners.append(add("Mul", f"Mul_{5 + i}", [weights[i], got]))
    total = add("Sum", "Sum", corners)
    mod = add("Mul", "Mul", ["modulator", const("two", np.array(2, np.float32))])
    total = add("Mul", "Mul_9", [total, reshape(18, mod, [1, 1, 1, n, h, w])])
    total = reshape(19, total, [1, c, k, k, h, w])
    total = add("Transpose", "Transpose_8", [total], perm=[0, 1, 4, 2, 5, 3])
    total = reshape(20, total, [1, c, h * k, w * k])
    inits.append(numpy_helper.from_array(rng.normal(size=(out_ch, c, k, k)).astype(np.float32), "weight"))
    add("Conv", "Conv", [total, "weight"], kernel_shape=[k, k], strides=stride or [k, k])

    def info(name, shape):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)

    g = helper.make_graph(nodes, "deform", [info("x", [1, c, h, w]), info("offsets", [1, 1, n, 2, h, w]),
                                            info("modulator", [1, n, h, w])],
                          [info(f"{P}Conv_output_0", [1, out_ch, None, None])], inits)
    model = helper.make_model(g, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)
    feeds = {"x": rng.normal(size=(1, c, h, w)), "offsets": rng.normal(scale=3, size=(1, 1, n, 2, h, w)),
             "modulator": rng.random((1, n, h, w))}
    return model, {name: v.astype(np.float32) for name, v in feeds.items()}


def run(model, feeds):
    return ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, feeds)[0]


@pytest.mark.parametrize("rows", [1, 4, 12])  # 13 rows: the last strip is a short one
def test_strips_give_the_same_output(rows):
    model, feeds = deform_model()
    want = run(model, feeds)
    assert onnx_strips.strip_model(model, strip_mb=rows * 4 * 4 * 9 * 11 / 2**20) == 1
    assert sum(n.op_type == "Conv" for n in model.graph.node) == -(-13 // rows)
    onnx.checker.check_model(model)
    np.testing.assert_allclose(run(model, feeds), want, rtol=1e-5, atol=1e-5)


def test_a_conv_with_overlapping_rows_is_left_alone():
    model, _ = deform_model(stride=[1, 1])
    assert onnx_strips.strip_model(model, strip_mb=0.001) == 0


def test_strip_file_is_built_once_and_other_models_pass_through(tmp_path, monkeypatch):
    model, _ = deform_model()
    monkeypatch.setattr(onnx_strips.strip_model, "__defaults__", (0.001,))
    src = tmp_path / "biref.onnx"
    onnx.save(model, src)
    out = onnx_strips.strip_file(src)
    assert out != src and out.exists() and not list(tmp_path.glob("*.part"))
    built = out.stat().st_mtime_ns
    assert onnx_strips.strip_file(src) == out and out.stat().st_mtime_ns == built
    broken = tmp_path / "other.onnx"
    del model.graph.node[-1]
    onnx.save(model, broken)
    assert onnx_strips.strip_file(broken) == broken
