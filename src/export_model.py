"""Build the deployable model: models/plant_resnet50.onnx + models/model_meta.npz."""
import argparse, json
from pathlib import Path
import numpy as np
import onnx_writer as ow
from h5_reader import load_h5
from resnet import Graph


def export(weights_h5, params, classes, out_dir):
    W1, b1, W2, b2, W3, b3, Wh, bh = params
    g = Graph(load_h5(weights_h5), float16=True)
    x = g.backbone()
    for i, (W, b, shape, pad) in enumerate([(W1, b1, (512, 2048, 1, 1), 0), (W2, b2, (512, 512, 3, 3), 1),
                                            (W3, b3, (2048, 512, 1, 1), 0)]):
        inp = x if i == 0 else f"ft{i - 1}_r"
        g.nodes.append(ow.node("Conv", [inp, g.const(f"ft_W{i}", W.T.reshape(shape)), g.const(f"ft_b{i}", b)],
                               [f"ft{i}"], pads=[pad] * 4))
        if i < 2:
            g.nodes.append(ow.node("Relu", [f"ft{i}"], [f"ft{i}_r"]))
    g.nodes += [ow.node("Add", ["ft2", x], ["sum"]), ow.node("Relu", ["sum"], ["features"]),
                ow.node("GlobalAveragePool", ["features"], ["gap"]), ow.node("Flatten", ["gap"], ["pooled"]),
                ow.node("Gemm", ["pooled", g.const("head_W", Wh), g.const("head_b", bh)], ["logits"]),
                ow.node("Softmax", ["logits"], ["probs"], axis=1)]
    m = ow.model(g.nodes, g.inits, [ow.value_info("image", ["N", 3, 224, 224])],
                 [ow.value_info("probs", ["N", len(classes)]), ow.value_info("features", ["N", 2048, 7, 7])])
    out_dir = Path(out_dir)
    (out_dir / "plant_resnet50.onnx").write_bytes(m)
    np.savez(out_dir / "model_meta.npz", head_W=Wh, classes=np.array(classes))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="../work")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--models", default="../models")
    a = ap.parse_args()
    z = np.load(Path(a.work) / "finetuned.npz")
    export(a.weights, [z[f"arr_{i}"] for i in range(8)], json.load(open(Path(a.work) / "classes.json")), a.models)
    print("exported")
