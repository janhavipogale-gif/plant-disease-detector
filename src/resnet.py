"""ResNet50 (Keras-applications ImageNet weights) expressed as an ONNX graph."""
import numpy as np
import onnx_writer as ow

BLOCKS = {2: "abc", 3: "abcd", 4: "abcdef", 5: "abc"}


class Graph:
    def __init__(self, w, float16=False):
        self.w, self.nodes, self.inits, self.float16 = w, [], [], float16

    def const(self, name, arr):
        arr = np.asarray(arr, np.float32)
        if self.float16 and arr.ndim > 1:          # store large weights as float16 to halve file size
            self.inits.append(ow.tensor(name + "_h", arr.astype(np.float16)))
            self.nodes.append(ow.node("Cast", [name + "_h"], [name], to=1))
        else:
            self.inits.append(ow.tensor(name, arr))
        return name

    def get(self, layer, suffix):
        for k, v in self.w.items():
            parts = k.split("/")
            if parts[0] == layer and parts[-1].startswith(f"{layer}_{suffix}"):
                return v
        raise KeyError((layer, suffix))

    def conv_bn(self, x, conv, bn, out, stride=1, pad=0, relu=True):
        W = self.get(conv, "W").transpose(3, 2, 0, 1)          # HWIO -> OIHW
        b = self.get(conv, "b")
        gamma, beta = self.get(bn, "gamma"), self.get(bn, "beta")
        mean, var = self.get(bn, "running_mean"), self.get(bn, "running_std")  # holds variance
        scale = gamma / np.sqrt(var + 1e-3)                     # fold batch-norm into the conv
        W = W * scale[:, None, None, None]
        b = (b - mean) * scale + beta
        y = out + ("_c" if relu else "")
        self.nodes.append(ow.node("Conv", [x, self.const(conv + "_W", W), self.const(conv + "_b", b)], [y],
                                  strides=[stride, stride], pads=[pad] * 4))
        if relu:
            self.nodes.append(ow.node("Relu", [y], [out]))
        return out

    def block(self, x, stage, blk):
        s = 2 if (blk == "a" and stage > 2) else 1
        p = f"{stage}{blk}_branch"
        out = f"out{stage}{blk}"
        y = self.conv_bn(x, f"res{p}2a", f"bn{p}2a", out + "_1", stride=s)
        y = self.conv_bn(y, f"res{p}2b", f"bn{p}2b", out + "_2", pad=1)
        y = self.conv_bn(y, f"res{p}2c", f"bn{p}2c", out + "_3", relu=False)
        if blk == "a":
            x = self.conv_bn(x, f"res{p}1", f"bn{p}1", out + "_s", stride=s, relu=False)
        self.nodes.append(ow.node("Add", [y, x], [out + "_sum"]))
        self.nodes.append(ow.node("Relu", [out + "_sum"], [out]))
        return out

    def backbone(self):
        """input: NCHW float, BGR, ImageNet mean subtracted. returns name of block 5b output."""
        x = self.conv_bn("image", "conv1", "bn_conv1", "stem", stride=2, pad=3)
        self.nodes.append(ow.node("MaxPool", [x], ["pool1"], kernel_shape=[3, 3], strides=[2, 2],
                                  pads=[0, 0, 1, 1]))
        x = "pool1"
        for stage, blks in BLOCKS.items():
            for blk in blks:
                if (stage, blk) == (5, "c"):
                    return x
                x = self.block(x, stage, blk)


def build_extractor(w, path):
    """Outputs block-5b feature map (N,2048,7,7) and pooled block-5c features (N,2048)."""
    g = Graph(w)
    x5b = g.backbone()
    x5c = g.block(x5b, 5, "c")
    g.nodes.append(ow.node("GlobalAveragePool", [x5c], ["gap"]))
    g.nodes.append(ow.node("Flatten", ["gap"], ["pooled"]))
    g.nodes.append(ow.node("Identity", [x5b], ["x5b"]))
    m = ow.model(g.nodes, g.inits, [ow.value_info("image", ["N", 3, 224, 224])],
                 [ow.value_info("x5b", ["N", 2048, 7, 7]), ow.value_info("pooled", ["N", 2048])])
    open(path, "wb").write(m)
