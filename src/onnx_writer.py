"""Tiny ONNX serialiser (protobuf wire format) so no `onnx` package is needed."""
import numpy as np


def _varint(n):
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _int(field, v):
    return _varint(field << 3) + _varint(v)


def _bytes(field, b):
    if isinstance(b, str):
        b = b.encode()
    return _varint((field << 3) | 2) + _varint(len(b)) + b


_DTYPE = {np.dtype("float32"): 1, np.dtype("int64"): 7, np.dtype("float16"): 10}


def tensor(name, arr):
    arr = np.ascontiguousarray(arr)
    return (b"".join(_int(1, d) for d in arr.shape) + _int(2, _DTYPE[arr.dtype])
            + _bytes(8, name) + _bytes(9, arr.tobytes()))


def node(op, inputs, outputs, **attrs):
    msg = b"".join(_bytes(1, i) for i in inputs) + b"".join(_bytes(2, o) for o in outputs)
    msg += _bytes(3, outputs[0]) + _bytes(4, op)
    for k, v in attrs.items():
        a = _bytes(1, k)
        if isinstance(v, int):
            a += _int(3, v) + _int(20, 2)
        elif isinstance(v, float):
            a += _varint((2 << 3) | 5) + np.float32(v).tobytes() + _int(20, 1)
        else:
            a += b"".join(_int(8, x) for x in v) + _int(20, 7)
        msg += _bytes(5, a)
    return msg


def value_info(name, shape, elem=1):
    dims = b"".join(_bytes(1, _bytes(2, d) if isinstance(d, str) else _int(1, d)) for d in shape)
    ttype = _int(1, elem) + _bytes(2, dims)
    return _bytes(1, name) + _bytes(2, _bytes(1, ttype))


def model(nodes, inits, inputs, outputs, opset=13):
    g = b"".join(_bytes(1, n) for n in nodes) + _bytes(2, "g")
    g += b"".join(_bytes(5, t) for t in inits)
    g += b"".join(_bytes(11, v) for v in inputs) + b"".join(_bytes(12, v) for v in outputs)
    return _int(1, 8) + _bytes(7, g) + _bytes(8, _int(2, opset))
