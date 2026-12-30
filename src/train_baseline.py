"""Baseline CNN trained from scratch (NumPy implementation, 64x64 input, pixels scaled to 0-1).
conv16-pool, conv32-pool, conv64-pool, dense128, dense38."""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from preprocess import load_rgb
from metrics import summary

SIZE = 64


def conv_f(x, W, b):
    """x NHWC, W (9*Cin, Cout), 3x3 same padding."""
    n, h, w, c = x.shape
    xp = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0)))
    col = sliding_window_view(xp, (3, 3), axis=(1, 2)).reshape(n * h * w, c * 9)
    return (col @ W + b).reshape(n, h, w, -1), col


def conv_b(dy, col, W, xshape):
    n, h, w, c = xshape
    dyf = dy.reshape(n * h * w, -1)
    gW, gb = col.T @ dyf, dyf.sum(0)
    dcol = (dyf @ W.T).reshape(n, h, w, c, 3, 3)
    dxp = np.zeros((n, h + 2, w + 2, c), np.float32)
    for i in range(3):
        for j in range(3):
            dxp[:, i:i + h, j:j + w] += dcol[..., i, j]
    return dxp[:, 1:-1, 1:-1], gW, gb


def pool_f(x):
    n, h, w, c = x.shape
    r = x.reshape(n, h // 2, 2, w // 2, 2, c)
    m = r.max((2, 4))
    return m, r == m[:, :, None, :, None, :]


def pool_b(dm, mask):
    d = mask * dm[:, :, None, :, None, :]
    n, a, _, b, _, c = d.shape
    return d.reshape(n, a * 2, b * 2, c)


def forward(P, x, y=None):
    cache, h = [], x
    for i in (0, 1, 2):
        z, col = conv_f(h, P[2 * i], P[2 * i + 1])
        r = np.maximum(z, 0)
        m, mask = pool_f(r)
        cache.append((col, z > 0, mask, h.shape))
        h = m
    flat = h.reshape(len(x), -1)
    z1 = flat @ P[6] + P[7]
    a1 = np.maximum(z1, 0)
    drop = 1.0
    if y is not None:
        drop = (np.random.random(a1.shape) > 0.3).astype(np.float32) / 0.7
    a1 = a1 * drop
    logits = a1 @ P[8] + P[9]
    e = np.exp(logits - logits.max(1, keepdims=True))
    prob = e / e.sum(1, keepdims=True)
    if y is None:
        return prob
    loss = -np.log(prob[np.arange(len(y)), y] + 1e-9).mean()
    g = prob.copy(); g[np.arange(len(y)), y] -= 1; g /= len(y)
    G = [None] * 10
    G[8], G[9] = a1.T @ g, g.sum(0)
    d1 = (g @ P[8].T) * drop * (z1 > 0)
    G[6], G[7] = flat.T @ d1, d1.sum(0)
    d = (d1 @ P[6].T).reshape(h.shape)
    for i in (2, 1, 0):
        col, pos, mask, xshape = cache[i]
        d = pool_b(d, mask) * pos
        d, G[2 * i], G[2 * i + 1] = conv_b(d, col, P[2 * i], xshape)
    return loss, G


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="../work")
    ap.add_argument("--models", default="../models")
    ap.add_argument("--epochs", type=int, default=8)
    a = ap.parse_args()
    work = Path(a.work)
    d = np.load(work / "index.npz")
    with ThreadPoolExecutor(4) as pool:
        X = np.stack(list(pool.map(lambda p: load_rgb(p, SIZE), d["path"])))
    y, split = d["label"], d["split"]
    tr, va, te = (np.where(split == s)[0] for s in (0, 1, 2))
    rng = np.random.default_rng(0)
    np.random.seed(0)
    he = lambda i, o: (rng.standard_normal((i, o)) * np.sqrt(2 / i)).astype(np.float32)
    zeros = lambda n: np.zeros(n, np.float32)
    P = [he(27, 16), zeros(16), he(144, 32), zeros(32), he(288, 64), zeros(64),
         he(8 * 8 * 64, 128), zeros(128), he(128, 38) * 0.5, zeros(38)]
    M, V = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    prep = lambda ids: X[ids].astype(np.float32) / 255.0
    predict = lambda ids: np.concatenate([forward(P, prep(ids[s:s + 128])).argmax(1)
                                          for s in range(0, len(ids), 128)])
    B, t, best, history, t0 = 64, 0, 0, [], time.time()
    steps = a.epochs * (len(tr) // B)
    for ep in range(a.epochs):
        order = rng.permutation(tr)
        losses = []
        for s in range(0, len(order) - B + 1, B):
            ids = order[s:s + B]
            xb = prep(ids)
            flip = rng.random(B) < 0.5; xb[flip] = xb[flip, :, ::-1]
            flip = rng.random(B) < 0.3; xb[flip] = xb[flip, ::-1]
            rot = rng.integers(0, 4); xb = np.rot90(xb, rot, (1, 2))
            xb = np.ascontiguousarray(xb * rng.uniform(0.8, 1.2, (B, 1, 1, 1)).astype(np.float32))
            loss, G = forward(P, xb, y[ids])
            losses.append(loss); t += 1
            lr = 1.5e-3 * (0.05 + 0.95 * 0.5 * (1 + np.cos(np.pi * t / steps)))
            for i in range(10):
                M[i] = 0.9 * M[i] + 0.1 * G[i]; V[i] = 0.999 * V[i] + 0.001 * G[i] ** 2
                P[i] -= (lr * (M[i] / (1 - 0.9 ** t)) / (np.sqrt(V[i] / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
        acc = float((predict(va) == y[va]).mean())
        history.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "val_acc": acc})
        print(history[-1], f"{(time.time() - t0) / 60:.1f} min", flush=True)
        if acc > best:
            best = acc
            np.savez(Path(a.models) / "baseline_cnn.npz", *P)
    z = np.load(Path(a.models) / "baseline_cnn.npz")
    P = [z[f"arr_{i}"] for i in range(10)]
    res = {"val_accuracy": best, "test": summary(y[te], predict(te)), "history": history}
    json.dump(res, open(work / "baseline_results.json", "w"), indent=1)
    print(res["test"])
