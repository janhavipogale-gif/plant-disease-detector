"""Transfer learning stage 2: fine-tune ResNet50's last residual block (conv5_block3) plus the head.
Batch-norm statistics stay frozen (folded into the convolution weights). Gradients are written in NumPy."""
import argparse, json, time
from pathlib import Path
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from h5_reader import load_h5
from resnet import Graph
from train_transfer import softmax


def folded(g, name):
    """Return (W as [in*k*k, out], b) with batch-norm folded in."""
    W = g.get(f"res5c_branch{name}", "W")                      # HWIO
    b = g.get(f"res5c_branch{name}", "b")
    bn = f"bn5c_branch{name}"
    scale = g.get(bn, "gamma") / np.sqrt(g.get(bn, "running_std") + 1e-3)
    b = (b - g.get(bn, "running_mean")) * scale + g.get(bn, "beta")
    W = W * scale
    k, _, ci, co = W.shape
    W = W.transpose(2, 0, 1, 3).reshape(ci * k * k, co)        # rows ordered (channel, ky, kx)
    return np.ascontiguousarray(W, np.float32), b.astype(np.float32)


def forward(P, x, y=None):
    """x: block-5b output, NHWC float32 (n,7,7,2048)."""
    W1, b1, W2, b2, W3, b3, Wh, bh = P
    n = len(x)
    xf = x.reshape(n * 49, 2048)
    z1 = xf @ W1 + b1
    a1 = np.maximum(z1, 0).reshape(n, 7, 7, 512)
    col = sliding_window_view(np.pad(a1, ((0, 0), (1, 1), (1, 1), (0, 0))), (3, 3), axis=(1, 2)
                              ).reshape(n * 49, 512 * 9)
    z2 = col @ W2 + b2
    a2 = np.maximum(z2, 0)
    s = a2 @ W3 + b3 + xf
    pooled = np.maximum(s, 0).reshape(n, 49, 2048).mean(1)
    p = softmax(pooled @ Wh + bh)
    if y is None:
        return p
    loss = -np.log(p[np.arange(n), y] + 1e-9).mean()
    g = p.copy(); g[np.arange(n), y] -= 1; g /= n
    Gh, gbh = pooled.T @ g, g.sum(0)
    ds = np.repeat((g @ Wh.T)[:, None, :] / 49, 49, 1).reshape(n * 49, 2048) * (s > 0)
    G3, gb3 = a2.T @ ds, ds.sum(0)
    d2 = (ds @ W3.T) * (z2 > 0)
    G2, gb2 = col.T @ d2, d2.sum(0)
    dcol = (d2 @ W2.T).reshape(n, 7, 7, 512, 3, 3)
    dp = np.zeros((n, 9, 9, 512), np.float32)
    for i in range(3):
        for j in range(3):
            dp[:, i:i + 7, j:j + 7] += dcol[..., i, j]
    d1 = dp[:, 1:-1, 1:-1].reshape(n * 49, 512) * (z1 > 0)
    G1, gb1 = xf.T @ d1, d1.sum(0)
    return loss, [G1, gb1, G2, gb2, G3, gb3, Gh, gbh]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="../work")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--max-minutes", type=float, default=30)
    a = ap.parse_args()
    work = Path(a.work)
    g = Graph(load_h5(a.weights))
    head = np.load(work / "head.npz")
    P = [*folded(g, "2a"), *folded(g, "2b"), *folded(g, "2c"), head["W"].copy(), head["b"].copy()]
    r = np.load(work / "rows.npz")
    y, split, aug = r["label"], r["split"], r["is_aug"]
    F = np.load(work / "x5b.npy", mmap_mode="r")
    tr = np.where(split == 0)[0]
    va = np.where((split == 1) & ~aug)[0]
    nhwc = lambda arr: np.ascontiguousarray(arr.transpose(0, 2, 3, 1), np.float32)

    def evaluate(ids):
        return np.concatenate([forward(P, nhwc(F[ids[s:s + 64]])).argmax(1) for s in range(0, len(ids), 64)])

    rng = np.random.default_rng(0)
    M, V = [np.zeros_like(p) for p in P], [np.zeros_like(p) for p in P]
    base_lr = [1e-5] * 6 + [1e-4] * 2
    B, CHUNK, t, history = 32, 2048, 0, []
    best = float((evaluate(va) == y[va]).mean())
    print("val before fine-tuning", best, flush=True)
    history.append({"epoch": 0, "val_acc": best})
    np.savez(work / "finetuned.npz", *P)
    steps = a.epochs * (len(tr) // B)
    t0 = time.time()
    for ep in range(a.epochs):
        losses = []
        starts = rng.permutation(np.arange(0, len(tr), CHUNK))
        for start in starts:
            ids = tr[start:start + CHUNK]
            block = np.array(F[ids])                            # contiguous read, then shuffle in RAM
            order = rng.permutation(len(ids))
            for s in range(0, len(order) - B + 1, B):
                k = order[s:s + B]
                loss, G = forward(P, nhwc(block[k]), y[ids[k]])
                losses.append(loss); t += 1
                decay = 0.1 + 0.9 * 0.5 * (1 + np.cos(np.pi * min(t / steps, 1)))
                for i in range(8):
                    M[i] *= 0.9; M[i] += 0.1 * G[i]
                    V[i] *= 0.999; V[i] += 0.001 * G[i] * G[i]
                    u = M[i] / (np.sqrt(V[i] / (1 - 0.999 ** t)) + 1e-8)
                    u *= base_lr[i] * decay / (1 - 0.9 ** t)
                    P[i] -= u
            del block
            print(f"epoch {ep+1} step {t}/{steps} loss {np.mean(losses[-64:]):.4f} {(time.time()-t0)/60:.1f} min", flush=True)
            if (time.time() - t0) / 60 > a.max_minutes:
                break
        acc = float((evaluate(va) == y[va]).mean())
        frac = min(t / (len(tr) // B), ep + 1)
        history.append({"epoch": round(float(frac), 2), "loss": float(np.mean(losses)), "val_acc": acc})
        print(history[-1], flush=True)
        if acc > best:
            best = acc
            np.savez(work / "finetuned.npz", *P)
        if (time.time() - t0) / 60 > a.max_minutes:
            break
    json.dump({"val_accuracy": best, "history": history}, open(work / "finetune_results.json", "w"), indent=1)
    print("DONE best val", best)
