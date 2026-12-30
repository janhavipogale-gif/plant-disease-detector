"""Transfer learning stage 1: softmax head on frozen ResNet50 pooled features."""
import argparse, json
from pathlib import Path
import numpy as np
from metrics import summary


def softmax(z):
    e = np.exp(z - z.max(1, keepdims=True))
    return e / e.sum(1, keepdims=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", default="../work")
    ap.add_argument("--epochs", type=int, default=30)
    a = ap.parse_args()
    work = Path(a.work)
    r = np.load(work / "rows.npz")
    X = np.array(np.load(work / "pooled.npy", mmap_mode="r"))
    y, split, aug = r["label"], r["split"], r["is_aug"]
    tr = np.where(split == 0)[0]
    va = np.where((split == 1) & ~aug)[0]
    te = np.where((split == 2) & ~aug)[0]
    rng = np.random.default_rng(0)
    W, b = np.zeros((2048, 38), np.float32), np.zeros(38, np.float32)
    M, V = [0 * W, 0 * b], [0 * W, 0 * b]
    B, t, best, history = 256, 0, (0, None), []
    steps = a.epochs * (len(tr) // B)
    for ep in range(a.epochs):
        losses = []
        order = rng.permutation(tr)
        for s in range(0, len(order) - B + 1, B):
            ids = order[s:s + B]
            p = softmax(X[ids] @ W + b)
            losses.append(-np.log(p[np.arange(B), y[ids]] + 1e-9).mean())
            p[np.arange(B), y[ids]] -= 1
            G = [X[ids].T @ p / B + 1e-4 * W, p.mean(0)]
            t += 1
            lr = 3e-3 * 0.5 * (1 + np.cos(np.pi * t / steps))
            for i, P in enumerate((W, b)):
                M[i] = 0.9 * M[i] + 0.1 * G[i]; V[i] = 0.999 * V[i] + 0.001 * G[i] ** 2
                P -= (lr * (M[i] / (1 - 0.9 ** t)) / (np.sqrt(V[i] / (1 - 0.999 ** t)) + 1e-8)).astype(np.float32)
        acc = float(((X[va] @ W + b).argmax(1) == y[va]).mean())
        history.append({"epoch": ep + 1, "loss": float(np.mean(losses)), "val_acc": acc})
        print(history[-1], flush=True)
        if acc > best[0]:
            best = (acc, (W.copy(), b.copy()))
    W, b = best[1]
    np.savez(work / "head.npz", W=W, b=b)
    res = {"val_accuracy": best[0], "test": summary(y[te], (X[te] @ W + b).argmax(1)), "history": history}
    json.dump(res, open(work / "head_results.json", "w"), indent=1)
    print(res["test"])
