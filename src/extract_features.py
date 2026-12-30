"""Run the frozen ResNet50 once over every image (plus augmented copies of part of the training set)."""
import argparse, json, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np
import onnxruntime as ort
from h5_reader import load_h5
from resnet import build_extractor
from preprocess import load_rgb, augment, to_model_input

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="../work")
ap.add_argument("--weights", required=True, help="Keras ResNet50 notop .h5")
ap.add_argument("--aug-fraction", type=float, default=0.5)
a = ap.parse_args()
work = Path(a.work)

build_extractor(load_h5(a.weights), work / "extractor.onnx")
sess = ort.InferenceSession(str(work / "extractor.onnx"))
d = np.load(work / "index.npz")
paths, labels, split = d["path"], d["label"], d["split"]

train = np.where(split == 0)[0]
aug = np.sort(np.random.default_rng(1).choice(train, int(len(train) * a.aug_fraction), replace=False))
rows = np.concatenate([np.arange(len(paths)), aug])
is_aug = np.concatenate([np.zeros(len(paths), bool), np.ones(len(aug), bool)])
np.savez(work / "rows.npz", label=labels[rows], split=split[rows], is_aug=is_aug, src=rows)

N = len(rows)
x5b = np.lib.format.open_memmap(work / "x5b.npy", "w+", np.float16, (N, 2048, 7, 7))
pooled = np.lib.format.open_memmap(work / "pooled.npy", "w+", np.float32, (N, 2048))


def load(i):
    img = load_rgb(paths[rows[i]])
    return augment(img, np.random.default_rng(1000 + i)) if is_aug[i] else img


t0, B = time.time(), 32
with ThreadPoolExecutor(2) as pool:
    for s in range(0, N, B):
        imgs = np.stack(list(pool.map(load, range(s, min(s + B, N)))))
        f, p = sess.run(None, {"image": to_model_input(imgs)})
        x5b[s:s + len(imgs)] = f
        pooled[s:s + len(imgs)] = p
        if (s // B) % 100 == 0:
            print(f"{s}/{N}  {(time.time() - t0) / 60:.1f} min", flush=True)
pooled.flush(); x5b.flush()
print("DONE", N, (time.time() - t0) / 60, "min")
