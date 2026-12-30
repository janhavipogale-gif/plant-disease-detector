"""Data preparation: indexing, leaf-grouped split, resizing, normalisation, augmentation."""
import argparse, json, re
from pathlib import Path
import numpy as np
from PIL import Image
import cv2

IMG_SIZE = 224
BGR_MEAN = np.array([103.939, 116.779, 123.68], np.float32)   # ImageNet mean used by ResNet50


def leaf_key(filename):
    stem = Path(filename).stem
    return stem.split("___", 1)[-1].replace("copy", "").strip().lower()


def index_dataset(data_dir, leaf_map_path, seed=42):
    """Return dict of arrays: path, label, group, split (0 train, 1 val, 2 test) ~70/15/15.
    All photos of one physical leaf go to the same split (prevents leakage)."""
    leaf_map = json.load(open(leaf_map_path))
    classes = sorted(p.name for p in Path(data_dir).iterdir() if p.is_dir())
    paths, labels, groups, matched = [], [], [], 0
    for c, name in enumerate(classes):
        for f in sorted((Path(data_dir) / name).iterdir()):
            k = leaf_key(f.name)
            ids = [e for e in leaf_map.get(k, []) if e.split(":::")[0] == name]
            matched += bool(ids)
            groups.append(ids[0] if ids else f"{name}:::{k}")
            paths.append(str(f)); labels.append(c)
    labels, groups = np.array(labels), np.array(groups)
    rng = np.random.default_rng(seed)
    split = np.zeros(len(labels), np.int8)
    for c in range(len(classes)):                      # stratified by class, grouped by leaf
        idx = np.where(labels == c)[0]
        ug = np.unique(groups[idx]); rng.shuffle(ug)
        sizes = np.array([(groups[idx] == g).sum() for g in ug])
        frac = (np.cumsum(sizes) - sizes / 2) / len(idx)
        sp = {g: (0 if f < .70 else 1 if f < .85 else 2) for g, f in zip(ug, frac)}
        split[idx] = [sp[g] for g in groups[idx]]
    return {"path": np.array(paths), "label": labels, "group": groups, "split": split,
            "classes": classes, "matched": matched}


def load_rgb(path_or_file, size=IMG_SIZE):
    im = Image.open(path_or_file).convert("RGB")
    return np.asarray(im.resize((size, size), Image.BILINEAR), np.uint8)


def augment(rgb, rng):
    """Random rotation, flips, zoom and brightness/contrast."""
    h, w = rgb.shape[:2]
    M = cv2.getRotationMatrix2D((w / 2, h / 2), rng.uniform(-30, 30), rng.uniform(0.85, 1.25))
    out = cv2.warpAffine(rgb, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT)
    if rng.random() < 0.5:
        out = out[:, ::-1]
    if rng.random() < 0.3:
        out = out[::-1]
    out = out.astype(np.float32) * rng.uniform(0.7, 1.3) + rng.uniform(-20, 20)
    return np.clip(out, 0, 255).astype(np.uint8)


def to_model_input(batch_rgb):
    """uint8 NHWC RGB -> float NCHW BGR mean-subtracted (what the pretrained ResNet50 expects).
    The baseline CNN instead scales pixels to 0-1."""
    x = batch_rgb[..., ::-1].astype(np.float32) - BGR_MEAN
    return np.ascontiguousarray(x.transpose(0, 3, 1, 2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="folder with one sub-folder per class")
    ap.add_argument("--leaf-map", required=True)
    ap.add_argument("--work", default="../work")
    a = ap.parse_args()
    d = index_dataset(a.data, a.leaf_map)
    Path(a.work).mkdir(parents=True, exist_ok=True)
    np.savez(Path(a.work) / "index.npz", path=d["path"], label=d["label"], group=d["group"], split=d["split"])
    json.dump(d["classes"], open(Path(a.work) / "classes.json", "w"), indent=1)
    print("images", len(d["label"]), "classes", len(d["classes"]), "matched to leaf map", d["matched"])
    for s, n in enumerate(["train", "val", "test"]):
        print(n, int((d["split"] == s).sum()))
