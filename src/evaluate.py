"""Evaluate the deployed model on the held-out test set and create all visual outputs."""
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from PIL import Image
from sklearn.metrics import classification_report, confusion_matrix
from metrics import summary
from preprocess import load_rgb, to_model_input, augment

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "app"))
from inference import Predictor, pretty

PLANTDOC = {
    "Apple Scab Leaf": "Apple___Apple_scab", "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust", "Bell_pepper leaf": "Pepper,_bell___healthy",
    "Bell_pepper leaf spot": "Pepper,_bell___Bacterial_spot", "Blueberry leaf": "Blueberry___healthy",
    "Cherry leaf": "Cherry_(including_sour)___healthy",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight", "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Peach leaf": "Peach___healthy", "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight", "Raspberry leaf": "Raspberry___healthy",
    "Soyabean leaf": "Soybean___healthy", "Squash Powdery mildew leaf": "Squash___Powdery_mildew",
    "Strawberry leaf": "Strawberry___healthy", "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot", "Tomato leaf": "Tomato___healthy",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot", "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus", "Tomato mold leaf": "Tomato___Leaf_Mold",
    "grape leaf": "Grape___healthy", "grape leaf black rot": "Grape___Black_rot"}

ap = argparse.ArgumentParser()
ap.add_argument("--work", default="../work")
ap.add_argument("--plantdoc", help="optional PlantDoc test folder for an external field-photo test")
a = ap.parse_args()
work, out = Path(a.work), ROOT / "outputs"
out.mkdir(exist_ok=True)
d = np.load(work / "index.npz")
P = Predictor()
classes = P.classes
names = [pretty(c) for c in classes]


def predict_paths(paths, B=32):
    res = []
    for s in range(0, len(paths), B):
        imgs = np.stack([load_rgb(p) for p in paths[s:s + B]])
        res.append(P.sess.run(["probs"], {"image": to_model_input(imgs)})[0])
    return np.concatenate(res)


test = np.where(d["split"] == 2)[0]
y, paths = d["label"][test], d["path"][test]
probs = predict_paths(paths)
pred = probs.argmax(1)
np.savez(work / "test_preds.npz", y=y, pred=pred, probs=probs)
res = {"n_test": int(len(y)), "test": summary(y, pred), "errors": int((y != pred).sum()),
       "top3_accuracy": float(np.mean([t in p.argsort()[-3:] for t, p in zip(y, probs)]))}
(out / "classification_report.txt").write_text(
    classification_report(y, pred, labels=range(len(classes)), target_names=names, digits=4, zero_division=0))

cm = confusion_matrix(y, pred, labels=range(len(classes)))
np.savetxt(out / "confusion_matrix.csv", cm, fmt="%d", delimiter=",")
norm = cm / cm.sum(1, keepdims=True)
plt.figure(figsize=(17, 15))
sns.heatmap(norm, cmap="Greens", xticklabels=names, yticklabels=names, annot=cm, fmt="d",
            annot_kws={"size": 6}, cbar_kws={"label": "fraction of true class"})
plt.xlabel("Predicted"); plt.ylabel("True"); plt.title("Confusion matrix - test set (numbers are image counts)")
plt.tight_layout(); plt.savefig(out / "confusion_matrix.png", dpi=150); plt.close()
conf = sorted(((cm[i, j], names[i], names[j]) for i in range(38) for j in range(38) if i != j and cm[i, j]),
              reverse=True)[:5]
res["top_confusions"] = [(int(n), t, p) for n, t, p in conf]
rec = cm.diagonal() / cm.sum(1)
res["weakest_classes"] = [(names[i], round(float(rec[i]), 4), int(cm[i].sum())) for i in rec.argsort()[:5]]


def gradcam_grid(sample_ids, fname, title):
    fig, ax = plt.subplots(len(sample_ids), 2, figsize=(7, 3.1 * len(sample_ids)))
    for row, i in enumerate(sample_ids):
        r = P.predict(Image.open(paths[i]))
        ax[row, 0].imshow(r["image"]); ax[row, 0].set_title("True: " + names[y[i]], fontsize=9)
        ax[row, 1].imshow(r["overlay"])
        ax[row, 1].set_title(f"Pred: {pretty(r['label'])} ({r['confidence']:.0%})", fontsize=9)
        for c in ax[row]:
            c.axis("off")
    fig.suptitle(title); fig.tight_layout(); fig.savefig(out / fname, dpi=110); plt.close(fig)


rng = np.random.default_rng(3)
wanted = ["Tomato___Late_blight", "Potato___Early_blight", "Apple___Apple_scab",
          "Corn_(maize)___Common_rust_", "Grape___Black_rot", "Tomato___healthy"]
ids = [rng.choice(np.where((y == classes.index(c)) & (pred == y))[0]) for c in wanted]
gradcam_grid(ids, "gradcam_examples.png", "Grad-CAM: correct predictions")
wrong = np.where(pred != y)[0]
if len(wrong):
    gradcam_grid(rng.choice(wrong, min(4, len(wrong)), replace=False), "gradcam_errors.png",
                 "Grad-CAM: misclassified examples")

sample = load_rgb(paths[ids[0]])
fig, ax = plt.subplots(1, 6, figsize=(14, 2.7))
for i, c in enumerate(ax):
    c.imshow(sample if i == 0 else augment(sample, np.random.default_rng(i)))
    c.set_title("original" if i == 0 else f"augmented {i}", fontsize=9); c.axis("off")
fig.tight_layout(); fig.savefig(out / "augmentation_examples.png", dpi=120); plt.close(fig)

counts = np.bincount(d["label"], minlength=38)
order = counts.argsort()
plt.figure(figsize=(8, 9)); plt.barh([names[i] for i in order], counts[order], color="#2e6b3a")
plt.title("Images per class"); plt.yticks(fontsize=7); plt.tight_layout()
plt.savefig(out / "class_distribution.png", dpi=130); plt.close()

# latency: full request (resize, inference, Grad-CAM) on single images
imgs = [Image.open(p).convert("RGB") for p in paths[:60]]
P.predict(imgs[0])
ms = [P.predict(im)["latency_ms"] for im in imgs]
res["latency_ms"] = {"median": round(float(np.median(ms)), 1), "p95": round(float(np.percentile(ms, 95)), 1)}

if a.plantdoc:
    fp, fy = [], []
    for folder, cls in PLANTDOC.items():
        for f in sorted((Path(a.plantdoc) / folder).glob("*")):
            fp.append(str(f)); fy.append(classes.index(cls))
    fpred = predict_paths(fp).argmax(1)
    fy = np.array(fy)
    res["plantdoc"] = {"n": len(fy), "accuracy": round(float((fy == fpred).mean()), 4),
                       "crop_accuracy": round(float(np.mean(
                           [classes[i].split("___")[0] == classes[j].split("___")[0] for i, j in zip(fy, fpred)])), 4)}

json.dump(res, open(out / "metrics.json", "w"), indent=1)
print(json.dumps(res, indent=1))
