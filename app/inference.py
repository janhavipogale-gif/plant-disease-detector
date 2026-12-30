"""Prediction + Grad-CAM for the deployed ONNX model (no TensorFlow/PyTorch needed)."""
import json, time
from pathlib import Path
import numpy as np
import onnxruntime as ort
import cv2
from PIL import Image, ImageOps

ROOT = Path(__file__).resolve().parent.parent
BGR_MEAN = np.array([103.939, 116.779, 123.68], np.float32)


class Predictor:
    def __init__(self, model_dir=ROOT / "models"):
        model = Path(model_dir) / "plant_resnet50.onnx"
        if model.exists():
            source = str(model)
        else:                      # model shipped in two pieces: join them in memory
            parts = sorted(Path(model_dir).glob("plant_resnet50.onnx.part*"))
            if len(parts) != 2:
                raise FileNotFoundError("Model missing: unzip BOTH project zips into the same folder.")
            source = b"".join(p.read_bytes() for p in parts)
        self.sess = ort.InferenceSession(source, providers=["CPUExecutionProvider"])
        meta = np.load(Path(model_dir) / "model_meta.npz")
        self.W, self.classes = meta["head_W"], [str(c) for c in meta["classes"]]
        self.advice = json.load(open(ROOT / "app" / "advice.json"))

    def predict(self, image, top=3):
        """image: PIL image. Returns dict with predictions, advice, Grad-CAM overlay and latency."""
        t0 = time.perf_counter()
        im = ImageOps.exif_transpose(image).convert("RGB").resize((224, 224), Image.BILINEAR)
        rgb = np.asarray(im, np.uint8)
        x = (rgb[..., ::-1].astype(np.float32) - BGR_MEAN).transpose(2, 0, 1)[None]
        probs, feats = self.sess.run(None, {"image": np.ascontiguousarray(x)})
        order = probs[0].argsort()[::-1][:top]
        k = int(order[0])
        # Grad-CAM: for a global-average-pool + linear head, d(logit_k)/dA_c = W[c,k]/49
        cam = np.maximum(np.tensordot(self.W[:, k] / 49.0, feats[0], 1), 0)
        cam = cam / cam.max() if cam.max() > 0 else cam
        heat = cv2.applyColorMap(np.uint8(255 * cv2.resize(cam, (224, 224))), cv2.COLORMAP_JET)[..., ::-1]
        overlay = np.uint8(0.55 * rgb + 0.45 * heat)
        crop, _, disease = self.classes[k].partition("___")
        return {
            "label": self.classes[k],
            "crop": crop.replace("_", " "),
            "disease": disease.replace("_", " ").strip(),
            "confidence": float(probs[0, k]),
            "top": [(pretty(self.classes[i]), float(probs[0, i])) for i in order],
            "advice": self.advice[self.classes[k]],
            "image": rgb,
            "overlay": overlay,
            "latency_ms": (time.perf_counter() - t0) * 1000,
        }


def pretty(c):
    crop, _, disease = c.partition("___")
    return f"{crop.replace('_', ' ')} - {disease.replace('_', ' ').strip()}"
