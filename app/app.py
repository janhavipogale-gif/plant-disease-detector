"""Flask web app:  python app/app.py  then open http://localhost:5000"""
import base64, io, os
from flask import Flask, render_template, request, jsonify
from PIL import Image
from inference import Predictor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
Image.MAX_IMAGE_PIXELS = 40_000_000
predictor = Predictor()
LOW_CONFIDENCE = 0.70


def data_uri(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def run_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        raise ValueError("Please choose an image file.")
    try:
        img = Image.open(f.stream)
        if img.format not in ("JPEG", "PNG", "WEBP"):
            raise ValueError
        img.load()
    except Exception:
        raise ValueError("That file is not a readable JPG, PNG or WEBP image.")
    r = predictor.predict(img)
    r["low"] = r["confidence"] < LOW_CONFIDENCE
    r["image"], r["overlay"] = data_uri(r["image"]), data_uri(r["overlay"])
    return r


@app.route("/", methods=["GET", "POST"])
def index():
    result = error = None
    if request.method == "POST":
        try:
            result = run_upload()
        except ValueError as e:
            error = str(e)
    return render_template("index.html", result=result, error=error, classes=predictor.classes)


@app.post("/api/predict")
def api_predict():
    try:
        return jsonify(run_upload())
    except ValueError as e:
        return jsonify(error=str(e)), 400


@app.errorhandler(413)
def too_large(_):
    return render_template("index.html", result=None, error="Image is larger than 10 MB.",
                           classes=predictor.classes), 413


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 5000)))
