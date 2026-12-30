# Automated Plant Disease Detection (ResNet50 transfer learning + Flask)

## Run the app
Unzip **both** zip files into the same place first (the model is split between them).

Python 3.10+.

    pip install -r requirements.txt
    python app/app.py          # open http://localhost:5000

JSON API: `curl -F file=@leaf.jpg http://localhost:5000/api/predict`

## Results (held-out test set, 8,156 images, 38 classes)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) |
|---|---|---|---|---|
| Baseline CNN (from scratch, 64x64) | 86.61% | 83.74% | 80.59% | 81.43% |
| ResNet50 transfer learning (deployed) | 98.31% | 97.84% | 97.64% | 97.73% |

* Server processing time per image: about 53 ms median on a 2-core CPU (excludes upload and page rendering).
* Fine-tuning the last residual block for one epoch did not improve validation accuracy
  (98.61% vs 98.77% before), so the deployed model keeps the original block weights.
* **Field photos are a weak point:** on 236 PlantDoc test images the model got only 25.9% of
  diseases right (54.7% of crops). PlantVillage photos are single leaves on plain backgrounds.
  Do not rely on it for real farm decisions without retraining on field photos.
* Some Grad-CAM maps highlight the background, another sign of dataset bias.

## Retrain from scratch
    pip install -r requirements-train.txt
    git clone --depth 1 https://github.com/spMohanty/PlantVillage-Dataset pv
    curl -LO https://github.com/fchollet/deep-learning-models/releases/download/v0.2/resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5
    cd src
    W=../resnet50_weights_tf_dim_ordering_tf_kernels_notop.h5
    python preprocess.py --data ../pv/raw/color --leaf-map ../pv/leaf-map.json
    python extract_features.py --weights $W   # about 70 min on 2 cores, needs about 16 GB disk
    python train_baseline.py                  # about 25 min
    python train_transfer.py                  # under 1 min
    python finetune.py --weights $W           # about 20 min
    python export_model.py --weights $W
    python evaluate.py                        # add --plantdoc <PlantDoc/test> for the field test

The network runs on ONNX Runtime; the baseline CNN and fine-tuning gradients are written in NumPy.
TensorFlow and PyTorch are not used.

## Method
* Data: PlantVillage colour images, 54,305 files. Split about 70/15/15, stratified by class. Photos of
  the same leaf are kept in one split where the dataset's leaf map identifies them (40,490 images).
* Preprocessing: resize to 224x224. ResNet50 uses ImageNet mean subtraction (what its weights expect);
  the baseline scales pixels to 0-1.
* Augmentation: rotation, flips, zoom, brightness/contrast (an extra copy of half the training images).
* Heatmap: Grad-CAM on the last convolution block.

## Folders
`src/` training and evaluation, `app/` web app and advice text, `models/` trained models,
`outputs/` confusion matrix, classification report, Grad-CAM images, metrics.

## Deploy to the cloud
The Dockerfile serves the app on port 7860 (or `$PORT`). Push this folder to a host that builds
Dockerfiles, such as a Hugging Face Docker Space or a Render web service. Not yet deployed or
build-tested.

## Timeline and milestones (proposed: adjust to your own dates)
| Week | Milestone |
|---|---|
| 1 | Dataset download, exploration, preprocessing |
| 2 | Baseline CNN |
| 3 | Transfer learning and fine-tuning |
| 4 | Evaluation and Grad-CAM |
| 5 | Web app |
| 6 | Cloud deployment and testing |

## Advice text
`app/advice.json` holds general guidance that no agronomist has reviewed. Check local approved
products and label directions.
