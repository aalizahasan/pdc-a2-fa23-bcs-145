"""Food-101 classifier web service (FastAPI).

GET  /accuracy  -> the six fields from metrics.json that describe the model being served
POST /predict   -> multipart form, file field "image"  ->  {"label": ..., "confidence": ...}
"""
import io
import json
import os
from pathlib import Path

import torch
import torch.nn as nn
import torchvision
from fastapi import FastAPI, File, HTTPException, UploadFile
from PIL import Image, UnidentifiedImageError
from torchvision import transforms as T

MODEL_DIR = Path(os.environ.get("MODEL_DIR", "/srv/model"))
ACCURACY_FIELDS = ["accuracy", "model_version", "trained_on_batch", "gpus", "train_minutes", "student_id"]
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)

torch.set_num_threads(max(1, os.cpu_count() or 1))

ckpt = torch.load(MODEL_DIR / "model.pt", map_location="cpu", weights_only=True)
CLASSES = ckpt["classes"]
model = torchvision.models.resnet50(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(CLASSES))
model.load_state_dict(ckpt["state_dict"])
model.eval()

METRICS = json.loads((MODEL_DIR / "metrics.json").read_text())

# Exactly the evaluation preprocessing used for test.txt in kaggle/train.py
preprocess = T.Compose([T.Resize(ckpt.get("resize", 256), antialias=True),
                        T.CenterCrop(ckpt.get("image_size", 224)),
                        T.ToTensor(), T.Normalize(MEAN, STD)])

app = FastAPI(title="Food-101 classifier", version=METRICS.get("model_version", "unknown"))


def load_rgb(data: bytes) -> Image.Image:
    img = Image.open(io.BytesIO(data))
    img.draft("RGB", (256, 256))          # same fast JPEG decode as in training
    return img.convert("RGB")


@app.get("/")
def root():
    return {"service": "food-101 classifier", "endpoints": ["/accuracy", "/predict"],
            "model_version": METRICS.get("model_version")}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/accuracy")
def accuracy():
    return {k: METRICS[k] for k in ACCURACY_FIELDS}


@app.post("/predict")
def predict(image: UploadFile = File(...)):
    data = image.file.read()
    if not data:
        raise HTTPException(status_code=400, detail="empty file in field 'image'")
    try:
        x = preprocess(load_rgb(data)).unsqueeze(0)
    except (UnidentifiedImageError, OSError) as e:
        raise HTTPException(status_code=400, detail=f"not a readable image: {e}")
    with torch.inference_mode():
        probs = torch.softmax(model(x), dim=1)[0]
    conf, idx = probs.max(0)
    return {"label": CLASSES[int(idx)], "confidence": round(float(conf), 4)}
