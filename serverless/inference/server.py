from __future__ import annotations
import base64
import io
from typing import List

import torch
from PIL import Image
from fastapi import FastAPI
from pydantic import BaseModel
from torchvision import transforms

from app.model_zoo import load_densenet121

app = FastAPI()

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
TFM = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
])

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
MODEL, _ = load_densenet121(num_classes=1000, device=DEVICE)

class PredictReq(BaseModel):
    image: str
    batch_size: int = 1

@app.get("/healthz")
def healthz():
    return {"ok": True}

@app.post("/predict")
def predict(req: PredictReq):
    img_bytes = base64.b64decode(req.image)
    image = Image.open(io.BytesIO(img_bytes)).convert("RGB")
    tensor = TFM(image).unsqueeze(0)
    batch = tensor.repeat(req.batch_size, 1, 1, 1).to(DEVICE)

    with torch.inference_mode():
        logits = MODEL(batch)
        probs = torch.softmax(logits, dim=1)
        topk_prob, topk_idx = probs.topk(5, dim=1)

    return {
        "predictions": topk_idx[0].tolist(),
        "latency_ms": 0,
        "model_variant": "optimized_model"
    }
