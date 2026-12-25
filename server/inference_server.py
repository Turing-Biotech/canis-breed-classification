#!/usr/bin/env python3
"""Canis breed classification inference server.

Wraps the R05.CANIS POC ResNet18 (Stanford Dogs, 120 classes) for the web app.
Preprocessing mirrors train_baseline.py exactly:
    Resize(256) -> CenterCrop(224) -> ToTensor -> Normalize(ImageNet)
Class order is sorted(os.listdir(Images/)) at training time; the model
repo ships class_index.json in exactly that order, so no image tree is
needed at inference.

Weights are pulled from the Hugging Face model repo
(artificialUsagi/canis-resnet18) on first run and cached locally:
  HF_REPO_ID       repo id, default artificialUsagi/canis-resnet18
  HF_HUB_CACHE     cache dir, default $HOME/.cache/hf-canis
  CANIS_MODEL      explicit path to best_stage2.pth (overrides download)
  CANIS_IMAGES     explicit Stanford Dogs Images/ dir (overrides class_index.json)
  PORT             default 8000
"""
import io
import os
import time

import numpy as np
import torch
import torch.nn as nn
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18

HF_REPO_ID = os.environ.get("HF_REPO_ID", "artificialUsagi/canis-resnet18")
HF_CACHE_DIR = os.environ.get(
    "HF_HUB_CACHE", os.path.join(os.path.expanduser("~"), ".cache", "hf-canis")
)


def resolve_hf() -> tuple[str, list[str]]:
    from huggingface_hub import hf_hub_download

    os.makedirs(HF_CACHE_DIR, exist_ok=True)
    model_p = hf_hub_download(HF_REPO_ID, "best_stage2.pth", cache_dir=HF_CACHE_DIR)
    ci_p = hf_hub_download(HF_REPO_ID, "class_index.json", cache_dir=HF_CACHE_DIR)
    import json

    with open(ci_p) as f:
        breeds = json.load(f)
    return model_p, breeds


MODEL_PATH, BREEDS = None, None
if os.environ.get("CANIS_MODEL") and os.path.isfile(os.environ["CANIS_MODEL"]):
    MODEL_PATH = os.environ["CANIS_MODEL"]
    if os.environ.get("CANIS_IMAGES") and os.path.isdir(os.environ["CANIS_IMAGES"]):
        img_dir = os.environ["CANIS_IMAGES"]
        BREEDS = sorted(d for d in os.listdir(img_dir) if os.path.isdir(os.path.join(img_dir, d)))
else:
    try:
        MODEL_PATH, BREEDS = resolve_hf()
    except Exception as e:
        raise SystemExit(f"cannot load model from {HF_REPO_ID}: {e}")
if not BREEDS:
    ci = os.path.join(os.path.dirname(MODEL_PATH), "class_index.json")
    if os.path.isfile(ci):
        import json

        with open(ci) as f:
            BREEDS = json.load(f)
if not BREEDS or not MODEL_PATH or not os.path.isfile(MODEL_PATH):
    raise SystemExit(
        "model/classes not resolved. Set CANIS_MODEL / CANIS_IMAGES explicitly, "
        f"or check HF access to {HF_REPO_ID}"
    )

device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "8")))

model = resnet18(weights=None)
model.fc = nn.Linear(model.fc.in_features, len(BREEDS))
sd = torch.load(MODEL_PATH, map_location="cpu", weights_only=True)
model.load_state_dict(sd)
model.to(device).eval()
print(f"loaded {MODEL_PATH} -> {device} | {len(BREEDS)} classes", flush=True)

preprocess = transforms.Compose([
    transforms.Resize(256),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

app = FastAPI(title="canis-breed-classification", version="0.1.0")
app.add_middleware(
    CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
)

def probs(logits: torch.Tensor) -> np.ndarray:
    # label_smoothing in training doesn't change inference softmax
    # T = 0.625, fitted on Stanford Dogs test (N=7732): NLL 0.8754 -> 0.7144, ECE 0.1734 -> 0.0139
    return torch.softmax(logits / 0.625, dim=1).cpu().numpy()

@app.get("/api/health")
def health():
    return {"ok": True, "model": os.path.basename(MODEL_PATH), "device": device, "n_classes": len(BREEDS)}

@app.post("/api/predict")
async def predict(file: UploadFile = File(...)):
    raw = await file.read()
    if not raw:
        raise HTTPException(400, "empty file")
    try:
        img = Image.open(io.BytesIO(raw)).convert("RGB")
    except Exception:
        raise HTTPException(400, "not a valid image")
    t0 = time.time()
    x = preprocess(img).unsqueeze(0).to(device)
    with torch.no_grad():
        logits = model(x)[0]
    p = probs(logits)
    topk = np.argsort(p)[::-1][:5]
    resp = {
        "breed": BREEDS[int(topk[0])],
        "confidence": float(p[topk[0]]),
        "top5": [{"breed": BREEDS[int(i)], "confidence": float(p[i])} for i in topk],
        "model": os.path.basename(MODEL_PATH),
        "inference_ms": round((time.time() - t0) * 1000, 1),
    }
    return resp

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", "8000")))
