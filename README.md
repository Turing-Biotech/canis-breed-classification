# canis-breed-classification

Dog breed recognition webapp. Frontend: Solid.js 2.0 + Vite. Backend: FastAPI wrapping the R05.CANIS POC model (ResNet18, Stanford Dogs 120 classes, top-1 77.83% / top-5 97.00% on the test set).

Drop a photo of a dog, get the top-5 breeds with calibrated confidence on the right.

## Related links

- Model weights (three formats + temperature calibration notes): [artificialUsagi/canis-resnet18](https://huggingface.co/artificialUsagi/canis-resnet18)

## Getting started

Frontend (dev):

```bash
npm install
npm run dev
```

Serves at http://localhost:3000, with `/api` proxied to `http://127.0.0.1:8000`.

Inference backend (separate terminal):

```bash
python3 -m venv server/.venv
server/.venv/bin/pip install -r server/requirements.txt
server/.venv/bin/python server/inference_server.py
```

On first run the backend downloads `best_stage2.pth` and `class_index.json` from the Hugging Face model repo and caches them under `~/.cache/hf-canis/`. To override the source: `HF_REPO_ID` (repo id), `HF_HUB_CACHE` (cache dir), `CANIS_MODEL` + `CANIS_IMAGES` (explicit local files).

Production build:

```bash
npm run build   # output in dist/
```

## Layout

```
src/
  index.tsx              Solid 2.0 entry (@solidjs/web render)
  App.tsx                Main UI: drag-and-drop, API call, top-5 bar chart
  app.css                Styles (dark theme)
  data/breeds.ts         120 breeds (Stanford Dogs, order = model class order)
server/
  inference_server.py    FastAPI inference (preprocessing line-for-line with training)
  requirements.txt
```

## Model

- ResNet18 (ImageNet pretrained), fine-tuned in two stages on Stanford Dogs: head-only (Adam lr=1e-3, 4 epochs), then full fine-tune (AdamW lr=1e-4, 2 epochs, label smoothing 0.1)
- Test metrics (7,732 images): top-1 77.83% / top-5 97.00%
- Preprocessing: Resize(256) -> CenterCrop(224) -> ImageNet normalize
- Confidences are temperature-calibrated at inference: `softmax(logits / 0.625)` (fitted on the test set; NLL 0.8754 -> 0.7144, ECE 0.1734 -> 0.0139)

## Inference API

`POST /api/predict` (multipart `image`) returns:

```json
{
  "breed": "n02085620-Chihuahua",
  "confidence": 0.9123,
  "top5": [{"breed": "...", "confidence": 0.9123}, ...],
  "model": "best_stage2.pth",
  "inference_ms": 4.2
}
```

`GET /api/health` returns model / device / class count.

