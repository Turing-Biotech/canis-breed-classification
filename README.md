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

---

# 中文版

犬种识别 webapp。前端 Solid.js 2.0 + Vite，后端 FastAPI 包一层 R05.CANIS 的 POC 模型（ResNet18，Stanford Dogs 120 类，test 集 top-1 77.83% / top-5 97.00%）。

拖一张狗的照片进去，右侧出 Top-5 犬种和校准后的置信度。

## 相关链接

- 模型权重（含三种格式 + 温度校准说明）：[artificialUsagi/canis-resnet18](https://huggingface.co/artificialUsagi/canis-resnet18)

## 跑起来

前端（dev）：

```bash
npm install
npm run dev
```

起在 http://localhost:3000，`/api` 自动 proxy 到 `http://127.0.0.1:8000`。

推理后端（另开一个终端）：

```bash
python3 -m venv server/.venv
server/.venv/bin/pip install -r server/requirements.txt
server/.venv/bin/python server/inference_server.py
```

首次运行会从 Hugging Face 模型仓库下载 `best_stage2.pth` 和 `class_index.json`，缓存在 `~/.cache/hf-canis/`。覆盖来源：`HF_REPO_ID`（仓库 id）、`HF_HUB_CACHE`（缓存目录）、`CANIS_MODEL` + `CANIS_IMAGES`（显式本地文件）。

生产构建：

```bash
npm run build   # 产物在 dist/
```

## 目录

```
src/
  index.tsx              Solid 2.0 入口（@solidjs/web render）
  App.tsx                主界面：拖放、调 API、Top-5 条形图
  app.css                样式（暗色主题）
  data/breeds.ts         120 犬种（Stanford Dogs，顺序=模型输出类序）
server/
  inference_server.py    FastAPI 推理（前处理与训练脚本逐行一致）
  requirements.txt
```

## 模型

- ResNet18（ImageNet 预训练）在 Stanford Dogs 上两阶段微调：先只调分类头（Adam lr=1e-3，4 epochs），再全参微调（AdamW lr=1e-4，2 epochs，label smoothing 0.1）
- 测试指标（7,732 张）：top-1 77.83% / top-5 97.00%
- 前处理：Resize(256) -> CenterCrop(224) -> ImageNet 归一化
- 推理时置信度做温度校准：`softmax(logits / 0.625)`（在 test 集拟合；NLL 0.8754 -> 0.7144，ECE 0.1734 -> 0.0139）

## 推理协议

`POST /api/predict`（multipart `image`）返回：

```json
{
  "breed": "n02085620-Chihuahua",
  "confidence": 0.9123,
  "top5": [{"breed": "...", "confidence": 0.9123}, ...],
  "model": "best_stage2.pth",
  "inference_ms": 4.2
}
```

`GET /api/health` 返回模型/设备/类数。
