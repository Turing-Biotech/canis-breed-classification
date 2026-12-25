import { createSignal, createMemo, Show, For } from "solid-js";
import { BREEDS, displayBreed } from "./data/breeds";
import "./app.css";

export interface PredTopK {
  breed: string;
  confidence: number;
}

export interface Prediction {
  breed: string;
  confidence: number;
  top5: PredTopK[];
  latency_ms: number;
  model: string;
}

const API_BASE = (import.meta.env.VITE_API_BASE as string | undefined) ?? "/api";

function App() {
  const [image, setImage] = createSignal<File | null>(null);
  const [preview, setPreview] = createSignal<string>("");
  const [predicting, setPredicting] = createSignal(false);
  const [error, setError] = createSignal("");
  const [result, setResult] = createSignal<Prediction | null>(null);
  const [dragOver, setDragOver] = createSignal(false);
  const [showBreeds, setShowBreeds] = createSignal(false);

  const topBar = createMemo(() => {
    const r = result();
    if (!r) return [];
    const top = [...r.top5].sort((a, b) => b.confidence - a.confidence).slice(0, 5);
    const max = Math.max(top.length ? top[0].confidence : 0, 0.001);
    return top.map((t) => ({
      ...t,
      pct: Math.round((t.confidence / max) * 100),
    }));
  });

  function acceptFile(f: File | undefined | null) {
    if (!f || !f.type.startsWith("image/")) return;
    setImage(f);
    setResult(null);
    setError("");
    const url = URL.createObjectURL(f);
    setPreview(url);
    classify(f);
  }

  async function classify(f: File) {
    setPredicting(true);
    setError("");
    const t0 = performance.now();
    try {
      const form = new FormData();
      form.append("image", f);
      const res = await fetch(`${API_BASE}/predict`, { method: "POST", body: form });
      if (!res.ok) {
        const text = await res.text().catch(() => "");
        throw new Error(`HTTP ${res.status}${text ? `: ${text.slice(0, 200)}` : ""}`);
      }
      const data = (await res.json()) as Omit<Prediction, "latency_ms">;
      setResult({ ...data, latency_ms: Math.round(performance.now() - t0) });
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setPredicting(false);
    }
  }

  function onDrop(e: DragEvent) {
    e.preventDefault();
    setDragOver(false);
    acceptFile(e.dataTransfer?.files?.[0]);
  }

  return (
    <div class="page">
      <header class="topbar">
        <div class="brand">
          <img src="/paw.svg" alt="" class="paw" />
          <div>
            <h1>Canis · 犬种识别</h1>
            <p class="sub">R05.CANIS — 120 犬种视觉分类</p>
          </div>
        </div>
        <button
          class="breed-toggle"
          onClick={() => setShowBreeds(!showBreeds())}
        >
          支持犬种 ({BREEDS.length})
        </button>
      </header>

      <Show when={showBreeds()}>
        <section class="breeds">
          <For each={BREEDS}>{(b) => <span class="chip">{displayBreed(b)}</span>}</For>
        </section>
      </Show>

      <main class="grid">
        <section
          class={dragOver() ? "dropzone over" : "dropzone"}
          onDrop={onDrop}
          onDragOver={(e) => {
            e.preventDefault();
            setDragOver(true);
          }}
          onDragLeave={() => setDragOver(false)}
        >
          <Show when={preview()}>
            <img class="preview" src={preview()} alt="待识别犬只" />
          </Show>
          <Show when={!preview()}>
            <div class="empty">
              <p class="empty-paw">🐕</p>
              <p>拖一张狗的照片到这里，或点击选择</p>
              <p class="hint">支持 JPG / PNG</p>
            </div>
          </Show>
          <input
            type="file"
            accept="image/*"
            class="file-input"
            onChange={(e) => {
              acceptFile(e.currentTarget.files?.[0]);
              e.currentTarget.value = "";
            }}
          />
        </section>

        <section class="panel">
          <Show when={predicting()}>
            <div class="state">
              <div class="spinner" />
              <p>识别中…</p>
            </div>
          </Show>

          <Show when={error() && !predicting()}>
            <div class="state error-state">
              <p class="error-title">识别失败</p>
              <p class="error-detail">{error()}</p>
              <p class="hint">
                推理服务地址: <code>{API_BASE}</code>（VITE_API_BASE 可配置）
              </p>
            </div>
          </Show>

          <Show when={result() && !predicting()}>
            <div class="result">
              <div class="verdict">
                <span class="verdict-label">最可能犬种</span>
                <h2>{displayBreed(result()!.breed)}</h2>
                <p class="conf">
                  置信度 {(result()!.confidence * 100).toFixed(1)}%
                </p>
              </div>
              <div class="bars">
                <For each={topBar()}>
                  {(t) => (
                    <div class="bar-row">
                      <span class="bar-name" title={t.breed}>
                        {displayBreed(t.breed)}
                      </span>
                      <div class="bar-track">
                        <div class="bar-fill" style={{ width: `${t.pct}%` }} />
                      </div>
                      <span class="bar-num">{(t.confidence * 100).toFixed(1)}%</span>
                    </div>
                  )}
                </For>
              </div>
              <p class="meta">
                模型 {result()!.model} · 耗时 {result()!.latency_ms} ms
              </p>
            </div>
          </Show>

          <Show when={!result() && !predicting() && !error()}>
            <div class="state idle">
              <p>上传照片后这里会显示 Top-5 犬种概率。</p>
            </div>
          </Show>
        </section>
      </main>

      <footer class="foot">
        <p>
          模型: ResNet18 · Stanford Dogs 120 类 · 权重见{" "}
          <a href="https://huggingface.co/artificialUsagi/canis-resnet18" target="_blank" rel="noreferrer">
            artificialUsagi/canis-resnet18
          </a>
        </p>
      </footer>
    </div>
  );
}

export default App;
