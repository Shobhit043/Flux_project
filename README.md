# GenFillX

**GenFillX** is a FLUX image generation, inpainting, outpainting, and enhancement studio built around 4-bit quantized **`FLUX.1-schnell`** and **`FLUX.1-Fill-dev`** for ~15 GB VRAM GPUs.

---

## Key Features

- **Text-to-Image (`FLUX.1-schnell`)**: 4-bit quantized `043dumb/flux_fp4_model` via `POST /generate` with style presets, 16px-aligned aspect ratios, batch variations (1–4 images), seed control, and automatic non-English prompt translation.
- **Magic Fill & Inpainting (`FLUX.1-Fill-dev`)**: Interactive HTML5 canvas mask brush with undo, clear, invert mask, edge feathering (`mask_blur`), and split Before/After comparison slider via `POST /inpaint`.
- **Generative Expand / Outpainting**: Percentage-based canvas expansion (`+25%` to `+100%`) automatically centered and aligned to multiples of 16.
- **Enhance & Export Studio (`POST /enhance`)**: 2×/4× upscaling, brightness/contrast/saturation/sharpness/auto-contrast controls, 6 color filter presets, and `PNG`/`WEBP`/`JPEG` export.
- **GPU Lifecycle & Queue Management**: Centralized `ModelManager` loads models on demand, enforces single-model residency on ~15 GB GPUs, enables VAE slicing/tiling, and serializes inference through a bounded single-worker `GPUInferenceQueue` (`QUEUED → PROCESSING → COMPLETED / FAILED`).
- **Observability & Evaluation**: FastAPI `/health` and `/metrics` endpoints, structured JSON logging, reproducible quantization benchmarks (`scripts/run_quantization_benchmark.py`), and CLIPScore/PickScore/inpainting evaluation (`scripts/run_evaluation.py`).

---

## Architecture

```mermaid
flowchart LR
    User["User Browser"] --> UI["React + Vite Studio (web/frontend/)"]
    UI -- "/api/generate, /api/inpaint\n/api/enhance, /api/jobs/{id}" --> BFF["Node.js + Express.js Gateway (web/backend/)"]
    BFF -- "POST /generate, /inpaint, /enhance\nX-API-Key (server-side)" --> API["FastAPI ML Service (src/genfillx/api/)"]
    API --> Queue["Bounded GPUInferenceQueue (1 Worker)"]
    Queue --> Jobs["JobManager (QUEUED -> PROCESSING -> COMPLETED/FAILED)"]
    Queue --> MM["ModelManager (On-Demand Load / Unload / VAE Tiling)"]
    MM --> Gen["FLUX.1-schnell (043dumb/flux_fp4_model)"]
    MM --> Fill["FLUX.1-Fill-dev (043dumb/flux_fill_fp4_model)"]
    API --> Obs["MetricsRegistry (/metrics) & JSON Logs"]
```

---

## Supported Models

| Capability | Model ID | Base Model | Target Hardware |
|---|---|---|---|
| Text-to-Image Generation | `043dumb/flux_fp4_model` | `black-forest-labs/FLUX.1-schnell` | ~15 GB+ VRAM GPU (e.g., T4, L4, RTX 4080/4090) |
| Image Inpainting & Outpainting | `043dumb/flux_fill_fp4_model` | `black-forest-labs/FLUX.1-Fill-dev` | ~15 GB+ VRAM GPU (e.g., T4, L4, RTX 4080/4090) |

Model IDs and quantization modes (`prequantized`, `bnb_nf4`, `bnb_int8`, `torchao_int4`, `torchao_fp8`, `fp16`, `bf16`) are configurable in `.env` or [configs/default.yaml](configs/default.yaml).

---

## Screenshots & Sample Outputs

### GenFillX Studio UI (React + Express.js)

| Create Image (Text-to-Image) | Magic Fill & Inpaint |
|---|---|
| ![GenFillX Generate Studio](images/screenshots/studio_generate.png) | ![GenFillX Inpaint Studio](images/screenshots/studio_inpaint.png) |

| Generative Expand (Outpaint) | Upscale, Tone & Export Studio |
|---|---|
| ![GenFillX Outpaint Studio](images/screenshots/studio_outpaint.png) | ![GenFillX Enhance Studio](images/screenshots/studio_enhance.png) |

### FLUX Model Outputs

| `FLUX.1-schnell` (*Realistic dog*) | `FLUX.1-schnell` (*Frog holding sign*) |
|---|---|
| ![Dog](images/model_outputs/Screenshot%202025-06-25%20153509.png) | ![Frog](images/model_outputs/Screenshot%202025-06-25%20153519.png) |

| `FLUX.1-Fill-dev` Inpainting (*Write "hi" on the board*) | `FLUX.1-Fill-dev` Outpainting (*+25% expansion*) |
|---|---|
| ![Inpaint](images/model_outputs/Screenshot%202025-06-25%20160724.png) | ![Outpaint](images/model_outputs/Screenshot%202025-06-25%20160806.png) |

---

## Quickstart

### 1. Install Dependencies

```bash
git clone https://github.com/Shobhit043/Flux_project.git
cd Flux_project
cp .env.example .env

# Python ML API + dependencies
pip install -e ".[all]"   # or ".[dev]" for CPU-only testing

# Express.js BFF gateway
cd web/backend && npm install && cd ../..

# React + Vite frontend
cd web/frontend && npm install && cd ../..
```

Set `HF_TOKEN` in `.env` if pulling gated base `black-forest-labs` models. Never commit `.env` or credentials.

### 2. Run Locally

```bash
# Terminal 1 — FastAPI ML inference service (add GENFILLX_ALLOW_CPU_FALLBACK=true for CPU API checks)
uvicorn genfillx.api.main:app --host 0.0.0.0 --port 8000

# Terminal 2 — Express.js gateway
cd web/backend && GENFILLX_ML_API_URL=http://localhost:8000 npm start

# Terminal 3 — React Studio UI (http://localhost:5173)
cd web/frontend && npm run dev
```

### 3. Run Inference on a Remote Colab T4 GPU + Local Web UI

1. Start the FastAPI ML backend inside a Colab **T4 GPU** runtime:
```bash
!git clone https://github.com/Shobhit043/Flux_project.git /content/GenFillX
%cd /content/GenFillX
!pip install -q -e ".[ml]"
!wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared
!GENFILLX_API_KEY="your-secret-key" GENFILLX_JOB_TIMEOUT_SECONDS=300 uvicorn genfillx.api.main:app --host 0.0.0.0 --port 8000 &
!cloudflared tunnel --url http://127.0.0.1:8000
```
2. Point your local Express.js gateway at the tunnel URL and start the React UI:
```bash
cd web/backend && GENFILLX_ML_API_URL="https://YOUR-TUNNEL.trycloudflare.com" GENFILLX_API_KEY="your-secret-key" npm start
cd web/frontend && npm run dev
```

### 4. Docker Deployment

```bash
cp .env.example .env

# CPU-only API + UI stack
docker compose up --build

# NVIDIA GPU stack (requires NVIDIA Container Toolkit)
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

---

## API Reference

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/generate` | `POST` | Optional `X-API-Key` / Bearer | Queue text-to-image job (`202 Accepted`) |
| `/inpaint` | `POST` | Optional `X-API-Key` / Bearer | Queue inpainting/outpainting job (`202 Accepted`) |
| `/enhance` | `POST` | Optional `X-API-Key` / Bearer | Upscale (`1x`/`2x`/`4x`), adjust tone, filter, and convert (`PNG`/`JPEG`/`WEBP`) |
| `/jobs/{job_id}` | `GET` | Optional `X-API-Key` / Bearer | Poll job status (`QUEUED`, `PROCESSING`, `COMPLETED`, `FAILED`) |
| `/jobs/{job_id}/result` | `GET` | Optional `X-API-Key` / Bearer | Fetch JSON base64 (`?response_format=json`) or raw PNG (`?response_format=png`) |
| `/health` | `GET` | Public | Worker status, active model, device, and GPU VRAM telemetry |
| `/metrics` | `GET` | Optional `X-API-Key` / Bearer | Request counters, queue length, latency p50/p95, GPU telemetry |

---

## Scripts & Tests

```bash
# Python mocked tests (CPU-only)
pytest -m "not gpu"

# Real CUDA FLUX smoke test (requires ~15 GB GPU)
GENFILLX_RUN_GPU_TESTS=1 pytest -m gpu

# Express.js backend & React frontend tests
cd web/backend && npm test
cd web/frontend && npm test

# Quantization benchmark & evaluation CLIs (GPU host)
python scripts/run_quantization_benchmark.py --config configs/benchmark.yaml --save-images
python scripts/run_evaluation.py --images-root benchmarks/results/images --output-dir benchmarks/eval_results
```
