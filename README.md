# GenFillX

**GenFillX** is a production-oriented FLUX inference, quantization benchmarking, and image evaluation platform built to serve 4-bit quantized **`FLUX.1-schnell`** (text-to-image) and **`FLUX.1-Fill-dev`** (inpainting & outpainting) on ~15 GB VRAM GPUs, with optional low-VRAM fallback (`Sana-Sprint 0.6B` + `SD 1.5 Inpainting`) for 4 GB GPUs.

---

## 1. Project Overview

Full-precision FLUX pipelines require ~30–50 GB across transformer and T5 text-encoder weights, exceeding the ~15 GB VRAM available on common cloud GPUs such as NVIDIA T4. GenFillX solves this via 4-bit `bitsandbytes` NF4 double quantization, centralized on-demand model lifecycle management (never loading both large FLUX models onto one 15 GB GPU simultaneously), a bounded single-worker GPU inference queue, job-based FastAPI endpoints, reproducible quantization benchmarking, and multi-metric image evaluation.

---

## 2. Key Features

- **FLUX Text-to-Image, Inpainting & Outpainting**: Supports `043dumb/flux_fp4_model` (`FLUX.1-schnell`, `POST /generate`) and `043dumb/flux_fill_fp4_model` (`FLUX.1-Fill-dev`, `POST /inpaint`), with style presets, 16px-aligned aspect ratios, batch variations (1–4 images), mask feathering (`mask_blur`), and one-click mask inversion. Also supports optional `sana_sprint` / `sd_inpaint` low-VRAM backends via env vars.
- **Image Enhancement & Export Studio (`POST /enhance`)**: 2×/4× Lanczos + unsharp-mask upscaling, brightness/contrast/saturation/sharpness/auto-contrast controls, 6 color filter presets (`cinematic`, `warm_vintage`, `cool_noir`, `bw_high_contrast`, `soft_pastel`, `vivid_pop`), `PNG`/`WEBP`/`JPEG` export, and an interactive Before/After split comparison slider.
- **GPU-Aware Model Lifecycle Manager**: Loads models on demand, enforces single-active-model residency on constrained VRAM, checks free VRAM before loading, and avoids redundant reloads.
- **Bounded Single-Worker GPU Queue**: Serializes GPU forward passes through a configurable in-process queue (`QUEUED → PROCESSING → COMPLETED / FAILED`) with job timeouts and OOM protection.
- **Hardened FastAPI Backend**: Pydantic validation (resolution bounds, multiple-of-16 alignment, step limits, mask validation, payload byte limits), optional API-key authentication, structured JSON logging, `/health`, and `/metrics`.
- **Reproducible Quantization Benchmarking**: Hardware-probed benchmarking across FP16, BF16, `bitsandbytes` 8-bit, `bitsandbytes` NF4, `torchao` INT4, and `torchao` FP8 (`torch.cuda` peak memory, latency p50/p95, throughput, CPU RSS).
- **Expanded Image Evaluation**: 60-prompt suite (`configs/eval_prompts.json`), `CLIPScore`, `PickScore`, optional `GenEval`-style object count verification, and reference/unmasked preservation metrics for inpainting.
- **Decoupled React + Express.js Web Stack**: A React + Vite studio UI (with an interactive HTML5 canvas mask brush editor and outpainting canvas builder) backed by a Node.js + Express.js BFF gateway that secures ML API keys server-side and translates non-English prompts.

---

## 3. Architecture Diagram

```mermaid
flowchart LR
    User["User Browser"] --> UI["React + Vite Studio (web/frontend/)"]
    UI -- "/api/generate, /api/inpaint\n/api/jobs/{id}, /api/health" --> BFF["Node.js + Express.js Gateway (web/backend/)"]
    BFF -- "POST /generate, /inpaint\nX-API-Key (server-side)" --> API["FastAPI ML Service (src/genfillx/api/)"]
    API --> Queue["Bounded GPUInferenceQueue (1 Worker)"]
    Queue --> Jobs["JobManager (QUEUED -> PROCESSING -> COMPLETED/FAILED)"]
    Queue --> MM["ModelManager (On-Demand Load / Unload / VRAM Guard)"]
    MM --> Gen["FLUX.1-schnell (4-bit NF4)"]
    MM --> Fill["FLUX.1-Fill-dev (4-bit NF4)"]
    API --> Obs["MetricsRegistry (/metrics) & JSON Logs"]
```

---

## 4. Technology Stack

| Layer | Technologies |
|---|---|
| **Web Frontend** | React 18, Vite, HTML5 Canvas mask editor, CSS `light-dark()` theming |
| **Web Backend (BFF)** | Node.js 22, Express.js, Helmet, CORS, multilingual prompt translation |
| **ML Inference Backend** | FastAPI, Uvicorn, Pydantic v2, pydantic-settings |
| **ML & Quantization** | PyTorch, Hugging Face Diffusers, Transformers, Accelerate, bitsandbytes (NF4 / INT8), torchao (INT4 / FP8) |
| **Concurrency & Observability** | Python `queue.Queue` + `ThreadPoolExecutor`, structured JSON logging, `/health` & `/metrics` |
| **Evaluation** | CLIPScore, PickScore (`yuvalkirstain/PickScore_v1`), Inpainting MAE/PSNR/SSIM, Matplotlib, Pillow |
| **DevOps & Quality** | pytest, Node `node:test`, Ruff, GitHub Actions CI, Docker, Docker Compose |

---

## 5. Supported Models

| Capability | Default FLUX Model (~15 GB VRAM) | Optional 4 GB Low-VRAM Alternative |
|---|---|---|
| Text-to-Image Generation | `043dumb/flux_fp4_model` (`black-forest-labs/FLUX.1-schnell`) | `Efficient-Large-Model/Sana_Sprint_0.6B_1024px_diffusers` (`sana_sprint`) |
| Image Inpainting & Outpainting | `043dumb/flux_fill_fp4_model` (`black-forest-labs/FLUX.1-Fill-dev`) | `stable-diffusion-v1-5/stable-diffusion-inpainting` (`sd_inpaint`) |

Model IDs and quantization modes (`prequantized`, `bnb_nf4`, `bnb_int8`, `torchao_int4`, `torchao_fp8`, `fp16`, `bf16`) are configurable via environment variables or `configs/default.yaml`.

---

## 6. Quantization Explanation

1. **Why Quantize FLUX**: In `FLUX.1-schnell` and `FLUX.1-Fill-dev`, the largest memory consumers are the `FluxTransformer2DModel` (~12B parameters) and `T5EncoderModel` (`text_encoder_2`).
2. **4-bit NF4 + Double Quantization (`bitsandbytes`)**:
   - NormalFloat4 (`nf4`) matches normally distributed neural network weights better than uniform INT4.
   - `bnb_4bit_use_double_quant=True` quantizes the quantization constants themselves, saving additional memory per parameter block.
   - Component quantization scripts ([quantize_and_push.py](scripts/quantize_and_push.py)) provide a reproducible CLI for NF4/INT8 conversion and Hugging Face Hub uploads.
3. **Single-Model Residency**: Even in 4-bit, holding two FLUX pipelines simultaneously risks exhausting 15 GB VRAM. `ModelManager` unloads the inactive pipeline (`gc.collect()` + `torch.cuda.empty_cache()`) before loading the requested one.

---

## 7. Installation Instructions

```bash
git clone https://github.com/Shobhit043/Flux_project.git
cd Flux_project
cp .env.example .env

# 1. Python ML API + dev tools
pip install -e ".[dev]"
# Or full GPU inference, quantization, and evaluation stack:
pip install -e ".[all]"

# 2. Node.js + Express.js web backend
cd web/backend && npm install && cd ../..

# 3. React + Vite frontend
cd web/frontend && npm install && cd ../..
```

Configure `HF_TOKEN` inside `.env` (required when downloading gated `black-forest-labs` weights). Never commit `.env` or tokens.

---

## 8. Local Execution Instructions

### 1. Start the Python FastAPI ML Service
```bash
# For local CPU smoke-testing without a GPU:
export GENFILLX_ALLOW_CPU_FALLBACK=true
uvicorn genfillx.api.main:app --host 0.0.0.0 --port 8000
```

### 2. Start the Node.js + Express.js Web Backend
```bash
cd web/backend
GENFILLX_ML_API_URL=http://localhost:8000 npm start
# Runs on http://localhost:3001
```

### 3. Start the React Frontend
```bash
cd web/frontend
npm run dev
# Opens http://localhost:5173 (proxies /api to http://localhost:3001)
```

### 4. Running FLUX on Google Colab T4 (Remote GPU Backend + Local Web UI)
You can run **both** 4-bit FLUX models (`043dumb/flux_fp4_model` and `043dumb/flux_fill_fp4_model`) on a single free Google Colab T4 GPU (15 GB VRAM) without keeping `.ipynb` files in the repo, then connect your local Express.js + React studio to it:

1. In a Colab **T4 GPU** runtime, run:
```bash
!git clone https://github.com/Shobhit043/Flux_project.git /content/GenFillX
%cd /content/GenFillX
!pip install -q -e ".[ml]"
!wget -q -O /usr/local/bin/cloudflared https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64 && chmod +x /usr/local/bin/cloudflared
!GENFILLX_API_KEY="your-secret-key" GENFILLX_JOB_TIMEOUT_SECONDS=300 uvicorn genfillx.api.main:app --host 0.0.0.0 --port 8000 &
!cloudflared tunnel --url http://127.0.0.1:8000
```
2. Copy the printed `https://....trycloudflare.com` URL and run Express + React locally:
```bash
cd web/backend && GENFILLX_ML_API_URL="https://YOUR-TUNNEL.trycloudflare.com" GENFILLX_API_KEY="your-secret-key" npm start
cd web/frontend && npm run dev
```

### Run Quantization & Evaluation Scripts (GPU Host)
```bash
# 1. Quantize & push a FLUX component to Hugging Face Hub
python scripts/quantize_and_push.py \
  --base-model-id black-forest-labs/FLUX.1-schnell \
  --component transformer \
  --hub-repo-id your-username/flux_transformer_4bit

# 2. Run controlled quantization benchmark (saves JSON, CSV, Markdown, PNG charts)
python scripts/run_quantization_benchmark.py --config configs/benchmark.yaml --save-images

# 3. Run multi-metric image evaluation on generated tier images
python scripts/run_evaluation.py --images-root benchmarks/results/images --output-dir benchmarks/eval_results
```

---

## 9. Docker Deployment

No model weights or tokens are baked into the Docker image; models cache at runtime inside `./hf_cache`.

### CPU-Compatible Stack (API + UI testing)
```bash
cp .env.example .env
# Set GENFILLX_ALLOW_CPU_FALLBACK=true in .env for CPU-only /health & API testing
docker compose up --build
```

### NVIDIA GPU Deployment
Requires [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html):
```bash
cp .env.example .env
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up --build
```

---

## 10. API Documentation & Examples

| Endpoint | Method | Auth | Description |
|---|---|---|---|
| `/generate` | `POST` | Optional `X-API-Key` / Bearer | Submit text-to-image job (`202 Accepted`) |
| `/inpaint` | `POST` | Optional `X-API-Key` / Bearer | Submit inpainting/outpainting job (`202 Accepted`, supports `mask_blur`) |
| `/enhance` | `POST` | Optional `X-API-Key` / Bearer | Upscale (`1x`/`2x`/`4x`), tone-adjust, filter, and convert (`PNG`/`JPEG`/`WEBP`) |
| `/jobs/{job_id}` | `GET` | Optional `X-API-Key` / Bearer | Query job state (`QUEUED`, `PROCESSING`, `COMPLETED`, `FAILED`) |
| `/jobs/{job_id}/result` | `GET` | Optional `X-API-Key` / Bearer | Fetch base64 JSON (`?response_format=json`) or raw PNG (`?response_format=png`) |
| `/health` | `GET` | Public | Worker status, active model, device, GPU memory |
| `/metrics` | `GET` | Optional `X-API-Key` / Bearer | Request counters, queue length, latency p50/p95, GPU telemetry |

### Example Workflow
```bash
# Submit generation job
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "A glowing crystal forest under a violet sky", "steps": 4, "width": 512, "height": 512, "seed": 42}'

# Check status
curl http://localhost:8000/jobs/<job_id>

# Download PNG result
curl http://localhost:8000/jobs/<job_id>/result?response_format=png -o output.png
```

---

## 11. Evaluation Methodology

- **Standardized Prompt Suite**: `configs/eval_prompts.json` contains **60 curated prompts** across 6 categories (`photorealism`, `text_rendering`, `object_count`, `color_attribute`, `spatial_relation`, `artistic_style`).
- **Text-to-Image Metrics**:
  - **CLIPScore**: Scaled cosine similarity between prompt and image embeddings (`openai/clip-vit-base-patch32`).
  - **PickScore**: Human-preference reward alignment (`yuvalkirstain/PickScore_v1`).
  - **GenEval-style Check**: Optional zero-shot object count verification via `OWL-ViT`.
- **Inpainting Metrics** (`InpaintingEvaluator`): Unmasked region MAE, PSNR, exact pixel preservation ratio, mask-border gradient continuity, and optional masked-region SSIM/PSNR against ground truth.
- *Caveat*: CLIPScore and PickScore are complementary automated proxies and do not capture every aspect of perceptual fidelity or spatial reasoning.

---

## 12. Benchmark & Evaluation Results

### Measured Quantization Benchmark (`Sana_Sprint_0.6B_1024px_diffusers` on RTX 3050 4 GB VRAM)
Measured on **NVIDIA GeForce RTX 3050 Laptop GPU** (`sm_86`, 3.70 GB usable VRAM, 15.23 GB system RAM) at `512×512`, `steps=2`, `guidance_scale=4.5`, `seed=42` across 10 photorealism prompts (`configs/benchmark.yaml`) with 512px VAE tiling, VAE slicing, `use_resolution_binning=False`, and TF32 enabled:

| Tier | Status | Load (s) | Weight Footprint (GB) | Peak VRAM Alloc (GB) | Peak VRAM Reserved (GB) | CPU RAM RSS (GB) | Avg Latency (s) | p50 (s) | p95 (s) | Throughput (img/min) | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bf16` (sequential CPU offload) | completed | 11.92 | 6.56 | 1.10 | 1.25 | 8.32 | 2.61 | 2.18 | 4.08 | 23.01 | Streams all weights via PCIe |
| `bnb_int8` (8-bit text encoder) | failed | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | OOM in VAE decode on 3.70 GB usable VRAM |
| `bnb_nf4` (4-bit NF4 double-quant) | completed | 13.86 | **3.73** (-43.1%) | 2.48 | 2.56 | **3.85** (-53.7%) | **1.34** (1.94x faster) | **1.34** | **1.40** | **44.63** (+94%) | 4-bit Gemma stays on CUDA; DiT/VAE offloaded |
| `torchao_fp8` | unsupported | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | Requires Ada/Hopper (`sm_89+`); detected `sm_86` |

![Quantization Benchmark Chart](benchmarks/results/quantization_benchmark_chart.png)

### Measured Image Quality Evaluation (`CLIPScore`, 10 Prompts)
Evaluated with `openai/clip-vit-base-patch32` (`CLIPScoreEvaluator`, 0–100 scaled cosine similarity) on the exact images produced by `bf16` vs. `bnb_nf4`:

| Tier | Evaluated | Avg CLIPScore | Δ CLIP vs Baseline | Avg PickScore | GenEval Acc |
|---|---:|---:|---:|---:|---:|
| `bf16` | 10 | `33.9027` | `+0.0000` | N/A (not run) | N/A (not run) |
| `bnb_nf4` | 10 | `33.7897` | **`-0.1130`** (99.67% retained) | N/A (not run) | N/A (not run) |

![Quantization Comparison Grid](benchmarks/eval_results/comparison_grid.png)

### Live End-to-End API Benchmark (`Express.js → FastAPI → RTX 3050`)
Measured via `POST /api/generate` (`512×512`, `steps=2`, `bnb_nf4` warm GPU worker):
- Cold model load: `17.76s`
- Inference latency: `3.15s`
- Active VRAM allocation after inference: `2124.65 MB / 3790 MB` (`56.06%`)

---

## 13. GPU Compatibility Requirements

| GPU Tier | Compute Capability | VRAM | Recommended Configuration |
|---|---|---|---|
| **NVIDIA T4 (Colab / Kaggle)** | `7.5` | ~15 GB | **Default**: `flux` / `flux_fill` (`bnb_nf4`, `float16`, `unload_on_switch=true`) |
| **RTX 3050 Laptop / GTX 1650** | `7.5` / `8.6` | **4 GB** | Set `GENFILLX_GENERATION_BACKEND=sana_sprint` & `GENFILLX_INPAINT_BACKEND=sd_inpaint` |
| **RTX 3090 / A10G / A100** | `8.0` / `8.6` | 24–80 GB | `bnb_nf4`, `torchao_int4`, or `bf16` |
| **RTX 4090 / L4 / H100** | `8.9` / `9.0` | 24–80 GB | `torchao_fp8` or `bf16` |
| **CPU-only Host** | N/A | System RAM | Supported for API validation, tests, CI, and Express/React web stack (`GENFILLX_ALLOW_CPU_FALLBACK=true`) |

---

## 14. Screenshots & Sample Outputs

### GenFillX Studio (React + Express.js)
| Create Image (Text-to-Image) | Magic Fill & Inpaint |
|---|---|
| ![GenFillX Generate Studio](images/screenshots/studio_generate.png) | ![GenFillX Inpaint Studio](images/screenshots/studio_inpaint.png) |

| Generative Expand (Outpaint) | Upscale, Tone & Export Studio |
|---|---|
| ![GenFillX Outpaint Studio](images/screenshots/studio_outpaint.png) | ![GenFillX Enhance Studio](images/screenshots/studio_enhance.png) |

### Text-to-Image Generation (`FLUX.1-schnell` 4-bit)
| Prompt: *Realistic dog* | Prompt: *Frog holding a whiteboard with "bye"* |
|---|---|
| ![Dog](images/model_outputs/Screenshot%202025-06-25%20153509.png) | ![Frog](images/model_outputs/Screenshot%202025-06-25%20153519.png) |

### Inpainting & Outpainting (`FLUX.1-Fill-dev` 4-bit)
| Inpainting (*Write "hi" on the board*) | Outpainting (*25% expansion*) |
|---|---|
| ![Inpaint](images/model_outputs/Screenshot%202025-06-25%20160724.png) | ![Outpaint](images/model_outputs/Screenshot%202025-06-25%20160806.png) |

---

## 15. Known Limitations

- **In-Process Job Store**: `JobManager` stores job states and completed base64 images in memory (bounded by `max_retained_jobs`, default `100`). Restarting the server clears job history.
- **Single-Node GPU Execution**: Designed for one GPU worker process; multi-GPU / multi-node scaling would require a shared store and external queue.
- **Model Switching Latency**: Unloading the generation model to load the inpainting model on low-VRAM GPUs incurs model reload latency on task-type switches.
- **Remaining Unrun Evaluations**: `SD 1.5 Inpainting` real-GPU weights, `PickScore` (`CLIP-ViT-H-14`), `GenEval`, and the full 60-prompt evaluation suite have not yet been executed on GPU (only the 10-prompt `Sana-Sprint 0.6B` multi-tier benchmark + `CLIPScore` evaluation and E2E API test were run on RTX 3050).

---

## Running Tests

```bash
# Python mocked unit, queue, model lifecycle, API, and evaluation tests (no GPU needed)
pytest -m "not gpu"

# Express.js backend tests
cd web/backend && npm test

# React frontend utility tests
cd web/frontend && npm test

# Optional real CUDA smoke test
GENFILLX_RUN_GPU_TESTS=1 pytest -m gpu
```
