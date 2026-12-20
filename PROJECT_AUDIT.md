# GenFillX — Repository Audit & Refactoring Plan

## 1. Executive Summary

GenFillX is a prototype Generative AI application enabling text-to-image generation (`FLUX.1-schnell`), image inpainting, and image outpainting (`FLUX.1-Fill-dev`) on ~15 GB VRAM GPUs (such as NVIDIA T4 on Google Colab / Kaggle) using 4-bit `bitsandbytes` NF4 double quantization.

While the core quantization approach and Gradio user workflows work as a notebook prototype, the project currently lacks modular Python packaging, GPU lifecycle management, job-based asynchronous inference, robust validation/error handling, reproducible quantization benchmarks, automated evaluation beyond 10 local images, automated tests, CI/CD, and containerization.

---

## 2. Existing Architecture & Inventory

| Path | Role | Status |
|---|---|---|
| `quantization codes/flux_transformer_4bit_quantization.ipynb` | Quantizes `FLUX.1-schnell` transformer (`FluxTransformer2DModel`) to 4-bit NF4 double-quant and pushes to HF Hub | Prototype notebook |
| `quantization codes/flux_text_encoder_2_4bit_quantization.ipynb` | Quantizes `FLUX.1-schnell` `text_encoder_2` (`T5EncoderModel`) to 4-bit and pushes to HF Hub | Prototype notebook |
| `quantization codes/flux_fill_transformer_4bit_quantization.ipynb` | Quantizes `FLUX.1-Fill-dev` transformer to 4-bit and pushes to HF Hub | Prototype notebook |
| `quantization codes/flux_fill_text_encoder_2_4bit_quantization.ipynb` | Quantizes `FLUX.1-Fill-dev` `text_encoder_2` to 4-bit and pushes to HF Hub | Prototype notebook |
| `app codes/flux_4bit_api.ipynb` | Loads `043dumb/flux_fp4_model`, exposes `POST /` via FastAPI + pyngrok | Prototype notebook |
| `app codes/flux_fill_4bit_api.ipynb` | Loads `043dumb/flux_fill_fp4_model`, exposes `POST /` via FastAPI + pyngrok | Prototype notebook |
| `app codes/gradio_app.ipynb` | Multilingual Gradio UI (Generate, Inpaint, Outpaint) using `deep-translator` + HTTP calls | Prototype notebook |
| `evaluation code/clip_score.ipynb` | Computes CLIP `logits_per_image` on 10 hardcoded `/content/images/*.jpg` files | Prototype notebook |
| `README.md` | Overview, setup instructions, sample outputs, and 10-image CLIPScore table | Documentation |

---

## 3. Existing Functionality to Preserve

1. **4-bit Quantized FLUX Workflows**:
   - `FLUX.1-schnell` text-to-image generation (`043dumb/flux_fp4_model` or configurable quantized model ID).
   - `FLUX.1-Fill-dev` inpainting and outpainting (`043dumb/flux_fill_fp4_model` or configurable quantized model ID).
   - Component-level 4-bit `bitsandbytes` NF4 quantization (`transformer` and `text_encoder_2`) with `bnb_4bit_use_double_quant=True`.
2. **Multilingual Prompt Support**:
   - Automatic translation to English via `deep-translator` (`GoogleTranslator`).
3. **Three Core User Features in Gradio**:
   - Text-to-image generation (prompt, steps, height, width).
   - Interactive mask-based inpainting (`gr.ImageMask` background + layer alpha extraction).
   - Percentage-based outpainting (canvas expansion + inverted binary mask generation).
4. **CLIPScore Evaluation Concept**:
   - Measuring prompt-image semantic alignment (to be expanded and standardized).

---

## 4. Technical Shortcomings, Bugs & Limitations

### 4.1 Architectural & Packaging Issues
- **Notebook-only codebase**: All logic resides in `.ipynb` files with `!pip install`, `!huggingface-cli login --token HF_TOKEN`, and `nest_asyncio` + `pyngrok`.
- **Spaces in directory names**: `app codes/`, `quantization codes/`, `evaluation code/` break standard Python package imports and CLI conventions.
- **Two-notebook split deployment**: Requires running `flux_4bit_api.ipynb` and `flux_fill_4bit_api.ipynb` on separate Colab/Kaggle instances and manually pasting two ngrok URLs into `gradio_app.ipynb`.
- **Duplicated utilities**: Base64 image encoding/decoding (`encode` / `decode`) and `BitsAndBytesConfig` boilerplate are duplicated across multiple notebooks.
- **Hardcoded local paths & placeholders**: `/content/images/1.jpg`..`10.jpg`, `"HF_TOKEN"`, `"NGROK_AUTHENTICATION_CODE"`, `"URL_OF_FLUX_SCHNELL_API"`, `"URL_OF_FLUX_FILL_DEV_API"`.

### 4.2 Bugs & Robustness Defects
1. **Error masking with HTTP 200 OK**: `flux_4bit_api.ipynb` catches all exceptions and returns `{"image": "Error: ..."}` with HTTP `200 OK`. `flux_fill_4bit_api.ipynb` has no error handling at all.
2. **Missing `Content-Type: application/json` in Gradio client**: `gradio_app.ipynb` sends `requests.post(url=url, data=json.dumps(payload))` without `headers={"Content-Type": "application/json"}` (or `json=payload`), which causes FastAPI to reject requests with `422 Unprocessable Entity` in standard configurations.
3. **Schema mismatch (`neg_prompt`)**: `gradio_app.ipynb` sends `"neg_prompt"` in both inpainting and outpainting payloads, whereas `flux_fill_4bit_api.ipynb` commented out `neg_prompt` in `ImageRequest`. Additionally, `FLUX.1-schnell` typically ignores `negative_prompt` unless true CFG (`guidance_scale > 1.0`) is configured.
4. **Fragile mask extraction**: `get_inpaint_image_and_mask_and_size()` accesses `image_and_mask['layers'][0][:, :, 3]` without checking whether `layers` is empty or has an alpha channel, risking `IndexError`.
5. **Outpainting dimensions not aligned to FLUX latent stride**: `round((ratio * old_size[0]) / 100)` can yield heights/widths not divisible by 16 (or 8), which causes `FluxFillPipeline` tensor shape errors or unexpected cropping.
6. **Unused `torchmetrics` import & misleading CLIPScore**: `clip_score.ipynb` installs `torchmetrics` but manually calls `outputs.logits_per_image.item()` (unnormalized logit scale ~28–37) on only 10 images with no baseline comparison.

### 4.3 GPU Memory & Concurrency Risks
- **Unbounded concurrent execution**: FastAPI synchronous `def` routes run on AnyIO's worker threadpool (default 40 threads). Two simultaneous requests will execute `pipe(...)` concurrently and OOM a 15 GB GPU.
- **No model lifecycle manager**: Cannot host both `FLUX.1-schnell` and `FLUX.1-Fill-dev` behind one API on a 15 GB GPU without on-demand loading/unloading and explicit `gc.collect()` + `torch.cuda.empty_cache()`.
- **No request bounds**: Unvalidated `height`, `width`, `steps`, and oversized input images allow trivial OOM denial-of-service.
- **No observability or health probes**: No `/health`, `/metrics`, request IDs, or structured logging.

### 4.4 Hardware Compatibility Considerations
- **T4 (`sm_75`, Turing, ~15 GB VRAM)**:
  - Supports `float16`, `bitsandbytes` 8-bit, and `bitsandbytes` 4-bit NF4.
  - **Does NOT support** `bfloat16` native Tensor Cores efficiently (can emulate or fail depending on kernels) or `torchao` FP8 (`Float8WeightOnlyConfig` requires Ada/Hopper `sm_89+`).
  - Unquantized BF16/FP16 FLUX (~24–34 GB weights in active pipeline) exceeds 15 GB VRAM unless CPU offloading is enabled.
- Therefore, quantization benchmarking **must** probe CUDA compute capability (`torch.cuda.get_device_capability()`) and available VRAM before executing a tier, explicitly reporting unsupported tiers as `unsupported` instead of failing silently or fabricating numbers.

---

## 5. Target Architecture & Required Refactoring

Refactor the repository into a clean `src/genfillx` Python package:

- `src/genfillx/config.py`: `pydantic-settings` / env-driven configuration (`HF_TOKEN`, model IDs, quantization dtype, max resolution, max steps, queue size, timeout, API key).
- `src/genfillx/utils/images.py`: Shared base64 encode/decode, size/payload validation, RGBA mask extraction, outpainting canvas expansion with configurable multiple-of-16 alignment.
- `src/genfillx/models/`: Centralized `ModelManager` (single-active-model policy on constrained VRAM, load/unload, VRAM stats, graceful OOM handling) + `flux_generation.py` & `flux_inpainting.py` wrappers.
- `src/genfillx/quantization/`: Reproducible `bitsandbytes` & `torchao` config factories, hardware capability detector, and `benchmark_configs.py` + `benchmark_runner.py`.
- `src/genfillx/inference/`: Bounded `GPUInferenceQueue`, `JobManager` (`QUEUED -> PROCESSING -> COMPLETED / FAILED`), single GPU worker thread/task, timeouts, and metrics collector.
- `src/genfillx/api/`: FastAPI app (`POST /generate`, `POST /inpaint`, `GET /jobs/{job_id}`, `GET /jobs/{job_id}/result`, `GET /health`, `GET /metrics`), Pydantic schemas, API-key auth, structured logging.
- `src/genfillx/evaluation/`: `CLIPScore`, `PickScore`, heuristic/optional `GenEval` compositional evaluator, inpainting preservation/consistency metrics (masked vs. unmasked L1/SSIM/PSNR/LPIPS), prompt dataset loader (50–100 prompts), grid & markdown/CSV report generators.
- `src/genfillx/ui/gradio_app.py`: Standalone Gradio frontend talking to FastAPI job endpoints via `GENFILLX_API_URL` (polling job status, rendering errors gracefully, zero local model inference).
- `scripts/`: CLI entrypoints for quantization + HF upload, quantization benchmarking, and evaluation.
- `tests/`, `.github/workflows/ci.yml`, `Dockerfile`, `docker-compose.yml`, `pyproject.toml`, `.env.example`, `.gitignore`.

---

## 6. Prioritized Implementation Plan

1. **Phase 1 — Audit & Package Skeleton**: Create `PROJECT_AUDIT.md`, `pyproject.toml`, `.env.example`, `.gitignore`, `configs/`, `src/genfillx/config.py`, `src/genfillx/utils/images.py`, `src/genfillx/observability.py`.
2. **Phase 2 — Reproducible Quantization & Benchmarking**: Implement `src/genfillx/quantization/` (hardware probing, BNB NF4/8-bit, `torchao` INT4/FP8, FP16/BF16 baseline, `torch.cuda` peak VRAM & latency profiler, JSON/CSV + Markdown/plot generation) and `scripts/`.
3. **Phase 3 — Model Manager & GPU Inference Queue**: Implement `ModelManager`, FLUX generation/inpainting wrappers, `JobManager`, and bounded single-worker `GPUInferenceQueue`.
4. **Phase 4 — Job-Based FastAPI & Metrics**: Implement FastAPI app, schemas, auth, routes (`/generate`, `/inpaint`, `/jobs/{job_id}`, `/jobs/{job_id}/result`, `/health`, `/metrics`), and structured logging.
5. **Phase 5 — Image Evaluation Suite**: Implement `CLIPScore`, `PickScore`, compositional prompt suite (60 prompts), inpainting preservation metrics, comparison grids, and degradation report generator.
6. **Phase 6 — Testing, CI/CD & Docker**: Implement comprehensive `pytest` suite (with mocked pipelines/GPU), GitHub Actions workflow (`ruff` + `pytest` + startup check), `Dockerfile`, and `docker-compose.yml`.
7. **Phase 7 — Gradio Refactor & Documentation**: Refactor Gradio UI to consume job-based FastAPI endpoints, preserve existing notebooks under `notebooks/` (or keep existing references intact while documenting migration), and overhaul `README.md`.
