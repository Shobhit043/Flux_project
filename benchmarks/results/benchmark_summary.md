# Quantization Benchmark Results

- Generated (UTC): `2026-12-20T17:48:25.536321+00:00`
- Device: `NVIDIA GeForce RTX 3050 Laptop GPU`
- Compute Capability: `8.6`
- Total VRAM (GB): `3.7`

| Tier | Status | Load (s) | Footprint (GB) | Peak Alloc (GB) | Peak Reserved (GB) | Avg (s) | p50 (s) | p95 (s) | Img/min | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `bf16` | completed | 11.92 | 6.56 | 1.10 | 1.25 | 2.61 | 2.18 | 4.08 | 23.01 | ok |
| `bnb_int8` | failed | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | cannot access local variable 'image' where it is not associated with a value |
| `bnb_nf4` | completed | 13.86 | 3.73 | 2.48 | 2.56 | 1.34 | 1.34 | 1.40 | 44.63 | ok |
| `torchao_fp8` | unsupported | N/A | N/A | N/A | N/A | N/A | N/A | N/A | N/A | torchao FP8 inference requires Ada Lovelace or Hopper (sm_89+); detected sm_86 (NVIDIA GeForce RTX 3050 Laptop GPU). |
