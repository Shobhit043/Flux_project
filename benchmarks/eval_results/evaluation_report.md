# Quantization Image Quality Evaluation Report

> CLIPScore (semantic alignment) and PickScore (learned human preference) are complementary automated proxies rather than definitive ground-truth measures of visual quality.

| Tier | Evaluated | Avg CLIPScore | Δ CLIP vs Baseline | Avg PickScore | Δ PickScore vs Baseline | GenEval Acc |
|---|---:|---:|---:|---:|---:|---:|
| `bf16` | 10 | 33.9027 | +0.0000 | N/A | N/A | N/A |
| `bnb_nf4` | 10 | 33.7897 | -0.1130 | N/A | N/A | N/A |
