"""Evaluation metrics for text-to-image alignment, human preference, and inpainting quality."""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
from PIL import Image


class CLIPScoreEvaluator:
    """Computes cosine-similarity CLIPScore (0-100 scale) for prompt-image pairs."""

    def __init__(
        self,
        model_id: str = "openai/clip-vit-base-patch32",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self._device = device
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = CLIPProcessor.from_pretrained(self.model_id)
        self._model = CLIPModel.from_pretrained(self.model_id).to(self._device).eval()

    def score_pair(self, image: Image.Image, prompt: str) -> float:
        """Return scaled cosine similarity CLIPScore (max(100 * cos(img, txt), 0))."""
        import torch

        self._ensure_loaded()
        rgb = image.convert("RGB")
        inputs = self._processor(
            text=[prompt],
            images=rgb,
            return_tensors="pt",
            padding=True,
            truncation=True,
        ).to(self._device)

        with torch.no_grad():
            outputs = self._model(**inputs)
            img_emb = outputs.image_embeds / outputs.image_embeds.norm(dim=-1, keepdim=True)
            txt_emb = outputs.text_embeds / outputs.text_embeds.norm(dim=-1, keepdim=True)
            cosine = float((img_emb * txt_emb).sum(dim=-1).item())
        return round(max(0.0, 100.0 * cosine), 4)

    def score_batch(self, images: list[Image.Image], prompts: list[str]) -> list[float]:
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have equal length.")
        return [self.score_pair(img, prompt) for img, prompt in zip(images, prompts, strict=True)]


class PickScoreEvaluator:
    """Computes human-preference PickScore using PickScore_v1."""

    def __init__(
        self,
        model_id: str = "yuvalkirstain/PickScore_v1",
        processor_id: str = "laion/CLIP-ViT-H-14-laion2B-s32B-b79K",
        device: str | None = None,
    ) -> None:
        self.model_id = model_id
        self.processor_id = processor_id
        self._device = device
        self._model: Any = None
        self._processor: Any = None

    def _ensure_loaded(self) -> None:
        if self._model is not None:
            return
        import torch
        from transformers import AutoModel, AutoProcessor

        self._device = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
        self._processor = AutoProcessor.from_pretrained(self.processor_id)
        self._model = AutoModel.from_pretrained(self.model_id).to(self._device).eval()

    def score_pair(self, image: Image.Image, prompt: str) -> float:
        """Compute PickScore scalar logit alignment score for an image-prompt pair."""
        import torch

        self._ensure_loaded()
        rgb = image.convert("RGB")
        img_inputs = self._processor(
            images=rgb,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self._device)
        txt_inputs = self._processor(
            text=prompt,
            padding=True,
            truncation=True,
            max_length=77,
            return_tensors="pt",
        ).to(self._device)

        with torch.no_grad():
            img_embs = self._model.get_image_features(**img_inputs)
            img_embs = img_embs / img_embs.norm(dim=-1, keepdim=True)
            txt_embs = self._model.get_text_features(**txt_inputs)
            txt_embs = txt_embs / txt_embs.norm(dim=-1, keepdim=True)
            score = self._model.logit_scale.exp() * (txt_embs @ img_embs.T)
        return round(float(score.squeeze().item()), 4)

    def score_batch(self, images: list[Image.Image], prompts: list[str]) -> list[float]:
        if len(images) != len(prompts):
            raise ValueError("images and prompts must have equal length.")
        return [self.score_pair(img, prompt) for img, prompt in zip(images, prompts, strict=True)]


class GenEvalEvaluator:
    """Optional compositional correctness evaluator (GenEval-style object/count verification).

    Uses a lightweight zero-shot object detector (e.g. OWL-ViT) when installed; degrades
    gracefully by reporting availability=False when detector weights are disabled or missing.
    """

    def __init__(
        self,
        detector_id: str = "google/owlvit-base-patch32",
        score_threshold: float = 0.15,
        device: str | None = None,
    ) -> None:
        self.detector_id = detector_id
        self.score_threshold = score_threshold
        self._device = device
        self._pipeline: Any = None

    def _ensure_loaded(self) -> bool:
        if self._pipeline is not None:
            return True
        try:
            import torch
            from transformers import pipeline

            dev = self._device or ("cuda" if torch.cuda.is_available() else "cpu")
            self._pipeline = pipeline(
                "zero-shot-object-detection",
                model=self.detector_id,
                device=0 if dev == "cuda" else -1,
            )
            return True
        except Exception:
            return False

    def evaluate_item(
        self,
        image: Image.Image,
        expected_objects: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Verify expected object presence and counts for one image."""
        if not expected_objects:
            return {"evaluated": False, "passed": None, "reason": "No expected_objects spec."}
        if not self._ensure_loaded():
            return {"evaluated": False, "passed": None, "reason": "Detector backend unavailable."}

        labels = [obj["label"] for obj in expected_objects]
        detections = self._pipeline(image.convert("RGB"), candidate_labels=labels)
        counts: dict[str, int] = {lbl: 0 for lbl in labels}
        for det in detections:
            if float(det.get("score", 0.0)) >= self.score_threshold:
                lbl = det["label"]
                counts[lbl] = counts.get(lbl, 0) + 1

        passed = all(
            counts.get(obj["label"], 0) >= int(obj.get("count", 1)) for obj in expected_objects
        )
        return {"evaluated": True, "passed": passed, "detected_counts": counts}


@dataclass(frozen=True)
class InpaintingMetrics:
    """Quantitative metrics for inpainting preservation, reconstruction, and boundary blending."""

    unmasked_mae: float
    unmasked_psnr: float
    unmasked_exact_ratio: float
    boundary_gradient_diff: float
    masked_mae: float | None = None
    masked_psnr: float | None = None
    masked_ssim: float | None = None
    clip_score: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InpaintingEvaluator:
    """Evaluates inpainting unmasked preservation, boundary blending, and reconstruction."""

    @staticmethod
    def _psnr(arr_a: np.ndarray, arr_b: np.ndarray) -> float:
        mse = float(np.mean((arr_a.astype(np.float64) - arr_b.astype(np.float64)) ** 2))
        if mse <= 1e-12:
            return 100.0
        return round(20.0 * math.log10(255.0 / math.sqrt(mse)), 4)

    @staticmethod
    def _boundary_gradient_diff(
        generated: np.ndarray,
        source: np.ndarray,
        mask_bool: np.ndarray,
    ) -> float:
        """Compare pixel intensity discontinuities across the mask border."""
        h, w = mask_bool.shape
        if h < 3 or w < 3:
            return 0.0
        # 1-pixel border around masked region
        dilated = mask_bool.copy()
        dilated[1:, :] |= mask_bool[:-1, :]
        dilated[:-1, :] |= mask_bool[1:, :]
        dilated[:, 1:] |= mask_bool[:, :-1]
        dilated[:, :-1] |= mask_bool[:, 1:]
        border = dilated & (~mask_bool)
        if not np.any(border):
            return 0.0

        gen_f = generated.astype(np.float64)
        src_f = source.astype(np.float64)
        diff = np.abs(gen_f[border] - src_f[border])
        return round(float(np.mean(diff)), 4)

    def evaluate(
        self,
        *,
        source_image: Image.Image,
        mask_image: Image.Image,
        generated_image: Image.Image,
        reference_image: Image.Image | None = None,
        prompt: str | None = None,
        clip_evaluator: CLIPScoreEvaluator | None = None,
    ) -> InpaintingMetrics:
        """Compute preservation, boundary consistency, and optional reference metrics."""
        src = np.asarray(source_image.convert("RGB"))
        gen = np.asarray(generated_image.convert("RGB").resize(source_image.size))
        mask_resized = mask_image.convert("L").resize(source_image.size, Image.Resampling.NEAREST)
        mask_arr = np.asarray(mask_resized)
        mask_bool = mask_arr > 127
        unmasked_bool = ~mask_bool

        if np.any(unmasked_bool):
            src_unmasked = src[unmasked_bool].astype(np.float64)
            gen_unmasked = gen[unmasked_bool].astype(np.float64)
            unmasked_mae = round(float(np.mean(np.abs(src_unmasked - gen_unmasked))), 4)
            unmasked_psnr = self._psnr(src_unmasked, gen_unmasked)
            exact_pixels = np.all(src_unmasked == gen_unmasked, axis=-1)
            unmasked_exact_ratio = round(float(np.mean(exact_pixels)), 4)
        else:
            unmasked_mae = 0.0
            unmasked_psnr = 100.0
            unmasked_exact_ratio = 1.0

        boundary_diff = self._boundary_gradient_diff(gen, src, mask_bool)

        masked_mae: float | None = None
        masked_psnr: float | None = None
        masked_ssim: float | None = None

        if reference_image is not None and np.any(mask_bool):
            ref = np.asarray(reference_image.convert("RGB").resize(source_image.size))
            ref_masked = ref[mask_bool].astype(np.float64)
            gen_masked = gen[mask_bool].astype(np.float64)
            masked_mae = round(float(np.mean(np.abs(ref_masked - gen_masked))), 4)
            masked_psnr = self._psnr(ref_masked, gen_masked)
            try:
                from skimage.metrics import structural_similarity as ssim

                masked_ssim = round(float(ssim(ref, gen, channel_axis=2, data_range=255)), 4)
            except Exception:
                masked_ssim = None

        clip_val = None
        if prompt and clip_evaluator is not None:
            clip_val = clip_evaluator.score_pair(generated_image, prompt)

        return InpaintingMetrics(
            unmasked_mae=unmasked_mae,
            unmasked_psnr=unmasked_psnr,
            unmasked_exact_ratio=unmasked_exact_ratio,
            boundary_gradient_diff=boundary_diff,
            masked_mae=masked_mae,
            masked_psnr=masked_psnr,
            masked_ssim=masked_ssim,
            clip_score=clip_val,
        )
