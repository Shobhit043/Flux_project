import React, { useEffect, useId, useState } from "react";
import { pollJobUntilComplete, submitInpaint } from "../api/client.js";
import {
  buildOutpaintPayloads,
  computeOutpaintDimensions,
  loadImageFromDataUrl,
  loadImageFromFile,
} from "../utils/canvas.js";

const EXPANSION_OPTIONS = [25, 50, 75, 100];

export function OutpaintPanel({ onJobComplete, handoffImage, onSendToTab, onInspect }) {
  const formId = useId();
  const [sourceImg, setSourceImg] = useState(null);
  const [sourcePreviewUrl, setSourcePreviewUrl] = useState("");
  const [expansionPct, setExpansionPct] = useState(25);
  const [prompt, setPrompt] = useState("");
  const [steps, setSteps] = useState(20);
  const [seed, setSeed] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!handoffImage?.dataUrl) return;
    loadImageFromDataUrl(handoffImage.dataUrl)
      .then((img) => {
        setSourceImg(img);
        setSourcePreviewUrl(handoffImage.dataUrl);
        setResult(null);
        setError("");
      })
      .catch((err) => setError(err.message));
  }, [handoffImage]);

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    try {
      const img = await loadImageFromFile(file);
      setSourceImg(img);
      setSourcePreviewUrl(img.src);
      setResult(null);
    } catch (err) {
      setError(err.message);
    }
  }

  const targetDims = sourceImg
    ? computeOutpaintDimensions(
        sourceImg.naturalWidth || sourceImg.width,
        sourceImg.naturalHeight || sourceImg.height,
        expansionPct
      )
    : null;

  async function handleSubmit(event) {
    event.preventDefault();
    if (!sourceImg) {
      setError("Upload an image before outpainting.");
      return;
    }
    if (!prompt.trim()) {
      setError("Describe the expanded surroundings.");
      return;
    }

    setSubmitting(true);
    setError("");
    setStatusText("Preparing expanded canvas & mask...");

    try {
      const outpaintPayload = buildOutpaintPayloads(sourceImg, expansionPct);
      const payload = {
        ...outpaintPayload,
        prompt: prompt.trim(),
        steps: Number(steps),
      };
      if (seed.trim() !== "") {
        payload.seed = Number.parseInt(seed, 10);
      }

      const submitted = await submitInpaint(payload);
      setStatusText(`Job ${submitted.job_id}: ${submitted.status}`);

      const completed = await pollJobUntilComplete(submitted.job_id, {
        onStatus: (s) => setStatusText(`Outpaint · ${s.status}`),
      });

      const dataUrl = `data:image/png;base64,${completed.image}`;
      const record = {
        jobId: completed.job_id,
        prompt: submitted.translated_prompt || prompt.trim(),
        dataUrl,
        metadata: completed.metadata || {},
      };
      setResult(record);
      setStatusText(`Completed in ${record.metadata.inference_seconds ?? "?"}s`);
      onJobComplete?.(record);
    } catch (err) {
      setError(err.message || "Outpainting failed.");
      setStatusText("");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="studio-workspace">
      <form className="studio-rail" onSubmit={handleSubmit} aria-labelledby={`${formId}-heading`}>
        <div className="rail-header">
          <h2 id={`${formId}-heading`}>Generative Expand</h2>
        </div>

        <div className="field">
          <label htmlFor={`${formId}-file`}>Input Image</label>
          <input id={`${formId}-file`} type="file" accept="image/*" onChange={handleFileChange} />
          {targetDims && (
            <span className="field-hint">
              Expanded target: {targetDims.targetW}×{targetDims.targetH}px (FLUX multiple of 16)
            </span>
          )}
        </div>

        <fieldset>
          <legend>Expansion Percentage</legend>
          <div className="radio-group">
            {EXPANSION_OPTIONS.map((pct) => (
              <label key={pct} className="radio-option">
                <input
                  type="radio"
                  name="expansionPct"
                  value={pct}
                  checked={expansionPct === pct}
                  onChange={() => setExpansionPct(pct)}
                />
                <span>+{pct}%</span>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="field">
          <label htmlFor={`${formId}-prompt`}>
            Scene Prompt <span aria-hidden="true">*</span>
          </label>
          <textarea
            id={`${formId}-prompt`}
            required
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Describe the extended scene around the edges..."
          />
        </div>

        <details className="advanced-drawer">
          <summary>Advanced Parameters ({steps} steps)</summary>
          <div className="advanced-body">
            <div className="field">
              <label htmlFor={`${formId}-steps`}>Steps: {steps}</label>
              <input
                id={`${formId}-steps`}
                type="range"
                min="1"
                max="50"
                value={steps}
                onChange={(e) => setSteps(Number(e.target.value))}
              />
            </div>
            <div className="field" style={{ marginBottom: 0 }}>
              <label htmlFor={`${formId}-seed`}>Seed</label>
              <input
                id={`${formId}-seed`}
                type="number"
                min="0"
                placeholder="Random"
                value={seed}
                onChange={(e) => setSeed(e.target.value)}
              />
            </div>
          </div>
        </details>

        {error && (
          <div className="alert" role="alert">
            <span aria-hidden="true">⚠</span>
            <span>{error}</span>
          </div>
        )}

        <button type="submit" className="btn btn-primary btn-generate" disabled={submitting}>
          {submitting ? "Expanding..." : "Expand Canvas"}
        </button>

        {statusText && (
          <div className="job-status-box" role="status" aria-live="polite">
            {statusText}
          </div>
        )}
      </form>

      <div className="studio-stage" aria-live="polite">
        {result ? (
          <div className="stage-result">
            <div className="floating-toolbar" role="toolbar" aria-label="Outpainted image actions">
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onInspect?.(result)}
              >
                Fullscreen
              </button>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onSendToTab?.("enhance", result)}
              >
                Enhance
              </button>
              <a
                className="btn btn-primary btn-compact"
                href={result.dataUrl}
                download={`genfillx-outpaint-${result.jobId}.png`}
              >
                Download
              </a>
            </div>
            <button
              type="button"
              className="image-thumb-btn image-thumb-btn--stage"
              onClick={() => onInspect?.(result)}
              aria-label="Inspect outpainted image fullscreen"
            >
              <img
                src={result.dataUrl}
                alt={result.prompt}
                className="stage-image"
              />
            </button>
          </div>
        ) : sourcePreviewUrl ? (
          <div className="stage-result">
            <div className="outpaint-frame" style={{ padding: `${Math.min(48, expansionPct / 2)}px` }}>
              <img src={sourcePreviewUrl} alt="Original image centered in expanded frame" />
            </div>
            <p className="field-hint">
              Dashed frame illustrates +{expansionPct}% expanded area to be filled.
            </p>
          </div>
        ) : (
          <div className="stage-placeholder">
            <p className="stage-title">Extend beyond image borders</p>
            <p className="field-hint">
              Upload an image or send one from Generate, choose an expansion %, and describe the
              surrounding environment.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
