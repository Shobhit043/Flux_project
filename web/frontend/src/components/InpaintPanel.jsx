import React, { useEffect, useId, useRef, useState } from "react";
import { pollJobUntilComplete, submitInpaint } from "../api/client.js";
import {
  alignDimension,
  exportAlignedImageBase64,
  exportBinaryMaskBase64,
  invertMaskCanvas,
  loadImageFromDataUrl,
  loadImageFromFile,
} from "../utils/canvas.js";
import { CompareSlider } from "./CompareSlider.jsx";

const INPAINT_SUGGESTIONS = [
  "Remove the selected object cleanly and match background",
  "Replace with a sleek wooden coffee table",
  "Change sky to a dramatic golden hour sunset",
];

export function InpaintPanel({ onJobComplete, handoffImage, onSendToTab, onInspect }) {
  const formId = useId();
  const baseCanvasRef = useRef(null);
  const maskCanvasRef = useRef(null);
  const drawingRef = useRef(false);
  const undoStackRef = useRef([]);

  const [sourceImg, setSourceImg] = useState(null);
  const [sourceUrl, setSourceUrl] = useState("");
  const [targetSize, setTargetSize] = useState({ width: 512, height: 512 });
  const [brushSize, setBrushSize] = useState(28);
  const [maskBlur, setMaskBlur] = useState(4);
  const [prompt, setPrompt] = useState("");
  const [steps, setSteps] = useState(20);
  const [guidanceScale, setGuidanceScale] = useState(30);
  const [seed, setSeed] = useState("");
  const [submitting, setSubmitting] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!handoffImage?.dataUrl) return;
    loadImageFromDataUrl(handoffImage.dataUrl)
      .then((img) => {
        const alignedW = alignDimension(img.naturalWidth || img.width, 16, 256, 1024);
        const alignedH = alignDimension(img.naturalHeight || img.height, 16, 256, 1024);
        setTargetSize({ width: alignedW, height: alignedH });
        setSourceImg(img);
        setSourceUrl(handoffImage.dataUrl);
        setResult(null);
        setError("");
      })
      .catch((err) => setError(err.message));
  }, [handoffImage]);

  useEffect(() => {
    if (!sourceImg || !baseCanvasRef.current || !maskCanvasRef.current) return;
    const base = baseCanvasRef.current;
    const mask = maskCanvasRef.current;
    base.width = targetSize.width;
    base.height = targetSize.height;
    mask.width = targetSize.width;
    mask.height = targetSize.height;

    const ctx = base.getContext("2d");
    ctx.drawImage(sourceImg, 0, 0, targetSize.width, targetSize.height);
    const maskCtx = mask.getContext("2d");
    maskCtx.clearRect(0, 0, targetSize.width, targetSize.height);
    undoStackRef.current = [];
  }, [sourceImg, targetSize]);

  async function handleFileChange(event) {
    const file = event.target.files?.[0];
    if (!file) return;
    setError("");
    try {
      const img = await loadImageFromFile(file);
      const alignedW = alignDimension(img.naturalWidth || img.width, 16, 256, 1024);
      const alignedH = alignDimension(img.naturalHeight || img.height, 16, 256, 1024);
      setTargetSize({ width: alignedW, height: alignedH });
      setSourceImg(img);
      setSourceUrl(img.src);
      setResult(null);
    } catch (err) {
      setError(err.message);
    }
  }

  function getCanvasCoords(event) {
    const canvas = maskCanvasRef.current;
    const rect = canvas.getBoundingClientRect();
    const scaleX = canvas.width / rect.width;
    const scaleY = canvas.height / rect.height;
    return {
      x: (event.clientX - rect.left) * scaleX,
      y: (event.clientY - rect.top) * scaleY,
    };
  }

  function handlePointerDown(event) {
    if (!maskCanvasRef.current) return;
    const canvas = maskCanvasRef.current;
    const ctx = canvas.getContext("2d");
    undoStackRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    if (undoStackRef.current.length > 20) undoStackRef.current.shift();

    drawingRef.current = true;
    canvas.setPointerCapture(event.pointerId);
    const { x, y } = getCanvasCoords(event);
    ctx.fillStyle = "rgba(255, 59, 92, 0.72)";
    ctx.beginPath();
    ctx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
  }

  function handlePointerMove(event) {
    if (!drawingRef.current || !maskCanvasRef.current) return;
    const ctx = maskCanvasRef.current.getContext("2d");
    const { x, y } = getCanvasCoords(event);
    ctx.fillStyle = "rgba(255, 59, 92, 0.72)";
    ctx.beginPath();
    ctx.arc(x, y, brushSize / 2, 0, Math.PI * 2);
    ctx.fill();
  }

  function handlePointerUp() {
    drawingRef.current = false;
  }

  function handleUndo() {
    const canvas = maskCanvasRef.current;
    if (!canvas || undoStackRef.current.length === 0) return;
    const prev = undoStackRef.current.pop();
    canvas.getContext("2d").putImageData(prev, 0, 0);
  }

  function handleClearMask() {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    undoStackRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  }

  function handleInvertMask() {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    undoStackRef.current.push(ctx.getImageData(0, 0, canvas.width, canvas.height));
    invertMaskCanvas(canvas);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!sourceImg) {
      setError("Upload an image or send one from Generate first.");
      return;
    }
    if (!prompt.trim()) {
      setError("Describe what should fill the masked area.");
      return;
    }

    setSubmitting(true);
    setError("");
    setStatusText("Encoding image & mask...");

    try {
      const inputB64 = exportAlignedImageBase64(sourceImg, targetSize.width, targetSize.height);
      const maskB64 = exportBinaryMaskBase64(maskCanvasRef.current, targetSize.width, targetSize.height);

      const payload = {
        input_image: inputB64,
        mask_image: maskB64,
        prompt: prompt.trim(),
        steps: Number(steps),
        width: targetSize.width,
        height: targetSize.height,
        guidance_scale: Number(guidanceScale),
        mask_blur: Number(maskBlur),
      };
      if (seed.trim() !== "") {
        payload.seed = Number.parseInt(seed, 10);
      }

      const submitted = await submitInpaint(payload);
      setStatusText(`Job ${submitted.job_id}: ${submitted.status}`);

      const completed = await pollJobUntilComplete(submitted.job_id, {
        onStatus: (s) => setStatusText(`Inpaint · ${s.status}`),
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
      setError(err.message || "Inpainting failed.");
      setStatusText("");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="studio-workspace">
      <form className="studio-rail" onSubmit={handleSubmit} aria-labelledby={`${formId}-heading`}>
        <div className="rail-header">
          <h2 id={`${formId}-heading`}>Magic Fill &amp; Inpaint</h2>
        </div>

        <div className="field">
          <label htmlFor={`${formId}-file`}>Source Image</label>
          <input id={`${formId}-file`} type="file" accept="image/*" onChange={handleFileChange} />
          <span className="field-hint">
            Aligned to multiples of 16 ({targetSize.width}×{targetSize.height}px).
          </span>
        </div>

        <div className="field">
          <label htmlFor={`${formId}-prompt`}>
            Edit Prompt <span aria-hidden="true">*</span>
          </label>
          <textarea
            id={`${formId}-prompt`}
            required
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Describe what should appear inside the painted mask..."
          />
          <div className="chip-row">
            {INPAINT_SUGGESTIONS.map((text) => (
              <button
                key={text}
                type="button"
                className="btn btn-chip"
                onClick={() => setPrompt(text)}
              >
                + {text.split(" ").slice(0, 3).join(" ")}...
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <label htmlFor={`${formId}-brush`}>Brush Size: {brushSize}px</label>
          <input
            id={`${formId}-brush`}
            type="range"
            min="6"
            max="80"
            value={brushSize}
            onChange={(e) => setBrushSize(Number(e.target.value))}
          />
        </div>

        <div className="field">
          <label htmlFor={`${formId}-feather`}>Mask Edge Feathering: {maskBlur}px</label>
          <input
            id={`${formId}-feather`}
            type="range"
            min="0"
            max="16"
            value={maskBlur}
            onChange={(e) => setMaskBlur(Number(e.target.value))}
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
            <div className="field-row">
              <div className="field">
                <label htmlFor={`${formId}-guidance`}>Guidance</label>
                <input
                  id={`${formId}-guidance`}
                  type="number"
                  min="0"
                  max="50"
                  step="0.5"
                  value={guidanceScale}
                  onChange={(e) => setGuidanceScale(e.target.value)}
                />
              </div>
              <div className="field">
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
          </div>
        </details>

        {error && (
          <div className="alert" role="alert">
            <span aria-hidden="true">⚠</span>
            <span>{error}</span>
          </div>
        )}

        <button type="submit" className="btn btn-primary btn-generate" disabled={submitting}>
          {submitting ? "Inpainting..." : "Apply Generative Fill"}
        </button>

        {statusText && (
          <div className="job-status-box" role="status" aria-live="polite">
            {statusText}
          </div>
        )}
      </form>

      <div className="studio-stage" aria-live="polite">
        {!sourceImg ? (
          <div className="stage-placeholder">
            <p className="stage-title">Paint to edit any region</p>
            <p className="field-hint">
              Upload an image or send a generated image here, paint over what you want to replace, or
              click Invert Mask to replace the background.
            </p>
          </div>
        ) : (
          <div className="stage-result">
            <div className="floating-toolbar" role="toolbar" aria-label="Mask editor controls">
              <button type="button" className="btn btn-compact" onClick={handleUndo}>
                Undo
              </button>
              <button type="button" className="btn btn-compact" onClick={handleInvertMask}>
                Invert Mask
              </button>
              <button type="button" className="btn btn-compact" onClick={handleClearMask}>
                Clear Mask
              </button>
              {result && (
                <>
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
                    download={`genfillx-inpaint-${result.jobId}.png`}
                  >
                    Download
                  </a>
                </>
              )}
            </div>

            {result && sourceUrl ? (
              <CompareSlider
                beforeUrl={sourceUrl}
                afterUrl={result.dataUrl}
                beforeLabel="Original"
                afterLabel="Inpainted"
              />
            ) : (
              <div className="canvas-stage" aria-label="Inpaint mask drawing canvas">
                <canvas ref={baseCanvasRef} />
                <canvas
                  ref={maskCanvasRef}
                  style={{ position: "absolute", inset: 0 }}
                  onPointerDown={handlePointerDown}
                  onPointerMove={handlePointerMove}
                  onPointerUp={handlePointerUp}
                  onPointerCancel={handlePointerUp}
                />
              </div>
            )}

            {result && (
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => setResult(null)}
              >
                Edit Mask Again
              </button>
            )}
          </div>
        )}
      </div>
    </div>
  );
}
