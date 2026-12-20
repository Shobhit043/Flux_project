import React, { useEffect, useId, useState } from "react";
import { enhanceImage } from "../api/client.js";
import { loadImageFromDataUrl, loadImageFromFile, stripDataUrlPrefix } from "../utils/canvas.js";
import { CompareSlider } from "./CompareSlider.jsx";

const FILTER_PRESETS = [
  { id: "none", label: "Original" },
  { id: "cinematic", label: "Cinematic" },
  { id: "warm_vintage", label: "Warm Vintage" },
  { id: "cool_noir", label: "Cool Noir" },
  { id: "bw_high_contrast", label: "B&W Contrast" },
  { id: "soft_pastel", label: "Soft Pastel" },
  { id: "vivid_pop", label: "Vivid Pop" },
];

export function EnhancePanel({ handoffImage }) {
  const formId = useId();
  const [sourceUrl, setSourceUrl] = useState("");
  const [sourceDims, setSourceDims] = useState(null);
  const [upscaleFactor, setUpscaleFactor] = useState(2);
  const [filterPreset, setFilterPreset] = useState("none");
  const [brightness, setBrightness] = useState(1.0);
  const [contrast, setContrast] = useState(1.0);
  const [saturation, setSaturation] = useState(1.0);
  const [sharpness, setSharpness] = useState(1.0);
  const [autoContrast, setAutoContrast] = useState(false);
  const [outputFormat, setOutputFormat] = useState("PNG");
  const [quality, setQuality] = useState(92);
  const [submitting, setSubmitting] = useState(false);
  const [error, setError] = useState("");
  const [result, setResult] = useState(null);

  useEffect(() => {
    if (!handoffImage?.dataUrl) return;
    loadImageFromDataUrl(handoffImage.dataUrl)
      .then((img) => {
        setSourceUrl(handoffImage.dataUrl);
        setSourceDims({ width: img.naturalWidth, height: img.naturalHeight });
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
      setSourceUrl(img.src);
      setSourceDims({ width: img.naturalWidth, height: img.naturalHeight });
      setResult(null);
    } catch (err) {
      setError(err.message);
    }
  }

  function handleResetControls() {
    setUpscaleFactor(1);
    setFilterPreset("none");
    setBrightness(1.0);
    setContrast(1.0);
    setSaturation(1.0);
    setSharpness(1.0);
    setAutoContrast(false);
  }

  async function handleSubmit(event) {
    event.preventDefault();
    if (!sourceUrl) {
      setError("Upload an image or send one from Generate/Inpaint.");
      return;
    }

    setSubmitting(true);
    setError("");

    try {
      const res = await enhanceImage({
        image: stripDataUrlPrefix(sourceUrl),
        upscale_factor: Number(upscaleFactor),
        brightness: Number(brightness),
        contrast: Number(contrast),
        saturation: Number(saturation),
        sharpness: Number(sharpness),
        auto_contrast: Boolean(autoContrast),
        filter_preset: filterPreset,
        output_format: outputFormat,
        quality: Number(quality),
      });
      const mime = `image/${res.format.toLowerCase()}`;
      setResult({
        dataUrl: `data:${mime};base64,${res.image}`,
        width: res.width,
        height: res.height,
        format: res.format,
        sizeBytes: res.size_bytes,
      });
    } catch (err) {
      setError(err.message || "Enhancement failed.");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <div className="studio-workspace">
      <form className="studio-rail" onSubmit={handleSubmit} aria-labelledby={`${formId}-heading`}>
        <div className="rail-header">
          <h2 id={`${formId}-heading`}>Upscale &amp; Enhance</h2>
          <button type="button" className="btn btn-compact" onClick={handleResetControls}>
            Reset
          </button>
        </div>

        <div className="field">
          <label htmlFor={`${formId}-file`}>Source Image</label>
          <input id={`${formId}-file`} type="file" accept="image/*" onChange={handleFileChange} />
          {sourceDims && (
            <span className="field-hint">
              Source: {sourceDims.width}×{sourceDims.height}px
            </span>
          )}
        </div>

        <fieldset>
          <legend>Resolution Upscale</legend>
          <div className="radio-group">
            {[1, 2, 4].map((factor) => (
              <label key={factor} className="radio-option">
                <input
                  type="radio"
                  name="upscaleFactor"
                  value={factor}
                  checked={upscaleFactor === factor}
                  onChange={() => setUpscaleFactor(factor)}
                />
                <span>{factor}×</span>
              </label>
            ))}
          </div>
        </fieldset>

        <div className="field">
          <span className="field-label-text">Color Look</span>
          <div className="chip-row">
            {FILTER_PRESETS.map((p) => (
              <button
                key={p.id}
                type="button"
                aria-pressed={filterPreset === p.id}
                className={`btn btn-chip ${filterPreset === p.id ? "btn-chip--active" : ""}`}
                onClick={() => setFilterPreset(p.id)}
              >
                {p.label}
              </button>
            ))}
          </div>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor={`${formId}-bright`}>Brightness: {brightness.toFixed(2)}</label>
            <input
              id={`${formId}-bright`}
              type="range"
              min="0.5"
              max="1.5"
              step="0.05"
              value={brightness}
              onChange={(e) => setBrightness(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label htmlFor={`${formId}-contrast`}>Contrast: {contrast.toFixed(2)}</label>
            <input
              id={`${formId}-contrast`}
              type="range"
              min="0.5"
              max="1.5"
              step="0.05"
              value={contrast}
              onChange={(e) => setContrast(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor={`${formId}-sat`}>Saturation: {saturation.toFixed(2)}</label>
            <input
              id={`${formId}-sat`}
              type="range"
              min="0.0"
              max="2.0"
              step="0.05"
              value={saturation}
              onChange={(e) => setSaturation(Number(e.target.value))}
            />
          </div>
          <div className="field">
            <label htmlFor={`${formId}-sharp`}>Sharpness: {sharpness.toFixed(2)}</label>
            <input
              id={`${formId}-sharp`}
              type="range"
              min="0.0"
              max="2.0"
              step="0.05"
              value={sharpness}
              onChange={(e) => setSharpness(Number(e.target.value))}
            />
          </div>
        </div>

        <div className="field-row">
          <div className="field">
            <label htmlFor={`${formId}-fmt`}>Export Format</label>
            <select
              id={`${formId}-fmt`}
              value={outputFormat}
              onChange={(e) => setOutputFormat(e.target.value)}
            >
              <option value="PNG">PNG (Lossless)</option>
              <option value="WEBP">WEBP (Compact)</option>
              <option value="JPEG">JPEG</option>
            </select>
          </div>
          {outputFormat !== "PNG" && (
            <div className="field">
              <label htmlFor={`${formId}-qual`}>Quality: {quality}%</label>
              <input
                id={`${formId}-qual`}
                type="range"
                min="40"
                max="100"
                value={quality}
                onChange={(e) => setQuality(Number(e.target.value))}
              />
            </div>
          )}
        </div>

        <label className="radio-option" style={{ marginBottom: "1rem" }}>
          <input
            type="checkbox"
            checked={autoContrast}
            onChange={(e) => setAutoContrast(e.target.checked)}
          />
          <span>Auto-Contrast Tone Balance</span>
        </label>

        {error && (
          <div className="alert" role="alert">
            <span aria-hidden="true">⚠</span>
            <span>{error}</span>
          </div>
        )}

        <button type="submit" className="btn btn-primary btn-generate" disabled={submitting}>
          {submitting ? "Processing..." : "Apply & Render"}
        </button>
      </form>

      <div className="studio-stage" aria-live="polite">
        {result && sourceUrl ? (
          <div className="stage-result">
            <div className="floating-toolbar" role="toolbar" aria-label="Enhanced image actions">
              <span className="meta-chip">
                {result.width}×{result.height}px · {result.format} ·{" "}
                {(result.sizeBytes / 1024).toFixed(1)} KB
              </span>
              <a
                className="btn btn-primary btn-compact"
                href={result.dataUrl}
                download={`genfillx-enhanced.${result.format.toLowerCase()}`}
              >
                Download {result.format}
              </a>
            </div>
            <CompareSlider
              beforeUrl={sourceUrl}
              afterUrl={result.dataUrl}
              beforeLabel="Original"
              afterLabel="Enhanced"
            />
          </div>
        ) : sourceUrl ? (
          <div className="stage-result">
            <img src={sourceUrl} alt="Source image ready for enhancement" className="stage-image" />
          </div>
        ) : (
          <div className="stage-placeholder">
            <p className="stage-title">Upscale &amp; Color Grade</p>
            <p className="field-hint">
              Upload any image or click Enhance on a generated image to upscale up to 4× and export
              as PNG, WEBP, or JPEG.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
