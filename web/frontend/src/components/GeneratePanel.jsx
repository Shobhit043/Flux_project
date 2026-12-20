import React, { useId, useState } from "react";
import { pollJobUntilComplete, submitGenerate } from "../api/client.js";

const PROMPT_IDEAS = [
  {
    label: "Crystal Forest",
    text: "A glowing crystal forest under a violet sky, bioluminescent trees with mist swirling around roots",
  },
  {
    label: "Neon Cyberpunk",
    text: "A futuristic cyberpunk street at night, neon reflections on wet asphalt, cinematic lighting",
  },
  {
    label: "Typography Sign",
    text: "A green tree frog holding a neat wooden signboard with 'HELLO' written in bold white letters",
  },
  {
    label: "Studio Product",
    text: "A matte ceramic espresso cup on a dark walnut desk beside a leather notebook, soft morning light",
  },
];

const ASPECT_PRESETS = [
  { label: "1:1", sub: "512×512", width: 512, height: 512 },
  { label: "1:1 HD", sub: "1024×1024", width: 1024, height: 1024 },
  { label: "16:9", sub: "896×512", width: 896, height: 512 },
  { label: "9:16", sub: "512×896", width: 512, height: 896 },
  { label: "4:3", sub: "640×480", width: 640, height: 480 },
  { label: "3:4", sub: "480×640", width: 480, height: 640 },
];

const STYLE_PRESETS = [
  { id: "none", label: "Natural", icon: "✦", suffix: "" },
  {
    id: "photo",
    label: "Photo",
    icon: "📷",
    suffix: ", photorealistic 85mm lens photography, natural lighting, sharp focus",
  },
  {
    id: "cyberpunk",
    label: "Neon",
    icon: "⚡",
    suffix: ", futuristic cyberpunk neon lighting, rain reflections, cinematic atmosphere",
  },
  {
    id: "watercolor",
    label: "Watercolor",
    icon: "🎨",
    suffix: ", soft pastel watercolor illustration on textured cotton paper",
  },
  {
    id: "isometric",
    label: "3D Diorama",
    icon: "🧊",
    suffix: ", isometric 3D diorama render, soft global illumination, clean details",
  },
  {
    id: "product",
    label: "Product",
    icon: "✨",
    suffix: ", commercial studio product photography, softbox lighting, clean backdrop",
  },
];

export function GeneratePanel({ onJobComplete, onSendToTab, onInspect }) {
  const formId = useId();
  const [prompt, setPrompt] = useState("");
  const [styleId, setStyleId] = useState("none");
  const [negativePrompt, setNegativePrompt] = useState("");
  const [steps, setSteps] = useState(4);
  const [width, setWidth] = useState(512);
  const [height, setHeight] = useState(512);
  const [guidanceScale, setGuidanceScale] = useState(0);
  const [seed, setSeed] = useState("");
  const [batchCount, setBatchCount] = useState(1);
  const [submitting, setSubmitting] = useState(false);
  const [statusText, setStatusText] = useState("");
  const [error, setError] = useState("");
  const [results, setResults] = useState([]);

  async function handleSubmit(event) {
    event.preventDefault();
    if (!prompt.trim()) {
      setError("Enter a prompt or pick an inspiration chip to start generating.");
      return;
    }

    setSubmitting(true);
    setError("");
    setResults([]);
    const styleObj = STYLE_PRESETS.find((s) => s.id === styleId);
    const fullPrompt = `${prompt.trim()}${styleObj?.suffix || ""}`;
    const baseSeed = seed.trim() !== "" ? Number.parseInt(seed, 10) : Math.floor(Math.random() * 100000);
    const total = Number(batchCount);

    try {
      const generatedBatch = [];
      for (let idx = 0; idx < total; idx += 1) {
        const currentSeed = baseSeed + idx;
        setStatusText(`Submitting image ${idx + 1}/${total} (seed ${currentSeed})...`);

        const payload = {
          prompt: fullPrompt,
          negative_prompt: negativePrompt.trim() || null,
          steps: Number(steps),
          width: Number(width),
          height: Number(height),
          guidance_scale: Number(guidanceScale),
          seed: currentSeed,
        };

        const submitted = await submitGenerate(payload);
        const completed = await pollJobUntilComplete(submitted.job_id, {
          onStatus: (s) =>
            setStatusText(`Image ${idx + 1}/${total} · ${s.status}`),
        });

        const record = {
          jobId: completed.job_id,
          prompt: submitted.translated_prompt || fullPrompt,
          dataUrl: `data:image/png;base64,${completed.image}`,
          metadata: { ...(completed.metadata || {}), seed: currentSeed },
        };
        generatedBatch.push(record);
        setResults([...generatedBatch]);
        onJobComplete?.(record);
      }

      const last = generatedBatch[generatedBatch.length - 1];
      setStatusText(
        `Ready · ${generatedBatch.length} image(s) · ${last?.metadata?.inference_seconds ?? "?"}s`
      );
    } catch (err) {
      setError(err.message || "Generation failed.");
      setStatusText("");
    } finally {
      setSubmitting(false);
    }
  }

  const primaryResult = results[0] || null;

  return (
    <div className="studio-workspace">
      <form className="studio-rail" onSubmit={handleSubmit} aria-labelledby={`${formId}-heading`}>
        <div className="rail-header">
          <h2 id={`${formId}-heading`}>Create Image</h2>
          {prompt && (
            <button type="button" className="btn btn-compact" onClick={() => setPrompt("")}>
              Clear
            </button>
          )}
        </div>

        <div className="field">
          <label htmlFor={`${formId}-prompt`}>
            Prompt <span aria-hidden="true">*</span>
          </label>
          <textarea
            id={`${formId}-prompt`}
            name="prompt"
            required
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            placeholder="Describe what you want to create (any language)..."
            aria-describedby={`${formId}-prompt-hint`}
          />
          <span id={`${formId}-prompt-hint`} className="field-hint">
            Use quotes for exact text on signs; non-English prompts auto-translate.
          </span>
          <div className="chip-row" aria-label="Prompt inspiration presets">
            {PROMPT_IDEAS.map((idea) => (
              <button
                key={idea.label}
                type="button"
                className="btn btn-chip"
                onClick={() => setPrompt(idea.text)}
              >
                + {idea.label}
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <span className="field-label-text">Visual Style</span>
          <div className="style-grid">
            {STYLE_PRESETS.map((s) => (
              <button
                key={s.id}
                type="button"
                aria-pressed={styleId === s.id}
                className={`style-card ${styleId === s.id ? "style-card--active" : ""}`}
                onClick={() => setStyleId(s.id)}
              >
                <span aria-hidden="true">{s.icon}</span>
                <span>{s.label}</span>
              </button>
            ))}
          </div>
        </div>

        <div className="field">
          <span className="field-label-text">Aspect Ratio</span>
          <div className="chip-row">
            {ASPECT_PRESETS.map((preset) => {
              const active = width === preset.width && height === preset.height;
              return (
                <button
                  key={preset.label}
                  type="button"
                  aria-pressed={active}
                  className={`btn btn-chip ${active ? "btn-chip--active" : ""}`}
                  onClick={() => {
                    setWidth(preset.width);
                    setHeight(preset.height);
                  }}
                >
                  <strong>{preset.label}</strong>
                  <span className="chip-sub">{preset.sub}</span>
                </button>
              );
            })}
          </div>
        </div>

        <fieldset>
          <legend>Variations</legend>
          <div className="radio-group">
            {[1, 2, 3, 4].map((n) => (
              <label key={n} className="radio-option">
                <input
                  type="radio"
                  name="batchCount"
                  value={n}
                  checked={batchCount === n}
                  onChange={() => setBatchCount(n)}
                />
                <span>{n}×</span>
              </label>
            ))}
          </div>
        </fieldset>

        <details className="advanced-drawer">
          <summary>Advanced Parameters ({steps} steps · {width}×{height})</summary>
          <div className="advanced-body">
            <div className="field">
              <label htmlFor={`${formId}-steps`}>Inference Steps: {steps}</label>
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
                <label htmlFor={`${formId}-width`}>Width: {width}px</label>
                <input
                  id={`${formId}-width`}
                  type="range"
                  min="256"
                  max="1024"
                  step="16"
                  value={width}
                  onChange={(e) => setWidth(Number(e.target.value))}
                />
              </div>
              <div className="field">
                <label htmlFor={`${formId}-height`}>Height: {height}px</label>
                <input
                  id={`${formId}-height`}
                  type="range"
                  min="256"
                  max="1024"
                  step="16"
                  value={height}
                  onChange={(e) => setHeight(Number(e.target.value))}
                />
              </div>
            </div>

            <div className="field-row">
              <div className="field">
                <label htmlFor={`${formId}-guidance`}>Guidance Scale</label>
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

            <div className="field" style={{ marginBottom: 0 }}>
              <label htmlFor={`${formId}-neg`}>Negative Prompt (Guidance &gt; 1.0)</label>
              <input
                id={`${formId}-neg`}
                type="text"
                value={negativePrompt}
                onChange={(e) => setNegativePrompt(e.target.value)}
                placeholder="blurry, low resolution, artifacts..."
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
          {submitting ? "Generating..." : `Generate ${batchCount > 1 ? `(${batchCount} Images)` : ""}`}
        </button>

        {statusText && (
          <div className="job-status-box" role="status" aria-live="polite">
            {statusText}
          </div>
        )}
      </form>

      <div className="studio-stage" aria-live="polite">
        {submitting && results.length === 0 ? (
          <div className="stage-placeholder">
            <div className="pulse-orb" aria-hidden="true" />
            <p className="stage-title">Rendering on GPU...</p>
            <p className="field-hint">{statusText}</p>
          </div>
        ) : results.length > 1 ? (
          <div className="batch-grid">
            {results.map((item) => (
              <div key={item.jobId} className="batch-card">
                <button
                  type="button"
                  className="image-thumb-btn"
                  onClick={() => onInspect?.(item)}
                  aria-label="Inspect generated image fullscreen"
                >
                  <img src={item.dataUrl} alt={item.prompt} />
                </button>
                <div className="btn-row">
                  <a className="btn btn-compact" href={item.dataUrl} download={`genfillx-${item.jobId}.png`}>
                    Save
                  </a>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => onSendToTab?.("inpaint", item)}
                  >
                    Inpaint
                  </button>
                  <button
                    type="button"
                    className="btn btn-compact"
                    onClick={() => onSendToTab?.("enhance", item)}
                  >
                    Enhance
                  </button>
                </div>
              </div>
            ))}
          </div>
        ) : primaryResult ? (
          <div className="stage-result">
            <div className="floating-toolbar" role="toolbar" aria-label="Image actions">
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onInspect?.(primaryResult)}
              >
                Fullscreen
              </button>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onSendToTab?.("inpaint", primaryResult)}
              >
                Inpaint
              </button>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onSendToTab?.("outpaint", primaryResult)}
              >
                Outpaint
              </button>
              <button
                type="button"
                className="btn btn-compact"
                onClick={() => onSendToTab?.("enhance", primaryResult)}
              >
                Enhance
              </button>
              <a
                className="btn btn-primary btn-compact"
                href={primaryResult.dataUrl}
                download={`genfillx-${primaryResult.jobId}.png`}
              >
                Download
              </a>
            </div>
            <button
              type="button"
              className="image-thumb-btn image-thumb-btn--stage"
              onClick={() => onInspect?.(primaryResult)}
              aria-label="Inspect generated image fullscreen"
            >
              <img
                src={primaryResult.dataUrl}
                alt={primaryResult.prompt}
                className="stage-image"
              />
            </button>
            <div className="chip-row" style={{ justifyContent: "center" }}>
              <span className="meta-chip">
                {primaryResult.metadata?.width}×{primaryResult.metadata?.height}px
              </span>
              <span className="meta-chip">
                {primaryResult.metadata?.inference_seconds ?? "?"}s
              </span>
              <span className="meta-chip">Seed {primaryResult.metadata?.seed}</span>
            </div>
          </div>
        ) : (
          <div className="stage-placeholder">
            <p className="stage-title">Your canvas is ready</p>
            <p className="field-hint">
              Write a prompt or pick an inspiration chip on the left, then hit Generate.
            </p>
          </div>
        )}
      </div>
    </div>
  );
}
