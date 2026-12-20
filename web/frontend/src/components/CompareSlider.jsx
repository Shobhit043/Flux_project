import React, { useId, useState } from "react";

export function CompareSlider({ beforeUrl, afterUrl, beforeLabel = "Before", afterLabel = "After" }) {
  const sliderId = useId();
  const [splitPct, setSplitPct] = useState(50);

  return (
    <div className="compare-container">
      <div className="compare-frame">
        <img src={beforeUrl} alt={beforeLabel} className="compare-img" />
        <img
          src={afterUrl}
          alt={afterLabel}
          className="compare-img compare-img--after"
          style={{ clipPath: `inset(0 0 0 ${splitPct}%)` }}
        />
        <div className="compare-divider" style={{ left: `${splitPct}%` }} aria-hidden="true" />
        <span className="compare-badge compare-badge--left">{beforeLabel}</span>
        <span className="compare-badge compare-badge--right">{afterLabel}</span>
      </div>

      <div className="field" style={{ width: "100%", marginTop: "0.5rem", marginBottom: 0 }}>
        <label htmlFor={sliderId}>
          Split Comparison: {splitPct}% ({beforeLabel} / {afterLabel})
        </label>
        <input
          id={sliderId}
          type="range"
          min="0"
          max="100"
          value={splitPct}
          onChange={(e) => setSplitPct(Number(e.target.value))}
        />
      </div>
    </div>
  );
}
