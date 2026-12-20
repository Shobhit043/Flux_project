import React, { useEffect, useId, useRef } from "react";

export function ImageLightbox({ item, onClose, onSendToTab }) {
  const dialogRef = useRef(null);
  const titleId = useId();

  useEffect(() => {
    const dialog = dialogRef.current;
    if (!dialog) return;
    if (item && !dialog.open) {
      dialog.showModal();
    } else if (!item && dialog.open) {
      dialog.close();
    }
  }, [item]);

  function handleDialogClose() {
    onClose?.();
  }

  return (
    <dialog
      ref={dialogRef}
      className="lightbox-dialog"
      aria-labelledby={titleId}
      closedby="any"
      onClose={handleDialogClose}
    >
      {item && (
        <div className="lightbox-inner">
          <header className="lightbox-header">
            <h1 id={titleId} className="lightbox-title">
              Generated Image Preview
            </h1>
            <button
              type="button"
              className="btn"
              onClick={() => dialogRef.current?.close()}
              aria-label="Close preview"
            >
              Close
            </button>
          </header>

          <div className="lightbox-media">
            <img src={item.dataUrl} alt={item.prompt || "Generated output"} />
          </div>

          <div className="lightbox-meta">
            <p className="lightbox-prompt">{item.prompt}</p>
            <div className="chip-row">
              {item.metadata?.width && (
                <span className="meta-chip">
                  {item.metadata.width}×{item.metadata.height}px
                </span>
              )}
              {item.metadata?.inference_seconds !== undefined && (
                <span className="meta-chip">{item.metadata.inference_seconds}s inference</span>
              )}
              {item.metadata?.seed !== undefined && (
                <span className="meta-chip">Seed: {item.metadata.seed}</span>
              )}
              {item.metadata?.model_key && (
                <span className="meta-chip">Pipeline: {item.metadata.model_key}</span>
              )}
            </div>
          </div>

          <footer className="btn-row">
            <a className="btn btn-primary" href={item.dataUrl} download={`genfillx-${item.jobId}.png`}>
              Download PNG
            </a>
            <button
              type="button"
              className="btn"
              onClick={() => {
                dialogRef.current?.close();
                onSendToTab?.("inpaint", item);
              }}
            >
              Inpaint
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                dialogRef.current?.close();
                onSendToTab?.("outpaint", item);
              }}
            >
              Outpaint
            </button>
            <button
              type="button"
              className="btn"
              onClick={() => {
                dialogRef.current?.close();
                onSendToTab?.("enhance", item);
              }}
            >
              Enhance &amp; Upscale
            </button>
          </footer>
        </div>
      )}
    </dialog>
  );
}
