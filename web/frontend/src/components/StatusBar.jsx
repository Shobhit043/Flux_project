import React from "react";

export function StatusBar({ health, loading, onRefresh }) {
  const connected = Boolean(health?.mlApiConnected);
  const ml = health?.mlApi || {};
  const gpu = ml.gpu || {};
  const hasGpu = Boolean(gpu.available && gpu.total_mb > 0);
  const vramPct = hasGpu ? Math.round((gpu.allocated_mb / gpu.total_mb) * 100) : 0;

  return (
    <div className="status-bar" aria-label="Backend status">
      <span className={`status-pill ${connected ? "status-pill--ok" : "status-pill--err"}`}>
        <span aria-hidden="true">{connected ? "●" : "○"}</span>
        <span>{connected ? "GPU Worker Ready" : "ML Backend Offline"}</span>
      </span>

      {connected && (
        <>
          <span className="status-pill" title={gpu.device_name || ml.device}>
            <span>{gpu.device_name ? gpu.device_name.replace("NVIDIA GeForce ", "") : ml.device}</span>
          </span>

          {hasGpu && (
            <span className="status-pill vram-pill" title="Allocated GPU VRAM">
              <span>
                VRAM {Math.round(gpu.allocated_mb)}/{Math.round(gpu.total_mb)} MB
              </span>
              <progress max="100" value={vramPct} aria-label="GPU VRAM usage" />
            </span>
          )}

          <span className="status-pill">
            <span>Model: {ml.active_model || "idle"}</span>
          </span>

          <span className="status-pill">
            <span>Queue: {ml.queue_length ?? 0}</span>
          </span>
        </>
      )}

      <button type="button" className="btn btn-compact" onClick={onRefresh} disabled={loading}>
        {loading ? "Syncing..." : "Sync"}
      </button>
    </div>
  );
}
