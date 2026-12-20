/**
 * Frontend HTTP client for the Express.js BFF API (/api/*).
 */

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "").replace(/\/+$/, "");

async function requestJson(path, options = {}) {
  const response = await fetch(`${API_BASE}${path}`, {
    ...options,
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
  });

  const text = await response.text();
  let data = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = { detail: text };
  }

  if (!response.ok) {
    throw new Error(data?.detail || `Request failed with HTTP ${response.status}`);
  }
  return data;
}

export function fetchHealth() {
  return requestJson("/api/health", { method: "GET" });
}

export function submitGenerate(payload) {
  return requestJson("/api/generate", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function submitInpaint(payload) {
  return requestJson("/api/inpaint", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function enhanceImage(payload) {
  return requestJson("/api/enhance", {
    method: "POST",
    body: JSON.stringify(payload),
  });
}

export function fetchJobStatus(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}`, { method: "GET" });
}

export function fetchJobResult(jobId) {
  return requestJson(`/api/jobs/${encodeURIComponent(jobId)}/result`, { method: "GET" });
}

export async function pollJobUntilComplete(
  jobId,
  { onStatus, intervalMs = 600, timeoutMs = 240000, signal } = {}
) {
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (signal?.aborted) {
      throw new Error("Job polling cancelled.");
    }
    const statusData = await fetchJobStatus(jobId);
    onStatus?.(statusData);

    if (statusData.status === "COMPLETED") {
      return await fetchJobResult(jobId);
    }
    if (statusData.status === "FAILED") {
      throw new Error(statusData.error || `Job ${jobId} failed.`);
    }

    await new Promise((resolve) => setTimeout(resolve, intervalMs));
  }
  throw new Error(`Timed out waiting for job ${jobId}.`);
}
