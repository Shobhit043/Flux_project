/**
 * HTTP client communicating with the Python FastAPI FLUX inference backend.
 */

export class UpstreamAPIError extends Error {
  /**
   * @param {number} statusCode
   * @param {string} message
   * @param {unknown} [details]
   */
  constructor(statusCode, message, details = null) {
    super(message);
    this.name = "UpstreamAPIError";
    this.statusCode = statusCode;
    this.details = details;
  }
}

export class MLApiClient {
  /**
   * @param {{ baseUrl: string, apiKey?: string, timeoutMs?: number, fetchImpl?: typeof fetch }} options
   */
  constructor(options) {
    this.baseUrl = options.baseUrl.replace(/\/+$/, "");
    this.apiKey = options.apiKey || "";
    this.timeoutMs = options.timeoutMs ?? 30000;
    this.fetchImpl = options.fetchImpl || fetch;
  }

  /**
   * @param {Record<string, string>} [extraHeaders]
   */
  _buildHeaders(extraHeaders = {}) {
    const headers = {
      Accept: "application/json",
      ...extraHeaders,
    };
    if (this.apiKey) {
      headers["X-API-Key"] = this.apiKey;
    }
    return headers;
  }

  /**
   * @param {string} path
   * @param {RequestInit} [init]
   */
  async _requestRaw(path, init = {}) {
    const url = `${this.baseUrl}${path}`;
    try {
      return await this.fetchImpl(url, {
        ...init,
        headers: this._buildHeaders(init.headers || {}),
        signal: AbortSignal.timeout(this.timeoutMs),
      });
    } catch (err) {
      throw new UpstreamAPIError(
        502,
        `Unable to reach Python ML inference API (${this.baseUrl}): ${err.message || String(err)}`
      );
    }
  }

  /**
   * @param {string} path
   * @param {RequestInit} [init]
   */
  async _requestJson(path, init = {}) {
    const response = await this._requestRaw(path, init);
    let parsed = null;
    const text = await response.text();
    try {
      parsed = text ? JSON.parse(text) : null;
    } catch {
      parsed = { detail: text };
    }

    if (!response.ok) {
      const detail =
        (parsed && typeof parsed === "object" && parsed.detail) ||
        `Upstream ML API error (HTTP ${response.status})`;
      throw new UpstreamAPIError(response.status, String(detail), parsed);
    }

    return parsed;
  }

  getHealth() {
    return this._requestJson("/health", { method: "GET" });
  }

  getMetrics() {
    return this._requestJson("/metrics", { method: "GET" });
  }

  submitGenerate(payload) {
    return this._requestJson("/generate", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  submitInpaint(payload) {
    return this._requestJson("/inpaint", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  enhanceImage(payload) {
    return this._requestJson("/enhance", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  }

  getJobStatus(jobId) {
    return this._requestJson(`/jobs/${encodeURIComponent(jobId)}`, { method: "GET" });
  }

  async getJobResult(jobId, responseFormat = "json") {
    const safeId = encodeURIComponent(jobId);
    const fmt = responseFormat === "png" ? "png" : "json";
    if (fmt === "png") {
      const response = await this._requestRaw(`/jobs/${safeId}/result?response_format=png`, {
        method: "GET",
      });
      if (!response.ok) {
        const text = await response.text();
        let detail = text;
        try {
          detail = JSON.parse(text)?.detail || text;
        } catch {
          // keep raw text
        }
        throw new UpstreamAPIError(response.status, String(detail || "Upstream error"));
      }
      const buffer = Buffer.from(await response.arrayBuffer());
      return { contentType: "image/png", buffer };
    }

    return this._requestJson(`/jobs/${safeId}/result?response_format=json`, { method: "GET" });
  }
}
