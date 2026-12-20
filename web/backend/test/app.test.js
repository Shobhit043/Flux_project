import assert from "node:assert/strict";
import http from "node:http";
import { describe, it } from "node:test";

import { createApp } from "../src/app.js";
import { MLApiClient, UpstreamAPIError } from "../src/mlClient.js";
import { translatePromptToEnglish } from "../src/translator.js";

function startEphemeralServer(app) {
  return new Promise((resolve) => {
    const server = http.createServer(app);
    server.listen(0, "127.0.0.1", () => {
      const addr = server.address();
      resolve({
        server,
        baseUrl: `http://127.0.0.1:${addr.port}`,
      });
    });
  });
}

describe("Express Web Backend (BFF)", () => {
  it("translates prompts and falls back cleanly on network failure", async () => {
    const okResult = await translatePromptToEnglish("un gato", {
      fetchImpl: async () =>
        new Response(JSON.stringify([[["a cat", "un gato"]]]), { status: 200 }),
    });
    assert.equal(okResult.text, "a cat");
    assert.equal(okResult.translated, true);

    const fallback = await translatePromptToEnglish("bonjour", {
      fetchImpl: async () => {
        throw new Error("network down");
      },
    });
    assert.equal(fallback.text, "bonjour");
    assert.equal(fallback.translated, false);
  });

  it("proxies generate, inpaint, job status, result, and health endpoints", async () => {
    const submittedPayloads = [];
    const fakeMlClient = {
      async getHealth() {
        return { status: "ok", worker_running: true, active_model: "generation" };
      },
      async getMetrics() {
        return { requests: { total: 1 } };
      },
      async submitGenerate(payload) {
        submittedPayloads.push(payload);
        return { job_id: "gen-1", job_type: "generate", status: "QUEUED", queue_position: 0 };
      },
      async submitInpaint(payload) {
        submittedPayloads.push(payload);
        return { job_id: "inp-1", job_type: "inpaint", status: "QUEUED", queue_position: 0 };
      },
      async enhanceImage(payload) {
        submittedPayloads.push(payload);
        return { image: "ZW5oYW5jZWQ=", width: 1024, height: 1024, format: "PNG", size_bytes: 1234 };
      },
      async getJobStatus(jobId) {
        return { job_id: jobId, job_type: "generate", status: "COMPLETED" };
      },
      async getJobResult(jobId, fmt) {
        if (fmt === "png") {
          return { contentType: "image/png", buffer: Buffer.from("fakepng") };
        }
        return { job_id: jobId, status: "COMPLETED", image: "ZmFrZQ==" };
      },
    };

    const app = createApp({
      mlClient: fakeMlClient,
      translator: async (p) => ({ text: `translated:${p}`, translated: true }),
    });
    const { server, baseUrl } = await startEphemeralServer(app);

    try {
      const healthRes = await fetch(`${baseUrl}/api/health`);
      assert.equal(healthRes.status, 200);
      const health = await healthRes.json();
      assert.equal(health.mlApiConnected, true);

      const badRes = await fetch(`${baseUrl}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: "   " }),
      });
      assert.equal(badRes.status, 422);

      const genRes = await fetch(`${baseUrl}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: "un bosque", steps: 4, width: 512, height: 512, seed: 7 }),
      });
      assert.equal(genRes.status, 202);
      const genData = await genRes.json();
      assert.equal(genData.job_id, "gen-1");
      assert.equal(genData.translated_prompt, "translated:un bosque");
      assert.equal(submittedPayloads[0].prompt, "translated:un bosque");

      const inpRes = await fetch(`${baseUrl}/api/inpaint`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          input_image: "abc",
          mask_image: "def",
          prompt: "add hat",
          steps: 15,
        }),
      });
      assert.equal(inpRes.status, 202);

      const statusRes = await fetch(`${baseUrl}/api/jobs/gen-1`);
      assert.equal(statusRes.status, 200);

      const pngRes = await fetch(`${baseUrl}/api/jobs/gen-1/result?response_format=png`);
      assert.equal(pngRes.status, 200);
      assert.equal(pngRes.headers.get("content-type"), "image/png");

      const enhRes = await fetch(`${baseUrl}/api/enhance`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image: "abc", upscale_factor: 2, filter_preset: "cinematic" }),
      });
      assert.equal(enhRes.status, 200);
      const enhBody = await enhRes.json();
      assert.equal(enhBody.width, 1024);
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it("forwards upstream ML API errors with original HTTP status", async () => {
    const mlClient = new MLApiClient({
      baseUrl: "http://ml.local",
      apiKey: "secret",
      fetchImpl: async (_url, init) => {
        assert.equal(init.headers["X-API-Key"], "secret");
        return new Response(JSON.stringify({ detail: "Queue is full" }), { status: 429 });
      },
    });

    const app = createApp({
      mlClient,
      translator: async (p) => ({ text: p, translated: false }),
    });
    const { server, baseUrl } = await startEphemeralServer(app);
    try {
      const res = await fetch(`${baseUrl}/api/generate`, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ prompt: "a dog" }),
      });
      assert.equal(res.status, 429);
      const body = await res.json();
      assert.equal(body.detail, "Queue is full");
    } finally {
      await new Promise((resolve) => server.close(resolve));
    }
  });

  it("wraps unreachable ML API errors as 502 UpstreamAPIError", async () => {
    const client = new MLApiClient({
      baseUrl: "http://127.0.0.1:1",
      fetchImpl: async () => {
        throw new Error("ECONNREFUSED");
      },
    });
    await assert.rejects(() => client.getHealth(), (err) => err instanceof UpstreamAPIError && err.statusCode === 502);
  });
});
