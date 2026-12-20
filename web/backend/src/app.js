import fs from "node:fs";
import path from "node:path";
import cors from "cors";
import express from "express";
import helmet from "helmet";

import { loadConfig } from "./config.js";
import { MLApiClient, UpstreamAPIError } from "./mlClient.js";
import { translatePromptToEnglish } from "./translator.js";

function validateGenerateBody(body) {
  if (!body || typeof body !== "object") {
    return "Request body must be a JSON object.";
  }
  if (typeof body.prompt !== "string" || !body.prompt.trim()) {
    return "Prompt must be a non-empty string.";
  }
  return null;
}

function validateInpaintBody(body) {
  if (!body || typeof body !== "object") {
    return "Request body must be a JSON object.";
  }
  if (typeof body.prompt !== "string" || !body.prompt.trim()) {
    return "Prompt must be a non-empty string.";
  }
  if (typeof body.input_image !== "string" || !body.input_image.trim()) {
    return "input_image must be a non-empty base64 string.";
  }
  if (typeof body.mask_image !== "string" || !body.mask_image.trim()) {
    return "mask_image must be a non-empty base64 string.";
  }
  return null;
}

/**
 * Create the Express.js application.
 *
 * @param {{ config?: ReturnType<typeof loadConfig>, mlClient?: MLApiClient, translator?: typeof translatePromptToEnglish }} [deps]
 */
export function createApp(deps = {}) {
  const config = deps.config || loadConfig();
  const mlClient =
    deps.mlClient ||
    new MLApiClient({
      baseUrl: config.mlApiUrl,
      apiKey: config.mlApiKey,
      timeoutMs: config.upstreamTimeoutMs,
    });
  const translator = deps.translator || translatePromptToEnglish;

  const app = express();

  app.use(
    helmet({
      contentSecurityPolicy: false,
    })
  );
  app.use(
    cors({
      origin: config.corsOrigin === "*" ? true : config.corsOrigin.split(",").map((s) => s.trim()),
    })
  );
  app.use(express.json({ limit: config.requestBodyLimit }));

  app.use((req, res, next) => {
    const start = Date.now();
    res.on("finish", () => {
      const logEntry = {
        timestamp: new Date().toISOString(),
        service: "genfillx-web-backend",
        method: req.method,
        path: req.originalUrl,
        status: res.statusCode,
        duration_ms: Date.now() - start,
      };
      if (process.env.NODE_ENV !== "test") {
        console.log(JSON.stringify(logEntry));
      }
    });
    next();
  });

  app.get("/api/health", async (_req, res) => {
    try {
      const mlHealth = await mlClient.getHealth();
      res.status(200).json({
        status: "ok",
        service: "genfillx-web-backend",
        mlApiConnected: true,
        mlApi: mlHealth,
      });
    } catch (err) {
      res.status(200).json({
        status: "degraded",
        service: "genfillx-web-backend",
        mlApiConnected: false,
        mlError: err.message,
      });
    }
  });

  app.get("/api/metrics", async (_req, res, next) => {
    try {
      const metrics = await mlClient.getMetrics();
      res.status(200).json(metrics);
    } catch (err) {
      next(err);
    }
  });

  app.post("/api/generate", async (req, res, next) => {
    try {
      const errMsg = validateGenerateBody(req.body);
      if (errMsg) {
        return res.status(422).json({ detail: errMsg });
      }

      const translation = await translator(req.body.prompt, {
        enabled: config.translateEnabled,
      });

      const payload = {
        prompt: translation.text,
        negative_prompt: req.body.negative_prompt ?? null,
        steps: Number.parseInt(req.body.steps ?? 4, 10),
        height: Number.parseInt(req.body.height ?? 512, 10),
        width: Number.parseInt(req.body.width ?? 512, 10),
        guidance_scale: Number.parseFloat(req.body.guidance_scale ?? 0.0),
      };
      if (req.body.seed !== undefined && req.body.seed !== null && req.body.seed !== "") {
        payload.seed = Number.parseInt(req.body.seed, 10);
      }

      const job = await mlClient.submitGenerate(payload);
      return res.status(202).json({
        ...job,
        translated_prompt: translation.translated ? translation.text : null,
      });
    } catch (err) {
      return next(err);
    }
  });

  app.post("/api/inpaint", async (req, res, next) => {
    try {
      const errMsg = validateInpaintBody(req.body);
      if (errMsg) {
        return res.status(422).json({ detail: errMsg });
      }

      const translation = await translator(req.body.prompt, {
        enabled: config.translateEnabled,
      });

      const payload = {
        input_image: req.body.input_image,
        mask_image: req.body.mask_image,
        prompt: translation.text,
        steps: Number.parseInt(req.body.steps ?? 20, 10),
        guidance_scale: Number.parseFloat(req.body.guidance_scale ?? 30.0),
        mask_blur: Number.parseInt(req.body.mask_blur ?? 0, 10),
      };
      if (req.body.width !== undefined && req.body.width !== null) {
        payload.width = Number.parseInt(req.body.width, 10);
      }
      if (req.body.height !== undefined && req.body.height !== null) {
        payload.height = Number.parseInt(req.body.height, 10);
      }
      if (req.body.seed !== undefined && req.body.seed !== null && req.body.seed !== "") {
        payload.seed = Number.parseInt(req.body.seed, 10);
      }

      const job = await mlClient.submitInpaint(payload);
      return res.status(202).json({
        ...job,
        translated_prompt: translation.translated ? translation.text : null,
      });
    } catch (err) {
      return next(err);
    }
  });

  app.post("/api/enhance", async (req, res, next) => {
    try {
      if (!req.body || typeof req.body.image !== "string" || !req.body.image.trim()) {
        return res.status(422).json({ detail: "image must be a non-empty base64 string." });
      }
      const result = await mlClient.enhanceImage(req.body);
      return res.status(200).json(result);
    } catch (err) {
      return next(err);
    }
  });

  app.get("/api/jobs/:jobId", async (req, res, next) => {
    try {
      const statusData = await mlClient.getJobStatus(req.params.jobId);
      return res.status(200).json(statusData);
    } catch (err) {
      return next(err);
    }
  });

  app.get("/api/jobs/:jobId/result", async (req, res, next) => {
    try {
      const format = req.query.response_format === "png" ? "png" : "json";
      const result = await mlClient.getJobResult(req.params.jobId, format);
      if (format === "png") {
        res.setHeader("Content-Type", result.contentType);
        res.setHeader("Content-Disposition", `attachment; filename="genfillx-${req.params.jobId}.png"`);
        return res.status(200).send(result.buffer);
      }
      return res.status(200).json(result);
    } catch (err) {
      return next(err);
    }
  });

  if (config.staticDistDir && fs.existsSync(config.staticDistDir)) {
    const resolvedDist = path.resolve(config.staticDistDir);
    app.use(express.static(resolvedDist));
    app.get("*", (req, res, next) => {
      if (req.path.startsWith("/api/")) {
        return next();
      }
      return res.sendFile(path.join(resolvedDist, "index.html"));
    });
  }

  app.use((err, _req, res, _next) => {
    if (err instanceof UpstreamAPIError) {
      return res.status(err.statusCode).json({ detail: err.message });
    }
    if (err?.type === "entity.too.large") {
      return res.status(413).json({ detail: "Uploaded image payload exceeds size limit." });
    }
    return res.status(500).json({ detail: err?.message || "Internal web backend error." });
  });

  return app;
}
