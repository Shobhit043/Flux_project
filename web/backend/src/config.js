/**
 * Runtime configuration for the Express.js Backend-for-Frontend (BFF).
 */

export function loadConfig(env = process.env) {
  return {
    port: Number.parseInt(env.PORT || env.GENFILLX_WEB_PORT || "3001", 10),
    host: env.HOST || "0.0.0.0",
    mlApiUrl: (env.GENFILLX_ML_API_URL || env.GENFILLX_API_URL || "http://localhost:8000").replace(/\/+$/, ""),
    mlApiKey: env.GENFILLX_API_KEY || "",
    corsOrigin: env.CORS_ORIGIN || "*",
    translateEnabled: (env.GENFILLX_TRANSLATE_ENABLED || "true").toLowerCase() !== "false",
    requestBodyLimit: env.GENFILLX_REQUEST_BODY_LIMIT || "15mb",
    upstreamTimeoutMs: Number.parseInt(env.GENFILLX_UPSTREAM_TIMEOUT_MS || "30000", 10),
    staticDistDir: env.GENFILLX_STATIC_DIST_DIR || "",
  };
}
