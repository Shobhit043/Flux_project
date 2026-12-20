/**
 * Multilingual prompt translation helper with graceful offline fallback.
 */

const TRANSLATE_ENDPOINT = "https://translate.googleapis.com/translate_a/single";

/**
 * Translate arbitrary-language prompts to English for FLUX inference.
 * Falls back cleanly to the original prompt if disabled, offline, or rate-limited.
 *
 * @param {string} prompt
 * @param {{ enabled?: boolean, timeoutMs?: number, fetchImpl?: typeof fetch }} [options]
 * @returns {Promise<{ text: string, translated: boolean }>}
 */
export async function translatePromptToEnglish(prompt, options = {}) {
  const cleaned = typeof prompt === "string" ? prompt.trim() : "";
  if (!cleaned) {
    return { text: "", translated: false };
  }

  const enabled = options.enabled ?? true;
  if (!enabled) {
    return { text: cleaned, translated: false };
  }

  const fetchImpl = options.fetchImpl || fetch;
  const timeoutMs = options.timeoutMs ?? 3000;

  try {
    const url = new URL(TRANSLATE_ENDPOINT);
    url.searchParams.set("client", "gtx");
    url.searchParams.set("sl", "auto");
    url.searchParams.set("tl", "en");
    url.searchParams.set("dt", "t");
    url.searchParams.set("q", cleaned);

    const response = await fetchImpl(url.toString(), {
      method: "GET",
      signal: AbortSignal.timeout(timeoutMs),
    });

    if (!response.ok) {
      return { text: cleaned, translated: false };
    }

    const payload = await response.json();
    if (!Array.isArray(payload) || !Array.isArray(payload[0])) {
      return { text: cleaned, translated: false };
    }

    const segments = payload[0]
      .map((entry) => (Array.isArray(entry) && typeof entry[0] === "string" ? entry[0] : ""))
      .join("")
      .trim();

    if (!segments) {
      return { text: cleaned, translated: false };
    }

    return {
      text: segments,
      translated: segments.toLowerCase() !== cleaned.toLowerCase(),
    };
  } catch {
    return { text: cleaned, translated: false };
  }
}
