const STRUCTURED_INSTRUCTION =
  "Return only valid JSON with exactly these fields: direct_answer (string), key_points (array of strings), confidence (high, medium, or low), follow_up_question (string). Do not wrap it in markdown.";

const MODEL_CATALOG = {
  groq: {
    "openai/gpt-oss-20b": {
      contextTokens: 131072,
      inputRate: 0.17,
      outputRate: 0.36,
    },
    "openai/gpt-oss-120b": {
      contextTokens: 131072,
      inputRate: 0.15,
      outputRate: 0.6,
    },
  },
  gemini: {
    "gemini-3.7-flash": {
      contextTokens: 1048576,
      inputRate: 0.75,
      outputRate: 3.75,
    },
    "gemini-3.1-flash-lite": {
      contextTokens: 1048576,
      inputRate: 0.25,
      outputRate: 1.5,
    },
  },
  mock: {
    "mock-chat": {
      contextTokens: 50000,
      inputRate: 0,
      outputRate: 0,
    },
  },
};

const STRUCTURED_SCHEMA = {
  type: "OBJECT",
  properties: {
    direct_answer: { type: "STRING" },
    key_points: { type: "ARRAY", items: { type: "STRING" } },
    confidence: { type: "STRING", enum: ["high", "medium", "low"] },
    follow_up_question: { type: "STRING" },
  },
  required: [
    "direct_answer",
    "key_points",
    "confidence",
    "follow_up_question",
  ],
};

function clampInteger(value, fallback, minimum, maximum) {
  const parsed = Number.parseInt(value, 10);
  if (!Number.isFinite(parsed)) return fallback;
  return Math.max(minimum, Math.min(maximum, parsed));
}

function estimateTokens(text) {
  return Math.ceil(String(text || "").length / 3.8);
}

function validateStructuredData(value) {
  if (!value || typeof value !== "object" || Array.isArray(value)) {
    throw new Error("The model did not return a JSON object.");
  }
  const confidence = ["high", "medium", "low"].includes(value.confidence);
  if (
    typeof value.direct_answer !== "string" ||
    !Array.isArray(value.key_points) ||
    !value.key_points.every((item) => typeof item === "string") ||
    !confidence ||
    typeof value.follow_up_question !== "string"
  ) {
    throw new Error("The model response did not match the structured response schema.");
  }
  return {
    direct_answer: value.direct_answer,
    key_points: value.key_points,
    confidence: value.confidence,
    follow_up_question: value.follow_up_question,
  };
}

function trimMessages(messages, systemInstruction, historyWindow, maxContextTokens) {
  const cleaned = Array.isArray(messages)
    ? messages
        .filter(
          (item) =>
            item &&
            (item.role === "user" || item.role === "assistant") &&
            typeof item.content === "string"
        )
        .map((item) => ({ role: item.role, content: item.content }))
    : [];

  const turns = [];
  let current = [];
  for (const message of cleaned) {
    if (message.role === "user") {
      if (current.length) turns.push(current);
      current = [message];
    } else if (current.length) {
      current.push(message);
    } else {
      turns.push([message]);
    }
  }
  if (current.length) turns.push(current);

  const maxTurns = clampInteger(historyWindow, 8, 2, 20);
  const contextLimit = Math.max(0, maxContextTokens - estimateTokens(systemInstruction));
  let used = 0;
  const retained = [];
  for (const turn of turns.slice(-maxTurns).reverse()) {
    const turnTokens = turn.reduce((sum, item) => sum + estimateTokens(item.content), 0);
    if (used + turnTokens > contextLimit) continue;
    retained.push(turn);
    used += turnTokens;
  }

  const result = [{ role: "system", content: systemInstruction }];
  for (const turn of retained.reverse()) result.push(...turn);
  return result;
}

function jsonResponse(statusCode, body) {
  return {
    statusCode,
    headers: {
      "content-type": "application/json; charset=utf-8",
      "cache-control": "no-store",
      "x-content-type-options": "nosniff",
    },
    body: JSON.stringify(body),
  };
}

function failure(status, code, message, retryable = false) {
  return jsonResponse(status, {
    error: { code, message, retryable },
  });
}

function retryDelay(attempt, retryAfterHeader) {
  const retryAfter = Number.parseFloat(retryAfterHeader || "");
  if (Number.isFinite(retryAfter) && retryAfter >= 0) {
    return Math.min(10000, retryAfter * 1000);
  }
  const retryDate = Date.parse(retryAfterHeader || "");
  if (Number.isFinite(retryDate)) {
    return Math.max(0, Math.min(10000, retryDate - Date.now()));
  }
  const exponential = Math.min(4000, 1000 * 2 ** attempt);
  return exponential + Math.floor(Math.random() * 250);
}

async function fetchWithRetries(url, options) {
  let lastError;
  for (let attempt = 0; attempt <= 3; attempt += 1) {
    try {
      const response = await fetch(url, options);
      if (response.ok) return response;
      const detail = await response.text();
      const error = new Error(detail || "Upstream API request failed.");
      error.status = response.status;
      error.headers = response.headers;
      if (![429, 502, 503, 504].includes(response.status)) throw error;
      lastError = error;
      if (attempt === 3) break;
      await new Promise((resolve) =>
        setTimeout(resolve, retryDelay(attempt, response.headers.get("retry-after")))
      );
    } catch (error) {
      if (error.status && ![429, 502, 503, 504].includes(error.status)) throw error;
      lastError = error;
      if (attempt === 3) break;
      await new Promise((resolve) => setTimeout(resolve, retryDelay(attempt, null)));
    }
  }
  throw lastError || new Error("Upstream API request failed after retries.");
}

function mockResult(messages, model) {
  const lastUser =
    [...messages].reverse().find((item) => item.role === "user")?.content ||
    "your request";
  const reply =
    "Offline demo mode\n\nI received: “" +
    lastUser.slice(0, 240) +
    "”\n\nThis reply comes from the built-in mock provider. Add a Groq or Gemini key in Netlify environment variables or use your own key in this session for a live model response.";
  const promptTokens = messages.reduce(
    (sum, message) => sum + Math.max(1, Math.ceil(message.content.length / 4)),
    0
  );
  const completionTokens = Math.max(1, Math.ceil(reply.length / 4));
  return {
    reply,
    structuredData: null,
    usage: { promptTokens, completionTokens, totalTokens: promptTokens + completionTokens },
    latencyMs: 4,
    providerUsed: "mock",
    modelUsed: model,
    rateLimitInfo: {},
  };
}

function mockStructuredResult(messages, model) {
  const lastUser =
    [...messages].reverse().find((item) => item.role === "user")?.content ||
    "your request";
  const structuredData = {
    direct_answer: "Offline demo response for: " + lastUser.slice(0, 180),
    key_points: [
      "This response was generated by the built-in mock provider.",
      "Add a Groq or Gemini key to try a live model.",
    ],
    confidence: "medium",
    follow_up_question: "Would you like to try this with a live API key?",
  };
  const reply = JSON.stringify(structuredData);
  const promptTokens = messages.reduce(
    (sum, message) => sum + Math.max(1, Math.ceil(message.content.length / 4)),
    0
  );
  const completionTokens = Math.max(1, Math.ceil(reply.length / 4));
  return {
    reply,
    structuredData,
    usage: { promptTokens, completionTokens, totalTokens: promptTokens + completionTokens },
    latencyMs: 4,
    providerUsed: "mock",
    modelUsed: model,
    rateLimitInfo: {},
  };
}

async function callGroq(apiKey, model, messages, options) {
  const requestMessages = messages.map((message) => ({ ...message }));
  if (options.structuredMode) {
    requestMessages[0].content += "\n\n" + STRUCTURED_INSTRUCTION;
  }
  const start = Date.now();
  const response = await fetchWithRetries(
    "https://api.groq.com/openai/v1/chat/completions",
    {
      method: "POST",
      headers: {
        authorization: "Bearer " + apiKey,
        "content-type": "application/json",
      },
      body: JSON.stringify({
        model,
        messages: requestMessages,
        temperature: options.temperature,
        top_p: options.topP,
        max_completion_tokens: options.maxTokens,
        response_format: options.structuredMode
          ? { type: "json_object" }
          : { type: "text" },
      }),
    }
  );
  const result = await response.json();
  const reply = result.choices?.[0]?.message?.content || "";
  const promptTokens = Number(result.usage?.prompt_tokens || 0);
  const completionTokens = Number(result.usage?.completion_tokens || 0);
  let structuredData = null;
  if (options.structuredMode) {
    try {
      structuredData = validateStructuredData(JSON.parse(reply));
    } catch (error) {
      throw Object.assign(new Error(error.message), { status: 502 });
    }
  }
  const rateLimitInfo = {};
  for (const [key, value] of response.headers.entries()) {
    if (key.toLowerCase().startsWith("x-ratelimit-")) rateLimitInfo[key.toLowerCase()] = value;
  }
  return {
    reply,
    structuredData,
    usage: {
      promptTokens,
      completionTokens,
      totalTokens: promptTokens + completionTokens,
    },
    latencyMs: Date.now() - start,
    providerUsed: "groq",
    modelUsed: model,
    rateLimitInfo,
  };
}

async function callGemini(apiKey, model, messages, options) {
  const system = messages.find((message) => message.role === "system")?.content || "";
  const contents = messages
    .filter((message) => message.role !== "system")
    .map((message) => ({
      role: message.role === "assistant" ? "model" : "user",
      parts: [{ text: message.content }],
    }));
  const systemText = options.structuredMode
    ? system + "\n\n" + STRUCTURED_INSTRUCTION
    : system;
  const generationConfig = {
    temperature: options.temperature,
    topP: options.topP,
    maxOutputTokens: options.maxTokens,
  };
  if (options.structuredMode) {
    generationConfig.responseMimeType = "application/json";
    generationConfig.responseSchema = STRUCTURED_SCHEMA;
  }
  const start = Date.now();
  const response = await fetchWithRetries(
    "https://generativelanguage.googleapis.com/v1beta/models/" +
      encodeURIComponent(model) +
      ":generateContent",
    {
      method: "POST",
      headers: {
        "content-type": "application/json",
        "x-goog-api-key": apiKey,
      },
      body: JSON.stringify({
        systemInstruction: { parts: [{ text: systemText }] },
        contents,
        generationConfig,
      }),
    }
  );
  const result = await response.json();
  const reply =
    result.candidates?.[0]?.content?.parts
      ?.map((part) => part.text || "")
      .join("") || "";
  const promptTokens = Number(result.usageMetadata?.promptTokenCount || 0);
  const completionTokens = Number(result.usageMetadata?.candidatesTokenCount || 0);
  let structuredData = null;
  if (options.structuredMode) {
    try {
      structuredData = validateStructuredData(JSON.parse(reply));
    } catch (error) {
      throw Object.assign(new Error(error.message), { status: 502 });
    }
  }
  return {
    reply,
    structuredData,
    usage: {
      promptTokens,
      completionTokens,
      totalTokens: promptTokens + completionTokens,
    },
    latencyMs: Date.now() - start,
    providerUsed: "gemini",
    modelUsed: model,
    rateLimitInfo: {},
  };
}

export async function handler(event) {
  if (event.httpMethod === "OPTIONS") {
    return {
      statusCode: 204,
      headers: {
        "access-control-allow-methods": "POST, OPTIONS",
        "access-control-allow-headers": "content-type",
      },
      body: "",
    };
  }
  if (event.httpMethod !== "POST") {
    return failure(405, "method_not_allowed", "Use POST for chat requests.");
  }

  let body;
  try {
    if (!event.body || event.body.length > 100_000) {
      return failure(413, "request_too_large", "The chat request is too large.");
    }
    body = JSON.parse(event.body);
  } catch {
    return failure(400, "invalid_json", "Request body must be valid JSON.");
  }
  if (!body || typeof body !== "object" || Array.isArray(body)) {
    return failure(400, "invalid_request", "Request body must be a JSON object.");
  }

  const requestedProvider = ["groq", "gemini", "mock"].includes(body.provider)
    ? body.provider
    : "mock";
  const userKey =
    typeof body.userApiKey === "string" && body.userApiKey.length <= 512
      ? body.userApiKey.trim()
      : "";
  const envKey =
    requestedProvider === "groq"
      ? process.env.GROQ_API_KEY
      : requestedProvider === "gemini"
        ? process.env.GEMINI_API_KEY
        : "";
  let provider = requestedProvider;
  let apiKey = userKey || envKey || "";
  if (provider !== "mock" && !apiKey) provider = "mock";

  const model =
    provider === "mock"
      ? "mock-chat"
      : typeof body.model === "string" && MODEL_CATALOG[provider][body.model]
        ? body.model
        : Object.keys(MODEL_CATALOG[provider])[0];
  const systemInstruction =
    typeof body.systemInstruction === "string" && body.systemInstruction.trim()
      ? body.systemInstruction.slice(0, 12_000).trim()
      : "You are a helpful assistant.";
  const modelInfo = MODEL_CATALOG[provider][model];
  const maxTokens = clampInteger(body.maxTokens, 512, 128, 2048);
  const temperature = Math.max(
    0,
    Math.min(1.2, Number.isFinite(Number(body.temperature)) ? Number(body.temperature) : 0.4)
  );
  const topP = Math.max(
    0.1,
    Math.min(1, Number.isFinite(Number(body.topP)) ? Number(body.topP) : 1)
  );
  const structuredMode = body.structuredMode === true;
  const messages = trimMessages(
    body.messages,
    systemInstruction,
    body.historyWindow,
    modelInfo.contextTokens - maxTokens
  );

  try {
    let result;
    if (provider === "mock") {
      result = structuredMode
        ? mockStructuredResult(messages, model)
        : mockResult(messages, model);
    } else if (provider === "groq") {
      result = await callGroq(apiKey, model, messages, {
        temperature,
        topP,
        maxTokens,
        structuredMode,
      });
    } else {
      result = await callGemini(apiKey, model, messages, {
        temperature,
        topP,
        maxTokens,
        structuredMode,
      });
    }
    const estimatedCostUsd =
      (result.usage.promptTokens * modelInfo.inputRate +
        result.usage.completionTokens * modelInfo.outputRate) /
      1_000_000;
    return jsonResponse(200, {
      ...result,
      usage: { ...result.usage, estimatedCostUsd },
    });
  } catch (error) {
    if ([401, 403].includes(error.status)) {
      return failure(
        401,
        "invalid_api_key",
        "The provider rejected this API key. Check the key in Netlify environment variables or this session."
      );
    }
    if (error.status === 429) {
      return failure(
        429,
        "rate_limited",
        "The provider rate limit was reached after retries. Wait briefly and try again.",
        true
      );
    }
    if ([502, 503, 504].includes(error.status)) {
      return failure(
        503,
        "provider_unavailable",
        "The provider did not return a usable response. Try again shortly.",
        true
      );
    }
    return failure(
      502,
      "provider_error",
      "The chat request failed. Check the selected provider and try again."
    );
  }
}

export const internals = {
  estimateTokens,
  trimMessages,
  validateStructuredData,
  retryDelay,
};
