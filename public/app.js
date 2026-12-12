(() => {
  "use strict";

  const STORAGE = {
    messages: "ai-chat-studio.messages.v1",
    usage: "ai-chat-studio.usage.v1",
    system: "ai-chat-studio.system.v1",
    settings: "ai-chat-studio.settings.v1",
  };
  const SESSION_KEY_PREFIX = "ai-chat-studio.api-key.";
  const TOKEN_BUDGET = 50000;
  const MODEL_OPTIONS = {
    groq: [
      { id: "openai/gpt-oss-20b", label: "GPT-OSS 20B · fast" },
      { id: "openai/gpt-oss-120b", label: "GPT-OSS 120B · advanced" },
    ],
    gemini: [
      { id: "gemini-3.7-flash", label: "Gemini 3.7 Flash" },
      { id: "gemini-3.1-flash-lite", label: "Gemini 3.1 Flash-Lite" },
    ],
    mock: [{ id: "mock-chat", label: "Offline Mock Demo" }],
  };
  const PRESETS = {
    general:
      "You are a helpful, clear assistant. Give accurate answers, explain your reasoning when useful, and ask a concise follow-up question only when needed.",
    python:
      "You are a patient Python and systems tutor. Explain concepts in small steps, use runnable examples, point out common mistakes, and encourage the learner to reason through the solution.",
    json:
      "You are a careful analyst. Use the required structured response schema, distinguish facts from assumptions, and keep each key point concise.",
  };

  const $ = (selector) => document.querySelector(selector);
  const providerSelect = $("#provider");
  const modelSelect = $("#model");
  const apiKeyInput = $("#api-key");
  const instructionInput = $("#system-instruction");
  const presetSelect = $("#preset");
  const temperatureInput = $("#temperature");
  const maxTokensInput = $("#max-tokens");
  const historyWindowInput = $("#history-window");
  const structuredInput = $("#structured-mode");
  const promptInput = $("#prompt");
  const messageList = $("#message-list");
  const welcome = $("#welcome");
  const thinkingRow = $("#thinking-row");
  const sendButton = $("#send-button");
  const errorToast = $("#error-toast");
  const sidebar = $("#settings-panel");
  const mobileOverlay = $("#mobile-overlay");

  let messages = loadJson(STORAGE.messages, []);
  if (!Array.isArray(messages)) messages = [];
  messages = messages.filter(
    (item) =>
      item &&
      ["user", "assistant"].includes(item.role) &&
      typeof item.content === "string"
  );
  let usage = loadJson(STORAGE.usage, {
    promptTokens: 0,
    completionTokens: 0,
    totalTokens: 0,
    estimatedCostUsd: 0,
  });
  let settings = loadJson(STORAGE.settings, {});
  let sending = false;

  function loadJson(key, fallback) {
    try {
      const value = localStorage.getItem(key);
      return value ? JSON.parse(value) : fallback;
    } catch {
      return fallback;
    }
  }

  function save() {
    localStorage.setItem(STORAGE.messages, JSON.stringify(messages));
    localStorage.setItem(STORAGE.usage, JSON.stringify(usage));
  }

  function estimateTokens(value) {
    return Math.ceil(String(value || "").length / 3.8);
  }

  function selectedApiKey() {
    return apiKeyInput.value.trim();
  }

  function saveSettings() {
    settings = {
      provider: providerSelect.value,
      model: modelSelect.value,
      temperature: Number(temperatureInput.value),
      maxTokens: Number(maxTokensInput.value),
      historyWindow: Number(historyWindowInput.value),
      structuredMode: structuredInput.checked,
    };
    localStorage.setItem(STORAGE.settings, JSON.stringify(settings));
  }

  function loadKeyForProvider() {
    try {
      apiKeyInput.value =
        sessionStorage.getItem(SESSION_KEY_PREFIX + providerSelect.value) || "";
    } catch {
      apiKeyInput.value = "";
    }
    updateProviderStatus();
  }

  function saveKeyForProvider() {
    try {
      const key = apiKeyInput.value.trim();
      if (key) sessionStorage.setItem(SESSION_KEY_PREFIX + providerSelect.value, key);
      else sessionStorage.removeItem(SESSION_KEY_PREFIX + providerSelect.value);
    } catch {
      // The current input still works if browser storage is unavailable.
    }
    updateProviderStatus();
  }

  function updateProviderStatus() {
    const names = { groq: "Groq API", gemini: "Google Gemini", mock: "Offline demo" };
    const provider = providerSelect.value;
    const hasSessionKey = Boolean(selectedApiKey());
    $("#provider-status").textContent =
      provider === "mock"
        ? "Offline-ready chat"
        : names[provider] +
          (hasSessionKey
            ? " · session key set"
            : " · using deployment key if configured");
  }

  function updateModelOptions(preferred) {
    const options = MODEL_OPTIONS[providerSelect.value] || MODEL_OPTIONS.mock;
    modelSelect.replaceChildren();
    for (const option of options) {
      const element = document.createElement("option");
      element.value = option.id;
      element.textContent = option.label;
      modelSelect.append(element);
    }
    if (preferred && options.some((item) => item.id === preferred)) {
      modelSelect.value = preferred;
    }
  }

  function updateRangeOutputs() {
    $("#temperature-value").textContent = Number(temperatureInput.value).toFixed(1);
    $("#max-tokens-value").textContent = maxTokensInput.value;
    $("#history-window-value").textContent = historyWindowInput.value + " turns";
  }

  function updateUsageHud() {
    const total = Math.max(0, Number(usage.totalTokens) || 0);
    const percent = Math.min(100, (total / TOKEN_BUDGET) * 100);
    $("#prompt-tokens").textContent = formatNumber(usage.promptTokens);
    $("#completion-tokens").textContent = formatNumber(usage.completionTokens);
    $("#total-tokens").textContent = formatNumber(total);
    $("#estimated-cost").textContent =
      "$" + (Number(usage.estimatedCostUsd) || 0).toFixed(4);
    $("#budget-percent").textContent = Math.round(percent) + "%";
    $("#budget-progress").style.width = percent + "%";
    const progress = $(".progress-track");
    progress.setAttribute("aria-valuenow", String(Math.min(TOKEN_BUDGET, total)));
  }

  function formatNumber(value) {
    return new Intl.NumberFormat().format(Math.max(0, Number(value) || 0));
  }

  function make(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function addInlineText(parent, text) {
    const pieces = String(text).split(/(\*\*[^*]+\*\*|\*[^*]+\*)/g);
    for (const piece of pieces) {
      if (piece.startsWith("**") && piece.endsWith("**")) {
        parent.append(make("strong", "", piece.slice(2, -2)));
      } else if (piece.startsWith("*") && piece.endsWith("*")) {
        parent.append(make("em", "", piece.slice(1, -1)));
      } else {
        parent.append(document.createTextNode(piece));
      }
    }
  }

  function renderPlainText(parent, text) {
    const lines = String(text || "").split("\n");
    let paragraph = [];
    let list = null;
    const flushParagraph = () => {
      if (!paragraph.length) return;
      const node = make("p", "message-text");
      paragraph.forEach((line, index) => {
        if (index) node.append(document.createElement("br"));
        addInlineText(node, line);
      });
      parent.append(node);
      paragraph = [];
    };
    for (const line of lines) {
      if (/^\s*[-*]\s+/.test(line)) {
        flushParagraph();
        if (!list) list = make("ul", "structured-points");
        const item = make("li");
        addInlineText(item, line.replace(/^\s*[-*]\s+/, ""));
        list.append(item);
      } else {
        if (list) {
          parent.append(list);
          list = null;
        }
        if (!line.trim()) flushParagraph();
        else if (/^#{1,4}\s+/.test(line)) {
          flushParagraph();
          const heading = make("p", "message-text");
          const strong = make("strong", "", line.replace(/^#{1,4}\s+/, ""));
          heading.append(strong);
          parent.append(heading);
        } else {
          paragraph.push(line);
        }
      }
    }
    flushParagraph();
    if (list) parent.append(list);
  }

  function renderStructured(parent, data) {
    const card = make("div", "structured-card");
    const answerBlock = make("div");
    answerBlock.append(make("p", "structured-title", "Direct answer"));
    answerBlock.append(make("div", "structured-answer", data.direct_answer));
    card.append(answerBlock);

    const pointsBlock = make("div");
    pointsBlock.append(make("p", "structured-title", "Key points"));
    const list = make("ul", "structured-points");
    for (const point of data.key_points || []) list.append(make("li", "", point));
    pointsBlock.append(list);
    card.append(pointsBlock);

    const confidenceBlock = make("div");
    confidenceBlock.append(make("p", "structured-title", "Confidence"));
    const confidence = make("span", "structured-confidence", data.confidence);
    confidence.dataset.level = data.confidence;
    confidenceBlock.append(confidence);
    card.append(confidenceBlock);

    if (data.follow_up_question) {
      const followUp = make("div", "follow-up", data.follow_up_question);
      card.append(followUp);
    }
    const details = make("details", "raw-json");
    details.append(make("summary", "", "Inspect raw JSON"));
    const pre = make("pre");
    pre.textContent = JSON.stringify(data, null, 2);
    details.append(pre);
    card.append(details);
    parent.append(card);
  }

  function renderMessage(message) {
    const row = make("article", "message " + message.role);
    const avatar = make(
      "div",
      "message-avatar",
      message.role === "user" ? "◦" : "✳"
    );
    avatar.setAttribute("aria-hidden", "true");
    const content = make("div", "message-content");
    if (message.role === "assistant" && message.structuredData) {
      renderStructured(content, message.structuredData);
    } else {
      renderPlainText(content, message.content);
    }
    if (message.role === "assistant" && message.meta) {
      const meta = make("div", "message-meta");
      const labels = [
        message.meta.model,
        formatNumber(message.meta.latencyMs) + " ms",
        formatNumber(message.meta.promptTokens) +
          " in / " +
          formatNumber(message.meta.completionTokens) +
          " out",
      ];
      for (const label of labels) {
        if (label) meta.append(make("span", "meta-pill", label));
      }
      content.append(meta);
    }
    row.append(avatar, content);
    messageList.append(row);
  }

  function renderAll() {
    messageList.replaceChildren();
    for (const message of messages) renderMessage(message);
    welcome.classList.toggle("hidden", messages.length > 0);
    updateUsageHud();
    scrollToBottom();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      $(".conversation").scrollTop = $(".conversation").scrollHeight;
      window.scrollTo({ top: document.body.scrollHeight, behavior: "smooth" });
    });
  }

  function showError(message) {
    errorToast.textContent = message;
    errorToast.classList.remove("hidden");
  }

  function hideError() {
    errorToast.textContent = "";
    errorToast.classList.add("hidden");
  }

  async function sendMessage(text) {
    const prompt = String(text || "").trim();
    if (!prompt || sending) return;
    hideError();

    const historyTurns = Number(historyWindowInput.value);
    const previous = messages.slice(-historyTurns * 2);
    const promptTokens =
      estimateTokens(instructionInput.value) +
      previous.reduce((sum, item) => sum + estimateTokens(item.content), 0) +
      estimateTokens(prompt);
    if (
      Number(usage.totalTokens || 0) + promptTokens + Number(maxTokensInput.value) >
      TOKEN_BUDGET
    ) {
      showError(
        "This request may exceed the 50,000-token session budget. Clear the chat to start a new session."
      );
      return;
    }

    const userMessage = { role: "user", content: prompt };
    messages.push(userMessage);
    save();
    renderAll();
    promptInput.value = "";
    resizePrompt();
    sending = true;
    sendButton.disabled = true;
    thinkingRow.classList.remove("hidden");
    scrollToBottom();

    const body = {
      provider: providerSelect.value,
      model: modelSelect.value,
      messages: messages.map((item) => ({ role: item.role, content: item.content })),
      systemInstruction: instructionInput.value.trim(),
      temperature: Number(temperatureInput.value),
      maxTokens: Number(maxTokensInput.value),
      historyWindow: Number(historyWindowInput.value),
      structuredMode: structuredInput.checked,
      userApiKey: selectedApiKey(),
    };
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify(body),
      });
      let result;
      try {
        result = await response.json();
      } catch {
        throw new Error("The server returned an unreadable response. Try again.");
      }
      if (!response.ok) {
        throw new Error(
          result.error?.message || "The chat request failed. Try again."
        );
      }
      const tokens = result.usage || {};
      const assistantMessage = {
        role: "assistant",
        content: result.reply || "",
        structuredData: result.structuredData || null,
        meta: {
          model: result.modelUsed || modelSelect.value,
          latencyMs: Number(result.latencyMs) || 0,
          promptTokens: Number(tokens.promptTokens) || 0,
          completionTokens: Number(tokens.completionTokens) || 0,
        },
      };
      messages.push(assistantMessage);
      usage = {
        promptTokens: Number(usage.promptTokens || 0) +
          Number(tokens.promptTokens || 0),
        completionTokens: Number(usage.completionTokens || 0) +
          Number(tokens.completionTokens || 0),
        totalTokens: Number(usage.totalTokens || 0) +
          Number(tokens.totalTokens || 0),
        estimatedCostUsd: Number(usage.estimatedCostUsd || 0) +
          Number(tokens.estimatedCostUsd || 0),
      };
      save();
      renderAll();
    } catch (error) {
      showError(error instanceof Error ? error.message : "The chat request failed.");
      renderAll();
    } finally {
      sending = false;
      sendButton.disabled = false;
      thinkingRow.classList.add("hidden");
      promptInput.focus();
    }
  }

  function resizePrompt() {
    promptInput.style.height = "auto";
    promptInput.style.height = Math.min(promptInput.scrollHeight, 170) + "px";
  }

  function exportMarkdown() {
    const output = ["# AI Chat Studio transcript", ""];
    for (const item of messages) {
      if (item.role === "user") {
        output.push("## You", "", item.content, "");
      } else {
        output.push("## Assistant", "");
        if (item.structuredData) {
          output.push(
            "Direct answer: " + item.structuredData.direct_answer,
            "",
            "Key points:",
            ...item.structuredData.key_points.map((point) => "- " + point),
            "",
            "Confidence: " + item.structuredData.confidence,
            "",
            "Follow-up: " + item.structuredData.follow_up_question,
            ""
          );
        } else {
          output.push(item.content, "");
        }
      }
    }
    const blob = new Blob([output.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement("a");
    anchor.href = url;
    anchor.download = "ai-chat-studio-transcript.md";
    anchor.click();
    URL.revokeObjectURL(url);
  }

  function closeMobileMenu() {
    sidebar.classList.remove("open");
    mobileOverlay.classList.add("hidden");
    $("#menu-toggle").setAttribute("aria-expanded", "false");
  }

  function initialize() {
    const storedSystem = localStorage.getItem(STORAGE.system);
    instructionInput.value = storedSystem || PRESETS.general;
    const provider = MODEL_OPTIONS[settings.provider] ? settings.provider : "groq";
    providerSelect.value = provider;
    updateModelOptions(settings.model);
    temperatureInput.value =
      settings.temperature !== undefined ? settings.temperature : 0.4;
    maxTokensInput.value = settings.maxTokens || 512;
    historyWindowInput.value = settings.historyWindow || 8;
    structuredInput.checked = Boolean(settings.structuredMode);
    updateRangeOutputs();
    loadKeyForProvider();
    renderAll();
  }

  providerSelect.addEventListener("change", () => {
    updateModelOptions();
    loadKeyForProvider();
    saveSettings();
  });
  modelSelect.addEventListener("change", saveSettings);
  apiKeyInput.addEventListener("input", saveKeyForProvider);
  instructionInput.addEventListener("input", () => {
    localStorage.setItem(STORAGE.system, instructionInput.value);
    if (presetSelect.value !== "custom") presetSelect.value = "custom";
  });
  presetSelect.addEventListener("change", () => {
    if (PRESETS[presetSelect.value]) {
      instructionInput.value = PRESETS[presetSelect.value];
      localStorage.setItem(STORAGE.system, instructionInput.value);
      if (presetSelect.value === "json") structuredInput.checked = true;
      saveSettings();
    }
  });
  for (const input of [temperatureInput, maxTokensInput, historyWindowInput]) {
    input.addEventListener("input", () => {
      updateRangeOutputs();
      saveSettings();
    });
  }
  structuredInput.addEventListener("change", saveSettings);
  promptInput.addEventListener("input", resizePrompt);
  promptInput.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey) {
      event.preventDefault();
      $("#chat-form").requestSubmit();
    }
  });
  $("#chat-form").addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(promptInput.value);
  });
  $("#clear-chat").addEventListener("click", () => {
    messages = [];
    usage = {
      promptTokens: 0,
      completionTokens: 0,
      totalTokens: 0,
      estimatedCostUsd: 0,
    };
    hideError();
    save();
    renderAll();
    promptInput.focus();
  });
  $("#export-chat").addEventListener("click", exportMarkdown);
  for (const button of document.querySelectorAll(".suggestion")) {
    button.addEventListener("click", () => {
      promptInput.value = button.dataset.prompt || "";
      resizePrompt();
      promptInput.focus();
    });
  }
  $("#menu-toggle").addEventListener("click", () => {
    const isOpen = sidebar.classList.toggle("open");
    mobileOverlay.classList.toggle("hidden", !isOpen);
    $("#menu-toggle").setAttribute("aria-expanded", String(isOpen));
  });
  mobileOverlay.addEventListener("click", closeMobileMenu);
  window.addEventListener("resize", () => {
    if (window.innerWidth > 760) closeMobileMenu();
  });

  initialize();
})();
