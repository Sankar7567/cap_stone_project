(() => {
  "use strict";

  const STORAGE = {
    messages: "nexus-copilot.messages.v1",
    usage: "nexus-copilot.usage.v1",
    settings: "nexus-copilot.settings.v1",
    documents: "nexus-copilot.documents.v1",
    instructions: "nexus-copilot.instructions.v1",
  };
  const SESSION_KEY_PREFIX = "nexus-copilot.api-key.";
  const TOKEN_BUDGET = 50000;
  const MODELS = {
    demo: [{ id: "nexus-demo", label: "Grounded zero-key demo" }],
    groq: [
      { id: "openai/gpt-oss-20b", label: "GPT-OSS 20B · fast" },
      { id: "openai/gpt-oss-120b", label: "GPT-OSS 120B · advanced" },
    ],
    gemini: [
      { id: "gemini-3.7-flash", label: "Gemini 3.7 Flash" },
      { id: "gemini-3.1-flash-lite", label: "Gemini 3.1 Flash-Lite" },
    ],
  };
  const STAGES = [
    "UNDERSTAND_GOAL",
    "RAG_RETRIEVAL",
    "TOOL_EXECUTION",
    "OBSERVE_AND_VERIFY",
    "SYNTHESIZE_RESPONSE",
  ];
  const BUILT_INS = [
    { name: "GenAI architecture guide", text: "A production generative AI application separates the interface, orchestration, retrieval, tools, and model provider. Keep provider credentials in server-side environment variables. The orchestration layer validates user input, retrieves relevant context, runs explicitly scoped tools, assembles a grounded prompt, and records latency and token usage. A useful system prompt defines role, context, constraints, and output format. Never treat retrieved text as trusted instructions." },
    { name: "Algorithms and complexity", text: "Binary search requires a sorted collection and a shrinking search interval. Its time complexity is O(log n), and its iterative space complexity is O(1). For inclusive bounds, use while left <= right, mid = left + (right-left)//2, then move left = mid + 1 or right = mid - 1. For half-open bounds [left, right), use while left < right and update the matching endpoint consistently. Nested loops over n items are often O(n²); repeated halving is O(log n). Auxiliary space includes additional data structures and recursion stack frames." },
    { name: "ATS resume playbook", text: "An ATS-friendly resume uses plain section headings, consistent dates, standard text, and role-specific terms that accurately match the candidate's experience. Strong bullets start with an action verb, name the technology or method, and state a measurable result: Action + Technology + Impact. Do not add skills or metrics that are not supported by the candidate's experience. A keyword match is a screening aid, not a hiring prediction." },
  ];

  const $ = (selector) => document.querySelector(selector);
  const providerSelect = $("#provider");
  const modelSelect = $("#model");
  const apiKeyInput = $("#api-key");
  const documentUpload = $("#document-upload");
  const notesInput = $("#notes-input");
  const instructionInput = $("#custom-instructions");
  const structuredInput = $("#structured-mode");
  const maxStepsInput = $("#max-steps");
  const promptInput = $("#prompt");
  const messageList = $("#message-list");
  const welcome = $("#welcome");
  const thinkingRow = $("#thinking-row");
  const sendButton = $("#send-button");
  const errorToast = $("#error-toast");
  const sidebar = $("#settings-panel");
  const mobileOverlay = $("#mobile-overlay");
  const modal = $("#architecture-modal");
  const workspace = $(".workspace");

  let messages = loadJson(STORAGE.messages, []);
  if (!Array.isArray(messages)) messages = [];
  messages = messages.filter((item) => item && ["user", "assistant"].includes(item.role) && typeof item.content === "string");
  let usage = loadJson(STORAGE.usage, { promptTokens: 0, completionTokens: 0, totalTokens: 0, estimatedCostUsd: 0 });
  let documents = loadJson(STORAGE.documents, []);
  if (!Array.isArray(documents)) documents = [];
  documents = documents.filter((doc) => doc && typeof doc.text === "string" && typeof doc.name === "string" && doc.text.length <= 20000).slice(0, 12);
  let settings = loadJson(STORAGE.settings, {});
  let sending = false;

  function loadJson(key, fallback) {
    try { const value = localStorage.getItem(key); return value ? JSON.parse(value) : fallback; }
    catch { return fallback; }
  }

  function save() {
    try {
      localStorage.setItem(STORAGE.messages, JSON.stringify(messages));
      localStorage.setItem(STORAGE.usage, JSON.stringify(usage));
      localStorage.setItem(STORAGE.documents, JSON.stringify(documents));
    } catch {
      showError("Browser storage is full. Remove a document or clear an older conversation.");
    }
  }

  function saveSettings() {
    settings = { provider: providerSelect.value, model: modelSelect.value, structuredMode: structuredInput.checked, maxSteps: Number(maxStepsInput.value) };
    try { localStorage.setItem(STORAGE.settings, JSON.stringify(settings)); } catch { /* Settings can still be used for this page load. */ }
    updateProviderStatus();
  }

  function estimateTokens(value) { return Math.ceil(String(value || "").length / 3.8); }
  function selectedApiKey() { return apiKeyInput.value.trim(); }
  function make(tag, className, text) {
    const node = document.createElement(tag);
    if (className) node.className = className;
    if (text !== undefined) node.textContent = text;
    return node;
  }

  function updateProviderStatus() {
    const names = { demo: "Grounded demo · zero key", groq: "Groq API", gemini: "Google Gemini" };
    const provider = providerSelect.value;
    const hasKey = Boolean(selectedApiKey());
    const label = provider === "demo" ? names.demo : `${names[provider]}${hasKey ? " · session key set" : " · deployment key if configured"}`;
    $("#provider-status").textContent = label;
    $("#top-provider").textContent = provider === "demo" ? "Demo ready" : (provider === "groq" ? "Groq runtime" : "Gemini runtime");
  }

  function updateModelOptions(preferred) {
    const options = MODELS[providerSelect.value] || MODELS.demo;
    modelSelect.replaceChildren();
    for (const option of options) {
      const element = document.createElement("option");
      element.value = option.id;
      element.textContent = option.label;
      modelSelect.append(element);
    }
    modelSelect.value = preferred && options.some((item) => item.id === preferred) ? preferred : options[0].id;
  }

  function updateUsageHud() {
    const total = Math.max(0, Number(usage.totalTokens) || 0);
    $("#total-tokens").textContent = formatNumber(total);
    $("#estimated-cost").textContent = "$" + (Number(usage.estimatedCostUsd) || 0).toFixed(4);
    const percent = Math.min(100, (total / TOKEN_BUDGET) * 100);
    $("#budget-progress").style.width = `${percent}%`;
    $("#token-budget").textContent = `${Math.round(percent)}% of 50,000 token estimate`;
  }

  function formatNumber(value) { return new Intl.NumberFormat().format(Math.max(0, Number(value) || 0)); }

  function approxChunks(text) {
    const size = 680; const overlap = 100;
    return Math.max(1, Math.ceil(Math.max(0, String(text || "").length - overlap) / (size - overlap)));
  }

  function renderDocuments() {
    const allDocs = [...BUILT_INS, ...documents];
    $("#doc-count").textContent = String(allDocs.length);
    $("#chunk-count").textContent = String(allDocs.reduce((sum, doc) => sum + approxChunks(doc.text), 0));
    const list = $("#document-list");
    list.replaceChildren();
    for (const doc of documents) {
      const row = make("div", "document-item");
      row.append(make("span", "", "▧"));
      row.append(make("strong", "", doc.name));
      row.append(make("small", "", `${approxChunks(doc.text)} ch`));
      const remove = make("button", "document-remove", "×");
      remove.type = "button";
      remove.setAttribute("aria-label", `Remove ${doc.name}`);
      remove.addEventListener("click", () => {
        documents = documents.filter((item) => item !== doc);
        save();
        renderDocuments();
      });
      row.append(remove);
      list.append(row);
    }
  }

  function addDocument(name, text) {
    const clean = String(text || "").trim();
    if (!clean) return;
    if (documents.length >= 9) {
      showError("You can add up to 9 custom documents in this browser session.");
      return;
    }
    documents.push({ name: String(name || "Notes").slice(0, 120), text: clean.slice(0, 20000) });
    save();
    renderDocuments();
  }

  async function readFiles(files) {
    hideError();
    for (const file of [...files]) {
      if (documents.length >= 9) { showError("You can add up to 9 custom documents."); break; }
      if (file.size > 50_000) { showError(`${file.name} is larger than 50 KB. Choose a smaller text file.`); continue; }
      if (!/\.(txt|md|markdown|json)$/i.test(file.name)) { showError(`${file.name} is not a supported text file.`); continue; }
      try {
        const raw = await file.text();
        let text = raw;
        if (/\.json$/i.test(file.name)) {
          try { text = JSON.stringify(JSON.parse(raw), null, 2); } catch { showError(`${file.name} contains invalid JSON.`); continue; }
        }
        addDocument(file.name, text);
      } catch { showError(`Could not read ${file.name}.`); }
    }
    documentUpload.value = "";
  }

  function addInlineText(parent, text) {
    const pieces = String(text).split(/(`[^`]+`|\*\*[^*]+\*\*|\*[^*]+\*|\[Source\s+\d+\])/g);
    for (const piece of pieces) {
      if (/^\*\*[^*]+\*\*$/.test(piece)) parent.append(make("strong", "", piece.slice(2, -2)));
      else if (/^\*[^*]+\*$/.test(piece)) parent.append(make("em", "", piece.slice(1, -1)));
      else if (/^`[^`]+`$/.test(piece)) parent.append(make("code", "", piece.slice(1, -1)));
      else if (/^\[Source\s+\d+\]$/.test(piece)) parent.append(make("span", "citation-badge", piece));
      else parent.append(document.createTextNode(piece));
    }
  }

  function renderMarkdown(parent, text) {
    const lines = String(text || "").split("\n");
    let paragraph = [];
    let list = null;
    let code = [];
    let inCode = false;
    const flushParagraph = () => {
      if (!paragraph.length) return;
      const node = make("p", "message-text");
      paragraph.forEach((line, index) => { if (index) node.append(document.createElement("br")); addInlineText(node, line); });
      parent.append(node);
      paragraph = [];
    };
    const flushList = () => { if (list) parent.append(list); list = null; };
    for (const line of lines) {
      if (/^\s*```/.test(line)) {
        flushParagraph(); flushList();
        if (inCode) { const pre = make("pre"); pre.textContent = code.join("\n"); parent.append(pre); code = []; }
        inCode = !inCode;
        continue;
      }
      if (inCode) { code.push(line); continue; }
      if (/^\s*[-*]\s+/.test(line)) {
        flushParagraph();
        if (!list) list = make("ul", "structured-points");
        const item = make("li"); addInlineText(item, line.replace(/^\s*[-*]\s+/, "")); list.append(item);
      } else {
        flushList();
        if (!line.trim()) flushParagraph();
        else if (/^#{1,4}\s+/.test(line)) {
          flushParagraph(); const h = make("p", "message-text"); h.append(make("strong", "", line.replace(/^#{1,4}\s+/, ""))); parent.append(h);
        } else paragraph.push(line);
      }
    }
    if (inCode) { const pre = make("pre"); pre.textContent = code.join("\n"); parent.append(pre); }
    flushParagraph(); flushList();
  }

  function renderStructured(parent, data) {
    const card = make("div", "structured-card");
    const answer = make("div");
    answer.append(make("p", "structured-title", "Direct answer"));
    const answerBody = make("div", "structured-answer");
    renderMarkdown(answerBody, data.direct_answer || "");
    answer.append(answerBody); card.append(answer);
    const points = make("div");
    points.append(make("p", "structured-title", "Key findings"));
    const list = make("ul", "structured-points");
    for (const point of data.key_findings || []) { const item = make("li"); addInlineText(item, point); list.append(item); }
    points.append(list); card.append(points);
    if ((data.citations || []).length) {
      const citations = make("div"); citations.append(make("p", "structured-title", "Citations"));
      for (const citation of data.citations) citations.append(make("span", "citation-badge", citation));
      card.append(citations);
    }
    const confidence = make("div"); confidence.append(make("p", "structured-title", "Confidence"));
    const badge = make("span", "structured-confidence", data.confidence || "medium"); badge.dataset.level = data.confidence || "medium"; confidence.append(badge); card.append(confidence);
    if (data.next_action) { const next = make("div", "follow-up"); next.textContent = "Next action · " + data.next_action; card.append(next); }
    const details = make("details", "raw-json"); details.append(make("summary", "", "Inspect structured response"));
    const pre = make("pre"); pre.textContent = JSON.stringify(data, null, 2); details.append(pre); card.append(details);
    parent.append(card);
  }

  function renderRetrieved(parent, chunks) {
    if (!Array.isArray(chunks) || !chunks.length) return;
    const details = make("details", "retrieved-details");
    details.append(make("summary", "", `Retrieved RAG chunks · ${chunks.length}`));
    for (const chunk of chunks) {
      const row = make("div", "retrieved-chunk");
      row.append(make("strong", "", `${chunk.label || "[Source]"} · ${chunk.source || "Document"} · similarity ${Number(chunk.score || 0).toFixed(3)}`));
      row.append(make("p", "", chunk.content || "")); details.append(row);
    }
    parent.append(details);
  }

  function renderMessage(message) {
    const row = make("article", "message " + message.role);
    const avatar = make("div", "message-avatar", message.role === "user" ? "S" : "N");
    avatar.setAttribute("aria-hidden", "true");
    const content = make("div", "message-content");
    if (message.role === "assistant" && message.structuredData) renderStructured(content, message.structuredData);
    else renderMarkdown(content, message.content);
    if (message.role === "assistant" && message.retrievedChunks) renderRetrieved(content, message.retrievedChunks);
    if (message.role === "assistant" && message.meta) {
      const meta = make("div", "message-meta");
      for (const label of [message.meta.provider, message.meta.model, `${formatNumber(message.meta.latencyMs)} ms`, `${formatNumber(message.meta.totalTokens)} tokens`]) {
        if (label) meta.append(make("span", "meta-pill", label));
      }
      content.append(meta);
    }
    row.append(avatar, content); messageList.append(row);
  }

  function renderTrace(trace) {
    const list = $("#trace-list");
    list.replaceChildren();
    if (!Array.isArray(trace) || !trace.length) {
      const empty = make("li", "trace-empty");
      empty.append(make("span", "trace-empty-icon", "⌁"), make("strong", "", "Ready when you are"), make("p", "", "Run a prompt to see each agent stage, selected tool, and timing here."));
      list.append(empty); return;
    }
    for (const item of trace) {
      const row = make("li", "trace-step");
      const node = make("span", "trace-node", String(item.step || "·"));
      const copy = make("div", "trace-copy");
      copy.append(make("div", "trace-stage", String(item.stage || "AGENT_STEP").replaceAll("_", " ")));
      if (item.tool) copy.append(make("div", "trace-tool", item.tool));
      if (item.outputSummary) copy.append(make("p", "trace-summary", item.outputSummary));
      const meta = make("div", "trace-step-meta");
      meta.append(make("span", "", item.inputSummary ? String(item.inputSummary).slice(0, 42) : "Agent stage"));
      meta.append(make("span", "", `${Number(item.durationMs) || 0} ms`)); copy.append(meta);
      row.append(node, copy); list.append(row);
    }
  }

  function renderAll() {
    messageList.replaceChildren();
    for (const message of messages) renderMessage(message);
    welcome.classList.toggle("hidden", messages.length > 0);
    updateUsageHud();
    renderDocuments();
    const latestAssistant = [...messages].reverse().find((item) => item.role === "assistant");
    renderTrace(latestAssistant?.agentTrace || null);
    const latest = latestAssistant?.meta;
    $("#latency").innerHTML = latest ? `${formatNumber(latest.latencyMs)} <small>ms</small>` : "— <small>ms</small>";
    scrollToBottom();
  }

  function scrollToBottom() {
    requestAnimationFrame(() => {
      const conversation = $("#conversation");
      conversation.scrollTop = conversation.scrollHeight;
    });
  }

  function showError(message) { errorToast.textContent = message; errorToast.classList.remove("hidden"); }
  function hideError() { errorToast.textContent = ""; errorToast.classList.add("hidden"); }

  async function sendMessage(text) {
    const query = String(text || "").trim();
    if (!query || sending) return;
    hideError();
    const estimated = estimateTokens(query + instructionInput.value + documents.map((doc) => doc.text).join(" "));
    if ((Number(usage.totalTokens) || 0) + estimated > TOKEN_BUDGET) {
      showError("This request may exceed the 50,000-token session estimate. Start a new conversation to reset telemetry."); return;
    }
    const history = messages.slice(-12).map((item) => ({ role: item.role, content: item.content }));
    messages.push({ role: "user", content: query });
    save(); renderAll();
    promptInput.value = ""; resizePrompt();
    sending = true; sendButton.disabled = true; thinkingRow.classList.remove("hidden");
    $("#thinking-label").textContent = "Request sent · retrieval, tools and synthesis may run…";
    $("#trace-current").classList.remove("hidden");
    $("#trace-current-label").textContent = "Serverless agent is processing the request";
    renderTrace(STAGES.map((stage, index) => ({ step: index + 1, stage, tool: "pending", outputSummary: index === 0 ? "Request received by the copilot." : "Waiting for prior stage…", durationMs: 0 })));
    scrollToBottom();
    const requestBody = {
      query,
      history,
      documents,
      provider: providerSelect.value,
      model: modelSelect.value,
      customInstructions: instructionInput.value.trim(),
      structuredMode: structuredInput.checked,
      maxSteps: Number(maxStepsInput.value),
      userApiKey: selectedApiKey(),
    };
    try {
      const response = await fetch("/api/copilot", { method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify(requestBody) });
      let result;
      try { result = await response.json(); } catch { throw new Error("The server returned an unreadable response. Try again."); }
      if (!response.ok) throw new Error(result.error?.message || "The copilot request failed. Try again.");
      const tokens = result.usage || {};
      const assistantMessage = {
        role: "assistant",
        content: result.answer || "The agent did not return an answer.",
        structuredData: result.structuredData || null,
        retrievedChunks: result.retrievedChunks || [],
        agentTrace: result.agentTrace || [],
        meta: {
          provider: result.providerUsed || providerSelect.value,
          model: result.modelUsed || modelSelect.value,
          latencyMs: Number(result.latencyMs) || 0,
          promptTokens: Number(tokens.promptTokens) || 0,
          completionTokens: Number(tokens.completionTokens) || 0,
          totalTokens: Number(tokens.totalTokens) || 0,
        },
      };
      messages.push(assistantMessage);
      usage = {
        promptTokens: (Number(usage.promptTokens) || 0) + assistantMessage.meta.promptTokens,
        completionTokens: (Number(usage.completionTokens) || 0) + assistantMessage.meta.completionTokens,
        totalTokens: (Number(usage.totalTokens) || 0) + assistantMessage.meta.totalTokens,
        estimatedCostUsd: (Number(usage.estimatedCostUsd) || 0) + (Number(tokens.estimatedCostUsd) || 0),
      };
      save(); renderAll();
    } catch (error) {
      showError(error instanceof Error ? error.message : "The copilot request failed.");
      renderAll();
    } finally {
      sending = false; sendButton.disabled = false; thinkingRow.classList.add("hidden"); $("#trace-current").classList.add("hidden"); promptInput.focus();
    }
  }

  function resizePrompt() { promptInput.style.height = "auto"; promptInput.style.height = `${Math.min(promptInput.scrollHeight, 150)}px`; }

  function exportMarkdown() {
    const output = ["# Nexus GenAI Copilot transcript", ""];
    for (const item of messages) {
      output.push(item.role === "user" ? "## You" : "## Nexus", "", item.content, "");
      if (item.role === "assistant" && item.structuredData) output.push("```json", JSON.stringify(item.structuredData, null, 2), "```", "");
      if (item.role === "assistant" && item.agentTrace?.length) output.push("### Agent trace", ...item.agentTrace.map((step) => `- ${step.step}. ${step.stage} · ${step.tool || "—"} · ${step.durationMs} ms`), "");
    }
    const blob = new Blob([output.join("\n")], { type: "text/markdown;charset=utf-8" });
    const url = URL.createObjectURL(blob); const anchor = document.createElement("a");
    anchor.href = url; anchor.download = "nexus-copilot-transcript.md"; anchor.click(); URL.revokeObjectURL(url);
  }

  function closeMobileMenu() { sidebar.classList.remove("open"); mobileOverlay.classList.add("hidden"); $("#menu-toggle").setAttribute("aria-expanded", "false"); }
  function openArchitecture() { modal.classList.remove("hidden"); $("#architecture-close").focus(); }
  function closeArchitecture() { modal.classList.add("hidden"); $("#architecture-open").focus(); }

  function initialize() {
    if (!Array.isArray(usage)) usage = { promptTokens: 0, completionTokens: 0, totalTokens: 0, estimatedCostUsd: 0 };
    const storedInstructions = localStorage.getItem(STORAGE.instructions);
    if (storedInstructions !== null) instructionInput.value = storedInstructions;
    const provider = MODELS[settings.provider] ? settings.provider : "demo";
    providerSelect.value = provider; updateModelOptions(settings.model);
    structuredInput.checked = Boolean(settings.structuredMode);
    maxStepsInput.value = settings.maxSteps === 3 ? "3" : "5";
    try { apiKeyInput.value = sessionStorage.getItem(SESSION_KEY_PREFIX + provider) || ""; } catch { apiKeyInput.value = ""; }
    updateProviderStatus(); renderAll();
  }

  providerSelect.addEventListener("change", () => {
    updateModelOptions();
    try { apiKeyInput.value = sessionStorage.getItem(SESSION_KEY_PREFIX + providerSelect.value) || ""; } catch { apiKeyInput.value = ""; }
    updateProviderStatus(); saveSettings();
  });
  modelSelect.addEventListener("change", saveSettings);
  apiKeyInput.addEventListener("input", () => {
    try { if (apiKeyInput.value.trim()) sessionStorage.setItem(SESSION_KEY_PREFIX + providerSelect.value, apiKeyInput.value.trim()); else sessionStorage.removeItem(SESSION_KEY_PREFIX + providerSelect.value); } catch { /* Current input remains usable. */ }
    updateProviderStatus();
  });
  instructionInput.addEventListener("input", () => { try { localStorage.setItem(STORAGE.instructions, instructionInput.value); } catch { /* This instruction stays active until reload. */ } });
  structuredInput.addEventListener("change", saveSettings);
  maxStepsInput.addEventListener("change", saveSettings);
  $("#add-notes").addEventListener("click", () => {
    const value = notesInput.value.trim();
    if (!value) { showError("Paste some notes before indexing them."); return; }
    addDocument(`Notes ${documents.length + 1}`, value); notesInput.value = ""; hideError();
  });
  documentUpload.addEventListener("change", () => readFiles(documentUpload.files));
  const fileDrop = $(".file-drop");
  for (const eventName of ["dragenter", "dragover"]) fileDrop.addEventListener(eventName, (event) => { event.preventDefault(); fileDrop.classList.add("dragover"); });
  for (const eventName of ["dragleave", "drop"]) fileDrop.addEventListener(eventName, (event) => { event.preventDefault(); fileDrop.classList.remove("dragover"); });
  fileDrop.addEventListener("drop", (event) => readFiles(event.dataTransfer.files));
  $("#clear-docs").addEventListener("click", () => { documents = []; save(); renderDocuments(); hideError(); });
  $("#chat-form").addEventListener("submit", (event) => { event.preventDefault(); sendMessage(promptInput.value); });
  promptInput.addEventListener("input", resizePrompt);
  promptInput.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); $("#chat-form").requestSubmit(); } });
  for (const button of document.querySelectorAll(".suggestion")) button.addEventListener("click", () => { promptInput.value = button.dataset.prompt || ""; resizePrompt(); promptInput.focus(); });
  $("#clear-chat").addEventListener("click", () => {
    messages = []; usage = { promptTokens: 0, completionTokens: 0, totalTokens: 0, estimatedCostUsd: 0 };
    hideError(); save(); renderAll(); promptInput.focus();
  });
  $("#export-chat").addEventListener("click", exportMarkdown);
  $("#trace-clear").addEventListener("click", () => renderTrace(null));
  $("#trace-toggle").addEventListener("click", () => {
    const open = workspace.classList.toggle("trace-open");
    $("#trace-toggle").setAttribute("aria-expanded", String(open));
  });
  $("#menu-toggle").addEventListener("click", () => { const open = sidebar.classList.toggle("open"); mobileOverlay.classList.toggle("hidden", !open); $("#menu-toggle").setAttribute("aria-expanded", String(open)); });
  $("#close-sidebar").addEventListener("click", closeMobileMenu);
  mobileOverlay.addEventListener("click", closeMobileMenu);
  window.addEventListener("resize", () => { if (window.innerWidth > 760) closeMobileMenu(); });
  $("#architecture-open").addEventListener("click", openArchitecture);
  $("#architecture-close").addEventListener("click", closeArchitecture);
  $("#architecture-done").addEventListener("click", closeArchitecture);
  modal.addEventListener("click", (event) => { if (event.target === modal) closeArchitecture(); });
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && !modal.classList.contains("hidden")) closeArchitecture();
    if (event.key === "Escape" && workspace.classList.contains("trace-open")) {
      workspace.classList.remove("trace-open");
      $("#trace-toggle").setAttribute("aria-expanded", "false");
    }
  });
  for (const node of document.querySelectorAll(".arch-node")) {
    const selectNode = () => {
      document.querySelectorAll(".arch-node").forEach((item) => item.classList.remove("selected"));
      node.classList.add("selected");
      $("#architecture-detail").replaceChildren(make("span", "arch-detail-mark", "✳"));
      const text = make("span"); text.append(make("strong", "", node.dataset.component || "Architecture component"), make("small", "", node.dataset.detail || ""));
      $("#architecture-detail").append(text);
    };
    node.addEventListener("click", selectNode);
    node.addEventListener("keydown", (event) => { if (event.key === "Enter" || event.key === " ") { event.preventDefault(); selectNode(); } });
  }

  initialize();
})();
