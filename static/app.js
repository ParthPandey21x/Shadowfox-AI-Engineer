/* StudyForge AI — Frontend Controller */

(() => {
  "use strict";

  const MAX_INPUT_CHARS = 40000;

  const MODE_CONFIG = {
    summarize: {
      label: "Summarize Notes",
      buttonLabel: "Summarize Notes",
      inputLabel: "Study Notes or Passage",
      placeholder:
        "Paste lecture notes, textbook excerpts, or messy bullet points here...",
      minChars: 20,
      hint: "Minimum 20 characters",
      sampleQuestion: "",
      sampleContent: `Cellular respiration is the metabolic process cells use to convert glucose and oxygen into usable chemical energy (ATP).
1. Glycolysis happens in the cytoplasm, does not require oxygen (anaerobic), and splits one 6-carbon glucose into two 3-carbon pyruvate molecules, yielding a net gain of 2 ATP and 2 NADH.
2. Pyruvate Oxidation & Citric Acid (Krebs) Cycle occur in the mitochondrial matrix. Acetyl-CoA enters the cycle, releasing CO2 and generating 2 ATP, 6 NADH, and 2 FADH2 per glucose.
3. Oxidative Phosphorylation (Electron Transport Chain + Chemiosmosis) occurs across the inner mitochondrial membrane. NADH and FADH2 donate electrons, pumping H+ ions into the intermembrane space. Oxygen acts as the final electron acceptor, forming water. ATP synthase uses the proton gradient to produce ~28-34 ATP.`,
      options: [
        {
          key: "style",
          label: "Summary Format",
          choices: [
            { value: "detailed", label: "Detailed Study Sheet" },
            { value: "brief", label: "Quick Bullet Brief" },
            { value: "cornell", label: "Cornell-Style Notes" },
          ],
          defaultValue: "detailed",
        },
      ],
    },
    quiz: {
      label: "Quiz Generator",
      buttonLabel: "Generate Practice Quiz",
      inputLabel: "Notes or Topic Material",
      placeholder:
        "Paste study notes or describe a unit/topic to generate practice questions...",
      minChars: 20,
      hint: "Minimum 20 characters",
      sampleQuestion: "",
      sampleContent: `HTTP vs HTTPS & TLS Handshake Basics:
- HTTP sends requests and responses in plaintext over TCP (typically port 80), leaving traffic readable to network eavesdroppers.
- HTTPS wraps HTTP inside TLS (typically port 443), providing encryption, data integrity, and server authentication.
- During a TLS handshake, the server presents a digital certificate signed by a trusted Certificate Authority (CA).
- Asymmetric cryptography (public/private keys) is used during the handshake to authenticate the server and agree on a shared session key.
- Symmetric encryption (such as AES-GCM) is then used for the bulk HTTP data transfer because it is much faster than asymmetric encryption.`,
      options: [
        {
          key: "questionType",
          label: "Question Type",
          choices: [
            { value: "mcq", label: "Multiple Choice (MCQ)" },
            { value: "short", label: "Short Answer" },
            { value: "mixed", label: "Mixed (MCQ + Short)" },
          ],
          defaultValue: "mcq",
        },
        {
          key: "difficulty",
          label: "Difficulty",
          choices: [
            { value: "beginner", label: "Beginner" },
            { value: "intermediate", label: "Intermediate" },
            { value: "exam", label: "Exam-Ready" },
          ],
          defaultValue: "intermediate",
        },
        {
          key: "count",
          label: "Questions",
          choices: [
            { value: "3", label: "3 Questions" },
            { value: "5", label: "5 Questions" },
            { value: "7", label: "7 Questions" },
            { value: "10", label: "10 Questions" },
          ],
          defaultValue: "5",
        },
      ],
    },
    improve: {
      label: "Answer Improver",
      buttonLabel: "Improve My Answer",
      inputLabel: "Your Draft Answer",
      placeholder:
        "Paste your rough or weak answer here to get feedback and a stronger rewrite...",
      minChars: 15,
      hint: "Minimum 15 characters",
      sampleQuestion:
        "Explain why indexes speed up database queries and mention one trade-off.",
      sampleContent:
        "Indexes make database queries faster because the database doesn't have to look at every single row in the table. It keeps things organized like the index in a book so searching is quick. The downside is it takes up extra memory or disk space.",
      options: [
        {
          key: "goal",
          label: "Improvement Focus",
          choices: [
            { value: "academic", label: "Academic / Exam Depth" },
            { value: "clarity", label: "Clarity & Flow" },
            { value: "concise", label: "Concise & Direct" },
          ],
          defaultValue: "academic",
        },
      ],
    },
    explain: {
      label: "Concept Explainer",
      buttonLabel: "Explain Concept",
      inputLabel: "Concept Name or Confusing Passage",
      placeholder:
        "Enter a topic (e.g. 'Recursion', 'Supply and Demand', 'Big-O Notation') or paste a confusing paragraph...",
      minChars: 2,
      hint: "Minimum 2 characters",
      sampleQuestion: "",
      sampleContent:
        "Dynamic Programming (memoization vs tabulation) and when to use it instead of plain recursion.",
      options: [
        {
          key: "level",
          label: "Explanation Depth",
          choices: [
            { value: "intro", label: "Intro / High School" },
            { value: "eli5", label: "ELI5 / Intuitive" },
            { value: "university", label: "University / Rigorous" },
          ],
          defaultValue: "intro",
        },
      ],
    },
  };

  const FALLBACK_MODELS = {
    gemini: [
      { id: "gemini-3.5-flash-lite", label: "Gemini 3.5 Flash Lite (Fast & Reliable Default)" },
      { id: "gemini-3.1-flash-lite", label: "Gemini 3.1 Flash Lite (Fast & Lightweight)" },
      { id: "gemini-3-flash-preview", label: "Gemini 3 Flash Preview (Balanced Reasoning)" },
      { id: "gemini-3.8-flash", label: "Gemini 3.8 Flash (High-Efficiency)" },
      { id: "gemini-3.7-flash", label: "Gemini 3.7 Flash" },
      { id: "gemini-3.6-flash", label: "Gemini 3.6 Flash" },
      { id: "gemini-3.5-flash", label: "Gemini 3.5 Flash" },
      { id: "gemini-3.1-pro-preview", label: "Gemini 3.1 Pro Preview (Deep Analysis)" },
      { id: "gemini-4-hydrogen", label: "Gemini 4 Hydrogen (Frontier Lightweight)" },
      { id: "gemini-4-neon", label: "Gemini 4 Neon (Fast Coding & Analysis)" },
      { id: "gemini-4-argon", label: "Gemini 4 Argon (Deep Multi-Step Study)" },
      { id: "gemini-4-carbon", label: "Gemini 4 Carbon (Frontier Flagship)" },
      { id: "gemini-flash-latest", label: "Gemini Flash Latest (Alias)" },
      { id: "gemini-pro-latest", label: "Gemini Pro Latest (Alias)" },
      { id: "gemma-4-31b-it", label: "Gemma 4 31B IT (Open Model)" },
      { id: "gemma-4-26b-a4b-it", label: "Gemma 4 26B A4B IT (Open Model)" },
    ],
  };

  const state = {
    mode: "summarize",
    provider: "gemini",
    modelsByProvider: {
      gemini: [...FALLBACK_MODELS.gemini],
    },
    envKeysPresent: { gemini: false },
    modeOptions: {
      summarize: { style: "detailed" },
      quiz: { questionType: "mcq", difficulty: "intermediate", count: "5" },
      improve: { goal: "academic" },
      explain: { level: "intro" },
    },
    isGenerating: false,
    lastResult: null,
    history: [],
    quizScore: { answered: 0, correct: 0, total: 0 },
  };

  const el = {
    protocolWarning: document.getElementById("protocolWarning"),
    keyStatusPill: document.getElementById("keyStatusPill"),
    keyStatusText: document.getElementById("keyStatusText"),
    toggleApiPanelBtn: document.getElementById("toggleApiPanelBtn"),
    toggleHistoryBtn: document.getElementById("toggleHistoryBtn"),
    historyCount: document.getElementById("historyCount"),
    apiPanel: document.getElementById("apiPanel"),
    autoFallbackCheckbox: document.getElementById("autoFallbackCheckbox"),
    rememberKeyCheckbox: document.getElementById("rememberKeyCheckbox"),
    apiKeyInput: document.getElementById("apiKeyInput"),
    toggleKeyVisibilityBtn: document.getElementById("toggleKeyVisibilityBtn"),
    modelSelect: document.getElementById("modelSelect"),
    verifyModelsBtn: document.getElementById("verifyModelsBtn"),
    extraModelRow: document.getElementById("extraModelRow"),
    customModelField: document.getElementById("customModelField"),
    customModelInput: document.getElementById("customModelInput"),
    apiFeedback: document.getElementById("apiFeedback"),
    modeTabs: Array.from(document.querySelectorAll(".mode-tab")),
    modeOptionsBar: document.getElementById("modeOptionsBar"),
    questionContextWrap: document.getElementById("questionContextWrap"),
    questionContextInput: document.getElementById("questionContextInput"),
    contentLabel: document.getElementById("contentLabel"),
    loadSampleBtn: document.getElementById("loadSampleBtn"),
    clearInputBtn: document.getElementById("clearInputBtn"),
    contentInput: document.getElementById("contentInput"),
    inputRequirementHint: document.getElementById("inputRequirementHint"),
    charCounter: document.getElementById("charCounter"),
    validationAlert: document.getElementById("validationAlert"),
    validationTitle: document.getElementById("validationTitle"),
    validationMessage: document.getElementById("validationMessage"),
    generateBtn: document.getElementById("generateBtn"),
    generateSpinner: document.getElementById("generateSpinner"),
    generateBtnLabel: document.getElementById("generateBtnLabel"),
    outputHeading: document.getElementById("outputHeading"),
    outputBadges: document.getElementById("outputBadges"),
    outputModeBadge: document.getElementById("outputModeBadge"),
    outputModelBadge: document.getElementById("outputModelBadge"),
    outputUsageBadge: document.getElementById("outputUsageBadge"),
    outputActions: document.getElementById("outputActions"),
    togglePromptBtn: document.getElementById("togglePromptBtn"),
    copyOutputBtn: document.getElementById("copyOutputBtn"),
    downloadOutputBtn: document.getElementById("downloadOutputBtn"),
    promptPreviewBox: document.getElementById("promptPreviewBox"),
    promptSystemPre: document.getElementById("promptSystemPre"),
    promptUserPre: document.getElementById("promptUserPre"),
    outputEmptyState: document.getElementById("outputEmptyState"),
    outputLoadingState: document.getElementById("outputLoadingState"),
    outputErrorState: document.getElementById("outputErrorState"),
    apiErrorCode: document.getElementById("apiErrorCode"),
    apiErrorMessage: document.getElementById("apiErrorMessage"),
    apiErrorHint: document.getElementById("apiErrorHint"),
    retryBtn: document.getElementById("retryBtn"),
    quizContainer: document.getElementById("quizContainer"),
    markdownOutput: document.getElementById("markdownOutput"),
    historyDrawer: document.getElementById("historyDrawer"),
    clearHistoryBtn: document.getElementById("clearHistoryBtn"),
    closeHistoryBtn: document.getElementById("closeHistoryBtn"),
    historyList: document.getElementById("historyList"),
  };

  function escapeHtml(text) {
    return String(text)
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;")
      .replace(/'/g, "&#39;");
  }

  function storageKeyForProvider(provider) {
    return `studyforge_api_key_${provider}`;
  }

  function loadStoredKey(provider) {
    try {
      const remembered = localStorage.getItem("studyforge_remember_key") === "true";
      el.rememberKeyCheckbox.checked = remembered;
      const fromLocal = localStorage.getItem(storageKeyForProvider(provider)) || "";
      const fromSession = sessionStorage.getItem(storageKeyForProvider(provider)) || "";
      return remembered ? fromLocal || fromSession : fromSession || fromLocal;
    } catch {
      return "";
    }
  }

  function persistKey(provider, keyValue) {
    try {
      const remember = el.rememberKeyCheckbox.checked;
      localStorage.setItem("studyforge_remember_key", remember ? "true" : "false");
      sessionStorage.setItem(storageKeyForProvider(provider), keyValue);
      if (remember && keyValue) {
        localStorage.setItem(storageKeyForProvider(provider), keyValue);
      } else {
        localStorage.removeItem(storageKeyForProvider(provider));
      }
    } catch {
      // Ignore storage quota / privacy mode failures gracefully
    }
  }

  function getActiveModelId() {
    if (el.modelSelect.value === "__custom__") {
      return el.customModelInput.value.trim();
    }
    return el.modelSelect.value;
  }

  function updateKeyStatusPill() {
    const keyVal = el.apiKeyInput.value.trim();
    const hasEnv = Boolean(state.envKeysPresent.gemini);
    if (keyVal.length >= 10) {
      el.keyStatusPill.className = "status-pill status-pill--ok";
      el.keyStatusText.textContent = "Gemini Key Ready";
      el.apiKeyInput.placeholder = "Paste your Gemini API key (or set GEMINI_API_KEY in .env)...";
    } else if (hasEnv && !keyVal) {
      el.keyStatusPill.className = "status-pill status-pill--ok";
      el.keyStatusText.textContent = ".env Key Ready";
      el.apiKeyInput.placeholder = "Loaded from .env / environment (paste here to override)";
    } else {
      el.keyStatusPill.className = "status-pill status-pill--warn";
      el.keyStatusText.textContent = "API Key Needed";
      el.apiKeyInput.placeholder = "Paste your Gemini API key (or set GEMINI_API_KEY in .env)...";
    }
  }

  function showApiFeedback(kind, message) {
    el.apiFeedback.textContent = message;
    el.apiFeedback.className = `inline-notice ${
      kind === "ok" ? "inline-notice--ok" : "inline-notice--error"
    }`;
    el.apiFeedback.classList.remove("hidden");
  }

  function hideApiFeedback() {
    el.apiFeedback.classList.add("hidden");
  }

  function renderModelOptions(preferredModelId = "") {
    const list = state.modelsByProvider[state.provider] || [];
    el.modelSelect.innerHTML = "";
    list.forEach((m) => {
      const opt = document.createElement("option");
      opt.value = m.id;
      opt.textContent = m.label || m.id;
      el.modelSelect.appendChild(opt);
    });

    const customOpt = document.createElement("option");
    customOpt.value = "__custom__";
    customOpt.textContent = "Custom Model ID...";
    el.modelSelect.appendChild(customOpt);

    if (preferredModelId && list.some((m) => m.id === preferredModelId)) {
      el.modelSelect.value = preferredModelId;
    } else if (list.length > 0) {
      el.modelSelect.value = list[0].id;
    }
    syncExtraModelRow();
  }

  function syncExtraModelRow() {
    const isCustomModel = el.modelSelect.value === "__custom__";
    el.customModelField.classList.toggle("hidden", !isCustomModel);
    el.extraModelRow.classList.toggle("hidden", !isCustomModel);
  }

  function renderModeUI() {
    const cfg = MODE_CONFIG[state.mode];
    el.modeTabs.forEach((tab) => {
      const isActive = tab.dataset.mode === state.mode;
      tab.classList.toggle("active", isActive);
      tab.setAttribute("aria-selected", isActive ? "true" : "false");
    });

    el.contentLabel.textContent = cfg.inputLabel;
    el.contentInput.placeholder = cfg.placeholder;
    el.inputRequirementHint.textContent = cfg.hint;
    el.generateBtnLabel.textContent = cfg.buttonLabel;
    el.questionContextWrap.classList.toggle("hidden", state.mode !== "improve");

    // Render mode-specific dropdowns
    el.modeOptionsBar.innerHTML = "";
    cfg.options.forEach((optDef) => {
      const group = document.createElement("div");
      group.className = "option-group";

      const label = document.createElement("label");
      const selectId = `opt_${state.mode}_${optDef.key}`;
      label.setAttribute("for", selectId);
      label.textContent = optDef.label;

      const select = document.createElement("select");
      select.id = selectId;
      optDef.choices.forEach((c) => {
        const optionEl = document.createElement("option");
        optionEl.value = c.value;
        optionEl.textContent = c.label;
        select.appendChild(optionEl);
      });
      select.value = state.modeOptions[state.mode][optDef.key] || optDef.defaultValue;
      select.addEventListener("change", () => {
        state.modeOptions[state.mode][optDef.key] = select.value;
      });

      group.appendChild(label);
      group.appendChild(select);
      el.modeOptionsBar.appendChild(group);
    });

    clearValidationError();
    updateCounters();
  }

  function updateCounters() {
    const text = el.contentInput.value;
    const trimmed = text.trim();
    const words = trimmed ? trimmed.split(/\s+/).length : 0;
    el.charCounter.textContent = `${words.toLocaleString()} words \u2022 ${text.length.toLocaleString()} / ${MAX_INPUT_CHARS.toLocaleString()} chars`;
  }

  function showValidationError(title, message, targetEl = null) {
    el.validationTitle.textContent = title;
    el.validationMessage.textContent = message;
    el.validationAlert.classList.remove("hidden");

    [el.apiKeyInput, el.contentInput, el.customModelInput].forEach((node) =>
      node.classList.remove("field-invalid")
    );

    if (targetEl) {
      targetEl.classList.add("field-invalid");
      targetEl.focus();
    }
  }

  function clearValidationError() {
    el.validationAlert.classList.add("hidden");
    [el.apiKeyInput, el.contentInput, el.customModelInput].forEach((node) =>
      node.classList.remove("field-invalid")
    );
  }

  function validateClientInput() {
    clearValidationError();
    const cfg = MODE_CONFIG[state.mode];
    const apiKey = el.apiKeyInput.value.trim();
    const hasEnvKey = Boolean(state.envKeysPresent.gemini);

    if (!apiKey && !hasEnvKey) {
      el.apiPanel.classList.remove("hidden");
      el.toggleApiPanelBtn.setAttribute("aria-expanded", "true");
      showValidationError(
        "Gemini API Key Required",
        "Set GEMINI_API_KEY in .env or paste your Gemini API key above before generating.",
        el.apiKeyInput
      );
      return false;
    }

    if (apiKey && (apiKey.length < 10 || /\s/.test(apiKey))) {
      el.apiPanel.classList.remove("hidden");
      showValidationError(
        "Invalid API Key Format",
        "Your API key looks incomplete or contains spaces. Please check and paste the full key.",
        el.apiKeyInput
      );
      return false;
    }

    const modelId = getActiveModelId();
    if (!modelId) {
      el.apiPanel.classList.remove("hidden");
      showValidationError(
        "Model ID Required",
        "Please select a Gemini model or enter a custom model ID.",
        el.customModelInput
      );
      return false;
    }

    const content = el.contentInput.value.trim();
    if (!content) {
      showValidationError(
        "Input Cannot Be Empty",
        `Please enter your ${cfg.inputLabel.toLowerCase()} before clicking "${cfg.buttonLabel}".`,
        el.contentInput
      );
      return false;
    }

    if (content.length < cfg.minChars) {
      showValidationError(
        "More Detail Needed",
        `Please enter at least ${cfg.minChars} characters for ${cfg.label} mode (currently ${content.length}).`,
        el.contentInput
      );
      return false;
    }

    if (content.length > MAX_INPUT_CHARS) {
      showValidationError(
        "Input Too Long",
        `Maximum input length is ${MAX_INPUT_CHARS.toLocaleString()} characters. Please shorten your text.`,
        el.contentInput
      );
      return false;
    }

    return true;
  }

  function setOutputVisibility(view) {
    el.outputEmptyState.classList.toggle("hidden", view !== "empty");
    el.outputLoadingState.classList.toggle("hidden", view !== "loading");
    el.outputErrorState.classList.toggle("hidden", view !== "error");
    el.quizContainer.classList.toggle("hidden", view !== "quiz");
    el.markdownOutput.classList.toggle("hidden", view !== "markdown");

    const hasResult = view === "quiz" || view === "markdown";
    el.outputBadges.classList.toggle("hidden", !hasResult);
    el.outputActions.classList.toggle("hidden", !hasResult);
    if (!hasResult) {
      el.promptPreviewBox.classList.add("hidden");
    }
  }

  function renderInlineMarkdown(escapedLine) {
    let out = escapedLine;
    out = out.replace(/`([^`]+)`/g, "<code>$1</code>");
    out = out.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    out = out.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    return out;
  }

  function markdownToSafeHtml(markdownText) {
    const normalized = String(markdownText || "").replace(/\r\n/g, "\n");
    const lines = normalized.split("\n");
    const htmlParts = [];
    let inCodeBlock = false;
    let codeLines = [];
    let listType = null;

    function closeList() {
      if (listType) {
        htmlParts.push(`</${listType}>`);
        listType = null;
      }
    }

    for (const rawLine of lines) {
      if (rawLine.trim().startsWith("```")) {
        closeList();
        if (!inCodeBlock) {
          inCodeBlock = true;
          codeLines = [];
        } else {
          htmlParts.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
          inCodeBlock = false;
          codeLines = [];
        }
        continue;
      }

      if (inCodeBlock) {
        codeLines.push(rawLine);
        continue;
      }

      const trimmed = rawLine.trim();
      if (!trimmed) {
        closeList();
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        closeList();
        const level = headingMatch[1].length;
        htmlParts.push(`<h${level}>${renderInlineMarkdown(escapeHtml(headingMatch[2]))}</h${level}>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*+]\s+(.+)$/);
      if (ulMatch) {
        if (listType !== "ul") {
          closeList();
          listType = "ul";
          htmlParts.push("<ul>");
        }
        htmlParts.push(`<li>${renderInlineMarkdown(escapeHtml(ulMatch[1]))}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+[.)]\s+(.+)$/);
      if (olMatch) {
        if (listType !== "ol") {
          closeList();
          listType = "ol";
          htmlParts.push("<ol>");
        }
        htmlParts.push(`<li>${renderInlineMarkdown(escapeHtml(olMatch[1]))}</li>`);
        continue;
      }

      closeList();
      htmlParts.push(`<p>${renderInlineMarkdown(escapeHtml(trimmed))}</p>`);
    }

    closeList();
    if (inCodeBlock && codeLines.length) {
      htmlParts.push(`<pre><code>${escapeHtml(codeLines.join("\n"))}</code></pre>`);
    }

    return htmlParts.join("\n");
  }

  function renderQuiz(quizData) {
    el.quizContainer.innerHTML = "";
    const mcqTotal = quizData.questions.filter((q) => q.type === "mcq" && q.options.length > 0).length;
    state.quizScore = { answered: 0, correct: 0, total: mcqTotal };

    const headerBar = document.createElement("div");
    headerBar.className = "quiz-header-bar";

    const titleEl = document.createElement("h3");
    titleEl.className = "quiz-title";
    titleEl.textContent = quizData.title || "Practice Quiz";

    const scoreEl = document.createElement("div");
    scoreEl.className = "quiz-score";
    const updateScoreDisplay = () => {
      if (state.quizScore.total > 0) {
        scoreEl.textContent = `MCQ Score: ${state.quizScore.correct} / ${state.quizScore.total} (${state.quizScore.answered} answered)`;
      } else {
        scoreEl.textContent = `${quizData.questions.length} Short-Answer Questions`;
      }
    };
    updateScoreDisplay();

    headerBar.appendChild(titleEl);
    headerBar.appendChild(scoreEl);
    el.quizContainer.appendChild(headerBar);

    quizData.questions.forEach((q, idx) => {
      const card = document.createElement("div");
      card.className = "quiz-card";

      const qTitle = document.createElement("p");
      qTitle.className = "quiz-question";
      qTitle.textContent = `${idx + 1}. ${q.question}`;
      card.appendChild(qTitle);

      const explainBox = document.createElement("div");
      explainBox.className = "quiz-explanation hidden";
      const answerStrong = document.createElement("strong");
      answerStrong.textContent = `Answer: ${q.answer}`;
      explainBox.appendChild(answerStrong);
      if (q.explanation) {
        const expP = document.createElement("div");
        expP.style.marginTop = "4px";
        expP.textContent = q.explanation;
        explainBox.appendChild(expP);
      }

      if (q.type === "mcq" && q.options.length > 0) {
        const optsWrap = document.createElement("div");
        optsWrap.className = "quiz-options";
        let answered = false;

        q.options.forEach((optText, optIndex) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "quiz-option-btn";
          const letter = String.fromCharCode(65 + optIndex);
          btn.textContent = `${letter}. ${optText}`;

          btn.addEventListener("click", () => {
            if (answered) return;
            answered = true;
            state.quizScore.answered += 1;

            const normalizedOpt = optText.trim().toLowerCase();
            const normalizedAns = q.answer.trim().toLowerCase();
            const isCorrect =
              normalizedOpt === normalizedAns ||
              normalizedAns === letter.toLowerCase() ||
              normalizedAns.startsWith(`${letter.toLowerCase()}.`);

            if (isCorrect) {
              btn.classList.add("is-correct");
              state.quizScore.correct += 1;
            } else {
              btn.classList.add("is-wrong");
              Array.from(optsWrap.children).forEach((childBtn, cIdx) => {
                const cText = q.options[cIdx].trim().toLowerCase();
                const cLetter = String.fromCharCode(65 + cIdx).toLowerCase();
                if (
                  cText === normalizedAns ||
                  normalizedAns === cLetter ||
                  normalizedAns.startsWith(`${cLetter}.`)
                ) {
                  childBtn.classList.add("is-correct");
                }
              });
            }

            Array.from(optsWrap.children).forEach((b) => {
              b.disabled = true;
            });
            explainBox.classList.remove("hidden");
            updateScoreDisplay();
          });

          optsWrap.appendChild(btn);
        });

        card.appendChild(optsWrap);
      } else {
        const shortInput = document.createElement("textarea");
        shortInput.className = "quiz-short-input";
        shortInput.placeholder = "Type your practice answer here, then reveal the model answer...";
        card.appendChild(shortInput);

        const revealBtn = document.createElement("button");
        revealBtn.type = "button";
        revealBtn.className = "btn btn-secondary btn-xs";
        revealBtn.style.alignSelf = "flex-start";
        revealBtn.textContent = "Reveal Model Answer";
        revealBtn.addEventListener("click", () => {
          explainBox.classList.toggle("hidden");
          revealBtn.textContent = explainBox.classList.contains("hidden")
            ? "Reveal Model Answer"
            : "Hide Model Answer";
        });
        card.appendChild(revealBtn);
      }

      card.appendChild(explainBox);
      el.quizContainer.appendChild(card);
    });
  }

  function formatQuizAsMarkdown(quizData) {
    const lines = [`# ${quizData.title || "Practice Quiz"}`, ""];
    quizData.questions.forEach((q, i) => {
      lines.push(`### Question ${i + 1}: ${q.question}`);
      if (q.options && q.options.length) {
        q.options.forEach((opt, idx) => {
          lines.push(`- ${String.fromCharCode(65 + idx)}. ${opt}`);
        });
      }
      lines.push(`**Answer:** ${q.answer}`);
      if (q.explanation) {
        lines.push(`*Explanation:* ${q.explanation}`);
      }
      lines.push("");
    });
    return lines.join("\n");
  }

  function renderResult(result) {
    state.lastResult = result;
    el.outputHeading.textContent = result.modeLabel || "Study Output";
    el.outputModeBadge.textContent = result.modeLabel;
    el.outputModelBadge.textContent = result.fallbackFrom
      ? `${result.model} (fallback from ${result.fallbackFrom})`
      : `${result.model}`;

    if (result.usage && result.usage.totalTokens) {
      el.outputUsageBadge.textContent = `${result.usage.totalTokens.toLocaleString()} tokens`;
      el.outputUsageBadge.classList.remove("hidden");
    } else {
      el.outputUsageBadge.classList.add("hidden");
    }

    if (result.promptUsed) {
      el.promptSystemPre.textContent = result.promptUsed.systemInstruction || "";
      el.promptUserPre.textContent = result.promptUsed.userPrompt || "";
    }

    if (result.quizData && Array.isArray(result.quizData.questions)) {
      renderQuiz(result.quizData);
      setOutputVisibility("quiz");
    } else {
      el.markdownOutput.innerHTML = markdownToSafeHtml(result.outputText);
      setOutputVisibility("markdown");
    }
  }

  function renderHistoryDrawer() {
    el.historyCount.textContent = String(state.history.length);
    el.historyList.innerHTML = "";

    if (state.history.length === 0) {
      const p = document.createElement("p");
      p.className = "muted-text";
      p.textContent = "No generations yet in this session.";
      el.historyList.appendChild(p);
      return;
    }

    state.history.forEach((entry) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "history-item";

      const top = document.createElement("div");
      top.className = "history-item-top";
      top.innerHTML = `<span>${escapeHtml(entry.modeLabel)}</span><span>${escapeHtml(entry.timestamp)}</span>`;

      const preview = document.createElement("div");
      preview.className = "history-item-preview";
      preview.textContent = entry.inputPreview;

      btn.appendChild(top);
      btn.appendChild(preview);
      btn.addEventListener("click", () => {
        renderResult(entry.result);
        el.historyDrawer.classList.add("hidden");
        el.toggleHistoryBtn.setAttribute("aria-expanded", "false");
      });
      el.historyList.appendChild(btn);
    });
  }

  async function verifyAndLoadModels() {
    hideApiFeedback();
    const apiKey = el.apiKeyInput.value.trim();
    const hasEnv = Boolean(state.envKeysPresent[state.provider]);
    if (!apiKey && !hasEnv) {
      showApiFeedback("error", "Enter your API key first before verifying models.");
      el.apiKeyInput.focus();
      return;
    }

    const originalText = el.verifyModelsBtn.textContent;
    el.verifyModelsBtn.disabled = true;
    el.verifyModelsBtn.textContent = "Verifying...";

    try {
      const resp = await fetch("/api/models", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          provider: "gemini",
          apiKey,
          model: getActiveModelId() || FALLBACK_MODELS.gemini[0].id,
        }),
      });
      const data = await resp.json();
      if (!resp.ok || !data.ok) {
        const err = data.error || {};
        showApiFeedback(
          "error",
          `${err.message || "Failed to verify key."}${err.hint ? ` ${err.hint}` : ""}`
        );
        return;
      }

      if (Array.isArray(data.models) && data.models.length > 0) {
        const current = getActiveModelId();
        state.modelsByProvider.gemini = data.models;
        renderModelOptions(current);
        showApiFeedback(
          "ok",
          `Gemini API key verified! Loaded ${data.models.length} text study model(s).`
        );
      } else {
        showApiFeedback("ok", "Gemini API key verified!");
      }
    } catch {
      showApiFeedback(
        "error",
        "Could not reach the local StudyForge server. Make sure app.py is still running."
      );
    } finally {
      el.verifyModelsBtn.disabled = false;
      el.verifyModelsBtn.textContent = originalText;
    }
  }

  async function runGeneration() {
    if (state.isGenerating) return;
    if (!validateClientInput()) return;

    state.isGenerating = true;
    el.generateBtn.disabled = true;
    el.generateSpinner.classList.remove("hidden");
    el.generateBtnLabel.textContent = "Generating...";
    setOutputVisibility("loading");

    const payload = {
      mode: state.mode,
      provider: "gemini",
      model: getActiveModelId(),
      apiKey: el.apiKeyInput.value.trim(),
      autoFallback: el.autoFallbackCheckbox ? el.autoFallbackCheckbox.checked : true,
      content: el.contentInput.value.trim(),
      questionContext:
        state.mode === "improve" ? el.questionContextInput.value.trim() : "",
      options: state.modeOptions[state.mode],
    };

    try {
      const resp = await fetch("/api/generate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const data = await resp.json();

      if (!resp.ok || !data.ok) {
        const err = data.error || {};
        el.apiErrorCode.textContent = err.code || `Error (${resp.status})`;
        el.apiErrorMessage.textContent =
          err.message || "The AI request could not be completed.";
        el.apiErrorHint.textContent = err.hint || "";
        setOutputVisibility("error");
        return;
      }

      renderResult(data);
      state.history.unshift({
        modeLabel: data.modeLabel,
        timestamp: new Date().toLocaleTimeString([], {
          hour: "2-digit",
          minute: "2-digit",
        }),
        inputPreview: payload.content.slice(0, 72),
        result: data,
      });
      if (state.history.length > 20) {
        state.history.pop();
      }
      renderHistoryDrawer();
    } catch {
      el.apiErrorCode.textContent = "CONNECTION_ERROR";
      el.apiErrorMessage.textContent =
        "Lost connection to the StudyForge local server or timed out.";
      el.apiErrorHint.textContent =
        "Verify python app.py is running in your terminal and click Retry.";
      setOutputVisibility("error");
    } finally {
      state.isGenerating = false;
      el.generateBtn.disabled = false;
      el.generateSpinner.classList.add("hidden");
      el.generateBtnLabel.textContent = MODE_CONFIG[state.mode].buttonLabel;
    }
  }

  function getExportText() {
    if (!state.lastResult) return "";
    if (state.lastResult.quizData) {
      return formatQuizAsMarkdown(state.lastResult.quizData);
    }
    return state.lastResult.outputText || "";
  }

  function bindEvents() {
    el.toggleApiPanelBtn.addEventListener("click", () => {
      const hidden = el.apiPanel.classList.toggle("hidden");
      el.toggleApiPanelBtn.setAttribute("aria-expanded", hidden ? "false" : "true");
    });

    el.toggleHistoryBtn.addEventListener("click", () => {
      const hidden = el.historyDrawer.classList.toggle("hidden");
      el.toggleHistoryBtn.setAttribute("aria-expanded", hidden ? "false" : "true");
    });

    el.closeHistoryBtn.addEventListener("click", () => {
      el.historyDrawer.classList.add("hidden");
      el.toggleHistoryBtn.setAttribute("aria-expanded", "false");
    });

    el.clearHistoryBtn.addEventListener("click", () => {
      state.history = [];
      renderHistoryDrawer();
    });

    el.modelSelect.addEventListener("change", syncExtraModelRow);

    el.apiKeyInput.addEventListener("input", () => {
      persistKey(state.provider, el.apiKeyInput.value.trim());
      updateKeyStatusPill();
      clearValidationError();
    });

    el.rememberKeyCheckbox.addEventListener("change", () => {
      persistKey(state.provider, el.apiKeyInput.value.trim());
    });

    el.toggleKeyVisibilityBtn.addEventListener("click", () => {
      const isHidden = el.apiKeyInput.type === "password";
      el.apiKeyInput.type = isHidden ? "text" : "password";
      el.toggleKeyVisibilityBtn.textContent = isHidden ? "Hide" : "Show";
    });

    el.verifyModelsBtn.addEventListener("click", verifyAndLoadModels);

    el.modeTabs.forEach((tab) => {
      tab.addEventListener("click", () => {
        state.mode = tab.dataset.mode;
        renderModeUI();
      });
    });

    el.contentInput.addEventListener("input", () => {
      updateCounters();
      clearValidationError();
    });

    el.loadSampleBtn.addEventListener("click", () => {
      const cfg = MODE_CONFIG[state.mode];
      el.contentInput.value = cfg.sampleContent;
      el.questionContextInput.value = cfg.sampleQuestion || "";
      updateCounters();
      clearValidationError();
    });

    el.clearInputBtn.addEventListener("click", () => {
      el.contentInput.value = "";
      el.questionContextInput.value = "";
      updateCounters();
      clearValidationError();
      el.contentInput.focus();
    });

    el.generateBtn.addEventListener("click", runGeneration);
    el.retryBtn.addEventListener("click", runGeneration);

    // Ctrl+Enter shortcut in textarea
    el.contentInput.addEventListener("keydown", (e) => {
      if ((e.ctrlKey || e.metaKey) && e.key === "Enter") {
        e.preventDefault();
        runGeneration();
      }
    });

    el.togglePromptBtn.addEventListener("click", () => {
      el.promptPreviewBox.classList.toggle("hidden");
    });

    el.copyOutputBtn.addEventListener("click", async () => {
      const text = getExportText();
      if (!text) return;
      try {
        await navigator.clipboard.writeText(text);
        const orig = el.copyOutputBtn.textContent;
        el.copyOutputBtn.textContent = "Copied!";
        setTimeout(() => {
          el.copyOutputBtn.textContent = orig;
        }, 1600);
      } catch {
        // Fallback ignored if clipboard blocked
      }
    });

    el.downloadOutputBtn.addEventListener("click", () => {
      const text = getExportText();
      if (!text) return;
      const blob = new Blob([text], { type: "text/markdown;charset=utf-8" });
      const url = URL.createObjectURL(blob);
      const a = document.createElement("a");
      a.href = url;
      a.download = `studyforge-${state.mode}-${Date.now()}.md`;
      document.body.appendChild(a);
      a.click();
      a.remove();
      URL.revokeObjectURL(url);
    });
  }

  async function init() {
    if (window.location.protocol === "file:" && el.protocolWarning) {
      el.protocolWarning.classList.remove("hidden");
    }

    bindEvents();
    renderModeUI();
    renderModelOptions();
    setOutputVisibility("empty");

    try {
      const resp = await fetch("/api/health");
      if (resp.ok) {
        const health = await resp.json();
        if (health.defaultModels && health.defaultModels.gemini) {
          state.modelsByProvider.gemini = health.defaultModels.gemini;
        }
        if (health.envKeysPresent) {
          state.envKeysPresent = health.envKeysPresent;
        }
        renderModelOptions();
      }
    } catch {
      // Fall back silently to client default model list
    }

    el.apiKeyInput.value = loadStoredKey(state.provider);
    updateKeyStatusPill();

    if (el.apiKeyInput.value.trim() || state.envKeysPresent.gemini) {
      verifyAndLoadModels();
    }
  }

  init();
})();
