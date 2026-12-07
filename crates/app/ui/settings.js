// Settings window: load the config, edit it, validate inline, save (applied live by Rust).
"use strict";

(function () {
  const { invoke, listen, $, setMsg, dotClass, formatMs, isMac } = window.aks;

  let saved = null; // last saved config (full object, unknown fields preserved)
  let hotkeyValid = true;
  let hotkeyCheckSeq = 0;
  let languageValid = true;
  let languageCheckSeq = 0;
  let dictText0 = ""; // textarea text matching saved.rewrite.dictionary
  let wordsText0 = ""; // textarea text matching saved.vocabulary.words
  let vocabSeq = 0;
  let vocabTimer = null;
  let pendingTrayMode = null; // tray mode change that arrived while a save was in flight
  let saving = false; // Save stays disabled until the in-flight save returns

  const els = {
    language: $("language"),
    useGpu: $("use-gpu"),
    hotkey: $("hotkey"),
    device: $("device"),
    keepOpen: $("keep-open"),
    minDuration: $("min-duration"),
    restoreDelay: $("restore-delay"),
    trailingSpace: $("trailing-space"),
    soundCues: $("sound-cues"),
    soundVolume: $("sound-volume"),
    overlayEnabled: $("overlay-enabled"),
    vocabWords: $("vocab-words"),
    initialPrompt: $("initial-prompt"),
    appsEnabled: $("apps-enabled"),
    appsRules: $("apps-rules"),
    historyEnabled: $("history-enabled"),
    historyMax: $("history-max"),
    historyDays: $("history-days"),
    historyAudio: $("history-audio"),
    autostart: $("autostart"),
    autoCheck: $("auto-check"),
    rwBudget: $("rewrite-budget"),
    rwKeep: $("rewrite-keep"),
    rwGpu: $("rewrite-gpu"),
    rwFillers: $("rewrite-fillers"),
    rwDict: $("rewrite-dict"),
    save: $("save"),
    saveMsg: $("save-msg"),
  };

  // ---------- form <-> config ----------

  function radio(name) {
    const el = document.querySelector(`input[name="${name}"]:checked`);
    return el ? el.value : null;
  }

  function setRadio(name, value) {
    const el = document.querySelector(`input[name="${name}"][value="${value}"]`);
    if (el) el.checked = true;
  }

  const REWRITE_HINTS = {
    raw: "Basic cleanup only (fillers, spacing, capitals). No AI.",
    clean: "AI fixes grammar and false starts; keeps your words.",
    structured: "Like Clean, and may format lists or emails when the content calls for it.",
  };

  function showRewriteModeHint() {
    $("rewrite-mode-hint").textContent = REWRITE_HINTS[radio("rewrite-mode")] || "";
  }

  function formatDictionary(list) {
    return (Array.isArray(list) ? list : []).map((d) => `${d.from} => ${d.to}`).join("\n");
  }

  /** Parse "from => to" lines. Returns { entries, ignored: [line numbers and text] }. */
  function parseDictionary(text) {
    const entries = [];
    const ignored = [];
    text.split(/\r?\n/).forEach((line, i) => {
      if (line.trim() === "") return;
      const at = line.indexOf("=>");
      const from = at < 0 ? "" : line.slice(0, at).trim();
      const to = at < 0 ? "" : line.slice(at + 2).trim();
      if (at < 0 || from === "") ignored.push(`line ${i + 1}`);
      else entries.push({ from, to });
    });
    return { entries, ignored };
  }

  const VOCAB_MAX = 500; // VOCAB_PROMPT_MAX_CHARS in aks-core
  const MAX_WORDS = 200;
  const MAX_WORD_CHARS = 64;
  const MAX_RULES = 200;
  const MAX_APP_CHARS = 256;
  const CONTROL_CHARS = /[\u0000-\u001f\u007f-\u009f]/;

  function parseWords(text) {
    return text
      .split(/\r?\n/)
      .map((w) => w.trim())
      .filter((w) => w !== "");
  }

  // ---------- per-app rules ----------

  /** A rule row: app id input, mode select, remove button. Values are set as properties. */
  function addRuleRow(app, mode, focus) {
    const row = document.createElement("div");
    row.className = "rule-row";
    row.setAttribute("role", "listitem");
    const input = document.createElement("input");
    input.type = "text";
    input.className = "rule-app";
    input.value = app;
    input.spellcheck = false;
    input.autocomplete = "off";
    input.setAttribute("list", "apps-suggest");
    input.setAttribute("aria-label", "App id");
    input.placeholder = isMac ? "com.apple.Terminal" : "WindowsTerminal.exe";
    const select = document.createElement("select");
    select.className = "rule-mode";
    select.setAttribute("aria-label", "Mode");
    for (const [v, label] of [["raw", "Raw"], ["clean", "Clean"], ["structured", "Structured"]]) {
      const o = document.createElement("option");
      o.value = v;
      o.textContent = label;
      select.append(o);
    }
    select.value = mode;
    const remove = document.createElement("button");
    remove.type = "button";
    remove.className = "quiet";
    remove.textContent = "Remove";
    remove.addEventListener("click", () => {
      row.remove();
      renderRulesEmpty();
      onEdit();
    });
    row.append(input, select, remove);
    els.appsRules.append(row);
    renderRulesEmpty();
    if (focus) input.focus();
  }

  function renderRulesEmpty() {
    const existing = $("apps-rules-empty");
    const hasRows = els.appsRules.querySelector(".rule-row") !== null;
    if (hasRows && existing) existing.remove();
    if (!hasRows && !existing) {
      const p = document.createElement("p");
      p.id = "apps-rules-empty";
      p.className = "rules-empty";
      p.textContent = "No rules. Every app uses the rewrite mode above.";
      els.appsRules.append(p);
    }
  }

  function fillRules(rules) {
    els.appsRules.textContent = "";
    for (const r of rules || []) addRuleRow(r.app, r.mode, false);
    renderRulesEmpty();
  }

  /** Rules from the rows. Blank rows are ignored (a fresh "Add rule" row is not an edit). */
  function collectRules() {
    const out = [];
    els.appsRules.querySelectorAll(".rule-row").forEach((row) => {
      const app = row.querySelector(".rule-app").value.trim();
      if (app !== "") out.push({ app, mode: row.querySelector(".rule-mode").value });
    });
    return out;
  }

  function checkRules() {
    const rules = collectRules();
    let msg = "";
    let blank = 0;
    els.appsRules.querySelectorAll(".rule-row").forEach((row) => {
      const input = row.querySelector(".rule-app");
      const v = input.value.trim();
      let bad = false;
      if (v === "") blank += 1;
      else if (/\s/.test(v) || CONTROL_CHARS.test(v)) {
        bad = true;
        msg = "An app id cannot contain spaces.";
      } else if (v.length > MAX_APP_CHARS) {
        bad = true;
        msg = `An app id can have at most ${MAX_APP_CHARS} characters.`;
      }
      input.setAttribute("aria-invalid", bad ? "true" : "false");
    });
    if (!msg && rules.length > MAX_RULES) msg = `At most ${MAX_RULES} rules.`;
    if (msg) setMsg($("apps-msg"), msg, "error");
    else setMsg($("apps-msg"), blank ? "Blank rows are ignored." : "", blank ? "warn" : "");
    return !msg;
  }

  async function loadSuggestions() {
    try {
      const apps = await invoke("recent_apps");
      const list = $("apps-suggest");
      list.textContent = "";
      for (const a of apps) {
        const o = document.createElement("option");
        o.value = a;
        list.append(o);
      }
    } catch (_) {
      /* suggestions are optional */
    }
  }

  // ---------- vocabulary ----------

  function checkVocab(preview) {
    const words = parseWords(els.vocabWords.value);
    let msg = "";
    if (words.length > MAX_WORDS) msg = `At most ${MAX_WORDS} words.`;
    else if (words.some((w) => w.length > MAX_WORD_CHARS))
      msg = `A word can have at most ${MAX_WORD_CHARS} characters. Put one word or name per line.`;
    else if (words.some((w) => CONTROL_CHARS.test(w))) msg = "Words cannot contain control characters.";
    els.vocabWords.setAttribute("aria-invalid", msg ? "true" : "false");
    if (msg) {
      setMsg($("vocab-meter"), msg, "error");
      return false;
    }
    if (preview) schedulePreview(words);
    return true;
  }

  function schedulePreview(words) {
    clearTimeout(vocabTimer);
    vocabTimer = setTimeout(() => showPreview(words), 150);
  }

  async function showPreview(words) {
    const seq = ++vocabSeq;
    const meter = $("vocab-meter");
    try {
      const p = await invoke("vocab_preview", { initialPrompt: els.initialPrompt.value, words });
      if (seq !== vocabSeq) return;
      if (!p.prompt && words.length === 0) {
        setMsg(meter, "", "");
        return;
      }
      const dropped =
        p.dropped > 0
          ? ` · ${p.dropped} ${p.dropped === 1 ? "word doesn't" : "words don't"} fit`
          : "";
      setMsg(meter, `${p.chars} of ${VOCAB_MAX} characters${dropped}`, p.dropped > 0 ? "warn" : "");
    } catch (_) {
      if (seq === vocabSeq) setMsg(meter, "", "");
    }
  }

  function fill(cfg) {
    els.language.value = cfg.stt.language || "";
    els.useGpu.checked = !!cfg.stt.use_gpu;
    els.hotkey.value = cfg.hotkey.trigger || "";
    setRadio("mode", cfg.hotkey.mode);
    els.device.value = cfg.audio.device || "";
    els.keepOpen.checked = !!cfg.audio.keep_mic_open;
    els.minDuration.value = cfg.pipeline.min_duration_ms;
    setRadio("method", cfg.insertion.method);
    els.restoreDelay.value = cfg.insertion.restore_delay_ms;
    els.trailingSpace.checked = !!cfg.insertion.trailing_space;
    els.soundCues.checked = !!cfg.ui.sound_cues;
    els.soundVolume.value = cfg.ui.sound_volume != null ? cfg.ui.sound_volume : 35;
    const ov = cfg.ui.overlay || {};
    els.overlayEnabled.checked = ov.enabled !== false;
    setRadio("overlay-position", ov.position || "bottom_center");
    els.initialPrompt.value = cfg.stt.initial_prompt || "";
    wordsText0 = ((cfg.vocabulary && cfg.vocabulary.words) || []).join("\n");
    els.vocabWords.value = wordsText0;
    const ap = cfg.apps || {};
    els.appsEnabled.checked = ap.enabled !== false;
    fillRules(ap.rules);
    const h = cfg.history || {};
    els.historyEnabled.checked = h.enabled !== false;
    els.historyMax.value = h.max_entries != null ? h.max_entries : 100;
    els.historyDays.value = h.max_days != null ? h.max_days : 30;
    els.historyAudio.checked = !!h.keep_audio;
    els.autoCheck.checked = !cfg.updates || cfg.updates.auto_check !== false;
    syncDependents();
    const rw = cfg.rewrite || {};
    setRadio("rewrite-mode", rw.mode || "clean");
    els.rwBudget.value = rw.budget_ms != null ? rw.budget_ms : 2000;
    els.rwKeep.value = rw.keep_loaded_mins != null ? rw.keep_loaded_mins : 10;
    els.rwGpu.checked = rw.use_gpu !== false;
    els.rwFillers.checked = rw.remove_fillers !== false;
    dictText0 = formatDictionary(rw.dictionary);
    els.rwDict.value = dictText0;
    showRewriteModeHint();
  }

  /** Dim and disable controls that depend on a checkbox. */
  function syncDependents() {
    const ov = els.overlayEnabled.checked;
    document.querySelectorAll('input[name="overlay-position"]').forEach((r) => (r.disabled = !ov));
    $("overlay-position-field").classList.toggle("is-off", !ov);
    els.soundVolume.disabled = !els.soundCues.checked;
    $("sound-volume-field").classList.toggle("is-off", !els.soundCues.checked);
    $("sound-volume-value").textContent = `${els.soundVolume.value}%`;
    els.soundVolume.setAttribute("aria-valuetext", `${els.soundVolume.value} percent`);
    const apps = els.appsEnabled.checked;
    $("apps-rules-field").classList.toggle("is-off", !apps);
    const h = els.historyEnabled.checked;
    for (const el of [els.historyMax, els.historyDays, els.historyAudio]) el.disabled = !h;
  }

  function collect() {
    const cfg = structuredClone(saved);
    // Empty means English, matching the placeholder (Rust normalises the same way).
    cfg.stt.language = els.language.value.trim().toLowerCase() || "en";
    cfg.stt.use_gpu = els.useGpu.checked;
    cfg.hotkey.trigger = els.hotkey.value.trim();
    cfg.hotkey.mode = radio("mode") || "push_to_talk";
    cfg.audio.device = els.device.value === "" ? null : els.device.value;
    cfg.audio.keep_mic_open = els.keepOpen.checked;
    cfg.pipeline.min_duration_ms = Number(els.minDuration.value);
    cfg.insertion.method = radio("method") || "paste";
    cfg.insertion.restore_delay_ms = Number(els.restoreDelay.value);
    cfg.insertion.trailing_space = els.trailingSpace.checked;
    cfg.ui.sound_cues = els.soundCues.checked;
    cfg.ui.sound_volume = Number(els.soundVolume.value);
    cfg.ui.overlay = Object.assign({}, cfg.ui.overlay, {
      enabled: els.overlayEnabled.checked,
      position: radio("overlay-position") || "bottom_center",
    });
    cfg.stt.initial_prompt = els.initialPrompt.value.trim();
    cfg.vocabulary = Object.assign({}, cfg.vocabulary, {
      // Untouched text keeps the saved words verbatim.
      words:
        els.vocabWords.value === wordsText0
          ? (saved.vocabulary && saved.vocabulary.words) || []
          : parseWords(els.vocabWords.value),
    });
    cfg.apps = Object.assign({}, cfg.apps, {
      enabled: els.appsEnabled.checked,
      rules: collectRules(),
    });
    cfg.history = Object.assign({}, cfg.history, {
      enabled: els.historyEnabled.checked,
      // While history is off the (unvalidated) limits are not edited: keep the saved ones.
      max_entries: els.historyEnabled.checked
        ? Number(els.historyMax.value)
        : saved.history?.max_entries ?? 100,
      max_days: els.historyEnabled.checked
        ? Number(els.historyDays.value)
        : saved.history?.max_days ?? 30,
      keep_audio: els.historyAudio.checked,
    });
    cfg.updates = Object.assign({}, cfg.updates, { auto_check: els.autoCheck.checked });
    // ctx_size and any other unknown rewrite fields are kept from `saved`.
    cfg.rewrite = Object.assign({}, cfg.rewrite, {
      mode: radio("rewrite-mode") || "raw",
      budget_ms: Number(els.rwBudget.value),
      keep_loaded_mins: Number(els.rwKeep.value),
      use_gpu: els.rwGpu.checked,
      remove_fillers: els.rwFillers.checked,
      // Untouched text keeps the saved entries verbatim (the text format is lossy).
      dictionary:
        els.rwDict.value === dictText0
          ? (saved.rewrite && saved.rewrite.dictionary) || []
          : parseDictionary(els.rwDict.value).entries,
    });
    return cfg;
  }

  function isDirty() {
    return saved !== null && JSON.stringify(collect()) !== JSON.stringify(saved);
  }

  // ---------- validation ----------

  function checkNumber(input, msgEl, max) {
    const v = input.value.trim();
    const n = Number(v);
    const ok = v !== "" && Number.isInteger(n) && n >= 0 && n <= max;
    input.setAttribute("aria-invalid", ok ? "false" : "true");
    setMsg(msgEl, ok ? "" : `Enter a whole number from 0 to ${max}.`, ok ? "" : "error");
    return ok;
  }

  function checkRange(input, msgEl, min, max) {
    const v = input.value.trim();
    const n = Number(v);
    const ok = v !== "" && Number.isInteger(n) && n >= min && n <= max;
    input.setAttribute("aria-invalid", ok ? "false" : "true");
    setMsg(msgEl, ok ? "" : `Enter a whole number from ${min} to ${max}.`, ok ? "" : "error");
    return ok;
  }

  function checkDictionary() {
    const { ignored } = parseDictionary(els.rwDict.value);
    setMsg(
      $("rewrite-dict-msg"),
      ignored.length ? `Ignored (needs "heard => written"): ${ignored.join(", ")}.` : "",
      ignored.length ? "warn" : "",
    );
  }

  async function checkHotkey() {
    const seq = ++hotkeyCheckSeq;
    const value = els.hotkey.value.trim();
    try {
      const res = await invoke("validate_hotkey", { hotkey: value, mode: radio("mode") });
      if (seq !== hotkeyCheckSeq) return;
      hotkeyValid = true;
      els.hotkey.setAttribute("aria-invalid", "false");
      setMsg($("hotkey-msg"), res.description, "");
    } catch (err) {
      if (seq !== hotkeyCheckSeq) return;
      hotkeyValid = false;
      els.hotkey.setAttribute("aria-invalid", "true");
      setMsg($("hotkey-msg"), String(err), "error");
    }
    updateSave();
  }

  async function checkLanguage() {
    const seq = ++languageCheckSeq;
    try {
      await invoke("validate_language", { language: els.language.value });
      if (seq !== languageCheckSeq) return;
      languageValid = true;
      els.language.setAttribute("aria-invalid", "false");
      setMsg($("language-msg"), "", "");
    } catch (err) {
      if (seq !== languageCheckSeq) return;
      languageValid = false;
      els.language.setAttribute("aria-invalid", "true");
      setMsg($("language-msg"), String(err), "error");
    }
    updateSave();
  }

  function numbersValid() {
    const a = checkNumber(els.minDuration, $("min-duration-msg"), 5000);
    const b = checkNumber(els.restoreDelay, $("restore-delay-msg"), 5000);
    const c = checkRange(els.rwBudget, $("rewrite-budget-msg"), 300, 10000);
    const d = checkRange(els.rwKeep, $("rewrite-keep-msg"), 0, 1440);
    // The history limits only matter (and only validate) while history is on.
    const hOn = els.historyEnabled.checked;
    const e = !hOn || checkRange(els.historyMax, $("history-max-msg"), 1, 1000);
    const f = !hOn || checkRange(els.historyDays, $("history-days-msg"), 0, 3650);
    checkDictionary();
    const g = checkVocab();
    const h = checkRules();
    return a && b && c && d && e && f && g && h;
  }

  function updateSave() {
    const valid = hotkeyValid && languageValid && numbersValid();
    els.save.disabled = saving || !(valid && isDirty());
  }

  // ---------- devices ----------

  async function loadDevices(selected) {
    const sel = els.device;
    sel.textContent = "";
    const def = document.createElement("option");
    def.value = "";
    sel.append(def);
    try {
      const res = await invoke("list_devices");
      def.textContent = res.default ? `System default (${res.default})` : "System default";
      for (const name of res.devices) {
        const o = document.createElement("option");
        o.value = name;
        o.textContent = name;
        sel.append(o);
      }
      setMsg($("device-msg"), "", "");
    } catch (err) {
      def.textContent = "System default";
      setMsg($("device-msg"), `Could not list devices: ${err}`, "warn");
    }
    if (selected && ![...sel.options].some((o) => o.value === selected)) {
      const o = document.createElement("option");
      o.value = selected;
      o.textContent = `${selected} (not connected)`;
      sel.append(o);
    }
    sel.value = selected || "";
  }

  // ---------- live status ----------

  function renderStatus(view) {
    const dot = $("status-dot");
    dot.className = "dot " + dotClass(view);
    $("status-text").textContent = view.line;
    $("status-meta").textContent = view.last
      ? `Last: ${formatMs(view.last.audio_ms)} of speech, ready in ${formatMs(view.last.total_ms)}`
      : "";
    window.aksModels.setStatus(view.model);
  }

  // ---------- rewrite status ----------

  const REWRITE_PILLS = {
    ready: ["Loaded", "is-ok"],
    starting: ["Loading…", "is-busy"],
    stopped: ["Sleeping (loads on next use)", ""],
    remote: ["Remote endpoint", "is-ok"],
    off: ["Off (Raw mode)", ""],
  };

  function lastText(last) {
    if (!last) return "";
    if (last.kind === "rewritten") return `Last: rewritten in ${formatMs(last.llm_ms || 0)}`;
    if (last.kind === "fallback") {
      const r = last.reason || {};
      const why = [r.kind && String(r.kind).replace(/_/g, " "), r.detail].filter(Boolean).join(": ");
      return `Last: pasted basic cleanup${why ? ` (${why})` : ""}`;
    }
    return "";
  }

  function setText(el, text) {
    if (el.textContent !== text) el.textContent = text;
  }

  function renderRewriteStatus(st) {
    const box = $("rw-status");
    if (!st) {
      box.hidden = true;
      return;
    }
    box.hidden = false;
    setText($("rw-model"), st.model || "No rewrite model — add one under Models");
    let [label, cls] = REWRITE_PILLS[st.state] || [null, ""];
    if (st.state === "no_model") {
      label = "";
    } else if (st.state === "failed" || st.state === "error") {
      label = st.message || "Error";
      cls = "is-needed";
    } else if (label === null) {
      label = st.message || String(st.state || "");
    }
    const pill = $("rw-pill");
    setText(pill, label);
    if (pill.title !== label) pill.title = label;
    pill.hidden = !label;
    const cn = "chip" + (cls ? " " + cls : "");
    if (pill.className !== cn) pill.className = cn;
    // In Raw mode the state stays "off" but a message can flag a broken model.
    const extra = st.state === "off" && st.message ? st.message : "";
    setText($("rw-last"), [extra, lastText(st.last)].filter(Boolean).join(" · "));
  }

  let rwTimer = null;
  let rwSeq = 0;
  let rwFailures = 0;
  let rwBroken = false; // command missing or repeatedly failing: stop polling for good

  async function pollRewrite() {
    if (rwBroken) return;
    const seq = ++rwSeq;
    try {
      const st = await invoke("rewrite_status");
      if (seq !== rwSeq) return;
      rwFailures = 0;
      renderRewriteStatus(st);
    } catch (err) {
      if (seq !== rwSeq) return;
      rwFailures += 1;
      if (rwFailures >= 3 || /unknown command|not found|not allowed/i.test(String(err))) {
        rwBroken = true;
        stopRewritePolling();
        renderRewriteStatus(null);
      }
    }
  }

  function stopRewritePolling() {
    if (rwTimer !== null) clearInterval(rwTimer);
    rwTimer = null;
  }

  function startRewritePolling() {
    if (rwBroken || rwTimer !== null || document.hidden) return;
    pollRewrite();
    rwTimer = setInterval(pollRewrite, 2000);
  }

  function applyTrayMode(mode) {
    if (!saved) return;
    saved.rewrite = Object.assign({}, saved.rewrite, { mode });
    setRadio("rewrite-mode", mode);
    showRewriteModeHint();
    updateSave();
    pollRewrite();
  }

  /** The tray changed the rewrite mode or microphone: update only those controls, keep other edits. */
  async function onConfigChanged(payload) {
    let cfg = payload && payload.rewrite ? payload : null;
    if (!cfg) {
      try {
        cfg = await invoke("get_config");
      } catch (_) {
        return; // the next Save or reload picks it up
      }
    }
    if (!saved || !cfg) return;
    const mode = cfg.rewrite && cfg.rewrite.mode;
    if (mode) {
      if (saving) pendingTrayMode = mode;
      else applyTrayMode(mode);
    }
    if (cfg.audio) syncTrayDevice(cfg.audio.device || null);
  }

  /** A tray mic switch must not be undone by the next Save. Unsaved picker edits win. */
  function syncTrayDevice(device) {
    const old = (saved.audio && saved.audio.device) || null;
    if (device === old) return;
    const untouched = els.device.value === (old || "");
    saved.audio = Object.assign({}, saved.audio, { device });
    if (untouched) loadDevices(device).then(updateSave);
    else updateSave();
  }

  // ---------- shortcut recording ----------

  const MODIFIER_NAMES = {
    ControlLeft: "LeftCtrl",
    ControlRight: "RightCtrl",
    ShiftLeft: "LeftShift",
    ShiftRight: "RightShift",
    AltLeft: isMac ? "LeftOption" : "LeftAlt",
    AltRight: isMac ? "RightOption" : "RightAlt",
    MetaLeft: isMac ? "LeftCmd" : "LeftWin",
    MetaRight: isMac ? "RightCmd" : "RightWin",
    OSLeft: isMac ? "LeftCmd" : "LeftWin",
    OSRight: isMac ? "RightCmd" : "RightWin",
    Fn: "Fn",
  };

  const NAMED_KEYS = new Set([
    "Space", "Enter", "Tab", "Backspace", "Delete", "Insert", "Home", "End", "PageUp",
    "PageDown", "ArrowUp", "ArrowDown", "ArrowLeft", "ArrowRight", "Minus", "Equal",
    "BracketLeft", "BracketRight", "Backslash", "Semicolon", "Quote", "Comma", "Period",
    "Slash", "Backquote", "CapsLock", "PrintScreen", "ScrollLock", "Pause",
  ]);

  /** Accelerator key name for a KeyboardEvent.code, or null when unsupported. */
  function keyName(code) {
    let m = /^Key([A-Z])$/.exec(code);
    if (m) return m[1];
    m = /^Digit([0-9])$/.exec(code);
    if (m) return m[1];
    if (/^F([1-9]|1[0-9]|2[0-4])$/.test(code)) return code;
    if (/^Numpad/.test(code) || NAMED_KEYS.has(code)) return code;
    return null;
  }

  let capture = null;

  /** Max gap between the synthetic ControlLeft and AltRight that make up AltGr (ms). */
  const ALTGR_GAP_MS = 50;

  function startCapture() {
    capture = { held: new Set(), onlyModifier: null, ctrlDownAt: 0, altGr: false };
    const btn = $("record");
    btn.setAttribute("aria-pressed", "true");
    btn.textContent = "Press keys…";
    setMsg($("hotkey-msg"), "Hold a single modifier and release it, or press a combination. Escape cancels.", "");
    invoke("suspend_hotkeys", { suspended: true }).catch(() => {});
    window.addEventListener("keydown", onCaptureDown, true);
    window.addEventListener("keyup", onCaptureUp, true);
    window.addEventListener("blur", stopCapture);
  }

  function stopCapture() {
    if (!capture) return;
    capture = null;
    const btn = $("record");
    btn.setAttribute("aria-pressed", "false");
    btn.textContent = "Record shortcut";
    invoke("suspend_hotkeys", { suspended: false }).catch(() => {});
    window.removeEventListener("keydown", onCaptureDown, true);
    window.removeEventListener("keyup", onCaptureUp, true);
    window.removeEventListener("blur", stopCapture);
  }

  function finishCapture(value) {
    stopCapture();
    els.hotkey.value = value;
    checkHotkey();
  }

  function onCaptureDown(e) {
    e.preventDefault();
    e.stopPropagation();
    if (e.repeat || !capture) return;
    if (MODIFIER_NAMES[e.code]) {
      // AltGr (Windows/Linux layouts): ControlLeft immediately followed by AltRight.
      if (
        e.code === "AltRight" &&
        capture.held.size === 1 &&
        capture.held.has("ControlLeft") &&
        e.timeStamp - capture.ctrlDownAt < ALTGR_GAP_MS
      ) {
        capture.held = new Set(["AltRight"]);
        capture.onlyModifier = "AltRight";
        capture.altGr = true;
        return;
      }
      if (e.code === "ControlLeft") capture.ctrlDownAt = e.timeStamp;
      capture.onlyModifier = capture.held.size === 0 ? e.code : null;
      capture.held.add(e.code);
      return;
    }
    if (e.code === "Escape" && capture.held.size === 0) {
      stopCapture();
      checkHotkey();
      return;
    }
    const key = keyName(e.code);
    if (!key) {
      setMsg($("hotkey-msg"), `${e.code} can't be used in a shortcut.`, "error");
      return;
    }
    const mods = [];
    if (e.ctrlKey) mods.push("Ctrl");
    if (e.altKey) mods.push(isMac ? "Option" : "Alt");
    if (e.shiftKey) mods.push("Shift");
    if (e.metaKey) mods.push(isMac ? "Cmd" : "Super");
    finishCapture([...mods, key].join("+"));
  }

  function onCaptureUp(e) {
    e.preventDefault();
    e.stopPropagation();
    if (!capture) return;
    // The synthetic ControlLeft of AltGr is not part of the shortcut.
    if (capture.altGr && e.code === "ControlLeft") return;
    const wasOnly = capture.onlyModifier === e.code && capture.held.size === 1;
    capture.held.delete(e.code);
    if (wasOnly) finishCapture(MODIFIER_NAMES[e.code]);
  }

  // ---------- actions ----------

  async function save(e) {
    e.preventDefault();
    if (els.save.disabled || saving) return;
    const cfg = collect();
    const dictText = els.rwDict.value;
    const wordsText = els.vocabWords.value;
    saving = true;
    els.save.disabled = true;
    setMsg(els.saveMsg, "Saving…", "");
    try {
      const res = await invoke("save_config", { config: cfg });
      saved = cfg;
      dictText0 = dictText;
      wordsText0 = wordsText;
      if (res.warnings.length) setMsg(els.saveMsg, res.warnings.join(" "), "warn");
      else setMsg(els.saveMsg, "Saved", "");
    } catch (err) {
      setMsg(els.saveMsg, String(err), "error");
    } finally {
      saving = false;
    }
    if (pendingTrayMode) {
      // The tray (or this save) changed the mode while saving: the queued value may be
      // older than what was saved last, so ask for the saved mode.
      pendingTrayMode = null;
      try {
        const latest = await invoke("get_config");
        const mode = latest && latest.rewrite && latest.rewrite.mode;
        if (mode) applyTrayMode(mode);
      } catch (_) {
        // the next Save or reload picks it up
      }
    }
    updateSave();
  }

  function onEdit(e) {
    if (e && e.target && e.target.closest && e.target.closest("#models-chapter")) return;
    setMsg(els.saveMsg, "", "");
    updateSave();
  }

  // ---------- start at login (applies immediately; the OS registration is the truth) ----------

  async function loadAutostart() {
    try {
      els.autostart.checked = await invoke("get_autostart");
      els.autostart.disabled = false;
      setMsg($("autostart-msg"), "", "");
    } catch (err) {
      els.autostart.disabled = true;
      setMsg($("autostart-msg"), `Could not read the login setting: ${err}`, "warn");
    }
  }

  async function onAutostart() {
    const want = els.autostart.checked;
    const msg = $("autostart-msg");
    els.autostart.disabled = true;
    try {
      await invoke("set_autostart", { enabled: want });
      setMsg(msg, want ? "Will start at login" : "Will not start at login", "ok");
    } catch (err) {
      setMsg(msg, `Could not change it: ${err}`, "error");
    }
    // Show what the OS now says, not what was asked for.
    try {
      els.autostart.checked = await invoke("get_autostart");
    } catch (_) {
      els.autostart.checked = !want;
    }
    els.autostart.disabled = false;
  }

  async function init() {
    const [cfg, status] = await Promise.all([
      invoke("get_config"),
      invoke("pipeline_state"),
    ]);
    saved = cfg;
    await loadDevices(cfg.audio.device);
    fill(cfg);
    renderStatus(status);
    await checkHotkey();
    await checkLanguage();
    if (isMac) $("permissions-field").hidden = false;
    // Only macOS can set the cue volume (Windows follows the system sound volume).
    $("sound-volume-field").hidden = !isMac;
    loadSuggestions();
    loadAutostart();
    checkVocab(true);

    $("form").addEventListener("submit", save);
    $("form").addEventListener("input", onEdit);
    $("form").addEventListener("change", onEdit);
    els.hotkey.addEventListener("input", checkHotkey);
    els.language.addEventListener("input", checkLanguage);
    document.querySelectorAll('input[name="mode"]').forEach((r) =>
      r.addEventListener("change", checkHotkey),
    );
    $("record").addEventListener("click", () => (capture ? stopCapture() : startCapture()));
    $("open-permissions").addEventListener("click", () =>
      invoke("open_onboarding").catch(() => {}),
    );
    els.initialPrompt.addEventListener("input", () => checkVocab(true));
    els.vocabWords.addEventListener("input", () => checkVocab(true));
    [els.overlayEnabled, els.soundCues, els.soundVolume, els.appsEnabled, els.historyEnabled].forEach(
      (c) => c.addEventListener("input", syncDependents),
    );
    $("apps-add").addEventListener("click", () => {
      addRuleRow("", "raw", true);
      onEdit();
    });
    $("apps-reset").addEventListener("click", async () => {
      if (!confirm("Replace all rules with the built-in defaults?")) return;
      try {
        fillRules(await invoke("default_app_rules"));
        onEdit();
      } catch (err) {
        setMsg($("apps-msg"), String(err), "error");
      }
    });
    $("history-open").addEventListener("click", () => invoke("open_history").catch(() => {}));
    $("history-clear").addEventListener("click", async () => {
      const msg = $("history-clear-msg");
      if (!confirm("Delete all history, including any saved audio? This cannot be undone.")) return;
      try {
        await invoke("history_clear");
        setMsg(msg, "History cleared", "ok");
      } catch (err) {
        setMsg(msg, String(err), "error");
      }
    });
    els.autostart.addEventListener("change", onAutostart);
    $("export-logs").addEventListener("click", async () => {
      const msg = $("export-logs-msg");
      setMsg(msg, "", "");
      try {
        const path = await invoke("export_logs");
        if (path) setMsg(msg, `Saved to ${path}`, "ok");
      } catch (err) {
        setMsg(msg, String(err), "error");
      }
    });
    listen("status", renderStatus);
    window.aks.safeListen("config-changed", onConfigChanged);
    document.querySelectorAll('input[name="rewrite-mode"]').forEach((r) =>
      r.addEventListener("change", showRewriteModeHint),
    );
    document.addEventListener("visibilitychange", () =>
      document.hidden ? stopRewritePolling() : startRewritePolling(),
    );
    window.addEventListener("blur", stopRewritePolling);
    window.addEventListener("focus", startRewritePolling);
    startRewritePolling();
    window.aksModels.init().catch(() => {});
    window.aksAbout.init().catch(() => {});
    updateSave();
  }

  init().catch((err) => setMsg(els.saveMsg, `Could not load settings: ${err}`, "error"));
})();
