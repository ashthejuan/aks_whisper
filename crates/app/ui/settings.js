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
    checkDictionary();
    return a && b && c && d;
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

  /** The tray changed the rewrite mode: update only that control, keep other edits. */
  async function onConfigChanged(payload) {
    let mode = payload && payload.rewrite && payload.rewrite.mode;
    if (!mode) {
      try {
        const cfg = await invoke("get_config");
        mode = cfg && cfg.rewrite && cfg.rewrite.mode;
      } catch (_) {
        return; // the next Save or reload picks it up
      }
    }
    if (!mode || !saved) return;
    if (saving) pendingTrayMode = mode;
    else applyTrayMode(mode);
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
    saving = true;
    els.save.disabled = true;
    setMsg(els.saveMsg, "Saving…", "");
    try {
      const res = await invoke("save_config", { config: cfg });
      saved = cfg;
      dictText0 = dictText;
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
    updateSave();
  }

  init().catch((err) => setMsg(els.saveMsg, `Could not load settings: ${err}`, "error"));
})();
