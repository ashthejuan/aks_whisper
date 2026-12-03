// Settings window: load the config, edit it, validate inline, save (applied live by Rust).
"use strict";

(function () {
  const { invoke, listen, $, setMsg, dotClass, formatMs, isMac } = window.aks;

  let saved = null; // last saved config (full object, unknown fields preserved)
  let hotkeyValid = true;
  let hotkeyCheckSeq = 0;
  let languageValid = true;
  let languageCheckSeq = 0;
  let saving = false; // Save stays disabled until the in-flight save returns

  const els = {
    modelPath: $("model-path"),
    language: $("language"),
    useGpu: $("use-gpu"),
    hotkey: $("hotkey"),
    device: $("device"),
    keepOpen: $("keep-open"),
    minDuration: $("min-duration"),
    restoreDelay: $("restore-delay"),
    trailingSpace: $("trailing-space"),
    soundCues: $("sound-cues"),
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
    return a && b;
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
    const m = view.model;
    const st = $("model-status");
    if (m.state === "ready") setMsg(st, `Loaded ${m.name} in ${formatMs(m.load_ms)}.`, "ok");
    else if (m.state === "loading") setMsg(st, "Loading the model…", "");
    else if (m.state === "failed") setMsg(st, m.message, "error");
    else setMsg(st, "No model selected. Choose a file to start dictating.", "warn");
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
    saving = true;
    els.save.disabled = true;
    setMsg(els.saveMsg, "Saving…", "");
    try {
      const res = await invoke("save_config", { config: cfg });
      saved = cfg;
      if (res.warnings.length) setMsg(els.saveMsg, res.warnings.join(" "), "warn");
      else setMsg(els.saveMsg, "Saved", "");
    } catch (err) {
      setMsg(els.saveMsg, String(err), "error");
    } finally {
      saving = false;
    }
    updateSave();
  }

  // Models are managed by the model commands, not the settings form (interim UI).
  // Errors go to #model-add-msg, which renderStatus never overwrites.
  async function refreshModel() {
    try {
      const v = await invoke("list_models");
      const active = v.stt.find((e) => e.active);
      els.modelPath.value = active ? active.name : "";
      els.modelPath.title = active ? active.source : "";
    } catch (err) {
      setMsg($("model-add-msg"), String(err), "error");
    }
  }

  async function browse() {
    const msg = $("model-add-msg");
    try {
      const path = await invoke("pick_model_path", { directory: false });
      if (path) {
        setMsg(msg, "", "");
        await invoke("add_model", { input: path, role: "stt", activate: true });
        await refreshModel();
      }
    } catch (err) {
      setMsg(msg, String(err), "error");
    }
  }

  function onEdit() {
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
    $("browse").addEventListener("click", browse);
    $("record").addEventListener("click", () => (capture ? stopCapture() : startCapture()));
    $("open-permissions").addEventListener("click", () =>
      invoke("open_onboarding").catch(() => {}),
    );
    listen("status", renderStatus);
    listen("models-changed", refreshModel);
    refreshModel();
    updateSave();
  }

  init().catch((err) => setMsg(els.saveMsg, `Could not load settings: ${err}`, "error"));
})();
