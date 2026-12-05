// Shared helpers for the settings and onboarding windows. Plain script (no build step).
"use strict";

(function () {
  const tauri = window.__TAURI__;

  /** Call a Rust command; rejects with the command's error string. */
  function invoke(cmd, args) {
    return tauri.core.invoke(cmd, args);
  }

  /** Subscribe to an app event; returns a promise of the unlisten function. */
  function listen(name, fn) {
    return tauri.event.listen(name, (e) => fn(e.payload));
  }

  function $(id) {
    return document.getElementById(id);
  }

  /** Set an inline message under a field. kind: "", "error", "warn" or "ok". */
  function setMsg(el, text, kind) {
    el.textContent = text || "";
    el.classList.remove("is-error", "is-warn", "is-ok");
    if (kind) el.classList.add("is-" + kind);
    // Errors interrupt (alert); progress and success are polite (status).
    if (el.hasAttribute("role")) el.setAttribute("role", kind === "error" ? "alert" : "status");
  }

  /** Dot class for a status view (see `StatusView` in status.rs). */
  function dotClass(view) {
    const s = view.pipeline && view.pipeline.state;
    if (s === "recording") return "is-recording";
    if (s === "transcribing" || s === "rewriting" || s === "inserting") return "is-busy";
    if (view.line === "Ready") return "is-ready";
    return "is-problem";
  }

  function formatMs(ms) {
    return ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : ms + " ms";
  }

  /** Human-readable byte size ("1.5 GB"). */
  function formatBytes(n) {
    if (typeof n !== "number" || !isFinite(n) || n < 0) return "";
    const units = ["B", "KB", "MB", "GB", "TB"];
    let i = 0;
    let v = n;
    while (v >= 1000 && i < units.length - 1) {
      v /= 1000;
      i += 1;
    }
    return (i === 0 || v >= 100 ? Math.round(v) : v.toFixed(1)) + " " + units[i];
  }

  const BACKEND_LABELS = {
    whisper_cpp: "Whisper",
    llama_server: "GGUF",
    sherpa_onnx: "ONNX",
    open_ai: "Remote",
  };

  function backendLabel(b) {
    return BACKEND_LABELS[b] || String(b || "Unknown");
  }

  /** Create an element. props: className, text, attrs{}; children appended. Text is never HTML. */
  function el(tag, props, children) {
    const e = document.createElement(tag);
    const p = props || {};
    if (p.className) e.className = p.className;
    if (p.text != null) e.textContent = p.text;
    if (p.attrs) for (const k of Object.keys(p.attrs)) e.setAttribute(k, p.attrs[k]);
    for (const c of children || []) if (c) e.append(c);
    return e;
  }

  /** Progress text for a download event: "42% · 120 MB of 600 MB". */
  function progressText(ev) {
    const done = formatBytes(ev.downloaded);
    if (ev.total) {
      const pct = Math.min(100, Math.floor((ev.downloaded / ev.total) * 100));
      return `${pct}% · ${done} of ${formatBytes(ev.total)}`;
    }
    return done;
  }

  /** Subscribe without letting a missing event bridge raise an unhandled rejection. */
  function safeListen(name, fn) {
    try {
      listen(name, fn).catch(() => {});
    } catch (_) {
      /* no event bridge (e.g. a static preview) */
    }
  }

  /** Window-level model drag/drop. onDrag(state, x, y); onDrop(paths, x, y). */
  function onModelDrop(onDrag, onDrop) {
    safeListen("model-drag", (p) => onDrag(p && p.state, p && p.x, p && p.y));
    safeListen("model-drop", (p) => onDrop((p && p.paths) || [], p && p.x, p && p.y));
  }

  const isMac = navigator.userAgent.includes("Mac");

  window.aks = {
    invoke, listen, safeListen, $, setMsg, dotClass, formatMs, isMac,
    formatBytes, backendLabel, el, progressText, onModelDrop,
  };
})();
