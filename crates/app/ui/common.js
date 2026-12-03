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
  }

  /** Dot class for a status view (see `StatusView` in status.rs). */
  function dotClass(view) {
    const s = view.pipeline && view.pipeline.state;
    if (s === "recording") return "is-recording";
    if (s === "transcribing" || s === "inserting") return "is-busy";
    if (view.line === "Ready") return "is-ready";
    return "is-problem";
  }

  function formatMs(ms) {
    return ms >= 1000 ? (ms / 1000).toFixed(1) + " s" : ms + " ms";
  }

  const isMac = navigator.userAgent.includes("Mac");

  window.aks = { invoke, listen, $, setMsg, dotClass, formatMs, isMac };
})();
