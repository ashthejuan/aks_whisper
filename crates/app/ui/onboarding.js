// Onboarding / permissions window: show each permission's state, poll while open.
"use strict";

(function () {
  const { invoke, $, setMsg } = window.aks;
  const POLL_MS = 1500;

  const CHIP = {
    granted: ["Granted", "is-ok"],
    denied: ["Needed", "is-needed"],
    not_determined: ["Needed", "is-needed"],
    not_applicable: ["Not needed", ""],
  };

  function renderRow(li, state, os, optional) {
    let [text, cls] = CHIP[state] || ["Unknown", ""];
    if (optional && (state === "denied" || state === "not_determined")) {
      [text, cls] = ["Optional", ""];
    }
    const chip = li.querySelector("[data-chip]");
    chip.textContent = text;
    chip.className = "chip " + cls;
    const missing = state === "denied" || state === "not_determined";
    const name = li.dataset.perm;
    // macOS only prompts for the microphone once; after a denial only Settings can change it.
    const canPrompt = os === "macos" && missing && !(name === "microphone" && state === "denied");
    li.querySelector("[data-grant]").hidden = !canPrompt;
    li.querySelector("[data-open]").hidden = !(missing || (os === "windows" && name === "microphone"));
  }

  function render(p) {
    const mac = p.os === "macos";
    document.querySelectorAll("[data-mac-only]").forEach((el) => (el.hidden = !mac));
    document.querySelectorAll("[data-windows-only]").forEach((el) => (el.hidden = p.os !== "windows"));
    // Input Monitoring is only required for a single-modifier hotkey; with a combination
    // it only adds Escape-to-cancel.
    document.querySelectorAll(".perm").forEach((li) =>
      renderRow(li, p[li.dataset.perm], p.os, li.dataset.perm === "input_monitoring" && !p.needs_hook),
    );
    $("secure-chip").hidden = !p.secure_input;

    let dot, text;
    if (p.hook_running) {
      [dot, text] = ["is-ready", "Hotkey is listening."];
    } else if (!p.needs_hook) {
      [dot, text] = ["is-ready", mac
        ? "Shortcut ready. Input Monitoring is optional."
        : "Your shortcut works."];
    } else {
      [dot, text] = ["is-problem", mac
        ? "Your hotkey needs Input Monitoring."
        : "The hotkey could not start."];
    }
    $("hook-dot").className = "dot " + dot;
    $("hook-text").textContent = text;
  }

  async function refresh() {
    try {
      render(await invoke("permission_status"));
    } catch (err) {
      setMsg($("perm-msg"), String(err), "error");
    }
  }

  async function act(cmd, name) {
    setMsg($("perm-msg"), "", "");
    try {
      await invoke(cmd, { name });
    } catch (err) {
      setMsg($("perm-msg"), String(err), "error");
    }
    refresh();
  }

  function init() {
    document.querySelectorAll(".perm").forEach((li) => {
      const name = li.dataset.perm;
      li.querySelector("[data-grant]").addEventListener("click", () => act("request_permission", name));
      li.querySelector("[data-open]").addEventListener("click", () => act("open_permission_settings", name));
    });
    $("done").addEventListener("click", async () => {
      try {
        await invoke("finish_onboarding");
      } catch (err) {
        setMsg($("perm-msg"), String(err), "error");
      }
    });
    $("settings").addEventListener("click", () => invoke("open_settings").catch(() => {}));
    refresh();
    setInterval(refresh, POLL_MS);
  }

  init();
})();
