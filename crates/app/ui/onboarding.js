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

  function renderRow(li, state, os) {
    const [text, cls] = CHIP[state] || ["Unknown", ""];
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
    document.querySelectorAll(".perm").forEach((li) => renderRow(li, p[li.dataset.perm], p.os));
    $("secure-chip").hidden = !p.secure_input;

    const hookOk = p.hook_running;
    $("hook-dot").className = "dot " + (hookOk ? "is-ready" : "is-problem");
    $("hook-text").textContent = hookOk
      ? "Hotkey is listening."
      : mac
        ? "Hotkey needs Input Monitoring."
        : "Hotkey is not available.";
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
