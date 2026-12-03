// Onboarding / permissions window: show each permission's state, poll while open.
"use strict";

(function () {
  const { invoke, $, setMsg, el, formatBytes, backendLabel, progressText, safeListen, onModelDrop } = window.aks;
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
    renderModelStep(!!p.has_speech_model);
  }

  // ---------- first-run speech model step ----------

  let stepSeen = false; // once shown, stay visible (as "ready") instead of vanishing
  let hasModel = false;
  let defaults = [];
  const jobs = {};
  let sttDefault = null;
  let llmDefault = null;

  function renderModelStep(has) {
    hasModel = has;
    if (!has && !stepSeen) {
      stepSeen = true;
      loadModelData();
    }
    $("model-step").hidden = !stepSeen;
    if (!stepSeen) return;
    const chip = $("model-chip");
    chip.textContent = has ? "Ready" : "Needed";
    chip.className = "chip " + (has ? "is-ok" : "is-needed");
    $("model-lead").textContent = has
      ? "A speech model is active. You can add or change models any time in App settings."
      : "Dictation needs a speech model to turn your voice into text. You can finish setup without one, but nothing will be typed until one is ready.";
    $("model-existing").hidden = has;
  }

  let loadSeq = 0;

  async function loadModelData() {
    const seq = ++loadSeq;
    try {
      const fresh = await invoke("default_models");
      if (seq !== loadSeq) return;
      defaults = fresh;
      for (const d of defaults) if (d.job && !jobs[d.id]) jobs[d.id] = d.job;
      renderRec();
    } catch (err) {
      setMsg($("rec-msg"), String(err), "error");
    }
    loadScan();
  }

  function renderRec() {
    if (!defaults.length) return; // not loaded yet: leave the card as it is
    sttDefault = defaults.find((d) => d.role === "stt") || null;
    llmDefault = defaults.find((d) => d.role === "llm") || null;
    const running = defaults.filter((d) => jobs[d.id] && jobs[d.id].state === "running");
    const sttPending = !!sttDefault && !sttDefault.installed;
    $("rec-card").hidden = !(sttPending || running.length);
    if (!sttPending && !running.length) return;
    const stt = sttPending ? sttDefault : running[0];
    $("rec-name").textContent = sttPending ? sttDefault.name : "Rewrite model still downloading…";
    $("rec-meta").textContent = sttPending ? formatBytes(sttDefault.size) : running.map((d) => d.name).join(", ");
    const showLlm = sttPending && !!llmDefault && !llmDefault.installed;
    $("rec-llm-wrap").hidden = !showLlm;
    if (showLlm) {
      $("rec-llm-label").textContent = `Also download the rewrite model (${llmDefault.name}, ${formatBytes(llmDefault.size)})`;
    }
    const ev = jobs[stt.id];
    $("rec-start").hidden = !sttPending || running.length > 0;
    $("rec-start").textContent = ev && (ev.state === "failed" || ev.state === "cancelled") ? "Try again" : "Download recommended";
    $("rec-cancel").hidden = !running.length;
    const bar = $("rec-bar");
    bar.hidden = !running.length;
    const first = jobs[running.length ? running[0].id : stt.id];
    if (running.length && first && first.total) bar.value = Math.min(100, Math.floor((first.downloaded / first.total) * 100));
    else bar.removeAttribute("value");
    $("rec-text").textContent = running.map((d) => `${d.name}: ${progressText(jobs[d.id])}`).join(" · ");
    const failed = defaults.find((d) => jobs[d.id] && jobs[d.id].state === "failed");
    const cancelled = sttPending && ev && ev.state === "cancelled";
    if (running.length) setMsg($("rec-msg"), "", "");
    else if (failed) setMsg($("rec-msg"), `${failed.name}: ${jobs[failed.id].message || "the download failed."}`, "error");
    else if (cancelled) setMsg($("rec-msg"), "Cancelled. A partial file is kept and resumes next time.", "");
  }

  async function startRecommended() {
    if (!sttDefault) return;
    $("rec-start").disabled = true;
    setMsg($("rec-msg"), "", "");
    try {
      await invoke("start_download", { id: sttDefault.id, activate: true });
      if (llmDefault && !llmDefault.installed && $("rec-llm").checked) {
        await invoke("start_download", { id: llmDefault.id, activate: false });
      }
    } catch (err) {
      setMsg($("rec-msg"), String(err), "error");
    } finally {
      $("rec-start").disabled = false;
    }
  }

  async function cancelRecommended() {
    for (const d of [sttDefault, llmDefault]) {
      if (!d) continue;
      try {
        await invoke("cancel_download", { id: d.id });
      } catch (err) {
        setMsg($("rec-msg"), String(err), "error");
      }
    }
  }

  async function loadScan() {
    const list = $("scan-list");
    try {
      const found = await invoke("scan_models");
      list.textContent = "";
      found.sort((a, b) => (a.role === b.role ? a.name.localeCompare(b.name) : a.role === "stt" ? -1 : 1));
      if (!found.length) {
        list.append(el("li", { className: "model-empty", text: "No models found in the usual places." }));
      }
      for (const r of found) list.append(scanRow(r));
      setMsg($("scan-msg"), "", "");
    } catch (err) {
      setMsg($("scan-msg"), String(err), "error");
    }
  }

  function scanRow(r) {
    const meta = [r.role === "stt" ? "Speech" : "Rewrite"];
    if (r.size_bytes) meta.push(formatBytes(r.size_bytes));
    if (r.language) meta.push(r.language);
    const btn = el("button", {
      text: r.registered ? "Added" : "Add",
      attrs: { type: "button", "aria-label": `${r.registered ? "Added" : "Add"} ${r.name}` },
    });
    btn.disabled = r.registered;
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      setMsg($("scan-msg"), "", "");
      try {
        await invoke("add_model", { input: r.source, role: r.role, activate: r.role === "stt" });
        setMsg($("scan-msg"), `Added ${r.name}.`, "ok");
      } catch (err) {
        btn.disabled = false;
        setMsg($("scan-msg"), String(err), "error");
      }
      loadScan();
      refresh();
    });
    return el("li", { className: "scan-row" }, [
      el("div", { className: "model-main" }, [
        el("div", { className: "model-line" }, [
          el("span", { className: "model-name", text: r.name }),
          el("span", { className: "badge", text: backendLabel(r.backend) }),
        ]),
        el("div", { className: "model-meta", text: meta.join(" · ") }),
        el("div", { className: "model-meta", text: r.source }),
      ]),
      btn,
    ]);
  }

  let adding = false;

  async function addOwn(path) {
    if (adding) return;
    adding = true;
    $("pick-file").disabled = $("pick-dir").disabled = true;
    const msg = $("drop-msg");
    setMsg(msg, "Checking…", "");
    try {
      const d = await invoke("inspect_model", { input: path, role: "stt" });
      await invoke("add_model", { input: path, role: "stt", activate: true });
      setMsg(msg, `Added ${d.name} (${backendLabel(d.backend)}).`, "ok");
    } catch (err) {
      setMsg(msg, String(err), "error");
    } finally {
      adding = false;
      $("pick-file").disabled = $("pick-dir").disabled = false;
    }
    refresh();
    loadScan();
  }

  async function pick(directory) {
    try {
      const path = await invoke("pick_model_path", { directory });
      if (path) await addOwn(path);
    } catch (err) {
      setMsg($("drop-msg"), String(err), "error");
    }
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
    $("rec-start").addEventListener("click", startRecommended);
    $("rec-cancel").addEventListener("click", cancelRecommended);
    $("pick-file").addEventListener("click", () => pick(false));
    $("pick-dir").addEventListener("click", () => pick(true));
    safeListen("models-changed", () => {
      refresh();
      if (stepSeen) loadModelData();
    });
    safeListen("download", (ev) => {
      if (!ev || !ev.id) return;
      jobs[ev.id] = ev;
      renderRec();
    });
    onModelDrop(
      (state) => $("model-drop").classList.toggle("is-dragover", state === "enter" && !hasModel),
      (paths) => {
        $("model-drop").classList.remove("is-dragover");
        if (paths.length && stepSeen && !hasModel) addOwn(paths[0]);
      },
    );
    refresh();
    setInterval(refresh, POLL_MS);
  }

  init();
})();
