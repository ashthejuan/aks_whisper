// Settings "Models" chapter: one panel per role (speech / rewrite) with the model list,
// drop zone, "Add a server" form and default downloads. Every action goes through the
// app command contract (context/phases/phase-2-design.md) and applies immediately.
"use strict";

(function () {
  const { invoke, safeListen, el, formatBytes, backendLabel, progressText, onModelDrop, formatMs } =
    window.aks;

  const ROLES = {
    stt: {
      title: "Speech model",
      intro: "Turns your voice into text. Use a Whisper file, an ONNX folder, or a speech server.",
      dropHint: "A Whisper model (.bin) or an ONNX folder.",
      urlLabel: "Server URL",
      modelLabel: "Model on the server",
      modelHint: "Required. Test the connection to pick from the server's list.",
      privacy: "Your audio is sent only to this server. Nothing else leaves this computer.",
      useLabel: "Use this model now",
    },
    llm: {
      title: "Rewrite model",
      intro:
        "Used once AI rewriting arrives. You can choose one now. It is not loaded yet, and dictation does not depend on it.",
      dropHint: "A language model (.gguf).",
      urlLabel: "Server URL",
      modelLabel: "Model on the server",
      modelHint: "Optional. Leave it empty to use the server's default.",
      privacy: "Your transcript text is sent only to this server. Nothing else leaves this computer.",
      useLabel: "Use this model now",
    },
  };

  const panels = {};
  let lastStatus = null;
  let refreshSeq = 0;
  const jobs = {}; // catalog id -> last DownloadEvent

  function describe(d) {
    const bits = [backendLabel(d.backend), d.name];
    const extra = [];
    if (d.size_bytes) extra.push(formatBytes(d.size_bytes));
    if (d.language) extra.push(d.language);
    if (d.info) extra.push(d.info);
    return extra.length ? `${bits.join(" · ")} (${extra.join(", ")})` : bits.join(" · ");
  }

  function createPanel(role, mount) {
    const cfg = ROLES[role];
    const frag = document.getElementById("panel-tpl").content.cloneNode(true);
    const root = frag.querySelector(".panel");
    root.dataset.rolePanel = role;
    const ref = {};
    root.querySelectorAll("[data-ref]").forEach((n) => (ref[n.dataset.ref] = n));

    // Unique ids so labels bind to their controls.
    const bind = (labelKey, inputKey) => {
      const id = `${role}-${inputKey}`;
      ref[inputKey].id = id;
      ref[labelKey].setAttribute("for", id);
    };
    bind("url-label", "url");
    bind("key-label", "key");
    bind("rm-label", "rm-text");
    bind("to-label", "timeout");
    bind("srv-use-label", "srv-use");
    bind("pending-use-label", "pending-use");
    ref["rm-select"].id = `${role}-rm-select`;
    ref["rm-label"].id = `${role}-rm-label`;
    ref["rm-select"].setAttribute("aria-labelledby", ref["rm-label"].id);

    const titleId = `${role}-title`;
    ref.title.id = titleId;
    root.setAttribute("aria-labelledby", titleId);
    ref.title.textContent = cfg.title;
    ref.intro.textContent = cfg.intro;
    ref["drop-hint"].textContent = cfg.dropHint;
    ref["rm-hint"].textContent = cfg.modelHint;
    ref["srv-privacy"].textContent = cfg.privacy;
    ref["srv-use-label"].textContent = cfg.useLabel;
    ref["rm-label"].textContent = cfg.modelLabel;
    ref.drop.setAttribute("aria-label", `Add a ${cfg.title.toLowerCase()}`);
    ref.drop.setAttribute("role", "group");
    if (role === "llm") {
      ref["pick-dir"].hidden = true;
      ref["rm-text"].placeholder = "Server default";
      ref.status.hidden = true;
    } else {
      ref["rm-text"].placeholder = "e.g. whisper-1";
    }
    mount.append(frag);

    const state = {
      entries: [],
      defaults: [],
      confirmId: null,
      confirmDelete: false,
      editId: null,
      editDraft: null,
      pending: null, // { path }
      adding: false,
      testSeq: 0,
      cards: {}, // catalog id -> refs
    };

    const hasRegistered = () => state.entries.some((e) => !e.dev_default);

    function msg(key, text, kind) {
      window.aks.setMsg(ref[key], text, kind);
    }

    // ---------- list ----------

    async function setActive(id) {
      msg("list-msg", "", "");
      try {
        await invoke("set_active_model", { role, id });
      } catch (err) {
        msg("list-msg", String(err), "error");
      }
      refreshAll();
    }

    async function remove(entry) {
      msg("list-msg", "", "");
      const deleteFile = entry.downloaded && state.confirmDelete;
      state.confirmId = null;
      try {
        const res = await invoke("remove_model", { role, id: entry.id, deleteFile });
        const warns = (res && res.warnings) || [];
        if (warns.length) msg("list-msg", warns.join(" "), "warn");
        else if (res && res.file_deleted) msg("list-msg", `Removed ${entry.name} and deleted its file.`, "ok");
        else msg("list-msg", `Removed ${entry.name}.`, "ok");
      } catch (err) {
        msg("list-msg", String(err), "error");
      }
      refreshAll();
    }

    async function saveEdit(entry) {
      const draft = state.editDraft;
      if (!draft || draft.saving) return;
      const remoteModel = draft.model.trim();
      if (role === "stt" && !remoteModel) {
        draft.msg = "Enter or choose the model name on the server.";
        draft.msgKind = "error";
        renderList(`${entry.id}:edit-model`);
        return;
      }
      draft.saving = true;
      draft.msg = "";
      draft.msgKind = "";
      renderList(`${entry.id}:edit-save`);
      try {
        const key = draft.clearKey ? null : draft.key.trim() ? draft.key : null;
        await invoke("update_model", {
          role,
          id: entry.id,
          remoteModel: remoteModel || null,
          apiKey: key,
          clearApiKey: !!draft.clearKey,
        });
        state.editId = null;
        state.editDraft = null;
        msg("list-msg", `Updated ${entry.name}.`, "ok");
        refreshAll();
      } catch (err) {
        draft.saving = false;
        draft.msg = String(err);
        draft.msgKind = "error";
        renderList(`${entry.id}:edit-save`);
      }
    }

    async function fetchEditModels(entry) {
      const draft = state.editDraft;
      if (!draft || draft.fetching) return;
      draft.fetching = true;
      draft.msg = "Fetching models…";
      draft.msgKind = "";
      renderList(`${entry.id}:edit-fetch`);
      try {
        const key = draft.clearKey ? null : draft.key.trim() ? draft.key : null;
        const ids = await invoke("test_endpoint", {
          url: entry.source,
          apiKey: key,
          entryId: draft.clearKey ? null : entry.id,
        });
        if (state.editId !== entry.id || !state.editDraft) return;
        draft.fetching = false;
        if (Array.isArray(ids) && ids.length) {
          draft.fetched = ids;
          draft.msg = `Loaded ${ids.length} model${ids.length === 1 ? "" : "s"}. Pick or type one above.`;
          draft.msgKind = "ok";
        } else {
          draft.fetched = null;
          draft.msg = "Connected, but the server lists no models. Type the model name above.";
          draft.msgKind = "warn";
        }
        renderList(`${entry.id}:edit-model`);
      } catch (err) {
        if (state.editId !== entry.id || !state.editDraft) return;
        draft.fetching = false;
        draft.msg = String(err);
        draft.msgKind = "error";
        renderList(`${entry.id}:edit-fetch`);
      }
    }

    function renderEditBox(e) {
      const draft = state.editDraft;
      const modelId = `${role}-edit-model-${e.id}`;
      const listId = `${role}-edit-list-${e.id}`;
      const keyId = `${role}-edit-key-${e.id}`;
      const clearId = `${role}-edit-clear-${e.id}`;

      const modelInput = el("input", {
        attrs: {
          type: "text",
          id: modelId,
          placeholder: role === "llm" ? "Server default" : "e.g. whisper-1",
          autocomplete: "off",
          "data-key": `${e.id}:edit-model`,
        },
      });
      modelInput.value = draft.model;
      if (draft.fetched && draft.fetched.length) modelInput.setAttribute("list", listId);
      modelInput.addEventListener("input", () => (draft.model = modelInput.value));

      const datalist =
        draft.fetched && draft.fetched.length
          ? el(
              "datalist",
              { attrs: { id: listId } },
              draft.fetched.map((id) => el("option", { attrs: { value: id } })),
            )
          : null;

      const fetchBtn = el("button", {
        className: "quiet",
        text: draft.fetching ? "Fetching…" : "Fetch list",
        attrs: { type: "button", "data-key": `${e.id}:edit-fetch` },
      });
      fetchBtn.disabled = draft.fetching || draft.saving;
      fetchBtn.addEventListener("click", () => fetchEditModels(e));

      const keyInput = el("input", {
        attrs: {
          type: "password",
          id: keyId,
          placeholder: e.has_api_key ? "Leave blank to keep saved key" : "Optional",
          autocomplete: "off",
          "data-key": `${e.id}:edit-key`,
        },
      });
      keyInput.value = draft.key;
      keyInput.disabled = draft.clearKey || draft.saving;

      const warnEl = el("div", { className: "msg" });
      const syncWarn = () => {
        const w = !draft.clearKey && draft.key.trim() && isPlainHttpRemote(e.source);
        window.aks.setMsg(warnEl, w ? "This key will be sent unencrypted over http." : "", w ? "warn" : "");
      };
      syncWarn();
      keyInput.addEventListener("input", () => {
        draft.key = keyInput.value;
        syncWarn();
      });

      let clearRow = null;
      if (e.has_api_key) {
        const clearCb = el("input", {
          attrs: { type: "checkbox", id: clearId, "data-key": `${e.id}:edit-clear` },
        });
        clearCb.checked = draft.clearKey;
        clearCb.disabled = draft.saving;
        clearCb.addEventListener("change", () => {
          draft.clearKey = clearCb.checked;
          if (draft.clearKey) draft.key = "";
          keyInput.value = draft.key;
          keyInput.disabled = draft.clearKey || draft.saving;
          syncWarn();
        });
        clearRow = el("span", { className: "check inline" }, [
          clearCb,
          el("label", { text: "Remove saved key", attrs: { for: clearId } }),
        ]);
      }

      const msgEl = el("div", { className: "msg" });
      window.aks.setMsg(msgEl, draft.msg, draft.msgKind);

      const saveBtn = el("button", {
        text: draft.saving ? "Saving…" : "Save",
        attrs: { type: "button", "data-key": `${e.id}:edit-save` },
      });
      saveBtn.disabled = draft.saving;
      saveBtn.addEventListener("click", () => saveEdit(e));

      const cancelBtn = el("button", {
        className: "quiet",
        text: "Cancel",
        attrs: { type: "button", "data-key": `${e.id}:edit-cancel` },
      });
      cancelBtn.disabled = draft.saving;
      cancelBtn.addEventListener("click", () => {
        state.editId = null;
        state.editDraft = null;
        renderList(`${e.id}:edit`);
      });

      const box = el(
        "div",
        { className: "model-edit", attrs: { role: "group", "aria-label": `Edit ${e.name}` } },
        [
          el("div", { className: "model-edit-field" }, [
            el("label", { text: cfg.modelLabel, attrs: { for: modelId } }),
            el("div", { className: "row" }, [modelInput, fetchBtn]),
            datalist,
          ]),
          el("div", { className: "model-edit-field" }, [
            el("label", { text: "API key", attrs: { for: keyId } }),
            keyInput,
            clearRow,
            warnEl,
          ]),
          msgEl,
          el("div", { className: "row" }, [saveBtn, cancelBtn]),
        ],
      );
      box.addEventListener("keydown", (ev) => {
        if (ev.key === "Escape") {
          ev.preventDefault();
          cancelBtn.click();
        } else if (ev.key === "Enter" && ev.target.tagName === "INPUT" && ev.target.type !== "checkbox") {
          ev.preventDefault();
          saveBtn.click();
        }
      });
      return box;
    }

    function renderRow(e) {
      const li = el("li", { className: "model-row" + (e.exists ? "" : " is-missing") });
      const radioId = `${role}-radio-${e.id}`;
      const radio = el("input", {
        attrs: { type: "radio", name: `active-${role}`, id: radioId, "data-key": `${e.id}:radio` },
      });
      radio.checked = e.active;
      radio.disabled = !e.exists;
      radio.setAttribute("aria-label", `Use ${e.name}`);
      radio.addEventListener("change", () => {
        if (radio.checked) setActive(e.id);
      });

      const meta = [];
      if (e.backend === "open_ai") {
        meta.push(e.source);
        if (e.remote_model) meta.push(e.remote_model);
        if (e.has_api_key) meta.push("API key saved");
      } else {
        if (e.size_bytes) meta.push(formatBytes(e.size_bytes));
        if (e.language) meta.push(e.language);
        if (e.info) meta.push(e.info);
      }

      const nameLine = el("div", { className: "model-line" }, [
        el("span", { className: "model-name", text: e.name }),
        el("span", { className: "badge", text: backendLabel(e.backend) }),
        e.dev_default ? el("span", { className: "badge", text: "Development default" }) : null,
        e.active ? el("span", { className: "badge is-active", text: "In use" }) : null,
      ]);
      const main = el("label", { className: "model-main", attrs: { for: radioId } }, [
        nameLine,
        meta.length ? el("div", { className: "model-meta", text: meta.join(" · ") }) : null,
        e.exists ? null : el("div", { className: "model-meta is-warn", text: "File missing. Remove it or restore the file." }),
      ]);
      li.append(radio, main);

      if (!e.dev_default) {
        if (state.editId === e.id && state.editDraft) {
          li.append(renderEditBox(e));
        } else if (state.confirmId === e.id) {
          const del = el("input", { attrs: { type: "checkbox", id: `${role}-del-${e.id}`, "data-key": `${e.id}:del` } });
          del.checked = state.confirmDelete;
          del.addEventListener("change", () => (state.confirmDelete = del.checked));
          const yes = el("button", { text: "Remove", attrs: { type: "button", "data-key": `${e.id}:yes` } });
          const no = el("button", { className: "quiet", text: "Keep", attrs: { type: "button", "data-key": `${e.id}:no` } });
          yes.addEventListener("click", () => remove(e));
          no.addEventListener("click", () => {
            state.confirmId = null;
            renderList(`${e.id}:rm`);
          });
          const box = el("div", { className: "confirm", attrs: { role: "group", "aria-label": `Remove ${e.name}` } }, [
            el("span", { className: "confirm-text", text: "Remove from the list?" }),
            e.downloaded
              ? el("span", { className: "check inline" }, [
                  del,
                  el("label", { text: "Also delete the file", attrs: { for: del.id } }),
                ])
              : null,
            el("div", { className: "row" }, [yes, no]),
          ]);
          li.append(box);
        } else {
          const actions = [];
          if (e.backend === "open_ai") {
            const edit = el("button", {
              className: "quiet",
              text: "Edit",
              attrs: { type: "button", "aria-label": `Edit ${e.name}`, "data-key": `${e.id}:edit` },
            });
            edit.addEventListener("click", () => {
              state.confirmId = null;
              state.editId = e.id;
              state.editDraft = {
                model: e.remote_model || "",
                key: "",
                clearKey: false,
                fetched: null,
                msg: "",
                msgKind: "",
                saving: false,
                fetching: false,
              };
              renderList(`${e.id}:edit-model`);
            });
            actions.push(edit);
          }
          const rm = el("button", {
            className: "quiet",
            text: "Remove",
            attrs: { type: "button", "aria-label": `Remove ${e.name}`, "data-key": `${e.id}:rm` },
          });
          rm.addEventListener("click", () => {
            state.editId = null;
            state.editDraft = null;
            state.confirmId = e.id;
            state.confirmDelete = false;
            renderList(`${e.id}:yes`);
          });
          actions.push(rm);
          li.append(el("div", { className: "model-actions" }, actions));
        }
      }
      return li;
    }

    function renderList(focusKey) {
      const active = document.activeElement;
      const keep = focusKey || (active && root.contains(active) ? active.getAttribute("data-key") : null);
      ref.list.textContent = "";
      ref.list.setAttribute("aria-label", `${cfg.title}s`);
      if (!state.entries.length) {
        ref.list.append(
          el("li", {
            className: "model-empty",
            text: role === "stt" ? "No speech model yet. Download one below or add your own." : "No rewrite model yet.",
          }),
        );
      }
      for (const e of state.entries) ref.list.append(renderRow(e));
      if (keep) {
        const target = [...root.querySelectorAll("[data-key]")].find((n) => n.getAttribute("data-key") === keep);
        if (target) target.focus();
      }
    }

    // ---------- adding from a path ----------

    function setBusy(busy) {
      state.adding = busy;
      ref["pending-add"].disabled = busy;
      ref["pick-file"].disabled = busy;
      ref["pick-dir"].disabled = busy;
    }

    async function doAdd(path, activate, detected) {
      msg("drop-msg", "", "");
      setBusy(true);
      try {
        const added = await invoke("add_model", { input: path, role, activate });
        state.pending = null;
        ref.pending.hidden = true;
        msg(
          "drop-msg",
          `Added ${added && added.name ? added.name : (detected && detected.name) || "model"}${activate ? " and switched to it" : ""}.`,
          "ok",
        );
      } catch (err) {
        msg("drop-msg", String(err), "error");
      } finally {
        setBusy(false);
      }
      refreshAll();
    }

    async function addPath(path) {
      if (state.adding) return;
      msg("drop-msg", "", "");
      state.pending = null;
      ref.pending.hidden = true;
      msg("drop-msg", "Checking…", "");
      setBusy(true);
      let d;
      try {
        d = await invoke("inspect_model", { input: path, role });
      } catch (err) {
        msg("drop-msg", String(err), "error");
        setBusy(false);
        return;
      }
      if (!hasRegistered()) {
        msg("drop-msg", `Detected ${describe(d)}.`, "");
        setBusy(false);
        await doAdd(path, true, d);
        return;
      }
      setBusy(false);
      state.pending = { path, detected: d };
      ref["pending-text"].textContent = `Detected ${describe(d)}.`;
      ref["pending-use"].checked = true;
      ref.pending.hidden = false;
      msg("drop-msg", "", "");
      ref["pending-add"].focus();
    }

    async function pick(directory) {
      try {
        const path = await invoke("pick_model_path", { directory });
        if (path) await addPath(path);
      } catch (err) {
        msg("drop-msg", String(err), "error");
      }
    }

    ref["pick-file"].addEventListener("click", () => pick(false));
    ref["pick-dir"].addEventListener("click", () => pick(true));
    ref["pending-add"].addEventListener("click", () => {
      if (state.pending && !state.adding) doAdd(state.pending.path, ref["pending-use"].checked, state.pending.detected);
    });
    ref["pending-cancel"].addEventListener("click", () => {
      state.pending = null;
      ref.pending.hidden = true;
      msg("drop-msg", "", "");
    });

    // ---------- server form ----------

    function remoteModelValue() {
      return (ref["rm-select"].hidden ? ref["rm-text"].value : ref["rm-select"].value).trim();
    }

    ref.test.addEventListener("click", async () => {
      const url = ref.url.value.trim();
      if (!url) {
        msg("test-msg", "Enter the server URL first.", "error");
        ref.url.focus();
        return;
      }
      msg("test-msg", "Testing…", "");
      ref.test.disabled = true;
      const seq = ++state.testSeq;
      try {
        const key = ref.key.value;
        const ids = await invoke("test_endpoint", { url, apiKey: key.trim() ? key : null });
        if (seq !== state.testSeq || ref.url.value.trim() !== url) return; // URL changed meanwhile
        const sel = ref["rm-select"];
        sel.textContent = "";
        if (Array.isArray(ids) && ids.length) {
          if (role === "llm") sel.append(el("option", { text: "Server default", attrs: { value: "" } }));
          for (const id of ids) sel.append(el("option", { text: id, attrs: { value: id } }));
          sel.hidden = false;
          ref["rm-text"].hidden = true;
          msg("test-msg", `Connected. The server lists ${ids.length} model${ids.length === 1 ? "" : "s"}.`, "ok");
        } else {
          sel.hidden = true;
          ref["rm-text"].hidden = false;
          msg("test-msg", "Connected, but the server lists no models. Type the model name below.", "warn");
        }
      } catch (err) {
        if (seq === state.testSeq && ref.url.value.trim() === url) msg("test-msg", String(err), "error");
      } finally {
        if (seq === state.testSeq) ref.test.disabled = false;
      }
    });

    // Warn (never block) when a key would travel over plain http to a non-local host.
    function isPlainHttpRemote(url) {
      const m = /^http:\/\/([^/?#]*)/i.exec(url.trim());
      if (!m) return false;
      let host = m[1].replace(/^[^@]*@/, "").toLowerCase();
      host = host.startsWith("[") ? host.slice(0, host.indexOf("]") + 1) : host.split(":")[0];
      return !(host === "localhost" || host === "[::1]" || /^127\.\d+\.\d+\.\d+$/.test(host));
    }

    function updateKeyWarning() {
      const warn = ref.key.value.trim() && isPlainHttpRemote(ref.url.value);
      msg("key-warn", warn ? "This key will be sent unencrypted over http." : "", warn ? "warn" : "");
    }

    ref.key.addEventListener("input", updateKeyWarning);
    ref.url.addEventListener("input", updateKeyWarning);

    ref.url.addEventListener("input", () => {
      state.testSeq += 1; // drop any in-flight test result
      ref.test.disabled = false;
      ref["rm-select"].hidden = true;
      ref["rm-select"].textContent = "";
      ref["rm-text"].hidden = false;
      msg("test-msg", "", "");
    });

    // Enter in a server field tests or adds; it must never submit the settings form.
    ref.server.addEventListener("keydown", (e) => {
      if (e.key !== "Enter" || e.target.tagName === "BUTTON" || e.target.tagName === "SUMMARY") return;
      e.preventDefault();
      if (e.target === ref.url || e.target === ref.key) ref.test.click();
      else ref["srv-add"].click();
    });

    // Closing the form forgets the typed key.
    ref.server.addEventListener("toggle", () => {
      if (!ref.server.open) {
        ref.key.value = "";
        updateKeyWarning();
      }
    });

    ref["srv-add"].addEventListener("click", async () => {
      const url = ref.url.value.trim();
      const remoteModel = remoteModelValue();
      msg("srv-msg", "", "");
      if (!url) {
        msg("srv-msg", "Enter the server URL.", "error");
        ref.url.focus();
        return;
      }
      if (role === "stt" && !remoteModel) {
        msg("srv-msg", "Enter or choose the model name on the server.", "error");
        (ref["rm-select"].hidden ? ref["rm-text"] : ref["rm-select"]).focus();
        return;
      }
      const t = ref.timeout.value.trim();
      const timeoutSecs = t === "" ? null : Number(t);
      if (timeoutSecs !== null && !(Number.isInteger(timeoutSecs) && timeoutSecs >= 1 && timeoutSecs <= 600)) {
        msg("srv-msg", "Timeout must be a whole number from 1 to 600 seconds.", "error");
        ref.timeout.focus();
        return;
      }
      if (ref["srv-add"].disabled) return;
      ref["srv-add"].disabled = true;
      try {
        const key = ref.key.value;
        const added = await invoke("add_model", {
          input: url,
          role,
          remoteModel: remoteModel || null,
          apiKey: key.trim() ? key : null,
          timeoutSecs,
          activate: ref["srv-use"].checked,
        });
        ref.key.value = ""; // never keep the key around once it is stored
        updateKeyWarning();
        msg("srv-msg", `Added ${added && added.name ? added.name : "server"}.`, "ok");
      } catch (err) {
        msg("srv-msg", String(err), "error");
      } finally {
        ref["srv-add"].disabled = false;
      }
      refreshAll();
    });

    // ---------- downloads ----------

    function updateCard(id) {
      const c = state.cards[id];
      if (!c) return;
      const ev = jobs[id];
      const running = ev && ev.state === "running";
      c.start.hidden = running;
      c.start.textContent = ev && (ev.state === "failed" || ev.state === "cancelled") ? "Try again" : "Download";
      c.cancel.hidden = !running;
      c.bar.hidden = !running;
      if (running) {
        const pct = ev.total ? Math.min(100, Math.floor((ev.downloaded / ev.total) * 100)) : null;
        if (pct === null) c.bar.removeAttribute("value");
        else c.bar.value = pct;
        c.text.textContent = progressText(ev);
        window.aks.setMsg(c.msg, "", "");
      } else if (ev && ev.state === "failed") {
        c.text.textContent = "";
        window.aks.setMsg(c.msg, ev.message || "The download failed.", "error");
      } else if (ev && ev.state === "cancelled") {
        c.text.textContent = "";
        window.aks.setMsg(c.msg, "Cancelled. A partial file is kept and resumes next time.", "");
      } else {
        c.text.textContent = "";
        window.aks.setMsg(c.msg, "", "");
      }
    }

    function renderDownloads() {
      ref.downloads.textContent = "";
      state.cards = {};
      const todo = state.defaults.filter((d) => d.role === role && (!d.installed || !d.registered));
      if (!todo.length) return;
      ref.downloads.append(el("h4", { className: "sub-title", text: "Available to download" }));
      for (const d of todo) {
        if (d.installed) {
          // The file is on disk but not in the list (e.g. removed without deleting): re-add it.
          const sep = state.modelsDir && state.modelsDir.includes("\\") ? "\\" : "/";
          const add = el("button", { text: "Add", attrs: { type: "button", "aria-label": `Add ${d.name}` } });
          const amsg = el("p", { className: "msg", attrs: { role: "status", "aria-live": "polite" } });
          add.addEventListener("click", async () => {
            if (!state.modelsDir) {
              window.aks.setMsg(amsg, "The models folder is unknown.", "error");
              return;
            }
            amsg.textContent = "";
            add.disabled = true;
            try {
              await invoke("add_model", { input: `${state.modelsDir}${sep}${d.file_name}`, role, activate: false });
            } catch (err) {
              window.aks.setMsg(amsg, String(err), "error");
            } finally {
              add.disabled = false;
            }
          });
          ref.downloads.append(
            el("div", { className: "dl-card" }, [
              el("div", { className: "dl-head" }, [
                el("div", {}, [
                  el("div", { className: "model-name", text: d.name }),
                  el("div", { className: "model-meta", text: `${formatBytes(d.size)} · already downloaded` }),
                ]),
                el("div", { className: "row" }, [add]),
              ]),
              amsg,
            ]),
          );
          continue;
        }
        const start = el("button", { text: "Download", attrs: { type: "button", "aria-label": `Download ${d.name}` } });
        const cancel = el("button", { className: "quiet", text: "Cancel", attrs: { type: "button", "aria-label": `Cancel downloading ${d.name}` } });
        cancel.hidden = true;
        const bar = el("progress", { attrs: { max: "100", "aria-label": `${d.name} download progress` } });
        bar.hidden = true;
        const text = el("span", { className: "dl-text", attrs: { "aria-live": "off" } });
        const dmsg = el("p", { className: "msg", attrs: { role: "status", "aria-live": "polite" } });
        start.addEventListener("click", async () => {
          dmsg.textContent = "";
          start.disabled = true;
          try {
            await invoke("start_download", { id: d.id, activate: false });
          } catch (err) {
            window.aks.setMsg(dmsg, String(err), "error");
          } finally {
            start.disabled = false;
          }
        });
        cancel.addEventListener("click", async () => {
          try {
            await invoke("cancel_download", { id: d.id });
          } catch (err) {
            window.aks.setMsg(dmsg, String(err), "error");
          }
        });
        const card = el("div", { className: "dl-card" }, [
          el("div", { className: "dl-head" }, [
            el("div", {}, [
              el("div", { className: "model-name", text: d.name }),
              el("div", { className: "model-meta", text: formatBytes(d.size) }),
            ]),
            el("div", { className: "row" }, [start, cancel]),
          ]),
          bar,
          text,
          dmsg,
        ]);
        ref.downloads.append(card);
        state.cards[d.id] = { start, cancel, bar, text, msg: dmsg };
        if (d.job && !jobs[d.id]) jobs[d.id] = d.job;
        updateCard(d.id);
      }
    }

    // ---------- status (speech role only) ----------

    function renderStatus() {
      if (role !== "stt" || !lastStatus) return;
      const m = lastStatus;
      if (m.state === "ready") msg("status", `Ready: ${m.name || "model"} loaded${m.load_ms ? ` in ${formatMs(m.load_ms)}` : ""}.`, "ok");
      else if (m.state === "loading") msg("status", `Loading ${m.name || "the model"}…`, "");
      else if (m.state === "failed") msg("status", m.message || "The model failed to load.", "error");
      else msg("status", "No speech model is active. Dictation needs one.", "warn");
    }

    function render(entries, defaults, modelsDir) {
      state.modelsDir = modelsDir || null;
      state.entries = entries;
      state.defaults = defaults;
      if (state.confirmId && !entries.some((e) => e.id === state.confirmId)) state.confirmId = null;
      if (state.editId && !entries.some((e) => e.id === state.editId)) {
        state.editId = null;
        state.editDraft = null;
      }
      renderList();
      renderDownloads();
      renderStatus();
    }

    return {
      role,
      root,
      zone: ref.drop,
      render,
      renderStatus,
      updateCard,
      addPath,
      listError: (text) => msg("list-msg", text, "error"),
      hasCard: (id) => !!state.cards[id],
    };
  }

  // ---------- shared refresh and events ----------

  async function refreshAll() {
    const seq = ++refreshSeq;
    try {
      const [view, defaults] = await Promise.all([invoke("list_models"), invoke("default_models")]);
      if (seq !== refreshSeq) return;
      for (const d of defaults) if (d.job && !jobs[d.id]) jobs[d.id] = d.job;
      panels.stt.render(view.stt || [], defaults || [], view.models_dir);
      panels.llm.render(view.llm || [], defaults || [], view.models_dir);
    } catch (err) {
      if (seq !== refreshSeq) return;
      for (const p of Object.values(panels)) p.listError(`Could not load models: ${err}`);
    }
  }

  function panelAt(x, y) {
    if (typeof x !== "number" || typeof y !== "number") return null;
    const hit = document.elementFromPoint(x, y);
    const root = hit && hit.closest("[data-role-panel]");
    return root ? panels[root.dataset.rolePanel] : null;
  }

  // Rust only sends enter/leave, so both zones light up during any drag; the drop position decides.
  function setHover(on) {
    for (const p of Object.values(panels)) p.zone.classList.toggle("is-dragover", on);
  }

  function onDrag(state) {
    setHover(state === "enter");
  }

  function onDrop(paths, x, y) {
    setHover(false);
    const panel = panelAt(x, y);
    if (!panel || !paths.length) return;
    panel.addPath(paths[0]); // one item at a time; drop the rest again if needed
  }

  function init() {
    panels.stt = createPanel("stt", document.getElementById("panel-stt"));
    panels.llm = createPanel("llm", document.getElementById("panel-llm"));
    safeListen("models-changed", refreshAll);
    safeListen("download", (ev) => {
      if (!ev || !ev.id) return;
      jobs[ev.id] = ev;
      for (const p of Object.values(panels)) p.updateCard(ev.id);
      if (ev.state === "done") refreshAll();
    });
    onModelDrop(onDrag, onDrop);
    return refreshAll();
  }

  window.aksModels = {
    init,
    setStatus(m) {
      lastStatus = m || null;
      if (panels.stt) panels.stt.renderStatus();
    },
  };
})();
