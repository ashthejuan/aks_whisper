// History window: list recent dictations with Copy, Re-transcribe and Delete.
"use strict";

(function () {
  const { invoke, $, setMsg, el, safeListen } = window.aks;

  const MODE_LABEL = { raw: "Raw", clean: "Clean", structured: "Structured" };
  const when = new Intl.DateTimeFormat(undefined, { dateStyle: "medium", timeStyle: "short" });

  let view = { entries: [], enabled: true, keep_audio: false, current_model: null };
  /** Re-transcribe results by entry id (kept across re-renders). */
  const retranscribed = new Map();
  /** Entries whose original text is expanded. */
  const expanded = new Set();
  let msgTimer = 0;

  function flash(text, kind) {
    setMsg($("msg"), text, kind);
    clearTimeout(msgTimer);
    if (text) msgTimer = setTimeout(() => setMsg($("msg"), ""), 4000);
  }

  function errText(e) {
    return typeof e === "string" ? e : (e && e.message) || "Something went wrong";
  }

  async function copy(id, button) {
    try {
      await invoke("history_copy", { id });
      flash("Copied", "ok");
    } catch (e) {
      flash(errText(e), "error");
    }
    button.blur();
  }

  async function copyText(text) {
    try {
      await navigator.clipboard.writeText(text);
      flash("Copied", "ok");
    } catch (_) {
      flash("Could not copy", "error");
    }
  }

  async function retranscribe(entry, button) {
    button.disabled = true;
    button.textContent = "Working…";
    try {
      retranscribed.set(entry.id, { text: await invoke("history_retranscribe", { id: entry.id }) });
    } catch (e) {
      retranscribed.set(entry.id, { error: errText(e) });
    }
    render();
  }

  async function remove(id) {
    try {
      await invoke("history_delete", { id });
    } catch (e) {
      flash(errText(e), "error");
    }
  }

  function chip(text, cls) {
    return el("span", { className: "chip" + (cls ? " " + cls : ""), text });
  }

  function row(entry) {
    const meta = el("div", { className: "h-meta" }, [
      el("span", { className: "h-time", text: when.format(new Date(entry.at_ms)) }),
      entry.app ? el("span", { className: "h-app", text: entry.app }) : null,
      chip(MODE_LABEL[entry.mode] || entry.mode),
      entry.rewrite === "fallback" ? chip("Unrewritten", "is-needed") : null,
      entry.inserted ? null : chip("Not inserted", "is-needed"),
    ]);

    const body = el("p", { className: "h-text", text: entry.text });

    const actions = el("div", { className: "h-actions" });
    const copyBtn = el("button", { text: "Copy", attrs: { type: "button" } });
    copyBtn.addEventListener("click", () => copy(entry.id, copyBtn));
    actions.append(copyBtn);
    if (entry.audio) {
      const re = el("button", { text: "Re-transcribe", attrs: { type: "button" } });
      if (!view.current_model) {
        re.disabled = true;
        re.title = "No speech model is loaded";
      } else {
        re.title = "Transcribe the saved audio again with " + view.current_model;
      }
      re.addEventListener("click", () => retranscribe(entry, re));
      actions.append(re);
    }
    const del = el("button", { className: "quiet", text: "Delete", attrs: { type: "button" } });
    del.addEventListener("click", () => remove(entry.id));
    actions.append(del);

    const li = el("li", { className: "h-row" }, [meta, body]);

    if (entry.raw && entry.raw !== entry.text) {
      const open = expanded.has(entry.id);
      const toggle = el("button", {
        className: "quiet h-toggle",
        text: open ? "Hide original" : "Show original",
        attrs: { type: "button", "aria-expanded": String(open) },
      });
      toggle.addEventListener("click", () => {
        if (expanded.has(entry.id)) expanded.delete(entry.id);
        else expanded.add(entry.id);
        render();
      });
      li.append(toggle);
      if (open) li.append(el("p", { className: "h-text h-raw", text: entry.raw }));
    }

    const res = retranscribed.get(entry.id);
    if (res) {
      const box = el("div", { className: "h-retx" });
      if (res.error) {
        box.append(el("p", { className: "msg is-error", text: res.error }));
      } else {
        box.append(
          el("p", { className: "h-label", text: "Re-transcribed" + (view.current_model ? " with " + view.current_model : "") }),
          el("p", { className: "h-text", text: res.text }),
        );
        const c = el("button", { text: "Copy", attrs: { type: "button" } });
        c.addEventListener("click", () => copyText(res.text));
        box.append(el("div", { className: "h-actions" }, [c]));
      }
      li.append(box);
    }

    li.append(actions);
    return li;
  }

  function render() {
    const list = $("list");
    list.replaceChildren(...view.entries.map(row));
    $("empty").hidden = view.entries.length > 0;
    $("off-note").hidden = view.enabled;
    $("clear").disabled = view.entries.length === 0;
    const n = view.entries.length;
    $("count").textContent = n === 0 ? "" : n === 1 ? "1 dictation" : n + " dictations";
  }

  async function refresh() {
    try {
      view = await invoke("history_list");
      const ids = new Set(view.entries.map((e) => e.id));
      for (const id of [...retranscribed.keys()]) if (!ids.has(id)) retranscribed.delete(id);
      for (const id of [...expanded]) if (!ids.has(id)) expanded.delete(id);
    } catch (e) {
      flash(errText(e), "error");
    }
    render();
  }

  $("clear").addEventListener("click", async () => {
    if (!confirm("Delete all history, including any saved audio? This cannot be undone.")) return;
    try {
      await invoke("history_clear");
    } catch (e) {
      flash(errText(e), "error");
    }
  });

  safeListen("history-changed", refresh);
  // The loaded model can change while the window is open.
  window.addEventListener("focus", refresh);
  refresh();
})();
