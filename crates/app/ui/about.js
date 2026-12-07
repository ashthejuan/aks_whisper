// "About & updates" chapter: version, update status, check/install, links. Plain script.
"use strict";

(function () {
  const { invoke, safeListen, $, setMsg } = window.aks;

  const MINUTE = 60 * 1000;
  let state = { state: "idle" };
  let busyCall = false; // a check_for_update / install_update call is in flight

  /** "just now", "5 min ago", "3 h ago", "2 days ago". */
  function ago(ms) {
    const d = Math.max(0, Date.now() - ms);
    if (d < MINUTE) return "just now";
    if (d < 60 * MINUTE) return `${Math.floor(d / MINUTE)} min ago`;
    if (d < 24 * 60 * MINUTE) return `${Math.floor(d / (60 * MINUTE))} h ago`;
    const days = Math.floor(d / (24 * 60 * MINUTE));
    return days === 1 ? "1 day ago" : `${days} days ago`;
  }

  /** Status text and message kind for an update state. */
  function describe(s) {
    switch (s.state) {
      case "unconfigured":
        return ["Updates aren't configured in this build.", ""];
      case "checking":
        return ["Checking for updates…", ""];
      case "up_to_date":
        return [`You're up to date (checked ${ago(s.checked_at)}).`, "ok"];
      case "available":
        return s.error
          ? [`Version ${s.version} is available. The last attempt failed: ${s.error}`, "error"]
          : [`Version ${s.version} is available.`, "ok"];
      case "waiting_for_dictation":
        return ["Finishing your dictation before installing…", ""];
      case "downloading": {
        const pct = s.total ? Math.min(100, Math.floor((s.downloaded / s.total) * 100)) : null;
        return [pct === null ? "Downloading the update…" : `Downloading the update… ${pct}%`, ""];
      }
      case "installing":
        return ["Installing the update. The app will restart.", ""];
      case "failed":
        return [`Update failed: ${s.message}`, "error"];
      default:
        return ["", ""];
    }
  }

  function render() {
    const s = state;
    const [text, kind] = describe(s);
    setMsg($("update-status"), text, kind);

    const bar = $("update-progress");
    const downloading = s.state === "downloading";
    bar.hidden = !downloading;
    if (downloading) {
      if (s.total) bar.value = Math.min(100, (s.downloaded / s.total) * 100);
      else bar.removeAttribute("value"); // indeterminate
    }

    const installing = s.state === "waiting_for_dictation" || s.state === "installing";
    const busy = busyCall || s.state === "checking" || downloading || installing;
    const check = $("update-check");
    check.disabled = busy || s.state === "unconfigured";
    const install = $("update-install");
    install.hidden = s.state !== "available" && !downloading && !installing;
    install.disabled = busy;

    // Release notes are server data: plain text only (line breaks via CSS white-space).
    const notes = $("update-notes");
    const hasNotes = s.state === "available" && !!s.notes;
    notes.hidden = !hasNotes;
    $("update-notes-body").textContent = hasNotes ? s.notes : "";
  }

  function setState(next) {
    if (next && next.state) state = next;
    render();
  }

  async function onCheck() {
    busyCall = true;
    render();
    try {
      setState(await invoke("check_for_update"));
    } catch (err) {
      setState({ state: "failed", message: String(err) });
    }
    busyCall = false;
    render();
  }

  async function onInstall() {
    busyCall = true;
    render();
    try {
      await invoke("install_update"); // resolves only if the app did not restart
    } catch (err) {
      // Refused before it started (for example while dictating): keep the Update button.
      setMsg($("update-status"), String(err), "error");
    }
    busyCall = false;
    try {
      setState(await invoke("update_status"));
    } catch (_) {
      render();
    }
  }

  /** Scroll the About chapter (or any chapter id) into view. */
  function scrollTo(id) {
    const el = id && document.getElementById(id);
    if (el) el.scrollIntoView({ block: "start" });
  }

  async function init() {
    try {
      $("about-version").textContent = "v" + (await invoke("app_version"));
    } catch (_) {
      $("about-version").textContent = "";
    }
    $("update-check").addEventListener("click", onCheck);
    $("update-install").addEventListener("click", onInstall);
    document.querySelectorAll("button[data-href]").forEach((b) =>
      b.addEventListener("click", () =>
        invoke("open_external", { url: b.dataset.href }).catch(() => {}),
      ),
    );
    safeListen("update://state", setState);
    safeListen("settings-scroll", scrollTo);
    try {
      setState(await invoke("update_status"));
    } catch (_) {
      render();
    }
    // Opened from the tray's "Update App": scroll once the page has been laid out.
    try {
      const anchor = await invoke("take_settings_anchor");
      if (anchor) requestAnimationFrame(() => scrollTo(anchor));
    } catch (_) {
      /* no anchor */
    }
    // "checked 5 min ago" ages while the window stays open.
    setInterval(render, MINUTE);
  }

  window.aksAbout = { init };
})();
