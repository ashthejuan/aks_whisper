// Recording overlay: renders `overlay-state` and `overlay-level` events. No commands, no
// input (the window is click-through and never focused).
"use strict";

(function () {
  const BARS = 16;
  /** Resting bar height as a fraction of the full 20 px (4 px). */
  const FLOOR = 0.2;
  /** Levels below this are room noise: shown as resting bars. */
  const NOISE = 0.12;
  const MODES = { raw: "Raw", clean: "Clean", structured: "Structured" };

  const listen = window.__TAURI__.event.listen;
  const pill = document.getElementById("pill");
  const label = document.getElementById("label");
  const chip = document.getElementById("chip");
  const barsEl = document.getElementById("bars");

  const bars = [];
  for (let i = 0; i < BARS; i++) {
    const b = document.createElement("span");
    b.className = "pill-bar";
    barsEl.appendChild(b);
    bars.push(b);
  }

  // Rolling history, oldest first; the newest level enters on the right.
  const levels = new Array(BARS).fill(0);
  let frame = 0;

  function render() {
    frame = 0;
    for (let i = 0; i < BARS; i++) {
      bars[i].style.setProperty("--l", (FLOOR + (1 - FLOOR) * levels[i]).toFixed(3));
    }
  }

  function schedule() {
    if (!frame) frame = requestAnimationFrame(render);
  }

  function pushLevel(v) {
    const x = Math.min(1, Math.max(0, (v - NOISE) / (1 - NOISE)));
    levels.shift();
    levels.push(x);
    schedule();
  }

  function applyState(p) {
    if (!p || p.state === "hidden") {
      pill.classList.remove("is-visible");
      pill.dataset.state = "hidden";
      return;
    }
    if (pill.dataset.state === "hidden") {
      levels.fill(0);
      schedule();
    }
    pill.dataset.state = p.state;
    document.body.classList.toggle("is-start", p.align === "start");
    label.textContent = p.label;
    chip.textContent = MODES[p.mode] || "";
    chip.hidden = !p.mode_overridden || !chip.textContent;
    pill.classList.add("is-visible");
  }

  listen("overlay-state", (e) => applyState(e.payload));
  listen("overlay-level", (e) => {
    if (pill.dataset.state === "recording") pushLevel(Number(e.payload) || 0);
  });
})();
