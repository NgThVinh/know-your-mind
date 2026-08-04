"use strict";

let state = null;
let sessionId = null;
const ui = { scrollTop: 0, rankingOpen: true, ineligibleOpen: false };

async function api(method, path, body) {
  const opts = { method };
  if (body !== undefined) {
    opts.headers = { "Content-Type": "application/json" };
    opts.body = JSON.stringify(body);
  }
  const res = await fetch(path, opts);
  const data = await res.json();
  if (!res.ok) throw new Error(data.error || `HTTP ${res.status}`);
  return data;
}

function el(tag, attrs, children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(attrs || {})) {
    if (key === "onclick") node.addEventListener("click", value);
    else if (key === "class") node.className = value;
    else if (value !== null && value !== undefined) node.setAttribute(key, value);
  }
  for (const child of children || []) {
    node.appendChild(typeof child === "string" ? document.createTextNode(child) : child);
  }
  return node;
}

// Data and kernel are independent axes -- one radio group each (mirrors the
// kyh CLI's --ddxplus/--vinmec data flags and orthogonal --noisy-or kernel flag).
function renderRadioGroup(name, values, defaultValue) {
  return values.map((value) =>
    el("label", { class: "mode-option" }, [
      el(
        "input",
        Object.assign(
          { type: "radio", name, value },
          value === defaultValue ? { checked: "checked" } : {}
        ),
        []
      ),
      ` ${value}`,
    ])
  );
}

function renderModePicker() {
  const dataRadios = renderRadioGroup("data", ["demo", "ddxplus", "vinmec"], "demo");
  const kernelRadios = renderRadioGroup("kernel", ["naive_bayes", "noisy_or"], "naive_bayes");
  const startBtn = el("button", { onclick: onStart }, ["Start"]);
  return el("div", { class: "mode-picker" }, [
    el("div", { class: "mode-axis" }, ["Data: ", ...dataRadios]),
    el("div", { class: "mode-axis" }, ["Kernel: ", ...kernelRadios]),
    startBtn,
  ]);
}

async function onStart() {
  const dataChoice = document.querySelector('input[name="data"]:checked');
  const kernelChoice = document.querySelector('input[name="kernel"]:checked');
  const data = dataChoice ? dataChoice.value : "demo";
  const kernel = kernelChoice ? kernelChoice.value : "naive_bayes";
  state = await api("POST", "/api/sessions", { data, kernel });
  sessionId = state.session_id;
  render();
}

async function onAnswer(attributeId, answer) {
  state = await api("POST", `/api/sessions/${sessionId}/answer`, {
    attribute_id: attributeId,
    answer,
  });
  render();
}

async function onUndo() {
  state = await api("POST", `/api/sessions/${sessionId}/undo`, {});
  render();
}

async function onCandidateClick(objectId) {
  const detail = await api("GET", `/api/sessions/${sessionId}/candidate/${objectId}`);
  renderCandidateDetail(objectId, detail);
}

function renderRanked() {
  const bars = state.ranked.map((c) => {
    const pct = Math.max(0, Math.min(100, c.score * 100));
    const bar = el("div", { class: "bar", style: `width:${pct}%` }, []);
    const label = el("div", { class: "bar-label" }, [`${c.name} (${pct.toFixed(1)}%)`]);
    return el("div", { class: "bar-row", onclick: () => onCandidateClick(c.object_id) }, [label, bar]);
  });
  return el("div", { class: "panel left-panel" }, [
    el("h3", {}, ["Ranked candidates"]),
    ...bars,
    el("div", { id: "candidate-detail" }, []),
  ]);
}

function renderCandidateDetail(objectId, detail) {
  const container = document.getElementById("candidate-detail");
  if (!container) return;
  container.innerHTML = "";
  container.appendChild(el("h4", {}, [`Evidence: ${objectId}`]));
  for (const [attrId, cell] of Object.entries(detail.cells)) {
    container.appendChild(
      el("div", { class: "cell-row" }, [
        `${attrId}: mean=${JSON.stringify(cell.mean)} confidence=${cell.confidence.toFixed(3)} state=${cell.state}`,
      ])
    );
  }
}

function renderQuestion() {
  if (state.stopped || !state.next_question) {
    return el("div", { class: "panel center-panel" }, [
      el("h3", {}, ["Differential settled"]),
      el("div", {}, [`Reason: ${state.stop_reason || "no more eligible questions"}`]),
    ]);
  }
  const q = state.next_question;
  const buttons = q.value_space.map((value) =>
    el("button", { onclick: () => onAnswer(q.attribute_id, value) }, [value])
  );
  const undoBtn = el(
    "button",
    state.can_undo ? { onclick: onUndo } : { disabled: "disabled" },
    ["Undo"]
  );
  return el("div", { class: "panel center-panel" }, [
    el("h3", {}, ["Current question"]),
    el("div", { class: "question-prompt" }, [q.prompt]),
    el("div", { class: "answer-buttons" }, buttons),
    undoBtn,
  ]);
}

function renderRightPanel() {
  const rankingRows = state.eligible_ranking.map((entry) =>
    el("div", { class: entry.chosen ? "ranking-row chosen" : "ranking-row" }, [
      `${entry.attribute_id} (${entry.information_gain.toFixed(4)}) ${entry.prompt}`,
    ])
  );
  const rankingSection = el("details", ui.rankingOpen ? { open: "open" } : {}, [
    el("summary", {}, ["Question ranking"]),
    ...rankingRows,
  ]);

  const ineligibleRows = state.ineligible.map((entry) => {
    const reasonText = entry.reasons
      .map((r) =>
        r.actual === null
          ? `${r.attribute_id}: needs ${r.expected.join("/")}, not yet answered`
          : `${r.attribute_id}: needs ${r.expected.join("/")}, got ${r.actual}`
      )
      .join("; ");
    return el("div", { class: "ineligible-row" }, [`${entry.attribute_id}: ${reasonText}`]);
  });
  const ineligibleSection = el("details", ui.ineligibleOpen ? { open: "open" } : {}, [
    el("summary", {}, ["Why not eligible"]),
    ...ineligibleRows,
  ]);

  return el("div", { class: "panel right-panel" }, [rankingSection, ineligibleSection]);
}

function renderTrace() {
  const lines = Object.entries(state.answers).map(([attrId, answer]) =>
    el("div", {}, [`${attrId}: ${answer}`])
  );
  return el("div", { class: "trace-log" }, [el("h3", {}, ["Trace"]), ...lines]);
}

function saveUiState() {
  const right = document.querySelector(".right-panel");
  ui.scrollTop = right ? right.scrollTop : ui.scrollTop;
  const detailsEls = document.querySelectorAll(".right-panel details");
  if (detailsEls[0]) ui.rankingOpen = detailsEls[0].open;
  if (detailsEls[1]) ui.ineligibleOpen = detailsEls[1].open;
}

function restoreUiState() {
  const right = document.querySelector(".right-panel");
  if (right) right.scrollTop = ui.scrollTop;
}

function render() {
  saveUiState();
  const app = document.getElementById("app");
  app.innerHTML = "";
  if (!state) {
    app.appendChild(renderModePicker());
    return;
  }
  app.appendChild(el("div", { class: "layout" }, [renderRanked(), renderQuestion(), renderRightPanel()]));
  app.appendChild(renderTrace());
  restoreUiState();
}

render();
