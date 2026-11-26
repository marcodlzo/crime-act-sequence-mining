"use strict";

const predictionSlot = document.getElementById("prediction-slot");
const sequenceSlot = document.getElementById("sequence-slot");

/** Build an element. Text children are added as text, never as HTML. */
function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") Object.assign(node.style, value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

const pretty = (label) => label.replaceAll("_", " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
const percent = (x) => `${Math.round(x * 100)}%`;

async function post(url, body) {
  let response;
  try {
    response = await fetch(url, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  } catch {
    throw new Error("Could not reach the server. Is server.py still running?");
  }
  const data = await response.json().catch(() => null);
  if (!response.ok) throw new Error(data && typeof data.detail === "string" ? data.detail : `The server answered with error ${response.status}.`);
  return data;
}

// ---------- Input ----------

const tabs = [...document.querySelectorAll('[role="tab"]')];
function selectTab(tab) {
  for (const other of tabs) {
    const selected = other === tab;
    other.setAttribute("aria-selected", selected);
    other.tabIndex = selected ? 0 : -1;
    document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
  }
}
for (const tab of tabs) tab.addEventListener("click", () => selectTab(tab));

document.getElementById("panel-url").addEventListener("submit", (event) => {
  event.preventDefault();
  const url = document.getElementById("url").value.trim();
  if (!url) return showError("Paste a decision link first.");
  run(document.getElementById("url-button"), () => post("/api/analyze-url", { url }));
});

const textBox = document.getElementById("text");
const exampleNote = document.getElementById("example-note");
document.getElementById("panel-text").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!textBox.value.trim()) return showError("Paste the facts of a decision first.");
  run(document.getElementById("text-button"), () => post("/api/analyze-text", { text: textBox.value }));
});
textBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) document.getElementById("panel-text").requestSubmit();
});
textBox.addEventListener("input", () => { exampleNote.hidden = true; });

async function run(button, request) {
  button.disabled = true;
  predictionSlot.setAttribute("aria-busy", "true");
  predictionSlot.replaceChildren(el("p", { class: "loading" }, "Reading the decision…"));
  sequenceSlot.replaceChildren();
  try {
    render(await request());
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    predictionSlot.setAttribute("aria-busy", "false");
  }
}

function showError(message) {
  sequenceSlot.replaceChildren();
  predictionSlot.replaceChildren(el("div", { class: "card error", role: "alert" },
    el("h3", { class: "card-title" }, "Could not read it"), el("p", {}, message)));
}

// ---------- Result ----------

const POLICE = "law enforcement";

function verdictText(verdict, level) {
  if (verdict.acquitted && !verdict.final_offenses.length) return "Acquitted";
  if (!verdict.final_offenses.length) return "Not in the text";
  return level === "group" ? pretty(verdict.final_group) : verdict.final_offenses.map(pretty).join(", ");
}

/** One level of the prediction (kind of crime, or exact offense) beside the Court's verdict. */
function predictionBlock(title, prediction, verdict, level) {
  const predicted = prediction.probabilities[0].offense;
  const actual = level === "group" ? verdict.final_group : verdict.final_offenses[0];
  const block = el("div", { class: "level" },
    el("div", { class: "verdict-row" },
      el("div", {}, el("p", { class: "label" }, `Predicted ${title}`), el("p", { class: "figure" }, pretty(predicted))),
      el("div", {}, el("p", { class: "label" }, "Court's verdict"), el("p", { class: "figure" }, verdictText(verdict, level)))),
    el("div", { class: "bars" }, prediction.probabilities.map((p, i) =>
      el("div", { class: i === 0 ? "bar-row lead" : "bar-row" },
        el("span", { class: "bar-name" }, pretty(p.offense)),
        el("span", { class: "bar-track" }, el("span", { class: "bar-fill", style: { width: percent(p.probability) } })),
        el("span", { class: "bar-value" }, percent(p.probability))))));
  if (actual) {
    const same = predicted === actual;
    block.append(el("p", { class: "status" }, el("span", { class: same ? "dot match" : "dot" }),
      same ? "Matches the verdict" : "Differs from the verdict"));
  }
  const rule = prediction.rule;
  block.append(rule
    ? el("p", { class: "rule" }, "Mined rule: ", el("b", {}, rule.acts.map(pretty).join(" → ")), " ⇒ ", el("b", {}, pretty(rule.offense)),
        ` · confidence ${percent(rule.confidence)} · in ${(rule.support * 100).toFixed(1)}% of past convictions`)
    : el("p", { class: "rule" }, "No mined rule covers this sequence, so the logistic regression alone decides"));
  return block;
}

/** The sentence with the words that matched each act underlined. */
function markedSentence(step) {
  const spans = step.acts.filter((act) => act.span)
    .map((act) => ({ start: act.span[0], end: act.span[1], police: act.category === POLICE }))
    .sort((a, b) => a.start - b.start);
  const nodes = [];
  let position = 0;
  for (const span of spans) {
    if (span.start < position) continue;
    nodes.push(step.sentence.slice(position, span.start),
               el("mark", { class: span.police ? "police" : null }, step.sentence.slice(span.start, span.end)));
    position = span.end;
  }
  nodes.push(step.sentence.slice(position));
  return el("p", {}, nodes);
}

function render(result) {
  const acts = result.sequence.reduce((n, step) => n + step.acts.length, 0);
  const card = el("section", { class: "card", "aria-label": "Prediction and verdict" },
    el("h3", { class: "card-title" }, "Prediction"),
    el("p", { class: "meta" }, `${acts} acts in ${result.narrative_sentences} sentences of the facts`));
  if (result.prediction) {
    const levels = el("div", { style: { marginTop: "20px" } },
      predictionBlock("kind of crime", result.prediction.group, result.verdict, "group"),
      predictionBlock("offense", result.prediction.offense, result.verdict, "offense"));
    card.append(levels);
  } else {
    card.append(el("p", { class: "rule" }, "No acts were found in the facts, so there is nothing to predict from. The Court's verdict: ",
      el("b", {}, verdictText(result.verdict, "offense"))));
  }
  predictionSlot.replaceChildren(card);

  sequenceSlot.replaceChildren(result.sequence.length
    ? el("section", { class: "card", "aria-label": "Act sequence" },
        el("h3", { class: "card-title" }, "Acts in the order narrated"),
        el("p", { class: "card-sub" }, "One step per sentence that names a new act. The underlined words are what the act lexicon matched, and outlined tags are police procedure."),
        el("ol", { class: "steps" }, result.sequence.map((step) =>
          el("li", {}, el("div", {},
            el("div", { class: "tags" }, step.acts.map((act) =>
              el("span", { class: act.category === POLICE ? "tag police" : "tag" }, pretty(act.label)))),
            markedSentence(step))))))
    : null);
}

// ---------- Example on first load ----------

const EXAMPLE = [
  "On the evening of May 3, 2016, the accused and the victim had a drinking session at a neighbor's house.",
  "An argument ensued. The accused drew a knife and stabbed the victim twice in the chest.",
  "The accused fled, and the victim died on the way to the hospital.",
  "WHEREFORE, the accused is found GUILTY beyond reasonable doubt of Homicide.",
  "SO ORDERED.",
].join("\n\n");

function showExample() {
  textBox.value = EXAMPLE;
  exampleNote.hidden = false;
  post("/api/analyze-text", { text: EXAMPLE }).then(render).catch(() => {});
}

// ---------- Findings ----------

const MODEL_NAMES = { majority: "Majority (baseline)", "sequential rules": "Sequential rules", logistic: "Logistic regression" };
const MODEL_ORDER = ["majority", "sequential rules", "logistic"];
const splitName = (split) => (split.includes("cross") ? "Cross-validation" : "Hold-out, 2024–2025");

async function loadFindings() {
  let findings;
  try {
    findings = await (await fetch("/api/findings")).json();
  } catch {
    return;
  }
  renderPatterns(findings.patterns);
  renderScores(findings.prediction);
}

function renderPatterns(patterns) {
  const byOffense = new Map();
  for (const row of patterns) {
    if (!byOffense.has(row.offense)) byOffense.set(row.offense, []);
    byOffense.get(row.offense).push(row);
  }
  const groups = [...byOffense.entries()]
    .map(([offense, rows]) => [offense, rows.sort((a, b) => b.lift - a.lift)])
    .sort((a, b) => b[1][0].lift - a[1][0].lift);

  document.getElementById("patterns").replaceChildren(
    el("div", { class: "ledger-head", "aria-hidden": "true" },
      el("span", {}, "Offense"), el("span", {}, "Act sequence"),
      el("span", { class: "num" }, "In offense"), el("span", { class: "num" }, "In others"), el("span", { class: "num" }, "Lift")),
    ...groups.map(([offense, rows]) => el("section", { class: "ledger-group" },
      el("div", { class: "ledger-offense" }, el("h3", {}, pretty(offense)), el("p", { class: "meta" }, `${rows[0].decisions} convictions`)),
      el("ol", { class: "ledger-rows" }, rows.map((row) => el("li", { class: "ledger-row" },
        el("div", { class: "tags" }, patternTags(row.pattern)),
        el("span", { class: "num", "data-label": "In offense" }, percent(row.support)),
        el("span", { class: "num", "data-label": "In others" }, percent(row.support_elsewhere)),
        el("span", { class: "num lift", "data-label": "Lift" }, `${row.lift.toFixed(1)}×`)))))));
}

function renderScores(rows) {
  const splitOrder = (split) => (split.includes("cross") ? 0 : 1);
  const sorted = [...rows].sort((a, b) =>
    a.level.localeCompare(b.level) || splitOrder(a.split) - splitOrder(b.split)
    || MODEL_ORDER.indexOf(a.model) - MODEL_ORDER.indexOf(b.model));
  const best = new Map();
  for (const row of sorted) {
    const key = `${row.level}|${row.split}`;
    if (!best.has(key) || row.accuracy > best.get(key)) best.set(key, row.accuracy);
  }
  const header = ["Predicting", "Test", "Model", "Accuracy", "Macro-F1"];
  document.getElementById("scores").replaceChildren(
    el("thead", {}, el("tr", {}, header.map((h, i) => el("th", { class: i > 2 ? "num" : null }, h)))),
    el("tbody", {}, sorted.map((row, i) => {
      const previous = sorted[i - 1];
      const newLevel = !previous || previous.level !== row.level;
      const newSplit = newLevel || previous.split !== row.split;
      const classes = [row.model === "majority" ? "baseline" : "", row.accuracy === best.get(`${row.level}|${row.split}`) ? "best" : "",
                       newLevel && i ? "level-start" : ""].filter(Boolean).join(" ");
      return el("tr", { class: classes || null },
        el("td", { class: "span" }, newLevel ? (row.level === "group" ? "Kind of crime" : "Exact offense") : ""),
        el("td", { class: "span" }, newSplit ? splitName(row.split) : ""),
        el("td", {}, MODEL_NAMES[row.model] || pretty(row.model)),
        el("td", { class: "num" }, row.accuracy.toFixed(2)),
        el("td", { class: "num" }, row.macro_f1.toFixed(2)));
    })));
}

/** "<{A}, {B, C}>" as tags with arrows between the steps. */
function patternTags(pattern) {
  const steps = pattern.replace(/^<|>$/g, "").split(/\},\s*\{/).map((s) => s.replace(/[{}]/g, "").split(/,\s*/));
  const nodes = [];
  steps.forEach((acts, i) => {
    if (i) nodes.push(el("span", { class: "arrow", "aria-label": "then" }, "→"));
    for (const act of acts) nodes.push(el("span", { class: "tag" }, pretty(act)));
  });
  return nodes;
}

showExample();
loadFindings();
