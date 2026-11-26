"use strict";

const output = document.getElementById("output");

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
for (const tab of tabs) {
  tab.addEventListener("click", () => {
    for (const other of tabs) {
      const selected = other === tab;
      other.setAttribute("aria-selected", selected);
      other.tabIndex = selected ? 0 : -1;
      document.getElementById(other.getAttribute("aria-controls")).hidden = !selected;
    }
  });
}

document.getElementById("panel-url").addEventListener("submit", (event) => {
  event.preventDefault();
  const url = document.getElementById("url").value.trim();
  if (!url) return showError("Paste a decision link first.");
  run(document.getElementById("url-button"), () => post("/api/analyze-url", { url }));
});

const textBox = document.getElementById("text");
document.getElementById("panel-text").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!textBox.value.trim()) return showError("Paste the facts of a decision first.");
  run(document.getElementById("text-button"), () => post("/api/analyze-text", { text: textBox.value }));
});
textBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) document.getElementById("panel-text").requestSubmit();
});

async function run(button, request) {
  button.disabled = true;
  output.setAttribute("aria-busy", "true");
  output.replaceChildren(el("div", { class: "loading" }, "Reading the decision…"));
  try {
    render(await request());
  } catch (error) {
    showError(error.message);
  } finally {
    button.disabled = false;
    output.setAttribute("aria-busy", "false");
  }
}

function showError(message) {
  output.replaceChildren(el("div", { class: "error", role: "alert" }, el("strong", {}, "Could not read it"), message));
}

// ---------- Result ----------

const POLICE = "law enforcement";

function verdictText(verdict, level) {
  if (verdict.acquitted && !verdict.final_offenses.length) return "Acquitted";
  if (!verdict.final_offenses.length) return "Not found in the text";
  return level === "group" ? pretty(verdict.final_group) : verdict.final_offenses.map(pretty).join(", ");
}

/** One level of the prediction (kind of crime, or exact offense) beside the Court's verdict. */
function predictionBlock(title, prediction, verdict, level) {
  const predicted = prediction.probabilities[0].offense;
  const actual = level === "group" ? verdict.final_group : verdict.final_offenses[0];
  const block = el("div", { class: "level" },
    el("div", { class: "verdict-row" },
      el("div", {},
        el("div", { class: "verdict-label" }, `${title}, predicted from the acts`),
        el("p", { class: "verdict-value" }, pretty(predicted))),
      el("div", {},
        el("div", { class: "verdict-label" }, "The Court's verdict"),
        el("p", { class: `verdict-value${verdict.acquitted ? " acquitted" : ""}` }, verdictText(verdict, level)))),
    el("div", { class: "bars" }, prediction.probabilities.map((p) =>
      el("div", { class: "bar-row" },
        el("span", {}, pretty(p.offense)),
        el("span", { class: "bar-track" }, el("span", { class: "bar-fill", style: { width: percent(p.probability), display: "block" } })),
        el("span", { class: "bar-value" }, percent(p.probability))))));
  if (actual) {
    block.append(el("p", { class: "match" }, predicted === actual ? "Matches the verdict." : "Differs from the verdict."));
  }
  const rule = prediction.rule;
  block.append(rule
    ? el("p", { class: "rule" }, "Mined rule that applies: ",
        el("b", {}, rule.acts.map(pretty).join(" → ")), " ⇒ ", el("b", {}, pretty(rule.offense)),
        ` (confidence ${percent(rule.confidence)}; seen in ${(rule.support * 100).toFixed(1)}% of past convictions).`)
    : el("p", { class: "rule" }, "No mined rule covers this sequence; the probabilities come from the logistic regression."));
  return block;
}

function render(result) {
  const parts = [];
  const card = el("section", { class: "card", "aria-label": "Prediction and verdict" },
    el("h3", {}, "Offense"),
    el("p", { class: "meta" }, `${result.sequence.length} acts found in ${result.narrative_sentences} sentences of the facts`));
  if (result.prediction) {
    card.append(predictionBlock("Kind of crime", result.prediction.group, result.verdict, "group"),
                predictionBlock("Exact offense", result.prediction.offense, result.verdict, "offense"));
  } else {
    card.append(el("p", {}, "No acts were found in the facts, so there is nothing to predict from. The Court's verdict: ",
                   el("b", {}, verdictText(result.verdict, "offense")), "."));
  }
  parts.push(card);

  if (result.sequence.length) {
    parts.push(el("section", { class: "card", "aria-label": "Act sequence" },
      el("h3", {}, "What happened, in order"),
      el("p", { class: "meta" }, "Each step is a sentence of the facts that names a new act. Police procedure is shown in grey."),
      el("ol", { class: "steps" }, result.sequence.map((step) =>
        el("li", {}, el("div", {},
          step.acts.map((act) => el("span", { class: act.category === POLICE ? "chip police" : "chip" }, pretty(act.label))),
          el("p", {}, step.sentence)))))));
  }
  output.replaceChildren(...parts);
}

// ---------- Findings ----------

async function loadFindings() {
  let findings;
  try {
    findings = await (await fetch("/api/findings")).json();
  } catch {
    return;
  }
  const byOffense = {};
  for (const row of findings.patterns) (byOffense[row.offense] ||= []).push(row);

  document.getElementById("patterns").replaceChildren(...Object.entries(byOffense).map(([offense, rows]) =>
    el("article", { class: "pattern-card" },
      el("h3", {}, pretty(offense)),
      el("p", { class: "meta" }, `${rows[0].decisions} convicted decisions`),
      el("ol", {}, rows.map((row) => el("li", {},
        el("div", {}, patternChips(row.pattern)),
        el("div", { class: "numbers" },
          `In ${percent(row.support)} of ${pretty(offense).toLowerCase()} decisions, ${percent(row.support_elsewhere)} of others · ${row.lift.toFixed(1)}× more common`)))))));

  const header = ["Predicting", "Test", "Model", "Accuracy", "Macro-F1"];
  document.getElementById("scores").replaceChildren(
    el("thead", {}, el("tr", {}, header.map((h, i) => el("th", { class: i > 2 ? "num" : null }, h)))),
    el("tbody", {}, findings.prediction.map((row) => el("tr", {},
      el("td", {}, row.level === "group" ? "Kind of crime" : "Exact offense"),
      el("td", {}, row.split),
      el("td", {}, pretty(row.model)),
      el("td", { class: "num" }, row.accuracy.toFixed(2)),
      el("td", { class: "num" }, row.macro_f1.toFixed(2))))));
}

/** "<{A}, {B, C}>" as chips with arrows between the steps. */
function patternChips(pattern) {
  const steps = pattern.replace(/^<|>$/g, "").split(/\},\s*\{/).map((s) => s.replace(/[{}]/g, "").split(/,\s*/));
  const nodes = [];
  steps.forEach((acts, i) => {
    if (i) nodes.push(el("span", { class: "arrow" }, "→"));
    for (const act of acts) nodes.push(el("span", { class: "chip" }, pretty(act)));
  });
  return nodes;
}

loadFindings();
