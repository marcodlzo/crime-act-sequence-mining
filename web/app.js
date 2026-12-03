"use strict";

const $ = (id) => document.getElementById(id);
const predictionSlot = $("prediction-slot");
const sequenceSlot = $("sequence-slot");
const calm = matchMedia("(prefers-reduced-motion: reduce)");

/** Build an element. Text children are added as text, never as HTML. */
function el(tag, props, ...children) {
  const node = document.createElement(tag);
  for (const [key, value] of Object.entries(props || {})) {
    if (value == null || value === false) continue;
    if (key === "class") node.className = value;
    else if (key === "style") for (const [name, v] of Object.entries(value)) node.style.setProperty(name, v);
    else if (key.startsWith("on")) node.addEventListener(key.slice(2), value);
    else node.setAttribute(key, value);
  }
  for (const child of children.flat()) {
    if (child == null || child === false) continue;
    node.append(child instanceof Node ? child : String(child));
  }
  return node;
}

const pretty = (label) => label.replaceAll("_", " ").toLowerCase().replace(/^\w/, (c) => c.toUpperCase());
const percent = (x) => (x > 0 && x < 0.01 ? "<1%" : `${Math.round(x * 100)}%`);
const count = (n, word) => `${n} ${word}${n === 1 ? "" : "s"}`;

/** A small sign beside the words that say the same thing. */
function icon(name) {
  const paths = { check: "M4 10.5l4 4 8-9", cross: "M5 5l10 10M15 5L5 15", question: "M7 7.2a3 3 0 1 1 4.4 2.7c-.9.5-1.4 1-1.4 2.1M10 15.4v.1",
                  play: "M6.5 4.5l9 5.5-9 5.5z", stop: "M5.5 5.5h9v9h-9z" };
  const svg = document.createElementNS("http://www.w3.org/2000/svg", "svg");
  svg.setAttribute("viewBox", "0 0 20 20");
  svg.setAttribute("aria-hidden", "true");
  const path = document.createElementNS(svg.namespaceURI, "path");
  for (const [key, value] of Object.entries({ d: paths[name], fill: "none", stroke: "currentColor", "stroke-width": 2.2 })) path.setAttribute(key, value);
  svg.append(path);
  return svg;
}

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
    $(other.getAttribute("aria-controls")).hidden = !selected;
  }
}
tabs.forEach((tab, i) => {
  tab.addEventListener("click", () => selectTab(tab));
  tab.addEventListener("keydown", (event) => {
    if (event.key !== "ArrowLeft" && event.key !== "ArrowRight") return;
    const next = tabs[(i + 1) % tabs.length];
    selectTab(next);
    next.focus();
  });
});

const urlBox = $("url");
$("form-url").addEventListener("submit", (event) => {
  event.preventDefault();
  readLink();
});
urlBox.addEventListener("input", markDemoCase);

function readLink() {
  const url = urlBox.value.trim();
  markDemoCase();
  if (!url) return showError("Paste a decision link first.");
  run($("url-button"), () => post("/api/analyze-url", { url }));
}

function markDemoCase() {
  for (const button of $("demo-cases").querySelectorAll("button")) button.setAttribute("aria-pressed", button.dataset.url === urlBox.value.trim());
}

async function loadDemoCases() {
  const cases = await (await fetch("/api/demo-cases")).json();
  $("demo-cases").replaceChildren(...cases.map((c) => el("li", {},
    el("button", { type: "button", "data-url": c.url, title: c.date, "aria-pressed": "false", onclick: () => { urlBox.value = c.url; readLink(); } }, c.name))));
  $("demo").hidden = !cases.length;
}

const textBox = $("text");
$("panel-text").addEventListener("submit", (event) => {
  event.preventDefault();
  if (!textBox.value.trim()) return showError("Paste the facts of a decision first.");
  run($("text-button"), () => post("/api/analyze-text", { text: textBox.value }));
});
textBox.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) $("panel-text").requestSubmit();
});
textBox.addEventListener("input", () => { $("example-note").hidden = true; });

let latest = 0; // Only the newest request may show its result.
async function run(button, request) {
  const mine = ++latest;
  button.disabled = true;
  predictionSlot.setAttribute("aria-busy", "true");
  predictionSlot.replaceChildren(el("p", { class: "note" }, el("b", {}, "Reading the decision…")));
  showActs(emptyActs(true));
  try {
    const result = await request();
    if (mine === latest) render(result);
  } catch (error) {
    if (mine === latest) showError(error.message);
  } finally {
    button.disabled = false;
    if (mine === latest) {
      predictionSlot.setAttribute("aria-busy", "false");
      // With one column the result is below the form, out of sight.
      if (matchMedia("(max-width: 860px)").matches) predictionSlot.scrollIntoView({ block: "start" });
    }
  }
}

function showError(message) {
  showActs(emptyActs());
  predictionSlot.replaceChildren(el("p", { class: "note", role: "alert" }, el("b", {}, "Could not read it"), message));
}

// The answer stays in view while a long decision scrolls, even when it is taller than the window.
const answerInner = $("answer-inner");
const keepAnswerInView = () => { answerInner.style.top = `${Math.min(0, innerHeight - answerInner.offsetHeight)}px`; };
new ResizeObserver(keepAnswerInView).observe(answerInner);
addEventListener("resize", keepAnswerInView);

// ---------- The answer ----------

const bar = (value) => el("span", { class: "track" }, el("span", { class: "fill", style: { width: `${value * 100}%` } }));

function verdictLine(verdict, level, predicted) {
  if (!verdict.final_offenses.length) return el("p", { class: "court" }, "Court’s verdict: ", el("b", {}, verdict.acquitted ? "Acquitted" : "not in the text"));
  const names = level === "group" ? [verdict.final_group] : verdict.final_offenses;
  const match = names[0] === predicted;
  return el("p", { class: "court" }, icon(match ? "check" : "cross"),
    el("span", {}, "Court’s verdict: ", el("b", {}, names.map(pretty).join(", ")), match ? ", a match" : ", not a match"));
}

/** Acts of a rule that share a sentence have no order between them. */
const evidenceText = (evidence, then) => evidence.map(({ acts }) => acts.map(pretty).join(" and ")).join(then);

/** One level of the prediction: the kind of crime, or the exact offense. */
function answer(title, prediction, verdict, level) {
  const [first, ...others] = prediction.probabilities;
  const name = pretty(first.offense), rule = prediction.rule;
  return el("section", { class: "answer" },
    el("p", { class: "small" }, title),
    el("p", { class: name.length > 12 ? "big long" : "big" }, el("span", {}, name), el("span", { class: "num" }, percent(first.probability))),
    verdictLine(verdict, level, first.offense),
    !prediction.sure && el("p", { class: "court" }, icon("question"), "Not sure, since no option reaches 50%"),
    el("div", { class: "bars" }, others.map((p) =>
      el("div", { class: "bar-row" }, el("span", {}, pretty(p.offense)), bar(p.probability), el("span", { class: "num" }, percent(p.probability))))),
    rule
      ? el("button", { type: "button", class: "rule", "aria-pressed": "false", title: "Show these acts in the facts", onclick: (event) => showEvidence(rule.evidence, event.currentTarget) },
        "Mined rule: ", el("b", { class: "evidence" }, evidenceText(rule.evidence, " → ")), " gives ", el("b", {}, pretty(rule.offense)), `, ${percent(rule.confidence)} confidence`)
      : el("p", { class: "rule" }, "No mined rule covers this sequence"));
}

function render(result) {
  predictionSlot.replaceChildren(...(result.prediction
    ? [answer("Predicted kind of crime", result.prediction.group, result.verdict, "group"),
       answer("Predicted offense", result.prediction.offense, result.verdict, "offense")]
    : [el("p", { class: "note" }, el("b", {}, "Nothing to predict from"), "No acts were found in the facts."), verdictLine(result.verdict, "offense")]));
  showActs(actsPanel(result));
}

// ---------- The acts, in order ----------

const POLICE = "law enforcement";
let file = null, playing = 0;
let showEvidence = () => {}; // Set by the acts on the page.

function showActs(nodes) {
  clearInterval(playing);
  if (file) file.destroy();
  file = null;
  sequenceSlot.replaceChildren(...nodes);
}

/** Before there are acts. While a decision is being read, the cards are leafed through. */
function emptyActs(reading) {
  const stage = el("div", { class: "file" });
  if (reading) queueMicrotask(() => {
    const cards = 7;
    let card = 0;
    file = CaseFile.mount(stage, cards, () => {});
    if (!calm.matches) playing = setInterval(() => file.choose(card++ % cards), 260);
  });
  return [el("div", { class: "acts-head" },
    el("div", {}, el("h2", {}, "Acts in the order narrated"), el("p", { class: "summary" }, "The acts of the decision will appear here.")),
    reading && el("div", {}, stage, el("p", { class: "caption small" })))];
}

/** Scroll to these rows, but only if they are not in view already. */
function reveal(first, last = first) {
  if (first.getBoundingClientRect().top < 40 || last.getBoundingClientRect().bottom > innerHeight - 40) first.scrollIntoView({ block: first === last ? "center" : "start" });
}

/** The sentence with the words that matched each act marked. */
function markedSentence(step, index) {
  const spans = step.acts.filter((act) => act.span).sort((a, b) => a.span[0] - b.span[0]);
  const nodes = [];
  let position = 0;
  for (const { span: [start, end], category } of spans) {
    if (start < position) continue;
    nodes.push(step.sentence.slice(position, start),
               el("mark", { class: category === POLICE ? "police" : null, style: { "--i": index } }, step.sentence.slice(start, end)));
    position = end;
  }
  nodes.push(step.sentence.slice(position));
  return el("p", {}, nodes);
}

/** "PEOPLE OF THE PHILIPPINES, PLAINTIFF-APPELLEE, VS. ..." as a normal title. Withheld names such as AAA or XXX stay as they are. */
const titleCase = (text) => text.replace(/[\p{L}\d]+/gu, (word, at) =>
  /^([A-Z])\1+\d*$/.test(word) || /^[IVX]{2,}$/.test(word) ? word
    : at && /^(of|the|and|vs|y|alias|in)$/i.test(word) ? word.toLowerCase()
    : word[0] + word.slice(1).toLowerCase());

function caseLines(info) {
  return [
    el("p", { class: "case" }, el("a", { href: info.url, target: "_blank", rel: "noopener" }, info.docket || "This decision"), info.date && `, ${info.date}. `,
      el("b", {}, info.in_study ? "Part of the study’s data." : "New to the models.")),
    el("p", { class: "case-title", title: titleCase(info.title) }, titleCase(info.title)),
  ];
}

function actsPanel(result) {
  const steps = result.sequence;
  const policeOnly = (step) => step.acts.every((act) => act.category === POLICE);
  const mixed = steps.some(policeOnly) && !steps.every(policeOnly);
  const total = steps.reduce((n, step) => n + step.acts.length, 0);

  const items = steps.map((step, i) => el("li", { class: policeOnly(step) ? "police-only" : null },
    el("div", {}, step.acts.map((act, n) => el("div", { class: act.category === POLICE ? "act police" : "act" },
      pretty(act.label), step.acts[n + 1]?.category !== act.category &&
        el("small", {}, act.category === POLICE ? "Police procedure" : pretty(act.category))))),
    markedSentence(step, i)));
  const list = el("ol", { class: "steps" }, items);
  const stage = el("div", { class: "file" });
  const caption = el("p", { class: "caption small" });
  const visible = () => items.filter((item) => !(list.classList.contains("no-police") && item.classList.contains("police-only")));

  let traced = null; // The rule whose evidence is shown.
  let touring = false; // Going through the steps slowly, with the page scrolling along.

  /** Show which step is chosen, in the list and in the caption under the cards. */
  function choose(row, jump) {
    const rows = visible();
    if (traced) {
      traced.setAttribute("aria-pressed", "false");
      traced = null;
      list.classList.remove("traced");
      items.forEach((item) => item.removeAttribute("data-thread"));
    }
    items.forEach((item) => item.classList.toggle("on", item === rows[row]));
    caption.textContent = row < 0 ? "Point at a card to find its sentence" : `${row + 1}. ${steps[items.indexOf(rows[row])].acts.map((act) => pretty(act.label)).join(", ")}`;
    if (jump && rows[row]) reveal(rows[row]);
  }
  function fillFile() {
    if (file) file.destroy();
    file = CaseFile.mount(stage, visible().length, (row, jump) => { stop(); choose(row, jump); });
    choose(-1);
  }
  function showPolice(shown) {
    stop();
    list.classList.toggle("no-police", !shown);
    fillFile();
  }
  const policeBox = el("input", { type: "checkbox", checked: "", onchange: () => showPolice(policeBox.checked) });

  const tourButton = el("button", { type: "button", class: "quiet", onclick: () => (touring ? stop() : play(1500, true)) });
  function setTouring(on) {
    touring = on;
    tourButton.replaceChildren(icon(on ? "stop" : "play"), on ? "Stop" : "Play in order");
  }
  setTouring(false);
  function stop() {
    clearInterval(playing);
    setTouring(false);
  }
  /** Go through the steps once. */
  function play(pace, tour) {
    stop();
    setTouring(tour);
    let next = 0;
    const turn = () => {
      const row = next < visible().length ? next++ : -1;
      if (row < 0) stop();
      choose(row, tour);
      file.choose(row);
    };
    playing = setInterval(turn, pace);
    if (!tour) return;
    turn();
    for (const scrolling of ["wheel", "touchmove"]) addEventListener(scrolling, stop, { once: true, passive: true });
  }

  /** Show the steps a mined rule rests on, with a line from the first to the last. A second click puts them away. */
  showEvidence = (evidence, button) => {
    const again = traced === button;
    const steps = evidence.map(({ step }) => items[step]);
    stop();
    if (!policeBox.checked && steps.some((item) => !visible().includes(item))) {
      policeBox.checked = true;
      showPolice(true);
    }
    choose(-1);
    file.choose(-1);
    if (again) return;

    const rows = visible(), places = steps.map((item) => rows.indexOf(item));
    const first = places[0], last = places[places.length - 1];
    list.style.setProperty("--pace", `${Math.min(110, 600 / (last - first + 1))}ms`);
    rows.forEach((item, i) => {
      item.classList.toggle("on", places.includes(i));
      item.style.setProperty("--turn", i - first);
      if (first < last && i >= first && i <= last) item.dataset.thread = i === first ? "first" : i === last ? "last" : "through";
    });
    list.classList.add("traced");
    file.raise(places);
    caption.textContent = evidenceText(evidence, ", then ");
    traced = button;
    button.setAttribute("aria-pressed", "true");
    reveal(steps[0], steps[steps.length - 1]);
  };

  // While the steps are played or a rule is shown, the pointer only passes over the rows.
  const chooseByHand = (row) => {
    if (touring || traced) return;
    clearInterval(playing);
    choose(row);
    file.choose(row);
  };
  items.forEach((item) => {
    item.addEventListener("pointerenter", () => chooseByHand(visible().indexOf(item)));
    item.addEventListener("pointerleave", () => chooseByHand(-1));
  });

  if (steps.length) queueMicrotask(() => {
    fillFile();
    // Once, go through the cards in order while the words are being marked.
    if (!calm.matches && steps.length <= 10) play(420, false);
  });

  return [
    el("div", { class: "acts-head" },
      el("div", {},
        el("h2", {}, "Acts in the order narrated"),
        result.case && caseLines(result.case),
        el("p", { class: "summary" }, steps.length
          ? `${count(total, "act")} in ${count(steps.length, "step")}, from ${count(result.narrative_sentences, "sentence")} of facts`
          : "No acts from the lexicon were found in the facts"),
        el("div", { class: "controls" },
          steps.length > 1 && tourButton,
          mixed && el("label", { class: "toggle" }, policeBox, "Show police procedure"))),
      steps.length > 0 && el("div", {}, stage, caption)),
    list,
  ];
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
  const mine = ++latest;
  textBox.value = EXAMPLE;
  $("example-note").hidden = false;
  showActs(emptyActs(true));
  post("/api/analyze-text", { text: EXAMPLE }).then((result) => { if (mine === latest) render(result); })
    .catch((error) => { if (mine === latest) showError(error.message); });
}

// ---------- The study's results ----------

const MODELS = { logistic: "Logistic regression", "sequential rules": "Sequential rules", majority: "Most common guess" };

const heads = (...names) => el("thead", {}, el("tr", {}, names.map((name) => el("th", { scope: "col", class: name === "Lift" ? "lift" : null }, name))));
const figure = (value, quiet, note) => el("td", {}, el("div", { class: quiet ? "figure other" : "figure" }, percent(value), bar(value), note && el("small", {}, note)));

async function loadFindings() {
  const findings = await (await fetch("/api/findings")).json();
  renderPatterns(findings.patterns);
  renderScores(findings.prediction);
}

function renderPatterns(patterns) {
  const byOffense = new Map();
  for (const row of patterns) byOffense.set(row.offense, [...(byOffense.get(row.offense) || []), row]);
  for (const rows of byOffense.values()) rows.sort((a, b) => b.lift - a.lift);
  const offenses = [...byOffense.keys()].sort((a, b) => byOffense.get(b)[0].lift - byOffense.get(a)[0].lift);
  const buttons = offenses.map((offense) => el("button", { type: "button", "aria-pressed": "false", onclick: () => show(offense) },
    pretty(offense), el("span", {}, byOffense.get(offense)[0].decisions)));

  function show(offense) {
    buttons.forEach((button, i) => button.setAttribute("aria-pressed", offenses[i] === offense));
    const rows = byOffense.get(offense);
    $("patterns").replaceChildren(el("table", {},
      el("caption", {}, `${pretty(offense)}, ${count(rows[0].decisions, "conviction")}`),
      heads("Acts in order", "In this offense", "In all others", "Lift"),
      el("tbody", {}, rows.map((row) => el("tr", {},
        el("td", { class: "sequence" }, patternText(row.pattern)),
        figure(row.support, false), figure(row.support_elsewhere, true),
        el("td", { class: "lift" }, `${row.lift < 10 ? row.lift.toFixed(1) : Math.round(row.lift)}×`))))));
  }
  $("offenses").replaceChildren(...buttons);
  if (offenses.length) show(offenses[0]);
}

/** "<{A}, {B, C}>" as "A → B and C". */
function patternText(pattern) {
  const steps = pattern.replace(/^<|>$/g, "").split(/\},\s*\{/).map((s) => s.replace(/[{}]/g, "").split(/,\s*/).map(pretty).join(" and "));
  return steps.flatMap((acts, i) => (i ? [" ", el("i", { "aria-label": "then" }, "→"), " ", acts] : [acts]));
}

function renderScores(rows) {
  $("scores").replaceChildren(...[["group", "Kind of crime"], ["offense", "Exact offense"]].map(([level, title]) => {
    const score = (model, crossValidated) => rows.find((row) => row.level === level && row.model === model && row.split.includes("cross") === crossValidated);
    return el("table", {}, el("caption", {}, title), heads("Model", "All years, cross-validated", "Tested on 2024 and 2025"),
      el("tbody", {}, Object.entries(MODELS).map(([model, name]) => el("tr", {}, el("th", { scope: "row" }, name),
        [true, false].map((crossValidated) => {
          const row = score(model, crossValidated);
          return row ? figure(row.accuracy, model === "majority", `F1 ${row.macro_f1.toFixed(2)}`) : el("td", {});
        })))));
  }));
}

showExample();
loadDemoCases().catch(() => {});
loadFindings().catch(() => {});
