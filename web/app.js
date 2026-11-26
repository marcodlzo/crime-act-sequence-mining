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

