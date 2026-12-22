"use strict";

const input = document.querySelector("#question");
const send = document.querySelector("#send");
const intro = document.querySelector("#intro");
const thread = document.querySelector("#thread");
const starters = document.querySelector("#starters");
const messages = document.querySelector("#messages");
const pending = document.querySelector("#pending");
const composer = document.querySelector("#composer");
let active = null;

function drawWave() {
  const canvas = document.querySelector("#wave");
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const color = ctx.createLinearGradient(0, 0, canvas.width, 0);
  color.addColorStop(0, "#3157dc00");
  color.addColorStop(0.5, "#3157dcce");
  color.addColorStop(1, "#3157dc00");
  ctx.strokeStyle = color;
  ctx.lineWidth = 1.7;
  for (let i = 0; i < 28; i++) {
    ctx.beginPath();
    for (let x = 0; x <= canvas.width; x += 2) {
      const t = (x - 320) / 320;
      const y = 82 * Math.exp(-4 * t * t) * Math.sin(10 * t + i * 0.104)
        * Math.cos(3 * t - i * 0.046);
      ctx.lineTo(x, 88 + y);
    }
    ctx.stroke();
  }
}

function syncControls() {
  send.disabled = Boolean(active) || !input.value.trim();
  pending.hidden = !active;
}

function append(label, text, type, source) {
  const item = document.createElement("div");
  item.className = type;
  const name = document.createElement("strong");
  name.textContent = label;
  const body = document.createElement("p");
  body.textContent = text;
  item.append(name, body);
  if (source) {
    const note = document.createElement("small");
    note.textContent = source;
    item.append(note);
  }
  messages.append(item);
  item.scrollIntoView({ block: "nearest" });
}

async function ask(question) {
  if (active || !question) return;
  const controller = new AbortController();
  active = controller;
  intro.hidden = starters.hidden = true;
  thread.hidden = false;
  input.value = "";
  syncControls();
  append("You", question, "visitor");
  pending.scrollIntoView({ block: "nearest" });
  const timer = setTimeout(() => controller.abort(), 16000);
  try {
    const result = await fetch("/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question }),
      signal: controller.signal,
    });
    if (active !== controller) return;
    if (!result.ok) {
      const wait = Number(result.headers.get("Retry-After")) || 60;
      const message = result.status === 429
        ? "Please try again in " + wait + " seconds."
        : result.status === 422 ? "Please edit your question and try again."
        : "Please try again in a moment.";
      append("Couldn’t send", message, "error");
      if (!input.value) input.value = question;
      return;
    }
    const reply = await result.json();
    if (active !== controller) return;
    if (typeof reply.response !== "string" || !reply.response.trim()) throw new Error();
    append(
      reply.generated ? "AI assistant" : "From the portfolio",
      reply.response, "answer", reply.sources?.join(" · ")
    );
  } catch {
    if (active !== controller) return;
    append("Couldn’t send", controller.signal.aborted
      ? "The request timed out. Please try again."
      : "Check your connection and try again.", "error");
    if (!input.value) input.value = question;
  } finally {
    clearTimeout(timer);
    if (active === controller) {
      active = null;
      syncControls();
    }
  }
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  ask(input.value.trim());
});
input.addEventListener("input", syncControls);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    composer.requestSubmit();
  }
});
starters.addEventListener("click", (event) => {
  const button = event.target.closest("[data-question]");
  if (button) ask(button.dataset.question);
});
document.querySelector("#reset").addEventListener("click", () => {
  active?.abort();
  active = null;
  input.value = "";
  messages.replaceChildren();
  intro.hidden = starters.hidden = false;
  thread.hidden = true;
  syncControls();
  input.focus();
});

// A shared link may prefill a draft. Only a visitor action submits it.
const project = new URLSearchParams(location.hash.slice(1)).get("project");
const draft = new URLSearchParams(location.search).get("question");
if (project || draft) {
  input.value = (project ? "Tell me about " + project : draft).slice(0, input.maxLength);
  history.replaceState(null, "", location.pathname);
  input.focus();
}
syncControls();
drawWave();
