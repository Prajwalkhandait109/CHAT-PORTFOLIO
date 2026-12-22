// Exercise event handlers without a network, browser or third-party dependencies.
const { test } = require("node:test");
const assert = require("node:assert/strict");
const fs = require("node:fs");
const vm = require("node:vm");
const { setImmediate: nextTick } = require("node:timers/promises");

class Element {
  value = "";
  maxLength = 1000;
  children = [];
  handlers = {};
  append(...nodes) { this.children.push(...nodes); }
  replaceChildren() { this.children = []; }
  addEventListener(type, handler) { this.handlers[type] = handler; }
  requestSubmit() { this.handlers.submit({ preventDefault() {} }); }
  focus() {}
  scrollIntoView() {}
  getContext() { return null; }
}

function start(fetch, hash = "") {
  const elements = {};
  const document = {
    querySelector(id) { return elements[id.slice(1)] ??= new Element(); },
    createElement() { return new Element(); },
  };
  vm.runInNewContext(fs.readFileSync("frontend/app.js", "utf8"), {
    document, fetch, AbortController, setTimeout, clearTimeout, URLSearchParams,
    location: { hash, search: "", pathname: "/" }, history: { replaceState() {} },
  });
  return elements;
}

test("project links prefill only, then submit JSON and render text", async () => {
  const calls = [];
  const ui = start(async (url, options) => {
    calls.push([url, options]);
    return Response.json({ response: "<b>content</b>", sources: ["Face AI"] });
  }, "#project=Face%20AI");
  assert.equal(calls.length, 0);
  assert.equal(ui.question.value, "Tell me about Face AI");
  ui.composer.requestSubmit();
  await nextTick();
  assert.equal(calls[0][0], "/chat");
  assert.equal(calls[0][1].method, "POST");
  assert.equal(JSON.parse(calls[0][1].body).question, "Tell me about Face AI");
  assert.equal(ui.messages.children[1].children[1].textContent, "<b>content</b>");
});

test("reset cancels a pending request and ignores late responses", async () => {
  const calls = [];
  const ui = start((url, opts) => new Promise(resolve => calls.push({ opts, resolve })));
  ui.question.value = "skills";
  ui.composer.requestSubmit();
  ui.question.value = "second";
  ui.composer.requestSubmit();
  assert.equal(calls.length, 1);
  ui.reset.handlers.click();
  assert.equal(calls[0].opts.signal.aborted, true);
  ui.question.value = "about";
  ui.composer.requestSubmit();
  calls[0].resolve(Response.json({ response: "old" }));
  await nextTick();
  assert.equal(ui.pending.hidden, false);
  calls[1].resolve(Response.json({ response: "new" }));
  await nextTick();
  assert.equal(ui.messages.children.length, 2);
  assert.equal(ui.messages.children[1].children[1].textContent, "new");
  assert.equal(ui.pending.hidden, true);
});

test("rate limiting restores the question and displays retry time", async () => {
  const ui = start(async () => new Response("", { status: 429, headers: { "Retry-After": "19" } }));
  ui.question.value = "projects";
  ui.composer.requestSubmit();
  await nextTick();
  assert.match(ui.messages.children[1].children[1].textContent, /19 seconds/);
  assert.equal(ui.question.value, "projects");
  assert.equal(ui.send.disabled, false);
});

test("a network failure preserves an in-progress draft", async () => {
  const ui = start(async () => { throw new Error("offline"); });
  ui.question.value = "skills";
  ui.composer.requestSubmit();
  ui.question.value = "another question";
  await nextTick();
  assert.equal(ui.question.value, "another question");
  assert.equal(ui.messages.children[1].className, "error");
});
