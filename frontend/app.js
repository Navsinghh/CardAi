// Chat client: posts to /api/chat and renders the Server-Sent Events it streams back.
const log = document.getElementById("log");
const form = document.getElementById("form");
const input = document.getElementById("message");
const send = document.getElementById("send");
const emptyState = document.getElementById("empty");
let threadId = null;

function el(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text !== undefined) node.textContent = text;
  return node;
}

function scroll() {
  log.scrollTop = log.scrollHeight;
}

function addMessage(who, text, extraClass) {
  const row = el("div", "row " + who);
  const bubble = el("div", "bubble" + (extraClass ? " " + extraClass : ""), text);
  row.appendChild(bubble);
  log.appendChild(row);
  scroll();
  return bubble;
}

// A bot reply: text with its inline [POL-FEE-007] citations turned into chips. Built from text nodes
// only (never innerHTML), so nothing in a model's answer can run as HTML.
// How each kind of source is named in the Sources list under an answer.
const LABELS = { ACCOUNT: "Your account", REQUEST: "Service request" };

// The final reply. If its text was streamed into a bubble already, that bubble is completed (its text
// replaced by the final message, which may differ if the reply check fell back to the verified notes).
function addReply(data, bubble = addMessage("bot", "")) {
  const r = data.reply;
  bubble.classList.remove("streaming");
  bubble.replaceChildren(el("p", "answer", r.message));

  if (r.citations.length) {
    const sources = el("div", "sources");
    sources.append(el("div", "sources-title", "Sources"));
    for (const c of r.citations) {
      const row = el("div", "source");
      row.append(el("span", "source-id", LABELS[c.doc_id] || c.doc_id), el("span", "", c.section));
      sources.append(row);
    }
    bubble.appendChild(sources);
  }

  if (r.judge_reasoning) {
    const review = el("details", "review");
    review.append(el("summary", "", "Judge's reasoning"), el("p", "", r.judge_reasoning));
    bubble.appendChild(review);
  }

  const tags = el("div", "tags");
  if (r.answer_type) tags.appendChild(el("span", "tag type", r.answer_type.replaceAll("_", " ")));
  if (r.request_id) tags.appendChild(el("span", "tag request", "request " + r.request_id));
  if (data.agents.length) tags.appendChild(el("span", "tag", "agents: " + data.agents.join(", ")));
  tags.appendChild(r.verified ? el("span", "tag ok", "verified") : el("span", "tag warn", "not verified"));
  bubble.appendChild(tags);
}

// A live list of what the graph is doing, filled from the stream's "step" events.
function addSteps() {
  const steps = el("details", "steps");
  steps.open = true;
  const summary = el("summary");
  summary.append(el("span", "spinner"), "Working...");
  const list = el("ol");
  steps.append(summary, list);
  log.appendChild(steps);
  scroll();
  return {
    add(step) {
      const li = el("li", /^(Not accepted|Citation check failed|Still not)/.test(step.text) ? "retry" : "");
      li.append(el("span", "node", step.node.replaceAll("_", " ")), el("span", "", step.text));
      list.appendChild(li);
      scroll();
    },
    finish(label) {
      summary.textContent = label + " (" + list.children.length + " steps)";
      steps.open = false;
    },
  };
}

// Yield {event, data} for each Server-Sent Event block ("event: x\ndata: {...}\n\n").
async function* readEvents(response) {
  const reader = response.body.pipeThrough(new TextDecoderStream()).getReader();
  let buffer = "";
  while (true) {
    const { value, done } = await reader.read();
    if (done) return;
    buffer += value;
    const blocks = buffer.split("\n\n");
    buffer = blocks.pop();
    for (const block of blocks) {
      const event = block.match(/^event: (.*)$/m)?.[1];
      const data = block.match(/^data: (.*)$/m)?.[1];
      if (event && data) yield { event, data: JSON.parse(data) };
    }
  }
}

async function ask(message) {
  emptyState.remove();
  addMessage("user", message);
  const steps = addSteps();
  send.disabled = input.disabled = true;
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        customer_id: document.getElementById("customer").value,
        message,
        thread_id: threadId,
      }),
    });
    if (!res.ok) throw new Error("HTTP " + res.status);
    let streamed = null; // the bubble the reply's tokens are written into as they arrive
    for await (const { event, data } of readEvents(res)) {
      if (event === "step") {
        steps.add(data);
        // the figure check rejected the streamed draft: the rewrite streams in its place
        if (streamed && data.node === "respond" && data.text.startsWith("Reply used figures")) {
          streamed.firstChild.textContent = "";
        }
      }
      if (event === "error") throw new Error(data.detail);
      if (event === "token") {
        if (!streamed) {
          steps.finish("How this answer was made");
          streamed = addMessage("bot", "", "streaming");
          streamed.append(el("p", "answer"));
        }
        streamed.firstChild.textContent += data.text;
        scroll();
      }
      if (event === "reply") {
        threadId = data.thread_id;
        steps.finish("How this answer was made");
        addReply(data, streamed || undefined);
        scroll();
      }
    }
  } catch (err) {
    steps.finish("Failed");
    addMessage("bot", "Sorry, something went wrong (" + err.message + ").", "error");
  } finally {
    send.disabled = input.disabled = false;
    input.focus();
  }
}

form.onsubmit = (e) => {
  e.preventDefault();
  const message = input.value.trim();
  if (!message) return;
  input.value = "";
  ask(message);
};

for (const chip of document.querySelectorAll(".chip")) {
  chip.onclick = () => ask(chip.textContent);
}

// Changing customer or pressing "New conversation" starts a fresh thread.
function reset() {
  threadId = null;
  log.replaceChildren(emptyState);
}
document.getElementById("new").onclick = reset;
document.getElementById("customer").onchange = reset;
