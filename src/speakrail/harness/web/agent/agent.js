/* Speakrail's coding agent page: the agent's feed, live, over /agent/ws (harness/server.py agent_ws_handler), and a box to type to it.
 *   in:  {type: hello, view, feed} | {type: feed, entry} | {type: view, ...} | {type: error, detail}
 *   out: {cmd: send, text} | {cmd: stop} | {cmd: permission, allow} */
const $ = (id) => document.getElementById(id);
if (new URLSearchParams(location.search).has("embed")) document.body.classList.add("embed");
const feedEl = $("feed"), textEl = $("text"), sendEl = $("send"), stopEl = $("stop");
let ws = null, view = {}, retry = null, lastText = null;
const tools = {};          // tool call id -> its <details>
const asks = {};           // feed id of a permission question -> its card

const esc = (s) => String(s ?? "").replace(/[&<>"]/g, (c) => ({"&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;"}[c]));
// the agent's messages are markdown-ish: fenced code, inline code; the rest stays text
function md(s) {
  return esc(s).replace(/```[\w-]*\n?([\s\S]*?)```/g, (_, c) => `<pre>${c.replace(/\n$/, "")}</pre>`).replace(/`([^`\n]+)`/g, "<code>$1</code>");
}
const when = (t) => new Date(t * 1000).toLocaleTimeString([], {hour: "2-digit", minute: "2-digit", second: "2-digit"});
const atBottom = () => feedEl.scrollHeight - feedEl.scrollTop - feedEl.clientHeight < 80;
let lastActivity = Date.now();       // the newest feed entry: how long the agent has been quiet since
function add(node, stick) {
  $("empty").hidden = true;
  feedEl.appendChild(node);
  feedEl.appendChild($("thinking"));  // the thinking row stays last
  if (stick) feedEl.scrollTop = feedEl.scrollHeight;
}
function el(cls, html, tag = "div") { const n = document.createElement(tag); n.className = cls; n.innerHTML = html; return n; }

// ---------------------------------------------------------------- one feed entry
function render(e) {
  const stick = atBottom();
  lastActivity = Math.max(lastActivity, (e.t || 0) * 1000);
  switch (e.kind) {
    case "started": add(el("line", `agent started · ${when(e.t)}`), stick); break;
    case "user":
      add(el("msg user", `<div class="who">you · ${e.source === "typed" ? "typed" : "by voice"}${e.follow_up ? " · follow-up" : ""} · ${when(e.t)}</div><div class="body">${esc(e.text)}</div>`), stick);
      break;
    case "text": {
      const n = el("msg agent", `<div class="who">agent · ${when(e.t)}</div><div class="body">${md(e.text)}</div>`);
      lastText = {node: n, text: e.text.trim()}; add(n, stick); break;
    }
    case "thinking": {
      const d = el("think", `<summary>thinking</summary><div class="txt">${esc(e.text)}</div>`, "details");
      add(d, stick); break;
    }
    case "tool": {
      const inp = e.input || {};
      const d = el("tool", `<summary><span class="spin"></span><span class="name">${esc(e.name)}</span><span class="sum">${esc(e.summary || "")}</span><span class="st">${when(e.t)}</span></summary>` +
        `<div class="io"><div class="lbl">input</div><pre>${esc(inp.command ?? JSON.stringify(inp, null, 2))}</pre><div class="out"></div></div>`, "details");
      tools[e.call] = d; add(d, stick); break;
    }
    case "tool_result": {
      const d = tools[e.call];
      if (!d) break;
      d.querySelector(".spin")?.remove();
      if (e.is_error) { d.classList.add("err"); d.querySelector(".st").textContent = "error · " + d.querySelector(".st").textContent; }
      d.querySelector(".out").innerHTML = `<div class="lbl">output${e.cut ? ` (the last ${e.cut} characters cut)` : ""}</div><pre>${esc(e.output || "(nothing)")}</pre>`;
      if (stick) feedEl.scrollTop = feedEl.scrollHeight;
      break;
    }
    case "asks": {
      const inp = e.input || {};
      const c = el("card asks", `<div class="h">The agent asks permission · ${when(e.t)}</div><div class="what">${esc(inp.command ?? e.what)}</div>` +
        (inp.description ? `<div class="faint" style="font-size:13px;margin-top:4px">${esc(inp.description)}</div>` : "") +
        `<div class="btns"><button class="btn allow">Allow</button><button class="btn reject">Reject</button><span class="ans"></span></div>`);
      c.querySelector(".allow").onclick = () => answer(true);
      c.querySelector(".reject").onclick = () => answer(false);
      asks[e.id] = c; add(c, true);
      break;
    }
    case "permission": {
      const c = e.asked && asks[e.asked];
      const how = `${e.allow ? "allowed" : "refused"} ${e.by === "button" ? "here" : e.by === "voice" ? "by voice" : "by policy"}`;
      if (c) { c.dataset.answered = "1"; c.querySelectorAll("button").forEach((b) => b.disabled = true); c.querySelector(".ans").textContent = how; }
      else add(el("line", `${esc(e.what)} · ${how}`), stick);
      break;
    }
    case "interrupt": add(el("line bad", `stopped ${e.by === "button" ? "here" : "by voice"} · ${when(e.t)}`), stick); break;
    case "result": {
      if (lastText && lastText.text === String(e.text || "").trim()) lastText.node.remove();   // its last message is the result: shown once
      lastText = null;
      const s = e.duration_ms ? ` · ${(e.duration_ms / 1000).toFixed(0)} s` : "";
      add(el(`card result${e.ok || e.stopped ? "" : " bad"}${e.stopped ? " stopped" : ""}`, `<div class="h">${e.stopped ? "stopped" : e.ok ? "done" : "failed"}${s}${e.turns ? ` · ${e.turns} steps` : ""} · ${when(e.t)}</div><div class="txt">${md(e.text)}</div>`), stick);
      break;
    }
    case "exited": add(el("line bad", `the agent stopped (exit ${esc(e.rc)}) · ${when(e.t)}; the next message starts it again`), stick); break;
  }
}

// ---------------------------------------------------------------- the agent's state
function showView(v) {
  view = v;
  const st = v.asks ? "asks" : (v.state || "idle");
  const label = {idle: v.started ? "idle" : "not started", working: "working", done: "done", stopped: "stopped", error: "error", exited: "not running", asks: "waiting for you"}[st] || st;
  $("state").className = "pill " + st; $("state").textContent = label;
  $("workspace").textContent = v.workspace ? "workspace: " + v.workspace : "";
  const t = v.elapsed_s >= 60 ? `${Math.floor(v.elapsed_s / 60)}m${String(v.elapsed_s % 60).padStart(2, "0")}s` : `${v.elapsed_s || 0}s`;
  $("now").textContent = v.state === "working" ? `${t} · ${v.tools} tool calls · ${v.current ? "running " + v.current : "thinking"}${v.queued ? ` · ${v.queued} follow-up queued` : ""}` : "";
  stopEl.disabled = v.state !== "working";
  showThinking();
  // a question's buttons work while it is the one waiting (the view says which) and nobody has answered it yet
  for (const [id, c] of Object.entries(asks)) c.querySelectorAll("button").forEach((b) => b.disabled = +id !== v.asks_id || !!c.dataset.answered);
}
// while the agent works with no tool running and nothing asked, it is writing (thinking or a message): Qwen Code sends both only once
// finished, so a row with pulsing dots and the time since its last activity shows it is alive
function showThinking() {
  const on = view.state === "working" && !view.current && !view.asks;
  const row = $("thinking"), was = !row.hidden, stick = atBottom();   // (asked before the row grows the feed)
  row.hidden = !on;
  if (!on) return;
  const s = Math.max(0, Math.round((Date.now() - lastActivity) / 1000));
  $("since").textContent = s >= 2 ? ` · ${s} s` : "";
  if (stick) requestAnimationFrame(() => { feedEl.scrollTop = feedEl.scrollHeight; });   // after layout; kept pinned unless scrolled up
}
setInterval(() => { if (view.state === "working") { view.elapsed_s = (view.elapsed_s || 0) + 1; showView(view); } }, 1000);

// ---------------------------------------------------------------- the socket
function connect() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}${location.pathname.replace(/\/?$/, "/")}ws`);
  ws.onopen = () => { $("err").hidden = true; sendEl.disabled = !textEl.value.trim(); };
  ws.onmessage = (ev) => {
    const m = JSON.parse(ev.data);
    if (m.type === "hello") {
      feedEl.querySelectorAll(":scope > :not(#empty):not(#thinking)").forEach((n) => n.remove());
      lastActivity = Date.now();
      for (const k in tools) delete tools[k];
      for (const k in asks) delete asks[k];
      $("empty").hidden = m.feed.length > 0; lastText = null;
      m.feed.forEach(render); showView(m.view); feedEl.scrollTop = feedEl.scrollHeight;
    } else if (m.type === "feed") render(m.entry);
    else if (m.type === "view") showView(m);
    else if (m.type === "error") { $("err").textContent = m.detail; $("err").hidden = false; }
  };
  ws.onclose = () => {
    $("state").className = "pill offline"; $("state").textContent = "offline"; sendEl.disabled = true; stopEl.disabled = true;
    clearTimeout(retry); retry = setTimeout(connect, 2000);
  };
}
const send = (obj) => ws && ws.readyState === 1 && ws.send(JSON.stringify(obj));
function answer(allow) { send({cmd: "permission", allow}); }

// ---------------------------------------------------------------- the composer
function grow() { textEl.style.height = "auto"; textEl.style.height = Math.min(200, textEl.scrollHeight) + "px"; }
textEl.oninput = () => { grow(); sendEl.disabled = !textEl.value.trim() || !ws || ws.readyState !== 1; };
textEl.onkeydown = (e) => { if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); $("form").requestSubmit(); } };
$("form").onsubmit = (e) => {
  e.preventDefault();
  const text = textEl.value.trim();
  if (!text) return;
  send({cmd: "send", text}); textEl.value = ""; grow(); sendEl.disabled = true; feedEl.scrollTop = feedEl.scrollHeight;
};
stopEl.onclick = () => send({cmd: "stop"});
$("clear").onclick = () => {
  if (!confirm("Clear the agent? It stops what it is doing and forgets this session; the files in its workspace stay as they are.")) return;
  send({cmd: "clear"});
};
connect();
textEl.focus();
