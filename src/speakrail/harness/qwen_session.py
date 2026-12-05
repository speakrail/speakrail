"""QwenSession: the live harness with Qwen4-35B-A3B as the brain, by prompting alone (no training), over OpenAI chat completions.

Everything that hears and speaks is MicroSession's, unchanged: the ASR words, the turn head and its endpoint rule (with the peek
and the silence fallback), TTS streaming with the phrase cache, playback, the tape, the browser protocol. Only the brain differs:

  context   a chat: the system prompt (persona, how the conversation works, examples), then user / assistant messages. A user
            message is what the recognizer heard since our last turn (and, with the coding module, the agent's news and its
            status line); an assistant message starts with its decision word: "Listen", "Speak: <words>", "Task: <words>" ...
            Append-only: a message, once sent, is never rewritten, so the engine reads only what is new (Qwen4's linear-
            attention layers can't be rewound cheaply; Strata resumes from its checkpoint at the last turn).
  calls     at the end of the user's turn (the endpoint rule's <complete>) and when the agent has news, never per word or on
            silence markers. One streamed chat completion: its first word decides. "Listen" -> nothing is said and the user's
            turn goes on; any other word -> what follows it is spoken (clauses to TTS as they arrive), and Task / Cancel /
            Allow / Reject also act on the agent. Line breaks are banned in a reply.
  barge-in  by rule, not by the model: a word over our speech that isn't a backchannel stops the reply. If at most undo_words
            of it had played, the user hadn't finished (an early start): the reply becomes "Listen". Otherwise it is kept as
            heard, and the user's next message starts with "(interrupting you)". Backchannels over our speech are ignored.
  coding    (CFG.coding) a Qwen Code agent (qwen_code_tool.py) in the workspace folder, on the same LLM engine. Task starts it
            or passes a follow-up on (the agent gets the user's own words and the recent conversation), Cancel interrupts it,
            Allow / Reject answer its permission question. Its news ([task asks permission], [task done], [task error]) waits for
            a quiet moment (we aren't speaking, the user isn't mid-turn) and goes in as a message the talker answers; while a
            task runs every user message carries a [task status] line, so "what's up?" is answered from facts.
  off       speculation, early start, listening notes, interjections, the local tools: the trained brain's, not wired here yet.

Per session (with a log dir): the same files as MicroSession; context.txt holds the chat as JSON, agent.jsonl the agent's events.
"""
from __future__ import annotations

import asyncio
import datetime
import json
import os
import re
import time
from dataclasses import replace

from . import protocol as P
from ..config import CFG
from .backchannel import is_backchannel
from .cascade import Session
from .session import DEFAULT_TZ, MicroCfg, MicroSession, Reply
from .tools import DEFAULT_CITY

MODEL = "qwen4-35b-a3b"                  # the name Strata's server serves it under (engines/llm/strata-docker/start.sh)
INTERRUPTED = "(interrupting you)"
WORDS = ("listen", "speak", "task", "cancel", "allow", "reject")
INLINE_WORD = re.compile(r"\s*\b(?:Speak|Task|Cancel|Allow|Reject|Listen):\s*")   # a second decision word inside a reply
# a Speak reply that promises to hand the work on ("On it, I'll have the agent look into that"): Qwen often labels its acknowledgement
# Speak, because it is spoken too. Its words say what it meant, so it becomes a Task (route_eval: 1 to 3 of 16 cases, depending on the prompt)
HANDOFF = re.compile(r"(?i)\b(i'?ll|i will|let me)\s+(have|get|ask|tell|let)\s+(the|my|our)\s+(coding\s+)?agent\b"
                     r"|\b(i'?ll|i will)\s+pass\s+(that|it|this|your request)\s+(on|along)\b|\bthe agent (will|is going to|can) (take a look|look into|sort|fix|handle)"
                     r"|\b(let me|i'?ll|i will)\s+(get\s+(that|it|this)\s+(going|started)|kick\s+(that|it|this)?\s*off|kick off\s+(that|the|this))")
# route_eval: with the tools on, requests for work on the computer were caught by the user's-organiser tools ("write me a script" ->
# todo_add, "check the README" -> list_add or web_search) instead of going to the coding agent. A call is taken for a Task when the
# user's words never asked for a list, a note or a reminder (organiser tools), or ask about their own files (web_search).
ORGANISER = {"todo_add", "list_add", "record_note"}
ASKS_ORGANISER = re.compile(r"(?i)\b(to-?dos?|lists?|notes?|remind|reminder|remember|shopping|grocer\w*|jot)\b")
OWN_FILES = re.compile(r"(?i)\b(my|our|the)\s+(project|repo|repository|code|files?|folder|workspace|script|tests?)\b|\breadme\b")


def misrouted(calls: list, said: str) -> bool:
    """with the coding module: is this tool call really work for the agent? (see above)"""
    names = {c["name"] for c in calls}
    if names <= ORGANISER and not ASKS_ORGANISER.search(said):
        return True
    return "web_search" in names and bool(OWN_FILES.search(said))


WORD_TAILS = ("Speak:", "Task:", "Cancel:", "Allow:", "Reject:", "Listen:")
AGENT_WAIT_S = 1.0                       # agent news waiting for a quiet moment is looked at again this often
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "qwen4_newline_ids.json")) as _f:
    NO_NEWLINES = {str(i): -100 for i in json.load(_f)["ids"]}

PROMPT_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "qwen_prompt.txt")


def system_prompt(coding: bool, city: str, date: str, path: str = PROMPT_FILE, search: bool = False, workspace: str = "") -> str:
    """the system prompt from data/qwen_prompt.txt (read on every call, so an edit applies to the next session): // comment lines out,
    <coding> ... </coding> kept only with the coding module and <no-coding> ... </no-coding> only without it (<search> the same for web
    search), the placeholders filled"""
    with open(path, encoding="utf-8") as f:
        text = "".join(l for l in f if not l.lstrip().startswith("//"))
    for tag, on in (("coding", coding), ("search", search)):
        keep, drop = (tag, "no-" + tag) if on else ("no-" + tag, tag)
        text = re.sub(rf"(?ms)^<{drop}>\n.*?^</{drop}>\n", "", text)      # a block: the marker lines and what is between them
        text = re.sub(rf"(?s)<{drop}>.*?</{drop}>", "", text)               # inside a line
        text = re.sub(rf"(?m)^</?{keep}>\n", "", text)
        text = re.sub(rf"</?{keep}>", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return (text.strip().replace("{interrupted}", INTERRUPTED).replace("{city}", city).replace("{date}", date)
            .replace("{workspace}", workspace or "its workspace"))


async def _prepend(first, gen):
    """the stream with one event put back in front (the decision loop read it already)"""
    try:
        yield first
        async for x in gen:
            yield x
    finally:
        await gen.aclose()                       # closing the wrapper closes the request


class QwenContext:
    """the chat the model sees (MicroSession keeps the brain's context in self.ctx; this one is messages, not token ids)"""
    def __init__(self, system: str):
        self.msgs: list[dict] = [{"role": "system", "content": system}]
        self.ids: list[int] = []                 # (token ids are the engine's business here)

    def render(self) -> str:
        return json.dumps(self.msgs, indent=1, ensure_ascii=False)


class QwenChat:
    """one streamed chat completion per call. It yields ("text", delta) as the reply is written, ("tool_start", None) when a tool call
    begins, and ("tools", [{id, name, arguments}]) at the end if it called tools. Closing the generator (or cancelling its task) closes
    the connection, which makes Strata stop the request."""
    def __init__(self, url: str, temperature: float, top_p: float, top_k: int, max_tokens: int, tools: list | None = None):
        self.url, self.temperature, self.top_p, self.top_k, self.max_tokens = url, temperature, top_p, top_k, max_tokens
        self.tools = tools or []

    def body(self, messages, stream=True, max_tokens=None):
        b = {"model": MODEL, "messages": messages, "stream": stream, "max_tokens": max_tokens or self.max_tokens,
             "reasoning_effort": "none", "temperature": self.temperature, "presence_penalty": 0.0}
        # no ban on line breaks (NO_NEWLINES): Qwen4's tool calls are XML over several lines, and a ban turned them into text the
        # server could not parse. Line breaks in what is spoken become spaces (_say)
        if self.temperature > 0:                 # every field explicit: Strata would otherwise fill in the model card's sampling
            b.update(top_p=self.top_p, top_k=self.top_k)
        if self.tools:
            b["tools"] = self.tools
        return b

    async def stream(self, http, messages):
        calls: dict[int, dict] = {}
        async with http.post(self.url, json=self.body(messages)) as r:
            if r.status != 200:
                raise RuntimeError(f"llm {r.status}: {(await r.text())[:300]}")
            async for line in r.content:
                line = line.decode(errors="replace").strip()
                if not line.startswith("data:") or line == "data: [DONE]":
                    continue
                j = json.loads(line[5:])
                for c in j.get("choices") or []:
                    delta = c.get("delta") or {}
                    if delta.get("content"):
                        yield "text", delta["content"]
                    for tc in delta.get("tool_calls") or []:
                        k = tc.get("index", 0)
                        if k not in calls:
                            calls[k] = {"id": tc.get("id") or f"call_{k}", "name": "", "arguments": ""}
                            yield "tool_start", None
                        f = tc.get("function") or {}
                        calls[k]["name"] += f.get("name") or ""
                        calls[k]["arguments"] += f.get("arguments") or ""
        if calls:
            yield "tools", [calls[k] for k in sorted(calls)]

    async def warm(self, http, messages):
        """read the system prompt once, so the first turn doesn't pay for it"""
        async with http.post(self.url, json=self.body(messages, stream=False, max_tokens=1)) as r:
            await r.read()


def first_word(raw: str, final: bool):
    """-> None (not sure yet), ("listen", None), or (word, where the spoken text starts in raw) for the other words; a reply that
    starts with none of them is spoken whole"""
    s = raw.lstrip()
    lead = len(raw) - len(s)
    if s.lower() == "listen":
        return "listen", None
    if not final and not s.endswith(":") and any((w + ":").startswith(s.lower()) for w in WORDS):
        return None
    m = re.match(r"(?i)(listen|speak|task|cancel|allow|reject)\b\s*:?\s*", s)
    if not m:
        return "speak", lead
    w = m.group(1).lower()
    return (w, None) if w == "listen" else (w, lead + m.end())


READ_TOOL = {"type": "function", "function": {
    "name": "read_my_things", "description": "Read back the user's notes, lists, to-dos and counters from this session.",
    "parameters": {"type": "object", "properties": {"what": {"type": "string", "enum": ["all", "notes", "lists", "todos", "counters"],
                                                            "description": "which of them; all if unsure"}}}}}
CHECK_AGAIN = re.compile(r"(?i)^\s*(okay,?\s*)?let me (check|look)[^.!?]*[.!?]\s*")   # Qwen's own lead-in after the harness said one


def _for_qwen(decl: dict) -> dict:
    """a tool declaration as Qwen gets it: todo_add's due date is optional (the trained catalog lists it as required, and Qwen would
    make one up)"""
    d = json.loads(json.dumps(decl))
    f = d["function"]
    if f["name"] == "todo_add":
        f["parameters"]["required"] = [r for r in f["parameters"].get("required", []) if r != "due"]
        # route_eval: "write me a script" and "look at my failing tests" went onto the to-do list instead of to the agent
        f["description"] = ("Add an item to the user's personal to-do list. Only when the user asks to put something on their to-do list "
                            "or to remind them of it; never for work they want done now.")
    elif f["name"] == "web_search":
        f["description"] += " For the public web only: never for the user's own files or projects."
    return d


class QwenSession(MicroSession):
    def __init__(self, cfg, hub, send, log_dir=None, mcfg: MicroCfg | None = None):
        cfg.spec = False                         # speculation forks the context; this brain is append-only
        m = replace(mcfg or MicroCfg(), claude=False, frontier=False, notes=False, allow_interject=False, early="off")
        self.coding = bool(CFG.coding)
        super().__init__(cfg, hub, send, log_dir, m)   # declares the local tools, reset_chat and web_search (SEARCH set) in self.decls
        tools = [_for_qwen(d) for d in self.decls]
        if self.m.tools:
            tools.append(READ_TOOL)                  # the trained catalog can add to lists but not read them back
        self.chat = QwenChat(self.m.url, self.m.reply_temp, self.m.reply_top_p, self.m.reply_top_k, self.m.reply_max_tokens, tools)
        self.pending: list[str] = []             # what the user said since the last call
        self.agent = None                        # the harness's coding agent (qwen_code_tool.shared()), when the module is on
        self.agent_news: list[str] = []          # its lines waiting for a quiet moment
        self.console: list[str] = []             # what the user did on the agent page: goes into the next message, starts no turn
        self.agent_check: asyncio.TimerHandle | None = None
        for k in ("barge_yield", "backchannels_ignored", "task", "cancel", "allow", "reject", "agent_calls"):
            self.counters[k] = 0

    # ------------------------------------------------------------------ the brain's context
    def _system_text(self):
        search = bool(self.m.search and self.cfg.search != "off")
        workspace = os.path.expanduser(CFG.coding_dir or os.path.join(CFG.home, "workspace"))
        text = system_prompt(getattr(self, "coding", False), DEFAULT_CITY, P.date_line(datetime.datetime.now(), DEFAULT_TZ),
                             search=search, workspace=workspace)
        rules = getattr(self, "user_rules", "")
        return text + ("\n\nThe user's standing instructions: " + rules.rstrip(".") + "." if rules else "")

    def _new_context(self, tools):
        return QwenContext(self.system)

    async def start(self):
        await Session.start(self)
        try:
            await self.chat.warm(self.http, self.ctx.msgs)
        except Exception as e:
            self.send({"type": "error", "where": "llm", "detail": repr(e)})
        self.decider = asyncio.create_task(self._decide_loop())
        self.send({"type": "brain", "brain": "qwen", "coding": self.coding, "system": self.system, "bias": {},
                   "end_rule": {"tau": self.m.tau, "k": self.m.k}})
        if self.coding:                          # the agent outlives this session: it is the harness's (the agent page uses it too)
            from .qwen_code_tool import shared
            self.agent = shared()
            self.agent.add_listener(self._on_agent)
            if self.agent.alive():
                self._agent_ui()

    async def close(self):
        if self.agent is not None:
            self.agent.remove_listener(self._on_agent)
        await super().close()

    # ------------------------------------------------------------------ inputs
    async def _process(self, batch):
        if self.reset_due is not None and (self.R is None or self.R.cut):   # the confirming reply was cut: reset now
            self._do_reset()
        for it in batch:
            if it[0] == "reply_end":
                self._reply_done(it[1])
        words = [x for x in batch if x[0] == "word"]
        complete = any(x[0] == "complete" for x in batch)
        R = self.R
        if R is not None and not R.cut and words:
            text = " ".join(x[1] for x in words)
            if is_backchannel(text):
                self.counters["backchannels_ignored"] += 1
                self._line(f"(backchannel over our speech: no barge-in, kept for the next message: {text!r})")
            else:
                self._barge(R, text)
        self.pending += [x[1] for x in words]
        for x in words:
            self._line(f"user  {x[1]}" + ("  (peek)" if x[2].get("peek") else ""))
        if self.R is not None and not self.R.cut:
            return                                # we are speaking and nobody spoke over us (a backchannel waits in pending)
        if complete and any(w != INTERRUPTED for w in self.pending):
            self._line("<complete>")
            await self._talk("complete")
        if self.agent_news:
            await self._deliver_news()            # now if it is quiet, else as soon as it is

    def _quiet(self) -> bool:
        """a moment for the agent's news: we aren't speaking and the user isn't in the middle of a turn"""
        return (self.R is None or self.R.cut) and not any(w != INTERRUPTED for w in self.pending) and self.spk_frames == 0

    async def _deliver_news(self):
        if not self._quiet():
            if self.agent_check is None:          # look again in a moment
                def again():
                    self.agent_check = None
                    self._push([("agent",)])
                self.agent_check = asyncio.get_running_loop().call_later(AGENT_WAIT_S, again)
            return
        self.counters["agent_calls"] += 1
        await self._talk("agent")

    def _barge(self, R: Reply, text: str):
        """a word over our speech: the reply stops where the user heard it (or is undone if they hadn't finished)"""
        played = R.played_words(self.onset_t or time.monotonic())
        if played <= self.m.undo_words:
            self.counters["undo"] += 1
            self._stop_reply(R, "undo (early start)")
            self._close_reply(R, heard=0)
            R.turn.cut = "undo"
            self._line(f"(early start undone: {played} reply words had played; the user goes on: {text!r})")
        else:
            self.counters["barge_yield"] += 1
            self._stop_reply(R, "yield")
            self._close_reply(R, heard=played)
            self.pending.append(INTERRUPTED)
            self._line(f"(barge-in on {text!r}: reply stopped after word {played})")
            self.send({"type": "decision", "t": self._rel(), "why": "barge rule", "set": "overlap", "decision": "yield", "probs": {}, "ms": 0})

    # ------------------------------------------------------------------ a call
    def _message(self, why) -> tuple[str, str]:
        """-> (the user message, the user's own words in it)"""
        said = " ".join(self.pending).strip()
        self.pending = []
        lines = [said] if said else []
        if why == "agent":                        # the agent's news goes in on its own: next to the user's words the talker reported
            lines += self.agent_news              # it and dropped what the user asked for (6 of 6 samples)
            self.agent_news = []
        lines += self.console                     # typed to the agent, or answered with a button, since the last call
        self.console = []
        if self.coding and why == "complete":
            status = self.agent.status() if self.agent is not None else "[task status] no task is running"
            lines.append(status)
            if status.startswith("[task asks permission]"):   # the talker has the question now: not again as news
                self.agent_news = [l for l in self.agent_news if not l.startswith("[task asks permission]")]
        return "\n".join(lines), " ".join(w for w in said.split() if w not in INTERRUPTED.split()) if said else ""

    async def _talk(self, why):
        text, said = self._message(why)
        self.ctx.msgs.append({"role": "user", "content": text})
        t0 = time.monotonic()
        gen = self.chat.stream(self.http, self.ctx.msgs)
        raw, dec, t_first = "", None, None
        try:
            async for kind, d in gen:
                t_first = t_first or time.monotonic()
                if kind == "tool_start":          # straight to a tool: the reply comes after its result
                    dec = first_word(raw, final=True)
                    if dec[0] == "listen":
                        dec = ("speak", len(raw))
                    gen = _prepend(("tool_start", None), gen)
                    break
                raw += d
                if (dec := first_word(raw, final=False)) is not None:
                    break
            if dec is None:
                dec = first_word(raw, final=True)
        except Exception as e:
            self.send({"type": "error", "where": "llm", "detail": repr(e)})
            self.ctx.msgs.append({"role": "assistant", "content": "Listen"})
            await gen.aclose()
            return
        word = dec[0] if self.coding or dec[0] in ("listen", "speak") else "speak"
        ms = round(((t_first or time.monotonic()) - t0) * 1000, 1)
        rec = {"t": self._rel(), "why": why, "set": "idle", "decision": word, "probs": {}, "ms": ms, "ctx": len(self.ctx.msgs)}
        self.calls_log.append(rec); self.counters["calls"] += 1; self.counters[word] = self.counters.get(word, 0) + 1
        self.send({"type": "decision", **rec})
        self._line(f"    CALL {why:14s} -> {word:12s} {ms:6.1f} ms  ({text[:100]!r})")
        if word == "listen":
            self.ctx.msgs.append({"role": "assistant", "content": "Listen"})
            try:                                  # let it end on its own (one more token), so the engine holds exactly that
                await asyncio.wait_for(self._drain(gen), 0.5)
            except asyncio.TimeoutError:
                pass
            await gen.aclose()
            return
        tr = self._close_user_turn(True)
        tr.t_llm_sent = t0
        R = Reply("speak", self.hub.new_utt(self), tr)
        R.qraw = raw
        self._adopt_reply(R)
        R.word, R.said = word, said
        R.task = asyncio.ensure_future(self._speak_stream(R, gen, raw[dec[1]:]))
        if word in ("task", "cancel", "allow", "reject"):
            asyncio.ensure_future(self._agent_act(word, said))

    @staticmethod
    async def _drain(gen):
        async for _ in gen:
            pass

    async def _speak_stream(self, R: Reply, gen, first: str):
        """the reply as it streams, in rounds: its words go to TTS; a round that ends in tool calls has them run (the trained brain's
        ToolBox, web search, reset_chat), and the round's message, its calls and their results go into the chat before the next round
        continues the same reply. A decision word at the start of a later round is not spoken (_say drops it)."""
        tr = R.turn
        R.round_w = 0                              # the words of earlier rounds are in their own messages already
        try:
            self._say(R, first)
            for rnd in range(self.m.tool_rounds + 1):
                calls = None
                held = None if not getattr(R, "filler", False) else ""   # after the filler: hold the start until a lead-in can be seen
                async for kind, d in gen:
                    if kind == "text":
                        R.qraw += d
                        tr.n_tokens += 1
                        if held is None:
                            self._say(R, d)
                            continue
                        held += d
                        if len(held.strip()) >= 24 or re.search(r"[.!?]", held):
                            self._say(R, CHECK_AGAIN.sub("", INLINE_WORD.sub(" ", held).lstrip(), count=1))
                            held = None
                    elif kind == "tools":
                        calls = d
                if held:
                    self._say(R, CHECK_AGAIN.sub("", INLINE_WORD.sub(" ", held).lstrip(), count=1))
                R.filler = False
                self._say(R, "", final=True)
                if not calls or rnd == self.m.tool_rounds:
                    break
                if rnd == 0 and self.m.tool_hold_ms > 0:
                    # the user may not be done (a pause the endpoint took for the end): a tool runs only once they have been quiet
                    # tool_hold_ms. If they go on, the early-start undo cancels this reply and the tool never runs (a counter went
                    # up twice: once for "count my push-ups." and once for the rest of the sentence)
                    await self._tool_hold(R)
                if rnd == 0 and self.coding and R.said and misrouted(calls, R.said):
                    self.counters["misroute_net"] = self.counters.get("misroute_net", 0) + 1
                    self._line(f"    (a tool call that is work for the agent: {[c['name'] for c in calls]} -> Task)")
                    if R.n_words() == 0:
                        self._say(R, "On it. ")
                    R.word, R.qraw = "task", "Task: " + (R.qraw.strip() or "On it.")
                    asyncio.ensure_future(self._agent_act("task", R.said))
                    break
                if (any(c["name"] == "web_search" for c in calls) and R.n_words() == R.round_w and not getattr(R, "hold", "")
                        and not getattr(tr, "search_filler", False)):                 # once per reply: a second search says nothing
                    # a search takes a second or two: if the model said nothing first, the harness does (as the trained brain's harness)
                    self._say(R, "Let me check. ")
                    self._flush(R, final=True)
                    tr.search_filler = R.filler = True
                    self.counters["search_fillers"] += 1
                results = []
                for c in calls:
                    try:
                        args = json.loads(c["arguments"] or "{}")
                    except ValueError:
                        args = {}
                    res = await self._run_tool(R, c["name"], args if isinstance(args, dict) else {})
                    R.units.append(("tool", c["name"], args, res))
                    results.append((c, res))
                self.ctx.msgs.append({"role": "assistant", "content": R.qraw.strip(),
                                      "tool_calls": [{"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                                     for c in calls]})
                for c, res in results:
                    self.ctx.msgs.append({"role": "tool", "tool_call_id": c["id"], "content": json.dumps(res, ensure_ascii=False)})
                R.round_w, R.qraw, R.tool_rounds = R.n_words(), "", getattr(R, "tool_rounds", 0) + 1
                await gen.aclose()
                gen = self.chat.stream(self.http, self.ctx.msgs)
            self._flush(R, final=True)
            tr.t_llm_done = time.monotonic()
            R.gen_done = True
            R.text = tr.reply = " ".join(u[1] for u in R.units if u[0] == "w")
            self._hist_reply(R)
            self._log({"type": "llm_done", "turn": tr.id, "utt": R.utt, "reply": R.text, "n_tokens": tr.n_tokens,
                       "ms": round((tr.t_llm_done - tr.t_llm_sent) * 1000)})
            self._line(f"    ASSISTANT: {R.text[:300]}")
            if self.coding and R.word == "speak" and R.said and HANDOFF.search(R.text):
                self.counters["handoff_net"] = self.counters.get("handoff_net", 0) + 1
                self._line("    (a Speak that promises a hand-off: it goes to the agent as a Task)")
                R.word = "task"
                R.qraw = re.sub(r"^\s*(speak\s*:?\s*)?", "Task: ", R.qraw, count=1, flags=re.I)   # the context says what was done
                asyncio.ensure_future(self._agent_act("task", R.said))
            self._maybe_finished(R)
        except asyncio.CancelledError:
            pass
        except Exception as e:
            self.send({"type": "error", "where": "reply", "detail": repr(e)})
            R.gen_done = True
            self._maybe_finished(R)
        finally:
            await gen.aclose()

    async def _run_tool(self, R: Reply, name: str, args: dict):
        if name != READ_TOOL["function"]["name"]:
            return await super()._run_tool(R, name, args)
        tb, what = self.toolbox, str(args.get("what") or "all")
        store = {"notes": tb.notes, "lists": tb.lists, "todos": tb.todos, "counters": tb.counters}
        result = store if what not in store else {what: store[what]}
        if not any(store.values()):
            result = {"empty": True, "note": "nothing saved in this session yet"}
        self.counters["tools"] += 1
        self.send({"type": "tool", "turn": R.turn.id, "name": name, "args": args, "result": result, "t": self._rel(), "ms": 0, "store": store})
        self._line(f"    TOOL {name}{json.dumps(args)} -> {json.dumps(result)[:200]}")
        return result

    def _say(self, R: Reply, text: str, final: bool = False):
        """spoken text as it streams. A decision word inside the reply ("On it. Speak: The agent wants ...": Qwen sometimes answers two
        things at once) is not spoken; a word that could still become one waits for the next delta."""
        buf = INLINE_WORD.sub(" ", getattr(R, "hold", "") + text.replace("\r", " ").replace("\n", " "))
        R.hold = ""
        if not final:
            last = re.search(r"\S*$", buf).group(0)
            if last and any(w.startswith(last) for w in WORD_TAILS):
                R.hold, buf = last, buf[: len(buf) - len(last)]
        if buf and R.turn.t_first_token is None and buf.strip():
            R.turn.t_first_token = time.monotonic()
        if buf:
            self._speak_text(R, buf)

    # ------------------------------------------------------------------ the coding agent
    def _recent(self, n=8) -> str:
        out = []
        for m in self.ctx.msgs[1:][-n:]:
            text = "\n".join(l for l in m["content"].split("\n") if not l.startswith("[task "))   # the agent's own lines: it knows them
            if text.strip():
                out.append(f"{'User' if m['role'] == 'user' else 'Assistant'}: {text}")
        return "\n".join(out)

    async def _agent_act(self, word, said):
        """Task / Cancel / Allow / Reject, on the agent"""
        try:
            if self.agent is None:
                self._line(f"    ({word}: the coding module is off)")
            elif word == "task":
                running = self.agent.state == "working"
                if running:
                    text = f"Follow-up from the user (spoken): {said}"
                else:
                    text = (f"{said}\n\nThe workspace is the current directory. This request was spoken and came through speech recognition, "
                            f"so it can contain recognition errors. The conversation with the voice assistant so far:\n{self._recent()}")
                await self.agent.send(text, new_task=not running, label=said, source="voice")
                self._line(f"    AGENT {'follow-up' if running else 'task'}: {said!r}")
            elif word == "cancel":
                r = await self.agent.interrupt(by="voice")
                self._line(f"    AGENT interrupted ({'ok' if r else 'no answer'})")
            elif self.agent.pending is None:
                self._line(f"    ({word}: the agent asked nothing)")
            else:
                await self.agent.answer_permission(word == "allow", by="voice")
                self._line(f"    AGENT permission: {word}")
        except Exception as e:
            self.send({"type": "error", "where": "agent", "detail": repr(e)})
            self._line(f"    AGENT error: {e!r}")
        self._agent_ui()

    def _on_agent(self, kind, info):
        """the agent's events (on the event loop): its news goes to the talker at a quiet moment; what the user did on the agent page
        goes into the talker's next message without a turn of its own; the voice UI's card follows the agent"""
        if kind == "feed":
            k, src = info.get("kind"), info.get("source") or info.get("by")
            if k == "user" and src == "typed":
                self.console.append(f"[console] the user typed to the agent: {' '.join(str(info.get('text', '')).split())[:300]}")
            elif k == "permission":                # answered, however: the question is not news any more (it was asked again after a
                self.agent_news = [l for l in self.agent_news if not l.startswith("[task asks permission]")]   # spoken yes)
                if src == "button":
                    self.console.append(f"[console] the user {'allowed' if info.get('allow') else 'refused'} it on the agent page: {info.get('what')}")
            elif k == "interrupt" and src == "button":
                self.console.append("[console] the user stopped the task on the agent page")
            if k in ("user", "permission", "interrupt", "result"):
                self._agent_ui()
            return
        if kind == "cleared":                     # a fresh agent: nothing of the old one is left to report
            self.agent_news = []
            self.console.append("[console] the user cleared the agent: it starts fresh and remembers nothing of the earlier tasks")
            self._agent_ui()
            return
        if kind == "stopped":
            self._agent_ui()
            return
        if kind == "asks":
            self.agent_news.append(f"[task asks permission] may it run {info['what']}?")
        elif kind == "done":
            self.agent_news.append(f"[task done] {' '.join(str(info.get('result', '')).split())[:700]}")
        elif kind == "error":
            self.agent_news.append(f"[task error] {' '.join(str(info.get('result', '')).split())[:300]}")
        elif kind == "exited" and not self.closed:
            self.agent_news.append("[task error] the agent stopped unexpectedly")
        if kind != "status":
            self._line(f"    AGENT {kind}: {self.agent_news[-1] if self.agent_news else ''}")
            self._push([("agent",)])
        self._agent_ui()

    def _agent_ui(self):
        if self.agent is not None and not self.closed:
            self.send({"type": "agent", **self.agent.view()})

    # ------------------------------------------------------------------ the reply's message
    def _close_reply(self, R: Reply, heard: int | None):
        """R's assistant message, once: all it generated (heard=None), "Listen" (heard=0: undone), or the words the user heard"""
        if getattr(R, "closed_msg", False):
            return
        R.closed_msg = True
        if heard is None:
            raw = R.qraw.strip()
            m = re.match(r"(?i)(listen|speak|task|cancel|allow|reject)\b\s*:?\s*", raw)
            head = raw[:m.end()] if m else ""
            if head.strip().lower().startswith("speak"):   # Speak is implicit: the chat keeps plain answers plain
                head = ""
            content = head + INLINE_WORD.sub(" ", raw[m.end() if m else 0:]).strip()
        elif heard == 0:
            content = "Listen"
        else:                                      # the words heard in the last round: earlier rounds are in their own messages
            word = (first_word(R.qraw, final=True) or ("speak", 0))[0] if R.qraw.strip() else "speak"
            words = [u[1] for u in R.units if u[0] == "w"][getattr(R, "round_w", 0):heard]
            content = ("" if word == "speak" else f"{word.capitalize()}: ") + " ".join(words) + " —"
        self.ctx.msgs.append({"role": "assistant", "content": content})

    def _reply_done(self, R: Reply):
        """the reply played to its end"""
        if R is not self.R or R.cut:
            return
        self._close_reply(R, None)
        self._line("(reply ends)")
        self.R = None
        self._after_speech()
        self._unduck()
        if self.reset_due is not None:            # reset_chat was confirmed in this reply
            self._do_reset()
        if self.agent_news:
            self._push([("agent",)])

    def _do_reset(self):
        """reset_chat, confirmed: a fresh chat (the system prompt with the user's standing instructions, if they gave any); the notes,
        lists and to-dos stay, the coding agent too"""
        rules, self.reset_due = self.reset_due or "", None
        self.n_resets += 1
        if self.log_dir:
            try:
                with open(f"{self.log_dir}/context_before_reset_{self.n_resets}.txt", "w") as f:
                    f.write(self.ctx.render())
            except OSError:
                pass
        self.hist = []; self.__dict__.pop("hist_keys", None); self.reset_ask = None
        self.user_rules = rules
        self.system = self._system_text()
        self.ctx = QwenContext(self.system)
        self.pending = []
        self._line(f"(chat reset #{self.n_resets}" + (f"; standing instructions: {rules!r})" if rules else ")"))
        self.send({"type": "reset", "n": self.n_resets, "instructions": rules})
        self.send({"type": "brain", "brain": "qwen", "coding": self.coding, "system": self.system, "bias": {},
                   "end_rule": {"tau": self.m.tau, "k": self.m.k}})

        async def warm():
            try:
                await self.chat.warm(self.http, self.ctx.msgs)
            except Exception as e:
                self.send({"type": "error", "where": "llm", "detail": repr(e)})
        asyncio.ensure_future(warm())

    def _cancel_reply(self, reason: str):
        """the UI's interrupt button / session close"""
        R = self.R
        if R is None or R.cut:
            return
        if reason != "session closed":
            heard = max(1, R.played_words(time.monotonic())) if R.segs else 0
            self._close_reply(R, heard)
            self._line(f"(cut by {reason} after reply word {heard})")
        self._stop_reply(R, reason)
