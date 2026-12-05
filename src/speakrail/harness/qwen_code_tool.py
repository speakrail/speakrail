"""The qwen brain's coding module: Qwen Code (github.com/QwenLM/qwen-code) as a background agent, driven over stream-json.

One agent per harness process (shared(): the voice session and the agent page both use it, and it outlives a voice session), started at
its first task: a container of engines/agent/qwen-code's image with only the workspace folder mounted (read-write, at the same path),
running as this user, on the host network so it reaches the LLM engine (the same Strata server the talker uses). Its Qwen Code
session lives as long as the harness, so later tasks remember earlier ones.

    send(text, new_task, label, source)   a new task (starts the container if needed) or a follow-up to the running one
    interrupt(by)                         stop the current task; the session stays
    answer_permission(allow, by)          the answer to the pending can_use_tool request
    status() / view()                     one line for the talker / a summary for the UI
    feed                                  everything that happened, for the agent page: the messages sent to it (by voice or typed), its
                                          messages and thinking, each tool call with its input and output, permission questions and
                                          answers, results

    clear(by)                             a fresh start: the session ends and the feed empties (the workspace's files stay)

Listeners (add_listener) are called on the event loop with (kind, info): "feed" (a new feed entry), "status" (a tool call started),
"asks" (a permission question), "done", "stopped", "error", "exited", "cleared".

Permissions: Qwen Code runs with --approval-mode auto-edit, so it edits files in the workspace without asking; a shell command on the
SAFE list (tests, reading, searching, git status) is allowed by policy; anything else becomes a question for the user (`pending`).
ask_user_question is refused with a note: the user is talking to the voice, not watching the agent.
"""
from __future__ import annotations

import asyncio
import collections
import itertools
import json
import os
import re
import subprocess
import time
import uuid

AGENT_NOTE = ("You work in the background for a voice assistant; the user is talking to the assistant, not watching you. Do not ask "
              "the user questions: make sensible choices and state them in your final message. Follow-up messages from the user may "
              "arrive while you work; take them into account. Make the final message short, one to three plain sentences that will "
              "be read aloud: what you did or found and the test result, no code, no markdown. For Python packages use uv: a "
              "project's own venv (uv venv, uv pip install, uv run), never pip into the system Python; this container is "
              "temporary, and only the workspace (with the venvs and uv's cache in it) stays.")
SAFE = re.compile(r"^\s*(python3? -m (unittest|pytest)|pytest|npm (test|run test)|cargo test|go test|ls|cat|head|tail|wc|grep|rg|"
                  r"find(?!.*-(delete|exec))|git (status|diff|log|show|branch)|sed -n|echo|pwd|tree|file|stat|du)\b")
FILTER = re.compile(r"^\s*(head|tail|grep|rg|wc|sort|uniq|cut)(\s+[\w.\-=/'\" ]*)?\s*$")   # what may read a safe command's output
CD = re.compile(r"^cd\s+(\"[^\"]*\"|'[^']*'|\S+)\s*$")
OUTPUT_MAX = 20000                                   # characters of a tool's output kept in the feed
FEED_MAX = 3000


def auto_allow(tool: str, inp: dict, workspace: str = "") -> bool:
    """the policy: reading, searching and editing in the workspace are fine; a shell command only if every command in it is: a cd into
    the workspace, or a safe command whose output may be merged (2>&1) and piped into readers (`pytest 2>&1 | tail -40`). Commands may
    be chained with ; && ||. Redirection, substitution and anything else ask the user."""
    if tool in ("run_shell_command", "shell", "bash", "Bash"):
        cmd = str(inp.get("command", "")).replace("2>&1", " ")
        if not cmd.strip() or re.search(r"[`$<>]", cmd):
            return False
        for part in re.split(r"\s*(?:&&|\|\||;)\s*", cmd.strip()):
            if not part:
                continue
            m = CD.match(part)
            if m:
                where = m.group(1).strip("\"'")
                if not workspace or not os.path.normpath(os.path.join(workspace, where)).startswith(os.path.normpath(workspace)):
                    return False
                continue
            first, *rest = part.split("|")
            if not SAFE.match(first) or any(not FILTER.match(r) for r in rest):
                return False
        return True
    return tool not in ("web_fetch", "web_search", "ask_user_question")


def _short(s, n=70):
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 1] + "…"


def _text_of(content) -> str:
    """a tool result's content: a string, or a list of text parts"""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(p.get("text", "")) if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else json.dumps(content, ensure_ascii=False)


class QwenCodeAgent:
    def __init__(self, llm_base: str, workspace: str, image: str, name: str, model: str = "qwen4-35b-a3b", log_dir: str | None = None):
        self.llm_base, self.workspace, self.image, self.name, self.model = llm_base, workspace, image, name, model
        self.log = None
        if log_dir:
            os.makedirs(log_dir, exist_ok=True)
            self.log = open(os.path.join(log_dir, "agent.jsonl"), "a", buffering=1)
        self.listeners: list = []
        self.proc = None
        self.reader = None
        self.launching = asyncio.Lock()
        self.ctl_waiters: dict[str, asyncio.Future] = {}
        self.state = "idle"                  # idle | working | done | stopped | error | exited
        self.pending: dict | None = None     # a permission question waiting for the user: {id, tool, input, what, feed_id}
        self.permissions: list[tuple] = []   # (what, allowed, by)
        self.tools = 0                       # tool calls in the current task
        self.current: str | None = None      # the tool call in flight ("run_shell_command: pytest")
        self.recent = collections.deque(maxlen=8)   # the latest tool calls, for the voice UI's card
        self.last_text = ""
        self.results: list[str] = []
        self.task_t0: float | None = None
        self.task_text = ""
        self.queued = 0                      # follow-ups sent while it worked: Qwen Code takes each as its next turn
        self.interrupted = False             # the current turn was stopped: its result is a stop, not an error
        self.feed: collections.deque = collections.deque(maxlen=FEED_MAX)
        self.ids = itertools.count(1)

    # ------------------------------------------------------------------ listeners and the feed
    def add_listener(self, fn):
        self.listeners.append(fn)

    def remove_listener(self, fn):
        if fn in self.listeners:
            self.listeners.remove(fn)

    def _tell(self, kind, info):
        for fn in list(self.listeners):
            try:
                fn(kind, info)
            except Exception as e:                       # noqa: BLE001 -- one broken page must not stop the agent
                print(f"[agent] a listener failed: {e!r}", flush=True)

    def _feed(self, kind, **kw) -> dict:
        e = {"id": next(self.ids), "t": round(time.time(), 2), "kind": kind, **kw}
        self.feed.append(e)
        self._rec(**{"feed": kind, **{k: v for k, v in kw.items() if k != "output"}})
        self._tell("feed", e)
        return e

    # ------------------------------------------------------------------ process
    def command(self) -> list[str]:
        os.makedirs(self.workspace, exist_ok=True)
        uv = os.path.join(self.workspace, ".uv")        # uv's cache and the Pythons it installs: in the workspace, so they stay
        return ["docker", "run", "--rm", "-i", "--network", "host", "--name", self.name, "--user", f"{os.getuid()}:{os.getgid()}",
                "-v", f"{self.workspace}:{self.workspace}", "-w", self.workspace,
                "-e", f"UV_CACHE_DIR={uv}/cache", "-e", f"UV_PYTHON_INSTALL_DIR={uv}/python", "-e", "UV_LINK_MODE=copy", self.image,
                "--input-format", "stream-json", "-o", "stream-json", "--append-system-prompt", AGENT_NOTE,
                "--auth-type", "openai", "--openai-base-url", self.llm_base, "--openai-api-key", "local", "-m", self.model,
                "--approval-mode", "auto-edit"]

    async def _launch(self):
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)    # one a crashed harness left behind
        self.proc = await asyncio.create_subprocess_exec(*self.command(), stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                         stderr=asyncio.subprocess.DEVNULL, limit=1 << 24)
        self.reader = asyncio.ensure_future(self._read())
        await asyncio.wait_for(self._control({"subtype": "initialize"}), 120)
        self._feed("started", workspace=self.workspace)

    def alive(self) -> bool:
        return self.proc is not None and self.proc.returncode is None

    async def _write(self, obj):
        self.proc.stdin.write((json.dumps(obj) + "\n").encode())
        await self.proc.stdin.drain()

    async def _control(self, request: dict, timeout: float = 30):
        rid = str(uuid.uuid4())
        fut = self.ctl_waiters[rid] = asyncio.get_running_loop().create_future()
        await self._write({"type": "control_request", "request_id": rid, "request": request})
        return await asyncio.wait_for(fut, timeout)

    # ------------------------------------------------------------------ what the user does (by voice through the talker, or typed)
    async def send(self, text: str, new_task: bool, label: str = "", source: str = "voice"):
        """a new task (starts the agent if needed) or a follow-up to the running one; label: what the UI shows for it"""
        async with self.launching:
            if not self.alive():
                await self._launch()
        follow_up = not new_task and self.state == "working"
        if follow_up:
            self.queued += 1
            self.recent.append(f"follow-up: {_short(label or text, 60)}")
        else:
            self.tools, self.current, self.task_t0, self.task_text, self.last_text = 0, None, time.monotonic(), label or text, ""
            self.recent.clear()
        self.state = "working"
        self._feed("user", text=label or text, source=source, follow_up=follow_up)
        await self._write({"type": "user", "session_id": "", "parent_tool_use_id": None, "message": {"role": "user", "content": text}})
        self._tell("status", {})

    async def interrupt(self, by: str = "voice"):
        if not self.alive() or self.state != "working":
            return None
        try:
            r = await self._control({"subtype": "interrupt"})
        except asyncio.TimeoutError:
            r = None
        self.interrupted = r is not None
        self._feed("interrupt", by=by, ok=r is not None)
        return r

    async def clear(self, by: str = "button"):
        """a fresh start: the running task stops, the Qwen Code session ends (the next message starts a new one, which remembers
        nothing), the feed and the counters are emptied. The workspace's files stay as they are."""
        self.clearing = True
        try:
            if self.alive():
                try:
                    self.proc.stdin.close()
                    await asyncio.wait_for(self.proc.wait(), 10)
                except Exception:
                    pass
            subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
            if self.reader is not None:
                await asyncio.gather(self.reader, return_exceptions=True)
        finally:
            self.clearing = False
        self.proc = self.reader = None
        for f in self.ctl_waiters.values():
            if not f.done():
                f.cancel()
        self.ctl_waiters.clear()
        self.state, self.pending, self.permissions, self.tools, self.current = "idle", None, [], 0, None
        self.recent.clear(); self.results.clear(); self.feed.clear()
        self.last_text, self.task_t0, self.task_text, self.queued, self.interrupted = "", None, "", 0, False
        self._rec(kind="cleared", by=by)
        self._tell("cleared", {"by": by})

    async def answer_permission(self, allow: bool, by: str = "voice"):
        p, self.pending = self.pending, None
        if p:
            self.permissions.append((p["what"], allow, by))
            await self._reply(p["id"], allow, None if allow else "The user said no.")
            self._feed("permission", what=p["what"], allow=allow, by=by, asked=p["feed_id"])
            self._tell("status", {})

    # ------------------------------------------------------------------ events
    async def _read(self):
        while True:
            line = await self.proc.stdout.readline()
            if not line:
                if getattr(self, "clearing", False):
                    return
                self.state = "exited" if self.state != "error" else self.state
                self._feed("exited", rc=self.proc.returncode)
                self._tell("exited", {})
                return
            try:
                ev = json.loads(line)
            except ValueError:
                continue
            t = ev.get("type")
            if t == "control_response":
                r = ev.get("response") or {}
                fut = self.ctl_waiters.pop(r.get("request_id"), None)
                if fut and not fut.done():
                    fut.set_result(r)
                continue
            if t == "control_request" and (ev.get("request") or {}).get("subtype") == "can_use_tool":
                await self._permission(ev)
                continue
            self._track(ev)

    async def _permission(self, ev):
        req = ev["request"]
        tool, inp = req.get("tool_name"), req.get("input") or {}
        what = f"{tool}: {_short(inp.get('command') or inp.get('file_path') or inp.get('url') or json.dumps(inp), 80)}"
        if tool == "ask_user_question":
            self.permissions.append((what, False, "policy"))
            await self._reply(ev["request_id"], False, "The user is not available for questions. Make a sensible choice yourself and say which in your final message.")
            self._feed("permission", what=what, allow=False, by="policy", asked=None)
            return
        if auto_allow(tool, inp, self.workspace):
            self.permissions.append((what, True, "policy"))
            await self._reply(ev["request_id"], True)
            return
        e = self._feed("asks", what=what, tool=tool, input=inp)
        self.pending = {"id": ev["request_id"], "tool": tool, "input": inp, "what": what, "feed_id": e["id"]}
        self._tell("asks", {"what": what})

    async def _reply(self, rid, allow, message=None):
        body = {"behavior": "allow"} if allow else {"behavior": "deny", "message": message or "The user said no."}
        await self._write({"type": "control_response", "response": {"subtype": "success", "request_id": rid, "response": body}})

    def _track(self, ev):
        t = ev.get("type")
        msg = ev.get("message") if isinstance(ev.get("message"), dict) else {}
        content = msg.get("content") if isinstance(msg.get("content"), list) else []
        if t == "assistant":
            for c in content:
                k = c.get("type")
                if k == "tool_use":
                    self.tools += 1
                    inp = c.get("input") or {}
                    what = inp.get("command") or inp.get("file_path") or inp.get("path") or inp.get("pattern") or inp.get("query") or ""
                    self.current = f"{c.get('name')}: {_short(what, 60)}"
                    self.recent.append(self.current)
                    self._feed("tool", call=c.get("id"), name=c.get("name"), input=inp, summary=_short(what, 120))
                    self._tell("status", {})
                elif k == "text" and c.get("text", "").strip():
                    self.last_text = c["text"].strip()
                    self._feed("text", text=c["text"])
                elif k == "thinking" and c.get("thinking", "").strip():
                    self._feed("thinking", text=c["thinking"])
        elif t == "user":
            for c in content:
                if c.get("type") == "tool_result":
                    out = _text_of(c.get("content"))
                    self._feed("tool_result", call=c.get("tool_use_id"), is_error=bool(c.get("is_error")),
                               output=out[:OUTPUT_MAX], cut=max(0, len(out) - OUTPUT_MAX))
                    self.current = None
        elif t == "result":
            ok = not ev.get("is_error")
            stopped, self.interrupted = self.interrupted, False
            if self.queued > 0:                  # a follow-up is next: it goes on working
                self.queued -= 1
                self.state = "working"
            else:
                self.state = "stopped" if stopped else "done" if ok else "error"
            self.results.append(str(ev.get("result") or self.last_text))
            self.current = None
            self._feed("result", ok=ok, stopped=stopped, text=self.results[-1], duration_ms=ev.get("duration_ms"), turns=ev.get("num_turns"))
            self._tell("stopped" if stopped else "done" if ok else "error", {"result": self.results[-1]})

    def _rec(self, **kw):
        if self.log:
            kw["t"] = round(time.time(), 2)
            self.log.write(json.dumps(kw, ensure_ascii=False, default=str) + "\n")

    # ------------------------------------------------------------------ for the talker and the UI
    def elapsed(self) -> float:
        return time.monotonic() - self.task_t0 if self.task_t0 else 0.0

    def status(self) -> str:
        if self.pending:
            return f"[task asks permission] may it run {self.pending['what']}? (waiting for the user's yes or no)"
        el = int(self.elapsed())
        tm = f"{el // 60}m{el % 60:02d}s" if el >= 60 else f"{el}s"
        if self.state == "working":
            now = f"running {self.current}" if self.current else "thinking"
            last = f"; its last note: {_short(self.last_text, 90)}" if self.last_text else ""
            return f"[task status] working for {tm}, {self.tools} tool calls so far, now {now}{last}"
        return "[task status] no task is running"      # a finished task's outcome reaches the talker as its own [task done] message:
                                                          # in the status line it made the talker report it instead of acting on the user's words

    def view(self) -> dict:
        return {"state": self.state, "task": self.task_text, "elapsed_s": round(self.elapsed()), "tools": self.tools, "current": self.current,
                "recent": list(self.recent), "asks": self.pending["what"] if self.pending else None, "asks_id": self.pending["feed_id"] if self.pending else None,
                "result": self.results[-1] if self.results and self.state in ("done", "error") else None, "queued": self.queued,
                "workspace": self.workspace, "started": self.alive(),
                "permissions": [{"what": w, "allowed": a, "by": b} for w, a, b in self.permissions[-6:]]}

    async def close(self):
        if self.proc and self.proc.returncode is None:
            try:
                self.proc.stdin.close()
                await asyncio.wait_for(self.proc.wait(), 15)
            except Exception:
                pass
        subprocess.run(["docker", "rm", "-f", self.name], capture_output=True)
        if self.log:
            self.log.close(); self.log = None


_SHARED: QwenCodeAgent | None = None


def shared() -> QwenCodeAgent:
    """the harness's one agent, made on first use from the settings (its container starts at the first task)"""
    global _SHARED
    if _SHARED is None:
        from ..config import CFG
        ws = os.path.expanduser(CFG.coding_dir or os.path.join(CFG.home, "workspace"))
        log_dir = os.path.join(CFG.sessions_dir, "agent-" + time.strftime("%Y%m%d-%H%M%S")) if CFG.sessions_dir else None
        _SHARED = QwenCodeAgent(CFG.llm_url.rsplit("/chat/completions", 1)[0], ws, CFG.coding_image, f"speakrail-agent-{os.getpid()}",
                                "qwen4-35b-a3b", log_dir)
    return _SHARED


async def close_shared():
    global _SHARED
    if _SHARED is not None:
        await _SHARED.close()
        _SHARED = None
