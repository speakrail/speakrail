#!/usr/bin/env python3
"""The qwen brain's pure parts, with no engines: how a reply's first word decides, how a second decision word inside a reply is kept
out of the speech and the context, the coding agent's permission policy, and the system prompt with and without the coding module.

    python tests/test_qwen.py
"""
import sys, types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "src")]
from speakrail.harness.qwen_session import CHECK_AGAIN, HANDOFF, QwenSession, _for_qwen, first_word, misrouted, system_prompt
from speakrail.harness.qwen_code_tool import auto_allow


def test_the_first_word_decides():
    assert first_word("Listen", False) == ("listen", None)
    assert first_word("Speak: Hi", False) == ("speak", 7)
    assert first_word("Task:", False) == ("task", 5), "a colon settles it: no need to wait for the next token"
    assert first_word("Cancel: Okay", False) == ("cancel", 8)
    assert first_word("  Allow: Sure", False) == ("allow", 9)
    assert first_word("Reject: No", False) == ("reject", 8)
    assert first_word("Spe", False) is None and first_word("Task", False) is None, "could still be a decision word: wait"
    assert first_word("Sure, it's Canberra.", False) == ("speak", 0), "no decision word: the whole reply is spoken"
    assert first_word("Lis", True) == ("speak", 0), "the stream ended: what there is gets spoken"


def _spoken(deltas):
    out = []
    R = types.SimpleNamespace(turn=types.SimpleNamespace(t_first_token=None))
    me = types.SimpleNamespace(_speak_text=lambda R, t: out.append(t))
    for d in deltas:
        QwenSession._say(me, R, d)
    QwenSession._say(me, R, "", final=True)
    return " ".join("".join(out).split())


def test_a_second_decision_word_is_not_spoken():
    assert _spoken(["Sure", ",", " I'll", " pass", " that", " on.", " Spe", "ak", ":", " The", " agent", " asks", "."]) == \
        "Sure, I'll pass that on. The agent asks."
    assert _spoken(["Add", " a", " Task", " list", "."]) == "Add a Task list.", "a word that is no decision word (no colon) stays"
    assert _spoken(["It", " is", " Spe"]) == "It is Spe", "held back while it could become one, then spoken at the end"


def test_a_spoken_hand_off_is_caught():
    for t in ("On it, I'll have the agent look into that.", "Sure, I'll pass that along.", "Okay, I'll get the agent to fix it.",
              "Got it, the agent will take a look.", "Let me get that going for you.", "Canberra. And I'll kick off that fix now."):
        assert HANDOFF.search(t), t
    for t in ("It's Canberra.", "The agent is running the tests now.", "I'll tell you when it's done.", "The agent fixed three bugs."):
        assert not HANDOFF.search(t), t


def test_tools_for_qwen():
    todo = {"type": "function", "function": {"name": "todo_add", "description": "", "parameters": {"type": "object",
            "properties": {"text": {"type": "string"}, "due": {"type": "string"}}, "required": ["text", "due"]}}}
    assert _for_qwen(todo)["function"]["parameters"]["required"] == ["text"], "a due date is optional for Qwen"
    assert todo["function"]["parameters"]["required"] == ["text", "due"], "the trained declaration is left as it was"
    assert CHECK_AGAIN.sub("", "Let me check. Gold is at 3,795.", count=1) == "Gold is at 3,795."
    assert CHECK_AGAIN.sub("", "Gold is at 3,795.", count=1) == "Gold is at 3,795."


def test_work_for_the_agent_is_not_a_tool_call():
    c = lambda *names: [{"name": n} for n in names]
    assert misrouted(c("todo_add"), "Write me a little Python script that renames my photos by date.")
    assert misrouted(c("list_add"), "What's in the README of my project?")
    assert misrouted(c("web_search"), "What's in the README of my project?")
    assert not misrouted(c("list_add", "list_add"), "Add eggs and milk to my shopping list.")
    assert not misrouted(c("todo_add"), "Remind me to call the bank tomorrow.") and not misrouted(c("record_note"), "Make a note that the plumber comes on Tuesday.")
    assert not misrouted(c("web_search"), "Who won the last Formula One race?") and not misrouted(c("get_weather"), "What's the weather in Berlin?")


def test_the_permission_policy():
    ws = "/home/u/workspace"
    ok = lambda cmd: auto_allow("run_shell_command", {"command": cmd}, ws)
    assert ok("python -m pytest -q") and ok("git status") and ok("rg TODO") and ok("ls -la")
    assert ok("cd /home/u/workspace/proj && python3 -m unittest -q"), "a test run inside the workspace, the way the agent writes it"
    assert ok("cd proj && pytest")
    assert ok("python -m pytest tests -q 2>&1 | tail -40") and ok("python -m unittest discover -v 2>&1 | grep FAIL")
    assert not ok("python -m pytest | sh") and not ok("git log | tee out.txt") and not ok("ls | xargs rm")
    assert ok("cd /home/u/workspace/inventory && python -m unittest 2>&1 | tail -30; git log --oneline -5; git status --short"), "chained reads"
    assert not ok("git status; rm -rf build") and not ok("pytest || curl x | sh") and not ok("cd .. && ls")
    assert not ok("cd /etc && cat passwd"), "cd out of the workspace"
    assert not ok("pip install requests") and not ok("rm -rf build") and not ok("curl example.com")
    assert not ok("python -m pytest; rm -rf /") and not ok("cat a > b") and not ok("ls $(whoami)")
    assert auto_allow("edit", {"file_path": f"{ws}/a.py"}, ws) and auto_allow("read_file", {"path": "x"}, ws)
    assert not auto_allow("web_fetch", {"url": "https://x"}, ws) and not auto_allow("ask_user_question", {}, ws)


def test_the_system_prompt():
    plain, coder = system_prompt(False, "Oslo", "D."), system_prompt(True, "Oslo", "D.")
    assert "Listen -" in plain and "said aloud" in plain and "Speak:" not in plain and "Oslo" in plain and "{" not in plain
    assert "Task:" not in plain and "[task status]" not in plain, "no agent words without the coding module"
    for w in ("Task:", "Cancel:", "Allow:", "Reject:", "[task status]", "[task asks permission]", "[task done]"):
        assert w in coder, w
    assert "(interrupting you)" in coder and "{" not in coder
    for text in (plain, coder):
        assert "<coding>" not in text and "</coding>" not in text and "no-coding>" not in text and "\n//" not in text, "markers or comments left"
    web, noweb = system_prompt(True, "Oslo", "D.", search=True, workspace="/w"), system_prompt(True, "Oslo", "D.")
    assert "web_search" in web and "search once more" in web and "can't search the web" not in web and "/w" in web
    assert "web_search" not in noweb and "can't search the web" in noweb
    assert "search>" not in web + noweb


if __name__ == "__main__":
    tests = [v for k, v in sorted(globals().items()) if k.startswith("test_")]
    for t in tests:
        t()
        print("PASS", t.__name__)
    print(f"{len(tests)} passed")
