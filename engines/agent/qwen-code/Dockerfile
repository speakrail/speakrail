# Qwen Code (github.com/QwenLM/qwen-code), the coding agent of the qwen brain's coding module (harness/qwen_code_tool.py).
# Not an engine the supervisor runs: the harness starts one container at the first task, with only the workspace folder
# mounted, and it talks to the LLM engine (Strata) on the host network. Python, git and ripgrep are here so the agent can run a
# project's tests and search its code, and uv so it can make venvs and install packages: the harness points uv's cache and its
# Pythons at <workspace>/.uv (qwen_code_tool.py), so they outlive the container, as the venvs in the projects do.
#
#   docker build -t speakrail/qwen-code:0.29.4 engines/agent/qwen-code
FROM ghcr.io/astral-sh/uv:0.11.8 AS uv
FROM node:24-bookworm-slim

ARG QWEN_CODE_VERSION=0.29.4

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-pip python3-venv git ripgrep ca-certificates curl >/dev/null \
    && rm -rf /var/lib/apt/lists/* && ln -s /usr/bin/python3 /usr/local/bin/python \
    && npm install -g --no-fund --no-audit "@qwen-code/qwen-code@${QWEN_CODE_VERSION}" \
    && npm cache clean --force
COPY --from=uv /uv /uvx /usr/local/bin/

ENV HOME=/tmp/home NO_COLOR=1 PIP_BREAK_SYSTEM_PACKAGES=1
ENTRYPOINT ["qwen"]
