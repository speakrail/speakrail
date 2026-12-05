# Strata (github.com/Niko1221/Strata) for Qwen4-35B-A3B, from Strata's own release: nothing is compiled here.
#
#   the engine  the release package strata-q4-lite (its `strata` program is the qwen4exp engine at the q4_lite geometry, which runs
#               Unsloth's GGUF; the package's other program, strata-q4-lite, is for Strata's own .strata builds and is left out) with
#               the CUDA 12.9 libraries it ships. Built for sm_60..sm_120; needs an NVIDIA driver 575.51 or newer.
#   the server  Strata's terminal/ at the same tag: the OpenAI server (serve/server.py) and the tools that prepare the GGUF
#               (tools/qwen4_split_gguf.py, tools/iq_pack.py), in a venv with Strata's pinned requirements.
#
#   docker build -t speakrail/strata-server:0.2.26-cuda12 engines/llm/strata-docker
#
# start.sh prepares the model on the first start and runs the server; engine.toml says how speakrail starts it.
FROM ubuntu:24.04

ARG STRATA_TAG=v0.2.26
ARG STRATA_PKG=strata-q4-lite-0.1.74-linux-x86_64-cuda-cuda12.tar.gz
ARG STRATA_PKG_SHA256=7aeaccedbf7bae025bdebfabde204957a2817adccb68bd4b9a2a710f2114567e

RUN apt-get update -qq && apt-get install -y -qq --no-install-recommends python3 python3-venv ca-certificates curl >/dev/null \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /opt/strata

# the engine package: checked against its sha256, then only the qwen4exp engine and its CUDA libraries are kept
RUN curl -fsSL -o /tmp/pkg.tgz "https://github.com/Niko1221/Strata/releases/download/${STRATA_TAG}/${STRATA_PKG}" \
    && echo "${STRATA_PKG_SHA256}  /tmp/pkg.tgz" | sha256sum -c - \
    && mkdir engine \
    && tar xzf /tmp/pkg.tgz -C engine strata libcudart.so.12 libcublas.so.12 libcublasLt.so.12 licenses BUILD.json engine-component.json \
    && rm /tmp/pkg.tgz

# the server and the tools, at the same tag (the GGUF reader the tools import lives in engine/third_party)
RUN curl -fsSL "https://codeload.github.com/Niko1221/Strata/tar.gz/refs/tags/${STRATA_TAG}" \
    | tar xz --strip-components=1 --wildcards '*/terminal/*' '*/engine/third_party/strata-gguf-py/*' '*/LICENSE' \
    && python3 -m venv venv \
    && venv/bin/pip install -q --no-cache-dir -r terminal/requirements.txt

COPY start.sh /opt/strata/start.sh

ENV LD_LIBRARY_PATH=/opt/strata/engine \
    NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=compute,utility \
    STRATA_TAG=${STRATA_TAG}

ENTRYPOINT ["/opt/strata/start.sh"]
