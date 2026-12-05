#!/usr/bin/env bash
# Speakrail LLM: Qwen4-35B-A3B on Strata's OpenAI server (serve/server.py), the engine `strata --serve` behind it.
#
#   /models              Unsloth's UD-Q4_K_XL in its two shards, read only (shard 2 holds the n-gram table, read with --ple-gguf)
#   /work                written: the trunk view, the pack and the expert profile, made on the first start (a few minutes), then reused
#   PORT                 the server's port (default 8000), on 127.0.0.1
#   EXPERT_CACHE         --expert-cache: MiB of VRAM for routed experts, or auto (the rest of the card less VRAM_RESERVE_MIB)
#   VRAM_RESERVE_MIB     --vram-reserve-mib (default 512)
#   MAX_CONTEXT          --max-context (default 65536)
#   KV                   --kv: int8 (default) | fp16 | fp8 | k8v4 | q4_0
#   KV_RESIDENT          --kv-resident: K/V cells kept on the card, the older ones in pinned RAM (empty: all on the card)
#   POOL_WORKERS         --pool-workers: CPU threads for experts that miss the cache (empty: the engine's choice)
#   PARALLEL             requests answered at once (Strata's batch slots); empty or 0: one at a time
#   EXTRA_ARGS           more engine flags, space separated
#   STRATA_DRY_RUN=1     print the run config and exit
set -euo pipefail

APP=/opt/strata
PY=$APP/venv/bin/python
WORK=${WORK:-/work}
PORT=${PORT:-8000}
cd "$APP/terminal"

shard1=$(ls /models/*-00001-of-00002.gguf 2>/dev/null | head -1 || true)
shard2=$(ls /models/*-00002-of-00002.gguf 2>/dev/null | head -1 || true)
[ -n "$shard1" ] && [ -n "$shard2" ] || { echo "strata: the two GGUF shards (*-00001-of-00002.gguf, *-00002-of-00002.gguf) are not in /models" >&2; exit 1; }

trunk=$WORK/trunk40.gguf
pack=$WORK/pack
profile=$WORK/expert-profile-40x256.bin
stamp="$STRATA_TAG $(basename "$shard1") $(stat -c %s "$shard1")"

# ---- the first start: Strata's own preparation of the published GGUF (as its setup does it)
if [ "$(cat "$WORK/prepared" 2>/dev/null || true)" != "$stamp" ]; then
    echo "strata: preparing the model for the engine (once): the 40-layer trunk view, the pack, the expert profile"
    rm -rf "$trunk" "$trunk.part" "$pack" "$pack.part" "$WORK/prepared"
    "$PY" tools/qwen4_split_gguf.py --gguf "$shard1" --out "$trunk.part"
    mv "$trunk.part" "$trunk"
    "$PY" tools/iq_pack.py --gguf "$trunk" --out "$pack.part" --compat-bf16
    mv "$pack.part" "$pack"
    "$PY" -c "import sys; from strata_control import qwen4_family as F; F.write_uniform_profile(sys.argv[1])" "$profile"
    echo "$stamp" > "$WORK/prepared"
    echo "strata: prepared"
fi

# ---- the run config Strata's server reads
args=(--pack "$pack" --native "$trunk" --native-dense-gguf "$trunk" --ple-gguf "$shard2" --expert-profile "$profile"
      --expert-cache "${EXPERT_CACHE:-auto}" --vram-reserve-mib "${VRAM_RESERVE_MIB:-512}" --prefill 4096 --spec 2
      --max-context "${MAX_CONTEXT:-65536}" --kv "${KV:-int8}"
      --conversation-cache-mib 0)        # no conversation parking: it stalled requests by 120-240 ms on the 4090
[ -n "${KV_RESIDENT:-}" ] && args+=(--kv-resident "$KV_RESIDENT")
[ -n "${POOL_WORKERS:-}" ] && args+=(--pool-workers "$POOL_WORKERS")
# shellcheck disable=SC2206  # EXTRA_ARGS is words on purpose
[ -n "${EXTRA_ARGS:-}" ] && args+=($EXTRA_ARGS)

"$PY" - "$WORK/run.json" "$pack/tokenizer" "${PARALLEL:-0}" "${args[@]}" <<'EOF'
import json, sys
out, tokenizer, parallel, args = sys.argv[1], sys.argv[2], int(sys.argv[3] or 0), sys.argv[4:]
cfg = {"exe": "/opt/strata/engine/strata", "args": args, "cwd": "/work", "tokenizer": tokenizer,
       "model_name": "qwen4-35b-a3b", "log": "/work/engine.log",
       "arch": "qwen4exp"}     # not Strata's "qwen4exp_q4_lite": that one is its .strata builds' host, which takes only a few flags
if parallel > 1:
    cfg["parallel"] = parallel
json.dump(cfg, open(out, "w"), indent=1)
EOF
if [ "${STRATA_DRY_RUN:-0}" = 1 ]; then cat "$WORK/run.json"; exit 0; fi

exec "$PY" -u serve/server.py --engine strata --config "$WORK/run.json" --host 127.0.0.1 --port "$PORT"
