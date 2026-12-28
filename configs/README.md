# Configs

One file per setup: which engines run, and which features they start with. Auto mode only picks `status = "tested"`, and a tested config has to say what it was tested on, in `[evidence]`. Everything else is `experimental`: it runs only when asked for by name, with `speakrail run --config NAME`.

    speakrail config            what auto mode would choose here, and why
    speakrail config list       every config, and whether it fits this machine
    speakrail verify            start a config, play the test tapes through it, and write a report

[Adding a config](../docs/adding-a-config.md) walks through writing one, verifying it, and getting it marked tested.

Replies are greedy and decisions have no bias unless a config says otherwise. These belong to the checkpoint, so a config that uses one benchmarked with them sets them in `[harness]`; no environment variable or `--set` reaches them:

    reply_temp = 0.7            # replies and interjections; decisions stay greedy. Needs an LLM engine with `sampling`
    reply_top_p = 0.95
    reply_top_k = 64
    decision_bias = "106:1.0"   # <token id>:<logit bias>[,...]; 106 is speak

| Config | For | Models | Peak, all processes | Last word to ear, p50/p90 |
|---|---|---|---|---|
| `mac-e4b` | Apple Silicon, 16 GB and up | E4B on MLX, Voxtral q4, Pocket on the CPU | 10.7 GB | 954/1351 ms |
| `nvidia-12b-24gb` | NVIDIA, 24 GB and up | 12B, Voxtral q8, Breeze (non-commercial) | 22.9 GB | 736/1327 ms |
| `nvidia-12b-20gb` | NVIDIA, 20 GB and up | 12B, Voxtral q8, Pocket on the CPU, 16k context | 18.7 GB | 1220/1720 ms |
| `nvidia-e4b-16gb` | NVIDIA, 16 GB and up | E4B with its per-layer embeddings in host memory and a 128k context, Voxtral q8, Pocket on the CPU | 13.8 GB | 537/1130 ms |
| `nvidia-12b-24gb-highctx` (experimental) | NVIDIA, 24 GB and up | 12B with a 128k context, Voxtral q8, Pocket on the CPU: a worse voice for eight times the context | 22.7 GB | 576/1463 ms (2 recordings) |
| `nvidia-qwen4-24gb` (experimental) | NVIDIA, 24 GB and up, about 40 GB of RAM | Qwen4-35B-A3B prompted to talk (no training), with the tools and web search, on Strata; Voxtral q4, Pocket on the CPU | 22.7 GB | 700 ms p50 (1 recording) |
| `nvidia-qwen4-24gb-coder` (experimental) | NVIDIA, 24 GB and up, about 52 GB of RAM | the same, with the coding module: a Qwen Code agent in a workspace folder, 256K context (see the [README](../README.md#coding-agent-experimental)) | 23.1 GB | 756/1482 ms (211 turns of live use) |
| `nvidia-e4b-12gb` (experimental) | NVIDIA, 12 GB and up | E4B with its per-layer embeddings in host memory and a 48k context, Voxtral q4, Pocket on the CPU | 10.6 GB | 650/1170 ms (verify; vLLM held to a 12 GB card's share on a 4090) |
