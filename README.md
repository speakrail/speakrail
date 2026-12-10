# Speakrail

A full-duplex voice assistant that runs on one NVIDIA GPU with 12 GB or more, or on an Apple Silicon Mac. It is capable of running a coding agent in parallel, all local on a single GPU.

```bash
curl -fsSL https://raw.githubusercontent.com/speakrail/speakrail/main/install.sh | sh
```

The installer checks the machine and lists the setups for it, with the memory each needs; the one it recommends is preselected, and any of them can be picked. Then it downloads what that setup needs. Then `speakrail start`, and open the page it shows you.

https://github.com/user-attachments/assets/e2f53474-5885-4780-9062-b517c4ba7cab

Speakrail listens while it talks. You can interrupt it, say "mm-hmm" without stopping it, pause mid-sentence without being cut off, and ask it to count your reps while you keep talking.

## Disk space for installation

The installer shows the model download size for the setup you pick before it downloads the weights. Models go in `~/.speakrail/models` by default. Use `--models` to put them on a different drive. Allow extra space for the app, its dependencies, and any container images.

- **Windows with WSL 2.** Run the installer from your Linux distribution with Docker Desktop's WSL integration enabled. The default model folder is inside the distribution's virtual disk. Check free space on the Windows drive that holds it. `df -h` inside WSL can report more space than the Windows drive has available. To put the models directly on another Windows drive, pass `--models /mnt/d/speakrail-models`, for example. Docker Desktop stores images separately, so check the drive that holds its disk image as well. [WSL disk space](https://learn.microsoft.com/en-us/windows/wsl/disk-space) · [Docker Desktop WSL storage](https://docs.docker.com/desktop/features/wsl/)
- **Linux.** Check free space on the model filesystem and the filesystem used by Docker. `df -h "$HOME"` checks the default model location, and `docker info --format '{{.DockerRootDir}}'` reports Docker's root directory. If both are on the same filesystem, leave room for the combined usage.
- **Apple Silicon macOS.** Check free space on the model volume and the volume holding `~/.speakrail`, which also holds the Python environments and local build files. The macOS setup runs without Docker.

For example, to store models on a different drive from WSL, run this inside your Linux distribution:

```bash
curl -fsSL https://raw.githubusercontent.com/speakrail/speakrail/main/install.sh | sh -s -- --models /mnt/d/speakrail-models
```

## How it works

```
mic ─► Voxtral Mini 4B Realtime (audio.cpp) + turn-taking head ─► words + "is the user done?" every 80 ms
                                                                         │
              Gemma 4 12B or E4B + Speakrail LoRA ◄──────────────────────┘
                       one decision per event: speak / listen / interrupt / yield / interject
                                   │
                                   ▼
                       Breeze TTS 2 or Pocket TTS ─► speaker
```

- **Turn-taking head:** a small head on Voxtral's hidden states tells, every 80 ms, whether you're speaking, finished, pausing mid-thought, or just backchanneling, and whether you're about to finish. [Weights](https://huggingface.co/speakrail/speakrail-voxtral-realtime-2602-turnhead-2611).
- **Turn-taking LLM:** Gemma 4 with a LoRA that reads your words as they arrive and makes every turn-taking decision itself, in one token per event (~60 ms): the 12B on 24 GB GPUs ([model card](https://huggingface.co/speakrail/gemma-4-12B-it-qat-Speakrail)), E4B, which we call the 4B, on 16 GB GPUs and Macs ([model card](https://huggingface.co/speakrail/gemma-4-E4B-it-qat-Speakrail-181026)).
- **Peek and speculation:** when the head thinks you're done, the recognizer's last words are drained early and the reply starts before the turn is confirmed, so the answer is ready the moment you stop.
- **Listening notes:** while you talk, the base model takes notes on what you want, so long or corrected requests are answered correctly.
- **Tools:** weather, timers, notes, lists, calculator, unit conversion, optional web search and an optional larger model for hard questions.

## Results

![FDB-v3 Pass@1 vs. reply quality](docs/charts/fdb3_pass_vs_reply_wide.png)

![FDB-v3 Pass@1 vs. time to task done](docs/charts/fdb3_pass_vs_done_wide.png)

### Conversational dynamics

Pause handling, turn-taking, interruptions and backchannels, scored with the Artificial Analysis formula on Full-Duplex-Bench v1.0 and v1.5: 93.4 for the 12B, the top open-weights score, and 88.0 for the 4B.

![Conversational dynamics](docs/charts/aa_conversational_dynamics.png)

Latency on real recorded conversations, from your last word to the reply reaching your ear (median): 0.74 s on the 24 GB setup (6 recordings, 66 replies) and 0.54 s on the 16 GB setup (2 recordings, 12 replies), both on an RTX 4090. Every setup's numbers are in [configs/](configs/README.md).

## Prerequisites

- **NVIDIA:** an x86_64 Linux machine, or Windows with WSL2, with a 12 GB or larger NVIDIA GPU and a recent driver; Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). The engines run in containers, so nothing is compiled. WSL2 hasn't been tested yet.
- **Mac:** Apple Silicon with 16 GB or more, and Apple's Command Line Tools (`xcode-select --install`).
- Disk: 15-25 GB of models, and on NVIDIA about 35-50 GB of container images.

## Installation

The one-liner above is all you need; `install.sh --help` lists its options. Which setup runs where is in [configs/](configs/README.md):

| Setup                     | For                                | Voice                                                  | Context     |
| ------------------------- | ---------------------------------- | ------------------------------------------------------ | ----------- |
| `nvidia-12b-24gb`         | NVIDIA, 24 GB and up               | Breeze TTS 2 (non-commercial)                          | 16k tokens  |
| `nvidia-e4b-16gb`         | NVIDIA, 16 GB and up               | Pocket TTS                                             | 128k tokens |
| `nvidia-12b-24gb-highctx` | NVIDIA, 24 GB and up, by name only | Pocket TTS: a worse voice, for eight times the context | 128k tokens |
| `nvidia-e4b-12gb`         | NVIDIA, 12 GB and up, by name only | Pocket TTS, with Voxtral q4                            | 48k tokens  |
| `mac-e4b`                 | Apple Silicon, 16 GB and up        | Pocket TTS                                             | 16k tokens  |

The setup picked at install is the one `speakrail start` runs; `speakrail start --config NAME` runs another one once, and `speakrail install` picks again. If the recommended one was picked, every start chooses again, so a new recommended setup comes with an update. `speakrail config` shows what it would run here and why. The first start measures the machine, a minute or two. `speakrail status`, `speakrail logs` and `speakrail stop` do what they say, and `speakrail doctor` checks the installation.

The container images come from Docker Hub: [speakrail/audiocpp-server](https://hub.docker.com/r/speakrail/audiocpp-server) (speech recognition and Pocket), [speakrail/breeze-tts-server](https://hub.docker.com/r/speakrail/breeze-tts-server) and [speakrail/vllm-openai](https://hub.docker.com/r/speakrail/vllm-openai) (vLLM 0.26 with a patch for Gemma 4's per-layer embeddings), and for the qwen4 setups [speakrail/strata-server](https://hub.docker.com/r/speakrail/strata-server) (Strata's release package) and [speakrail/qwen-code](https://hub.docker.com/r/speakrail/qwen-code) (the coding agent). Their Dockerfiles are in [engines/](engines/README.md).

Browsers allow the microphone only on `localhost` or over HTTPS. If Speakrail runs on another machine, use an SSH tunnel:

```bash
ssh -L 8080:localhost:8080 your-gpu-box
```

`http://localhost:8080/debug/` shows what the system sees and decides: turn-head probabilities, every decision, per-turn latencies.

## Coding agent (experimental)

Two experimental setups replace Gemma with Qwen4-35B-A3B, prompted rather than trained, on [Strata](https://github.com/Niko1221/Strata). `nvidia-qwen4-24gb` talks, with the same tools and web search. `nvidia-qwen4-24gb-coder` adds a coding agent: ask the assistant to do something on the computer (fix the tests, write a script, look into a project) and it hands your words to a [Qwen Code](https://github.com/QwenLM/qwen-code) agent. The agent works in the background on the same model while you keep talking.

```
you ─► voice (Qwen4-35B-A3B) ──"On it."──► Qwen Code agent (same Strata server, its own slot)
             ▲                                    │
             └── status / permission questions / result
```

- **What you can say:** a request for work on the computer starts a task, or adds to the one that is running. "How's it going?" is answered from the agent's live status, and "stop that" cancels it. When the agent wants to run a command that isn't on the safe list, the assistant asks you aloud and passes on your yes or no. When the task ends, it tells you the outcome in a sentence or two.
- **What the agent can touch:** it runs in a Docker container (`speakrail/qwen-code`) with only its workspace folder mounted: `CODING_DIR`, by default `~/.speakrail/workspace`.
  - Without asking, it edits files there, reads and searches, runs tests, and runs read-only commands like `ls` or `git status`. Any other shell command asks first.
  - The container is temporary: anything installed outside the workspace is gone after Clear or a restart. That's why the agent puts Python packages in venvs made with uv, whose cache stays in `<workspace>/.uv`.
- **The agent page:** `http://localhost:8080/agent/` shows what the agent does as it happens: its messages and thinking, every command with its output, and permission questions with Allow and Reject buttons. You can also type to it there. Stop interrupts the task, and Clear starts a fresh agent. The Agent button on the main page shows it next to the voice view.
- **The prompt:** the assistant's instructions are in `src/speakrail/harness/data/qwen_prompt.txt`. They are read again at the start of every conversation, so an edit applies to the next one.

To install it, pick `nvidia-qwen4-24gb-coder` from the installer's list, or run `speakrail install --config nvidia-qwen4-24gb-coder` on an existing install.
- The installer pulls the images `speakrail/strata-server` and `speakrail/qwen-code` from Docker Hub (their Dockerfiles are in [engines/](engines/README.md)) and downloads the model (36 GB).
- The first start prepares the model for Strata, which needs 25 GB more disk and a few minutes.

Then start it with the workspace you want the agent to work in:

```bash
CODING_DIR=~/projects speakrail start
```

On an RTX 4090 with a Ryzen 9 5950X and 128 GB of RAM, everything together uses 23.1 GB of VRAM and about 52 GB of RAM: Strata keeps the model's experts in RAM and caches the busiest ones on the GPU.
- **The agent:** context up to 256K tokens. It reads new context at about 6,000 tokens/s and writes at about 150 tokens/s (125 at 250K tokens of context).
- **The voice:** from your last word to the reply in your ear takes 0.76 s (median).

Known issues:
- The voice and the agent share one Strata server. When requests come one at a time, Strata keeps the cache of only one conversation, so after the voice replies, the agent's next request can read its whole context again (about 1 s per 5,000 tokens), and the other way round.
- The agent gets your words as you said them, so "ask the agent to…" can make Qwen Code start a sub-agent of its own, which can't ask for permission and is not shown on the agent page.
- A permission question that arrives while you are asking for something else can take over the reply.

## Troubleshooting

**`speakrail start` stops right away:** `speakrail doctor` says what is missing, with the command that fixes it. `speakrail logs` shows the service's log, and `speakrail logs asr-audiocpp-docker` (or another engine) one engine's.

**A port is taken by another program:** Speakrail says which program, and the command that moves its part to a free port, for example `UI_PORT=8180 speakrail start` for the page, or `speakrail start --param asr/audiocpp:port_backend=8190` for an engine. Or close that program. `speakrail doctor` checks every port before you start.

## Updating and uninstalling

```bash
speakrail update          # the newest version; it stops Speakrail first, and says which models changed
speakrail rollback        # back to the version before the last update
speakrail uninstall       # asks first; --keep-models leaves the models where they are
```

`speakrail status` says when a newer version is out; it asks GitHub at most once a day, and `SPEAKRAIL_UPDATE_CHECK=0` turns that off. `~/.speakrail/state.json` records what is installed: the commit of the code, the setup, and the repository and commit every model file came from. An update keeps the files and images the version before it used, so a rollback only downloads what the update replaced in place, and removes what neither of the two uses. It only ever removes files it downloaded itself.

## Using it from your own app

Speakrail serves OpenAI's GPT-Live protocol on a WebSocket, `ws://127.0.0.1:8080/v1/live/sessions`, with the token from `~/.speakrail/config/api_token`. [examples/gpt_live_client.py](examples/gpt_live_client.py) is a complete client in one file: it streams audio in, prints both sides of the conversation, answers a tool call of its own, and saves the reply. With Speakrail running:

```bash
python examples/gpt_live_client.py --wav question.wav --out answer.wav
```

Turn-taking is Speakrail's own, so there is no turn detection to configure. `src/speakrail/gateway/live.py` lists what the protocol supports so far.

## Adding your own

Engines and setups are files: [Adding an engine](docs/adding-an-engine.md) and [Adding a config](docs/adding-a-config.md) walk through both. `speakrail verify` starts a setup, plays five synthetic test conversations through it, and writes a report with this machine's details; `speakrail verify --quick` plays one, to check an install.

## Configuration

Settings come from environment variables, or from `--set key=value` on `speakrail start`:

| Setting                       | Default              |                                                                                                                       |
| ----------------------------- | -------------------- | --------------------------------------------------------------------------------------------------------------------- |
| `UI_HOST` / `UI_PORT`         | `127.0.0.1` / `8080` | where the web UI listens                                                                                              |
| `VOICE`                       | the setup's          | a Pocket voice name, or for Breeze a reference clip in `src/speakrail/harness/voices/` with its transcript next to it |
| `HOME_CITY` / `HOME_TIMEZONE` | London               | "home" for the weather and time tools                                                                                 |
| `SILENCE_MS`                  | `1000`               | silence that ends your turn when the head is unsure                                                                   |
| `NOTES`                       | the setup's          | listening notes (better answers to long requests)                                                                     |
| `SEARCH`                      | `off`                | `serper` or `brave` (API key), or `searxng` with your own SearXNG at `SEARXNG_URL`                                    |
| `FIREWORKS_API_KEY`           | empty                | enables asking a larger model for hard questions (paid)                                                               |
| `SESSIONS_DIR`                | off                  | save every session (log, context, audio) for debugging                                                                |
| `CODING_DIR`                  | `~/.speakrail/workspace` | the coding agent's workspace, the only folder it can touch (the `-coder` setup)                                   |

## Limitations

- English only.
- One conversation at a time.
- Echo cancellation comes from the client: browsers do it; a bare microphone and speaker on a device without it will hear the assistant as you.
- Following written-format instructions (word counts, markdown) is weaker than base Gemma: the model is tuned for short spoken answers.
- Breeze TTS 2, the voice of the 24 GB setup, is for research and non-commercial use only; see the license below. The other setups use Pocket TTS.

## License

Speakrail's code is licensed under the [Apache License 2.0](LICENSE).

The models it downloads keep their own licenses (details in [NOTICE](NOTICE)):

- **Gemma 4 12B and E4B** (Google DeepMind): Apache 2.0
- **Voxtral Mini 4B Realtime** (Mistral AI): Apache 2.0
- **Pocket TTS** (Kyutai): CC-BY-4.0; its terms prohibit illegal, harmful or deceptive use, including cloning a voice without explicit and lawful consent
- **Breeze TTS 2** (BreezeBlue): code Apache 2.0; model weights and the audio they generate are for research and non-commercial use only. If you want to use speakrail commercially, you will have to swap that for another TTS. Any streaming TTS should work (in theory).

Speech recognition runs on [our fork of audio.cpp](https://github.com/speakrail/audio.cpp) (Apache 2.0, by [ShugoAI LLC](https://github.com/0xShug0/audio.cpp)), which adds the turn-taking head and peek decoding to its Voxtral realtime model. The voice runs on [our fork of Breeze TTS](https://github.com/speakrail/breeze-tts), which adds int8 serving next to an LLM on one card.
