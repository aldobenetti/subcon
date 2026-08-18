# subcon — *subconscious* memory for LLM agents

> **Experimental.** The idea: keep the context of a large (and paid) model light by
> delegating retrieval to a tiny local model that acts as its **subconscious** —
> an *External Memory Unit* (EMU) that already "knows" everything.

Instead of stuffing a big model prompt with a huge knowledge base (expensive, slow,
wasteful on context), a **small local model** is preloaded once with the full
knowledge base and serves quick lookups on demand. The big model simply asks the
little one — before starting its task — whether there are any relevant directives.

## The idea

1. The **big/paid model** is instructed to **always call the `search_skill` tool**
   before answering technical questions.
2. When it does, the query is forwarded to a **small local model** (the EMU) running
   via `llama-server`.
3. The EMU has the **entire knowledge base loaded in its `system` prefill**. Thanks to
   **prompt caching** (`cache_prompt=true`), every subsequent query is served fast,
   because the expensive part (parsing the KB) is done only once.
4. The EMU answers **only from the knowledge base**; if the information is missing it
   replies with `404_SKILL_NOT_FOUND`, so the big model knows there is nothing to
   follow.

Net effect: the paid model never carries the full knowledge base in its context, and
the "memory" lives — cheaply and locally — in the subconscious.

## Architecture

```
┌──────────────────────────┐        ┌───────────────────────────────┐
│   Big / paid model       │        │  Small local model (EMU)      │
│   (hosted, Gemini)       │        │  llama-server (llama.cpp)     │
│   "always call           │        │  system = knowledge base      │
│   search_skill first"    │        │  + query → answer / 404       │
└─────────────┬────────────┘        └───────────────▲───────────────┘
              │ tool call: search_skill(query)      │
              ▼                                     │
    ┌────────────────────┐                          │
    │      server.py     │──────────────────────────┘
    │  interaction bridge│   /v1/chat/completions
    └────────────────────┘
```

`server.py` is both the **entry point** (interactive console) and the **library**
used by the benchmark and evaluation tooling.

## Project layout

| Path                   | Role                                                              |
| ---------------------- | ----------------------------------------------------------------- |
| `server.py`            | Core module: EMU/llama-server lifecycle, Gemini interactions, tool-call loop, console |
| `bench_eval.py`        | Multi-agent evaluation of the EMU (generator → judge → summary), resumes sessions, incremental `eval_results.json` |
| `bench_params.py`      | Benchmarks llama-server configs (ubatch variants) measuring prompt/gen speed and VRAM use |
| `bench_srvs.py`        | Compares two llama-server builds (e.g. `llama-bin` Clang vs. unsloth MSVC) on prefill/generation speed and peak VRAM |
| `bench_tune.py`        | Sweeps llama-server knobs (threads × ubatch) via `llama-bench`, reporting prefill/generation speed and peak VRAM |
| `bench_real.py`        | Real-server verification matrix (spec decoding × ubatch/batch × threads × poll/prio × cpu-mask × KV type × warm) on the actual EMU workload at `-lv 4` |
| `run.bat` / `run-eval.bat` / `run-benchmark.bat` / `run-srvs.bat` / `run-tune.bat` / `run-real.bat` | Windows launchers (respectively: console, eval, benchmark, server side-by-side, tuning, real verification) |
| `skills-small.txt`, `skills-medium.txt`, `skills-big.txt`, `skills.txt` | Knowledge base at four different detail levels |
| `requirements.txt`     | Python dependencies (`google-genai`)                               |
| `config.json`          | Local configuration / API keys (gitignored)                       |
| `llama-bin/`           | Local `llama.cpp` runtime (brings `llama-server.exe`)              |
| `artifacts/`           | Utilities and tests used during development                        |

## Requirements & setup

- Python 3 with a virtual environment (`.venv`).
- Install dependencies: `pip install -r requirements.txt`
  (`google-genai`).
- A `llama-bin/` folder containing a llama.cpp build with `llama-server.exe`
  (CUDA-enabled build recommended for full GPU offload).
- A GGUF model for the EMU (small enough to stay resident in VRAM with the
  configured context).
- Create a `config.json` in the project root with your API key, e.g.:

  ```json
  { "gemini_api_key": "your-key-here" }
  ```

  (The file is gitignored.)

## Configuration

All EMU knobs live at the top of `server.py` (Configuration section). The important ones:

| Setting                     | Default        | Note                                            |
| --------------------------- | -------------- | ----------------------------------------------- |
| Context size                | 131072         | Room for the prefilled KB + query               |
| KV cache (K/V)              | `q8_0`         | Verified: on Pascal `q8_0` beats `q4_0` on generation (+14%, ~40.9 → 46.6 t/s) at the cost of ~0.34 GB VRAM and ~9% slower cold prefill (irrelevant with cached KB) |
| Flash attention             | on             | Speeds up prompt processing                     |
| Sampling: temp / top_p / top_k / min_p | 0.7 / 0.8 / 20 / 0.0 |                                       |
| Presence penalty            | 1.5            | Reduces repetition / verbosity                     |
| Repeat penalty              | 1.0            |                                         |
| Prompt / ubatch size        | 8192 / 512     | Throughput tuning knobs (512 wins on GTX 1060 and frees ~0.5 GB VRAM) |
| Load mode                   | `none`         | No mmap / on-demand loading; model fully read and offloaded to VRAM |
| Threads (gen / batch)       | 4 / 4          | CPU threads for decode and batch processing (tune via `bench_tune.py`) |
| Log verbosity (`-lv`)       | 4              | **Critical**: at `-lv 5` per-token logging blocks the decode loop and halves generation (~21 → ~40 t/s) |
| `cache_prompt`              | `true`         | Enables KV-cache reuse across calls                 |
| EMU max output tokens       | 4096           |                                                 |
| Gemini rate-limit spacing   | 31 s           | Minimum gap enforced between Gemini calls       |
| Knowledge base file         | `skills-medium.txt` | Swappable for the other levels             |

`--spec-type` / `--spec-draft-n-max` (speculative decoding) are already wired into
the command builder for convenience.

## Usage

Start the console:

```bat
run.bat        :: or: .venv\Scripts\python.exe server.py
```

Boot sequence:

1. Load the knowledge base (`skills-medium.txt`) into the EMU system prompt.
2. Start `llama-server` (background, logs to `llama-server.log`).
3. **Warm-up**: one prefill call so the KV cache is populated before the first real
   query.
4. Console loop: your input → Gemini decides whether to call `search_skill` → the
   query is answered by the EMU → any result is saved under `query/` (one file per
   question) and fed back to Gemini for the final answer.

## Benchmarking & evaluation

- **Benchmark** (`run-benchmark.bat` → `bench_params.py`): runs the configured
  llama-server combos (e.g. default vs. different `ubatch`) against a fixed question,
  sampling VRAM during generation, and writes `benchmark_results.json`.
- **Server comparison** (`run-srvs.bat` → `bench_srvs.py`): runs the same probe against two
  different llama-server builds (e.g. `llama-bin` Clang vs. unsloth MSVC), reporting
  prefill/generation speed and peak VRAM, and writes `benchmark_srvs_results.json`.
- **Tuning** (`run-tune.bat` → `bench_tune.py`): sweeps `--threads` × `--ubatch-size` via the
  official `llama-bench` utility, with the same model/flags used by the EMU
  (`--load-mode none`, flash-attn on, q8_0 KV cache, `-p 512,15802` to cover the real KB
  prefill). Reports pp512/pp15802 speed, empty-context generation and peak VRAM, and writes
  `benchmark_tune_results.json`.
  Caveats: `llama-bench` uses a synthetic prompt, runs with a small context (~16k, so peak
  VRAM is *lower* than the real 131072-ctx run) and measures generation at **empty context**
  (an upper bound). Always confirm the winner with a real server run at full context.
- **Real verification** (`run-real.bat` → `bench_real.py`): runs the actual EMU workload on the
  real server (15.8k-token KB prefill + generation at full 131072 ctx, `-lv 4`) across a
  verification matrix: spec decoding (ngram), ubatch/batch, threads/threads-batch, poll/prio,
  cpu-mask, KV cache type, and a **warm** run (`cache_prompt=true`, the production path where
  only the query is prefilled). Writes `benchmark_verify_results.json`.
- **Logging warning**: `-lv 5` writes per-token log lines from inside the decode loop and
  **halves generation** (~21 → ~40 t/s on the GTX 1060). Keep `-lv 4` or lower for real
  measurements and production. Earlier numbers in `benchmark_srvs_results.json` (e.g.
  ~21 t/s) were measured at `-lv 5` and are log-limited, not GPU-limited.
- **Tuning outcome** (verified via `bench_real.py` at `-lv 4`, GTX 1060 / i7-7700K):
  winner is `ubatch 512` × `threads 4/4` × `batch 8192` × `--load-mode none` × KV cache
  **`q8_0`** → prefill ~1105 t/s (cold), generation ~46.6 t/s at 15.8k ctx, peak VRAM
  ~3.1 GB at 131072 ctx. Speculative decoding (ngram-simple/map-k) and
  `--poll`/`--prio`/`--cpu-mask` gave no measurable gain; `ubatch` > 512 needs more VRAM
  and is slower; `-b 16384` / `t8` are neutral-to-worse.
- **Evaluation** (`run-eval.bat` → `bench_eval.py`): a lightweight multi-agent setup —
  an *inquisitor* generates questions from the KB, the EMU answers them, a *judge*
  grades each answer (1–100), and a *summary* agent produces an overall Markdown
  report. Results accumulate in `eval_results.json`; resuming appends new questions.
  It expects a llama-server instance already running (start `server.py` first).
- Additional probes (Gemini caching behaviour, VRAM, GGUF metadata) live in
  `artifacts/`.

## Caching notes

The whole trick rests on the EMU's KV cache: the KB is parsed once during warm-up,
and later queries reuse it. Efficiency therefore scales with how much of the
prefilled context fits in VRAM, which is why the cache itself is quantized
(`q8_0`) and flash attention is enabled. If the knowledge base grows, the context
size / KV cache quantisation are the first knobs to revisit.

## Roadmap ideas

- Test the different knowledge-base sizes (small/medium/big/full) against evaluation
  results.
- Explore speculative decoding flags on the EMU to lower first-token latency.
- Spacing/tuning of Gemini rate-limit to stay under free-tier quotas (see
  `artifacts/test_cache.py` findings).