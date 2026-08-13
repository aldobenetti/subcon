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
| `run.bat` / `run-eval.bat` / `run-benchmark.bat` | Windows launchers (respectively: console, eval, benchmark) |
| `skills-small.txt`, `skills-medium.txt`, `skills.txt` | Knowledge base at three different detail levels |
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

All EMU knobs live at the top of `server.py` (section 2). The important ones:

| Setting                     | Default        | Note                                            |
| --------------------------- | -------------- | ----------------------------------------------- |
| Context size                | 131072         | Room for the prefilled KB + query               |
| KV cache (K/V)              | `q4_0`         | Quantized cache to fit more context in VRAM     |
| Flash attention             | on             | Speeds up prompt processing                     |
| Sampling: temp / top_p / top_k | 0.7 / 0.8 / 20 |                                            |
| Presence penalty            | 1.5            | Reduces repetition / verbosity                  |
| `cache_prompt`              | `true`         | Enables KV-cache reuse across calls             |
| EMU max output tokens       | 4096           |                                                 |
| Gemini rate-limit spacing   | 31 s           | Minimum gap enforced between Gemini calls       |
| Knowledge base file         | `skills-small.txt` | Swappable for the other levels              |

`--spec-type` / `--spec-draft-n-max` (speculative decoding) are already wired into
the command builder for convenience.

## Usage

Start the console:

```bat
run.bat        :: or: .venv\Scripts\python.exe server.py
```

Boot sequence:

1. Load the knowledge base (`skills-small.txt`) into the EMU system prompt.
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
- **Evaluation** (`run-eval.bat` → `bench_eval.py`): a lightweight multi-agent setup —
  an *inquisitor* generates questions from the KB, the EMU answers them, a *judge*
  grades each answer (1–100), and a *summary* agent produces an overall Markdown
  report. Results accumulate in `eval_results.json`; resuming appends new questions.
- Additional probes (Gemini caching behaviour, VRAM, GGUF metadata) live in
  `artifacts/`.

## Caching notes

The whole trick rests on the EMU's KV cache: the KB is parsed once during warm-up,
and later queries reuse it. Efficiency therefore scales with how much of the
prefilled context fits in VRAM, which is why the cache itself is quantized
(`q4_0`) and flash attention is enabled. If the knowledge base grows, the context
size / KV cache quantisation are the first knobs to revisit.

## Roadmap ideas

- Test the different knowledge-base sizes (small/medium/full) against evaluation
  results.
- Explore speculative decoding flags on the EMU to lower first-token latency.
- Spacing/tuning of Gemini rate-limit to stay under free-tier quotas (see
  `artifacts/test_cache.py` findings).