import argparse
import json
import time

import server
from bench_params import GpuSampler, build_messages, free_port

MAX_TOKENS = 512
LOG_FILE = "benchmark-real.log"

# Base comune: -lv 4, ub512, t4/tb4, b8192, --load-mode none, fa on, ctk/v q8_0.
# Ogni combo aggiunge solo le sue override.
COMBOS = [
    {"id": "A1-base",      "name": "baseline",                    "overrides": {}},
    {"id": "A2-ns5",       "name": "ngram-simple n=5",            "overrides": {"spec_type": "ngram-simple", "spec_draft_n_max": 5}, "reps": 3},
    {"id": "A3-nk3-prio",  "name": "ngram-map-k n=3 + prio",      "overrides": {"spec_type": "ngram-map-k", "spec_draft_n_max": 3, "prio": 2, "prio_batch": 3}, "reps": 3},
    {"id": "C2-ub1024",    "name": "ubatch 1024",                 "overrides": {"ubatch_size": 1024}},
    {"id": "C3-b16384",    "name": "batch 16384",                 "overrides": {"batch_size": 16384}},
    {"id": "C4-ub1024-b16", "name": "ubatch 1024 + batch 16384",  "overrides": {"ubatch_size": 1024, "batch_size": 16384}},
    {"id": "D2-t8-tb8",    "name": "threads 8 / tb 8",            "overrides": {"threads": 8, "threads_batch": 8}},
    {"id": "D3-t4-tb8",    "name": "threads 4 / tb 8",            "overrides": {"threads": 4, "threads_batch": 8}},
    {"id": "E2-poll100",   "name": "poll 100",                    "overrides": {"poll": 100}},
    {"id": "E3-poll0",     "name": "poll 0",                      "overrides": {"poll": 0}},
    {"id": "E4-pollb1",    "name": "poll-batch 1",                "overrides": {"poll_batch": 1}},
    {"id": "E5-prio2-pb3", "name": "prio 2 + prio-batch 3",       "overrides": {"prio": 2, "prio_batch": 3}},
    {"id": "F2-cpumask",   "name": "cpu-mask 0x55 strict",        "overrides": {"cpu_mask": "0x55", "cpu_strict": 1}},
    {"id": "G2-q8",        "name": "KV cache q8_0",               "overrides": {"cache_type_k": "q8_0", "cache_type_v": "q8_0"}},
    {"id": "H2-warm",      "name": "warm (cache_prompt)",         "overrides": {}, "warm": True},
]


def run_probe(overrides, warm=False, reps=1):
    vram_baseline = server.gpu_memory_used_mb()
    free_port()
    proc = server.start_llama_server(
        log_file=LOG_FILE,
        log_mode="w",
        register_exit=False,
        console_logging=False,
        **overrides,
    )
    try:
        server.wait_for_llama_server(proc)

        server.chat_completion(
            messages=[
                {"role": "system", "content": server.SYSTEM_PROMPT_LLAMA},
                {"role": "user", "content": "WARMUP"},
            ],
            max_tokens=1,
            cache_prompt=warm,
        )

        results = []
        for _ in range(reps):
            sampler = GpuSampler()
            sampler.start()
            data = server.chat_completion_raw(build_messages(), max_tokens=MAX_TOKENS,
                                              temperature=server.LLAMA_TEMPERATURE, cache_prompt=warm)
            sampler.stop()
            t = data.get("timings", {})
            results.append({
                "prompt_ps": t.get("prompt_per_second", 0.0),
                "predicted_ps": t.get("predicted_per_second", 0.0),
                "prompt_n": t.get("prompt_n", 0),
                "predicted_n": t.get("predicted_n", 0),
                "vram_max_mb": sampler.max_mb,
            })
        return results
    except Exception as e:
        return {"error": str(e)}
    finally:
        server.stop_llama_server(proc)
        server.wait_for_llama_stop(proc, port=server.LLAMA_PORT,
                                   vram_baseline_mb=vram_baseline, silent=True)
        time.sleep(2)


def aggregate(results):
    if isinstance(results, dict) and "error" in results:
        return {"error": results["error"]}
    n = len(results)
    if n == 0:
        return {"error": "nessun run valido"}
    return {
        "prompt_ps": round(sum(r["prompt_ps"] for r in results) / n, 2),
        "predicted_ps": round(sum(r["predicted_ps"] for r in results) / n, 2),
        "prompt_n": results[0]["prompt_n"],
        "predicted_n": sum(r["predicted_n"] for r in results),
        "vram_max_mb": max(r["vram_max_mb"] for r in results),
        "reps": n,
    }


def main():
    parser = argparse.ArgumentParser(description="Probe reale EMU a -lv 4: matrice di verifica")
    parser.add_argument("--only", default=",".join(c["id"] for c in COMBOS),
                        help="ids combo da includere (default: tutte)")
    parser.add_argument("--out", default="benchmark_verify_results.json", help="file di output")
    args = parser.parse_args()

    combos = [c for c in COMBOS if c["id"] in args.only.split(",")]
    if not combos:
        print("Nessuna combo selezionata.")
        return

    results = {}
    total = len(combos)
    for i, combo in enumerate(combos, 1):
        reps = combo.get("reps", 1)
        label = combo["name"] + (" (warm)" if combo.get("warm") else "")
        print(f"\n[{i}/{total}] === {combo['id']} — {label} (reps={reps}) ===")
        results[combo["id"]] = aggregate(run_probe(combo["overrides"], warm=combo.get("warm", False), reps=reps))

    print("\n\n=== RISULTATI (prefill 15.8k / generazione a 15.8k ctx, -lv 4) ===")
    print("warm = KB in cache, prefill solo della query")
    header = f"{'combo':<16}{'prefill':>11}{'generazione':>14}{'tok-in':>8}{'tok-out':>8}{'VRAM':>9}{'reps':>5}"
    print(header)
    print("-" * len(header))
    for cid, r in results.items():
        if "error" in r:
            print(f"{cid:<16}{'ERRORE':>49}")
            print(f"    {r['error']}")
        else:
            print(f"{cid:<16}{r['prompt_ps']:>9.1f} t/s{r['predicted_ps']:>9.1f} t/s"
                  f"{r['prompt_n']:>8d}{r['predicted_n']:>8d}{r['vram_max_mb']:>8d} MB{r['reps']:>5d}")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nRisultati salvati in {args.out}")


if __name__ == "__main__":
    main()