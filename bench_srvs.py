import json
import time

import server
from bench_params import (GpuSampler, build_messages, free_port)

BENCH_QUESTION = "Come si usano le Interactions API in Gemini API da Python?"
MAX_TOKENS = 512
LOG_FILE = "benchmark-srvs.log"
PORT = server.LLAMA_PORT

SERVERS = {
    "llama-bin (Clang)": r"llama-bin\llama-server.exe",
    "unsloth (MSVC)": r"T:\LLM\unsloth\llama.cpp\build\bin\Release\llama-server.exe",
}


def run_server_bench(name, exe, log_mode):
    print(f"\n=== Test server: {name} ===")

    vram_baseline = server.gpu_memory_used_mb()
    print(f"  VRAM baseline: {vram_baseline} MB")

    free_port()
    proc = server.start_llama_server(
        log_file=LOG_FILE,
        log_mode=log_mode,
        register_exit=False,
        console_logging=False,
        server_exe=exe,
    )
    try:
        server.wait_for_llama_server(proc)

        server.chat_completion(
            messages=[
                {"role": "system", "content": server.SYSTEM_PROMPT_LLAMA},
                {"role": "user", "content": "WARMUP"},
            ],
            max_tokens=1,
            cache_prompt=False,
        )

        sampler = GpuSampler()
        sampler.start()
        data = server.chat_completion_raw(build_messages(), max_tokens=MAX_TOKENS,
                                          temperature=server.LLAMA_TEMPERATURE, cache_prompt=False)
        sampler.stop()
        t = data.get("timings", {})
        result = {
            "prompt_ps": t.get("prompt_per_second", 0.0),
            "predicted_ps": t.get("predicted_per_second", 0.0),
            "prompt_n": t.get("prompt_n", 0),
            "predicted_n": t.get("predicted_n", 0),
            "vram_max_mb": sampler.max_mb,
        }
        print(f"  preloading {result['prompt_ps']:.1f} t/s | generazione {result['predicted_ps']:.1f} t/s | "
              f"tok-in {result['prompt_n']} | generati {result['predicted_n']} tok")
        return result
    except Exception as e:
        return {"error": str(e)}
    finally:
        server.stop_llama_server(proc)
        server.wait_for_llama_stop(proc, port=PORT, vram_baseline_mb=vram_baseline)
        time.sleep(2)


def main():
    results = {}
    log_console = server.spawn_log_console(LOG_FILE)
    print(f"Finestra log avviata (PID {log_console.pid if log_console else 'n/a'})")

    for i, (name, exe) in enumerate(SERVERS.items()):
        log_mode = "w" if i == 0 else "a"
        results[name] = run_server_bench(name, exe, log_mode)

    print("\n\n=== RISULTATI ===")
    header = f"{'server':<20}{'preloading':>12}{'generazione':>14}{'tok-in':>8}{'tok-out':>8}{'VRAM':>9}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<20}{'ERRORE':>49}")
            print(f"    {r['error']}")
        else:
            print(f"{name:<20}{r['prompt_ps']:>9.1f} t/s{r['predicted_ps']:>9.1f} t/s"
                  f"{r['prompt_n']:>8d}{r['predicted_n']:>8d}{r['vram_max_mb']:>8d} MB")

    with open("benchmark_srvs_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nRisultati salvati in benchmark_srvs_results.json")


if __name__ == "__main__":
    main()
