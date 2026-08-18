import argparse
import json
import subprocess

import server
from bench_params import GpuSampler

LLAMA_BENCH_EXE = r"llama-bin\llama-bench.exe"

THREADS = [4, 8]
UBATCH = [512, 1024, 2048, 4096]
BATCH_SIZE = 8192

PROMPTS = "512,15802"
N_GEN = 128
FIXED_FLAGS = [
    "-ngl", "-1",
    "-fa", "on",
    "-ctk", "q8_0",
    "-ctv", "q8_0",
    "-b", str(BATCH_SIZE),
    "-lm", "none",
    "-p", PROMPTS,
    "-n", str(N_GEN),
]


def build_cmd(threads, ubatch, reps):
    return [
        LLAMA_BENCH_EXE,
        "-m", server.MODEL_PATH,
        "-t", str(threads),
        "-ub", str(ubatch),
        "-r", str(reps),
        "-o", "json",
        *FIXED_FLAGS,
    ]


def run_bench(threads, ubatch, reps):
    cmd = build_cmd(threads, ubatch, reps)
    print(f"  > {' '.join(cmd)}\n")

    sampler = GpuSampler()
    sampler.start()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=900,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    finally:
        sampler.stop()

    if proc.returncode != 0:
        return {"error": (proc.stderr or proc.stdout or "").strip()[-500:]}

    data = _parse_json(proc.stdout)
    if data is None:
        return {"error": "output json non parsabile da llama-bench"}

    results = data.get("results") if isinstance(data, dict) else data
    if not isinstance(results, list):
        return {"error": "struttura json inattesa: " + str(type(results))}

    row = {
        "threads": threads,
        "ubatch": ubatch,
        "vram_max_mb": sampler.max_mb,
    }
    for r in results:
        n_prompt = r.get("n_prompt", 0)
        n_gen = r.get("n_gen", 0)
        avg = r.get("avg_ts")
        if avg is None:
            continue
        if n_gen == 0:
            key = f"pp{n_prompt}"
        else:
            # llama-bench misura tg a contesto vuoto (n_prompt=0): upper bound,
            # non la generazione reale a 15.8k token (~21 t/s da bench_srvs).
            key = f"tg{n_gen}_empty"
        row[key] = round(avg, 2)
    return row


def _parse_json(text):
    text = (text or "").strip()
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            try:
                return json.loads(text[start:end + 1])
            except json.JSONDecodeError:
                return None
    return None


def main():
    parser = argparse.ArgumentParser(description="Tuning llama-bin via llama-bench")
    parser.add_argument("--reps", type=int, default=3, help="ripetizioni per test (default: 3)")
    parser.add_argument("--out", default="benchmark_tune_results.json", help="file di output")
    args = parser.parse_args()

    results = {}
    print(f"Sweep threads={THREADS} x ubatch={UBATCH}, reps={args.reps}")
    print(f"Fissi: {' '.join(FIXED_FLAGS)} (model: {server.MODEL_PATH})\n")

    for t in THREADS:
        for ub in UBATCH:
            print(f"=== threads={t} ubatch={ub} ===")
            results[f"t{t}-ub{ub}"] = run_bench(t, ub, args.reps)

    print("\n\n=== RISULTATI ===")
    print("tg128_empty = generazione a contesto vuoto (upper bound ~57 t/s); la generazione reale")
    print("a 15.8k token è ~21 t/s e dipende poco da threads/ubatch (vedi bench_srvs).\n")
    header = f"{'combo':<14}{'pp512':>9}{'pp15802':>10}{'tg128_empty':>13}{'VRAM':>8}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<14}{'ERRORE':>49}")
            print(f"    {r['error']}")
        else:
            print(f"{name:<14}{r.get('pp512', 0):>8.1f} t/s{r.get('pp15802', 0):>9.1f} t/s"
                  f"{r.get('tg128_empty', 0):>11.1f} t/s"
                  f"{r['vram_max_mb']:>7d} MB")

    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\nRisultati salvati in {args.out}")


if __name__ == "__main__":
    main()