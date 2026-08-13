import json
import os
import socket
import subprocess
import threading
import time

import server

BENCH_QUESTION = "Come si usano le Interactions API in Gemini API da Python?"
MAX_TOKENS = 256
LOG_FILE = "benchmark-llama.log"
PORT = server.LLAMA_PORT

COMBOS = {
    "default": {},
    "ubatch-1024": {"ubatch_size": 1024},
    "ubatch-2048": {"ubatch_size": 2048},
}


def build_messages():
    return [
        {"role": "system", "content": server.SYSTEM_PROMPT_LLAMA},
        {"role": "user", "content": f"<query>\n{BENCH_QUESTION}\n</query>"},
    ]


def port_in_use():
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((server.LLAMA_HOST, PORT)) == 0
    except Exception:
        return False


def free_port():
    if not port_in_use():
        return
    out = subprocess.run(
        ["powershell", "-NoProfile", "-Command",
         f"Get-NetTCPConnection -State Listen -LocalPort {PORT} | Select-Object -ExpandProperty OwningProcess"],
        capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    pids = {line.strip() for line in out.stdout.splitlines() if line.strip().isdigit()}
    for pid in pids:
        subprocess.run(["taskkill", "/PID", pid, "/F"], capture_output=True,
                       creationflags=subprocess.CREATE_NO_WINDOW)
        print(f"[porta {PORT}] terminato processo {pid}")
    time.sleep(1)


class GpuSampler:
    def __init__(self, interval=0.3):
        self.interval = interval
        self.max_mb = 0
        self._stop = False
        self._thread = None

    def start(self):
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self._stop = True
        if self._thread:
            self._thread.join(timeout=5)

    def _run(self):
        while not self._stop:
            try:
                out = subprocess.run(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
                )
                line = out.stdout.strip()
                if line:
                    self.max_mb = max(self.max_mb, int(line.splitlines()[0]))
            except Exception:
                pass
            time.sleep(self.interval)


def apply_env(env):
    saved = {}
    for k, v in env.items():
        saved[k] = os.environ.get(k)
        os.environ[k] = v
    return saved


def restore_env(saved):
    for k, v in saved.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v


def run_combo(name, overrides):
    print(f"\n=== Test: {name} ===")
    env = overrides.get("env", {})
    server_overrides = {k: v for k, v in overrides.items() if k != "env"}

    free_port()
    saved_env = apply_env(env)
    proc = server.start_llama_server(log_file=LOG_FILE, register_exit=False, **server_overrides)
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
        print(f"  parsing {result['prompt_ps']:.1f} t/s | generazione {result['predicted_ps']:.1f} t/s | "
              f"tok-in {result['prompt_n']} | generati {result['predicted_n']} tok")
        return result
    except Exception as e:
        return {"error": str(e)}
    finally:
        restore_env(saved_env)
        server.stop_llama_server(proc)
        time.sleep(2)


def main():
    results = {}
    for name, opts in COMBOS.items():
        results[name] = run_combo(name, opts)

    print("\n\n=== RISULTATI ===")
    header = f"{'configurazione':<14}{'parsing':>10}{'generazione':>14}{'tok-in':>8}{'tok-out':>8}{'VRAM':>9}"
    print(header)
    print("-" * len(header))
    for name, r in results.items():
        if "error" in r:
            print(f"{name:<14}{'ERRORE':>49}")
            print(f"    {r['error']}")
        else:
            print(f"{name:<14}{r['prompt_ps']:>8.1f} t/s{r['predicted_ps']:>9.1f} t/s"
                  f"{r['prompt_n']:>8d}{r['predicted_n']:>8d}{r['vram_max_mb']:>8d} MB")

    with open("benchmark_results.json", "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print("\nRisultati salvati in benchmark_results.json")


if __name__ == "__main__":
    main()
