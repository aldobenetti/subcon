import json
import subprocess
import threading
import time
import urllib.request

import server

PORT = server.LLAMA_PORT
BASE = f"http://{server.LLAMA_HOST}:{PORT}"


def nvidia_smi_query(columns):
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={columns}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, creationflags=subprocess.CREATE_NO_WINDOW,
    )
    line = out.stdout.strip().splitlines()
    return line[0] if line else None


def gpu_total():
    return int(nvidia_smi_query("memory.total").split(",")[0])


class VramSampler:
    def __init__(self, interval=0.2):
        self.interval = interval
        self.max_used = 0
        self.samples = []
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
                used = int(nvidia_smi_query("memory.used").split(",")[0])
            except Exception:
                used = 0
            self.samples.append(used)
            self.max_used = max(self.max_used, used)
            time.sleep(self.interval)


def get_json(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=5) as resp:
        return json.loads(resp.read().decode("utf-8"))


def server_healthy():
    try:
        with urllib.request.urlopen(f"{BASE}/health", timeout=3) as resp:
            return resp.status == 200
    except Exception:
        return False


def main():
    total_mb = gpu_total()
    print(f"VRAM totale GPU: {total_mb} MiB")

    if not server_healthy():
        print(f"ATTENZIONE: nessun llama-server su porta {PORT}, interrompo.")
        return

    baseline = int(nvidia_smi_query("memory.used").split(",")[0])
    print(f"VRAM baseline: {baseline} MiB")

    sampler = VramSampler()
    sampler.start()
    for path in ["/health", "/props", "/slots", "/v1/models"]:
        try:
            data = get_json(path)
            print(f"GET {path} -> {len(bytes(str(data), 'utf-8'))} B")
        except Exception as e:
            print(f"GET {path} -> ERR {e}")
    time.sleep(1)
    sampler.stop()
    print(f"VRAM max durante le chiamate di stato: {sampler.max_used} MiB (delta +{sampler.max_used - baseline})")

    time.sleep(3)
    post = int(nvidia_smi_query("memory.used").split(",")[0])
    print(f"VRAM a riposo dopo le chiamate: {post} MiB (delta +{post - baseline})")

    try:
        props = get_json("/props")
        params = props.get("default_generation_settings", {}).get("params", {})
        print(f"Parametri da /props: temp={params.get('temperature')}, top_k={params.get('top_k')}, "
              f"top_p={params.get('top_p')}, min_p={params.get('min_p')}, "
              f"presence_penalty={params.get('presence_penalty')}, repeat_penalty={params.get('repeat_penalty')}")
    except Exception:
        pass

    try:
        slots = get_json("/slots")
        s = slots[0] if slots else {}
        print(f"Slot: n_ctx={s.get('n_ctx')}, n_prompt_tokens={s.get('n_prompt_tokens')}, "
              f"n_prompt_tokens_processed={s.get('n_prompt_tokens_processed')}, "
              f"n_prompt_tokens_cache={s.get('n_prompt_tokens_cache')}, is_processing={s.get('is_processing')}")
    except Exception:
        pass


if __name__ == "__main__":
    main()