import time

import benchmark_params
import server

def run():
    proc = server.start_llama_server(register_exit=False)
    try:
        server.wait_for_llama_server(proc, timeout=180)
        messages = [{"role": "user", "content": benchmark_params.BENCH_QUESTION}]
        out = server.chat_completion(messages, max_tokens=80)
        print("RISPOSTA:", out.strip()[:300])
    finally:
        server.stop_llama_server(proc)
        time.sleep(1)

if __name__ == "__main__":
    run()
