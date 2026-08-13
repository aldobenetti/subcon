import subprocess
import time
import requests
import json
import sys

SERVER_EXE = r"T:\LLM\unsloth\llama.cpp\build\bin\Release\llama-server.exe"
MODEL_PATH = r"t:\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf"
PORT = 8081
URL = f"http://localhost:{PORT}/completion"

print("Avvio del server Unsloth llama-server su porta 8081...")
server_process = subprocess.Popen(
    [SERVER_EXE, "-m", MODEL_PATH, "-ngl", "-1", "-c", "4096", "--port", str(PORT)],
    stdout=subprocess.PIPE,
    stderr=subprocess.STDOUT,
    text=True,
    encoding="utf-8",
    errors="replace"
)

# Attendiamo che il server sia pronto
ready = False
start_wait = time.time()
while time.time() - start_wait < 60:
    line = server_process.stdout.readline()
    if line:
        # Stampiamo solo alcune righe chiave o evitiamo troppo spam
        if "HTTP server is listening" in line or "server is listening" in line or "Uvicorn running" in line or "net.core" in line:
            pass
    try:
        r = requests.get(f"http://localhost:{PORT}/health", timeout=1)
        if r.status_code == 200:
            ready = True
            break
    except requests.exceptions.RequestException:
        time.sleep(0.5)

if not ready:
    print("Errore: Il server non si è avviato in tempo.")
    server_process.terminate()
    sys.exit(1)

print("Server pronto! Invio richiesta di test con prompt di ~130 caratteri e limite 100 token...\n")

prompt_text = "Spiega in dettaglio come funziona l'intelligenza artificiale generativa e quali sono i principali vantaggi per le aziende moderne nel 2026."
print(f"Prompt ({len(prompt_text)} caratteri): {prompt_text}\n")

payload = {
    "prompt": prompt_text,
    "n_predict": 100,
    "temperature": 0.0
}

start_req = time.time()
response = requests.post(URL, json=payload)
req_duration = time.time() - start_req

if response.status_code == 200:
    data = response.json()
    generated_text = data.get("content", "")
    timings = data.get("timings", {})
    
    print("=" * 60)
    print(" RISULTATI BENCHMARK PRECISO (UNSLOTH LLAMA-SERVER)")
    print("=" * 60)
    print(f"Testo generato:\n{generated_text}\n")
    print("-" * 60)
    print(f"Prompt tokens:        {timings.get('prompt_n', 'N/A')}")
    print(f"Prompt eval time:     {timings.get('prompt_ms', 'N/A')} ms")
    print(f"Velocità di parsing:  {timings.get('prompt_per_second', 'N/A'):.2f} token/sec")
    print("-" * 60)
    print(f"Token generati:       {timings.get('predicted_n', 'N/A')}")
    print(f"Generation eval time: {timings.get('predicted_ms', 'N/A')} ms")
    print(f"Velocità generazione: {timings.get('predicted_per_second', 'N/A'):.2f} token/sec")
    print("=" * 60)
else:
    print(f"Errore HTTP: {response.status_code} - {response.text}")

print("\nChiusura del server...")
server_process.terminate()
server_process.wait()
print("Test completato.")
