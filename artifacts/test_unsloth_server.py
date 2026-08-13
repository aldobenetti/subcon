import time
import requests
import subprocess
import sys
import os

SERVER_EXE = r"T:\LLM\unsloth\llama.cpp\build\bin\Release\llama-server.exe"
MODEL_PATH = r"t:\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf"
PORT = 8080
URL = f"http://localhost:{PORT}"

if not os.path.exists(SERVER_EXE):
    print(f"Errore: llama-server.exe non trovato in {SERVER_EXE}")
    sys.exit(1)

if not os.path.exists(MODEL_PATH):
    print(f"Errore: Modello non trovato in {MODEL_PATH}")
    sys.exit(1)

print("Avvio del server Unsloth llama-server...")
cmd = [
    SERVER_EXE,
    "-m", MODEL_PATH,
    "-ngl", "999",
    "-c", "4096",
    "--port", str(PORT)
]

server_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="ignore")

# Attesa che il server sia pronto
print("Attendendo l'avvio del server (può richiedere qualche secondo per il caricamento in VRAM)...")
start_time = time.time()
server_ready = False

while time.time() - start_time < 60:
    try:
        res = requests.get(f"{URL}/health", timeout=2)
        if res.status_code == 200:
            server_ready = True
            break
    except requests.exceptions.RequestException:
        pass
    time.sleep(1)

if not server_ready:
    print("Errore: Timeout nell'avvio del llama-server.")
    server_process.terminate()
    sys.exit(1)

print("Server pronto! Invio richiesta di test (100 token)...")

prompt_data = {
    "prompt": "Raccontami una breve storia di fantascienza di circa 100 parole.",
    "n_predict": 100,
    "temperature": 0.7
}

t0 = time.time()
try:
    response = requests.post(f"{URL}/completion", json=prompt_data, timeout=60)
    t1 = time.time()
    
    if response.status_code == 200:
        res_json = response.json()
        content = res_json.get("content", "")
        tokens_predicted = res_json.get("tokens_predicted", 0)
        tokens_evaluated = res_json.get("tokens_evaluated", 0)
        
        elapsed = t1 - t0
        speed = tokens_predicted / elapsed if elapsed > 0 else 0
        
        print("\n" + "="*50)
        print("RISULTATO BENCHMARK UNSLOTH LLAMA-SERVER")
        print("="*50)
        print(f"Testo generato:\n{content}\n")
        print(f"Token predetti (generati): {tokens_predicted}")
        print(f"Tempo impiegato: {elapsed:.2f} secondi")
        print(f"Velocita': {speed:.2f} token/sec")
        print("="*50)
    else:
        print(f"Errore HTTP {response.status_code}: {response.text}")
except Exception as e:
    print(f"Errore durante la richiesta: {e}")

print("Chiusura del server...")
server_process.terminate()
server_process.wait()
print("Test completato.")
