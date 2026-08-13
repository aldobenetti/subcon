import time
import subprocess
import requests
import json
import os

SERVER_EXE = r"T:\LLM\unsloth\llama.cpp\build\bin\Release\llama-server.exe"
MODEL_PATH = r"t:\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf"
PORT = 8081
URL = f"http://127.0.0.1:{PORT}"

print("Avvio del server Unsloth llama-server per il test preciso...")
cmd = [
    SERVER_EXE,
    "-m", MODEL_PATH,
    "-ngl", "999",
    "-c", "4096",
    "--port", str(PORT),
    "--no-webui"
]

server_process = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="ignore")

# Attendi che il server sia pronto leggendo l'output
startup_time = time.time()
server_ready = False
for line in server_process.stdout:
    if "listening on" in line or "model loaded" in line or "HTTP server" in line:
        server_ready = True
        break
    if time.time() - startup_time > 30:
        break

if not server_ready:
    print("Timeout durante l'avvio del server.")
    server_process.terminate()
    exit(1)

print("Server pronto! Invio prompt di test (circa 100 caratteri)...")

# Prompt di circa 100 caratteri
prompt = "Spiega in dettaglio come funziona l'architettura dei modelli linguistici di grandi dimensioni basati su GGUF."
print(f"Prompt ({len(prompt)} caratteri): {prompt}")

payload = {
    "prompt": prompt,
    "n_predict": 100,
    "temperature": 0.0,
    "cache_prompt": False
}

try:
    start_time = time.time()
    response = requests.post(f"{URL}/completion", json=payload, timeout=60)
    total_time = time.time() - start_time
    
    if response.status_code == 200:
        res_json = response.json()
        print("\n" + "="*50)
        print("RISULTATI DETTAGLIATI BENCHMARK UNSLOTH SERVER")
        print("="*50)
        print(f"Testo generato:\n{res_json.get('content', '')}\n")
        
        timings = res_json.get("timings", {})
        prompt_n = timings.get("prompt_n", 0)
        prompt_ms = timings.get("prompt_ms", 0.0)
        prompt_per_sec = timings.get("prompt_per_second", 0.0)
        
        predicted_n = timings.get("predicted_n", 0)
        predicted_ms = timings.get("predicted_ms", 0.0)
        predicted_per_sec = timings.get("predicted_per_second", 0.0)
        
        print(f"[+] Prompt processing (Parsing):")
        print(f"   - Token processati: {prompt_n}")
        print(f"   - Tempo impiegato: {prompt_ms:.2f} ms")
        print(f"   - Velocita parsing: {prompt_per_sec:.2f} token/sec")
        
        print(f"\n[+] Generazione (Decoding):")
        print(f"   - Token generati: {predicted_n}")
        print(f"   - Tempo impiegato: {predicted_ms:.2f} ms")
        print(f"   - Velocita generazione: {predicted_per_sec:.2f} token/sec")
        print("="*50)
    else:
        print(f"Errore HTTP: {response.status_code} - {response.text}")
        
except Exception as e:
    print(f"Errore durante la richiesta: {e}")

finally:
    print("Chiusura del server...")
    server_process.terminate()
    server_process.wait()
