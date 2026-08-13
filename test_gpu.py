import time
import sys
import io
from llama_cpp import Llama

# Forza stdout in utf-8 per evitare problemi con le emoji su Windows
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8')

MODEL_PATH = r"t:\llm\models\Qwen3.5-4B-UD-Q4_K_XL.gguf"

print(f"Tentativo di caricamento del modello da: {MODEL_PATH}")
print("Configurazione con n_gpu_layers=-1 (Offload totale su GPU) tramite llama-cpp-python...")

try:
    start_time = time.time()
    llm = Llama(
        model_path=MODEL_PATH,
        n_ctx=2048,
        n_gpu_layers=-1,
        verbose=True
    )
    load_time = time.time() - start_time
    print(f"\n[OK] Modello caricato con successo in {load_time:.2f} secondi!")

    prompt = "Spiega in dettaglio come funziona l'architettura dei modelli linguistici di grandi dimensioni basati su GGUF."
    print(f"\nPrompt ({len(prompt)} caratteri): {prompt}")
    
    t0 = time.time()
    response = llm(
        prompt,
        max_tokens=100,
        temperature=0.0,
        echo=False
    )
    t1 = time.time()
    
    print("\n" + "="*50)
    print("RISULTATI PYTHON llama-cpp-python")
    print("="*50)
    print(f"Testo generato:\n{response['choices'][0]['text']}\n")
    
    usage = response.get("usage", {})
    prompt_tokens = usage.get("prompt_tokens", 0)
    completion_tokens = usage.get("completion_tokens", 0)
    
    timings = response.get("timings", {})
    prompt_ms = timings.get("prompt_ms", 0.0)
    prompt_per_sec = timings.get("prompt_per_second", 0.0)
    predicted_ms = timings.get("predicted_ms", 0.0)
    predicted_per_sec = timings.get("predicted_per_second", 0.0)
    
    print(f"[+] Prompt processing (Parsing):")
    print(f"   - Token processati: {prompt_tokens}")
    if prompt_ms > 0:
        print(f"   - Tempo impiegato: {prompt_ms:.2f} ms")
        print(f"   - Velocità parsing: {prompt_per_sec:.2f} token/sec")
    
    print(f"\n[+] Generazione (Decoding):")
    print(f"   - Token generati: {completion_tokens}")
    if predicted_ms > 0:
        print(f"   - Tempo impiegato: {predicted_ms:.2f} ms")
        print(f"   - Velocità generazione: {predicted_per_sec:.2f} token/sec")
    else:
        elapsed = t1 - t0
        print(f"   - Tempo totale impiegato: {elapsed:.2f} s")
        print(f"   - Velocità complessiva: {completion_tokens/elapsed:.2f} token/sec")
    print("="*50)

except Exception as e:
    print(f"\n[ERRORE] Errore durante il caricamento o l'inferenza: {e}")


