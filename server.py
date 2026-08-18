import atexit
import ctypes
import ctypes.wintypes
import json
import os
import re
import socket
import subprocess
import sys
import threading
import time
import urllib.request
from google import genai

# ==========================================
# 0. CONFIGURAZIONE
# ==========================================

MODEL_PATH = r"T:\llm\models\Qwen3.5-2B-Q4_K_M.gguf"
LLAMA_SERVER_EXE = r"llama-bin\llama-server.exe"
LLAMA_HOST = "127.0.0.1"
LLAMA_PORT = 8081
LLAMA_CTX = 131072
LLAMA_PARALLEL = 1
LLAMA_CACHE_TYPE_K = "q8_0"
LLAMA_CACHE_TYPE_V = "q8_0"
LLAMA_FLASH_ATTN = "on"
LLAMA_TEMPERATURE = 0.7
LLAMA_TOP_P = 0.8
LLAMA_TOP_K = 20
LLAMA_MIN_P = 0.0
LLAMA_PRESENCE_PENALTY = 1.5
LLAMA_REPEAT_PENALTY = 1.0
LLAMA_BATCH_SIZE = 8192
LLAMA_UBATCH_SIZE = 512
LLAMA_LOAD_MODE = "none"
LLAMA_THREADS = 4
LLAMA_THREADS_BATCH = 4
LLAMA_PRIO = None
LLAMA_PRIO_BATCH = None
LLAMA_POLL = None
LLAMA_POLL_BATCH = None
LLAMA_CPU_MASK = None
LLAMA_CPU_STRICT = None
LLAMA_CPU_MASK_BATCH = None
LLAMA_CPU_STRICT_BATCH = None
LLAMA_LOG_FILE = "llama-server.log"
LLAMA_MAX_OUTPUT_TOKENS = 4096
LLAMA_LOG_VERBOSITY = 4
KNOWLEDGE_FILE = "skills-medium.txt"

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

# ==========================================
# 1. API KEY
# ==========================================
try:
    with open('config.json', 'r', encoding='utf-8') as f:
        config_data = json.load(f)
        api_key = config_data.get("gemini_api_key")
        if not api_key:
            raise ValueError("gemini_api_key mancante.")
except FileNotFoundError:
    print("Errore: Crea un file config.json con {'gemini_api_key': 'tuo_token'}")
    sys.exit(1)

client = genai.Client(api_key=api_key)

RETRY_TRANSIENT_CODES = {429, 500, 502, 503, 504}
RETRY_IN_RE = re.compile(r"Please retry in ([\d.]+)s", re.IGNORECASE)


def create_interaction_with_retry(model, system_instruction, input_value,
                                  max_retries=3, base_delay=2.0, **kwargs):
    """Wrapper robusto su client.interactions.create: ritenta gli errori transitori comuni
    (429 too_many_requests, 5xx, timeout di rete). Per il 429 estrae l'hint
    'Please retry in Xs' e attende quel tempo prima di riprovare."""
    attempt = 0
    while True:
        _wait_gemini_rate_limit()
        try:
            return client.interactions.create(
                model=model,
                system_instruction=system_instruction,
                input=input_value,
                **kwargs
            )
        except Exception as e:
            code = getattr(e, "code", None)
            text = str(e).lower()
            is_transient = (
                code in RETRY_TRANSIENT_CODES
                or "too_many_requests" in text
                or isinstance(e, (ConnectionError, TimeoutError, OSError))
            )
            if not is_transient:
                raise

            attempt += 1
            if attempt > max_retries:
                print(f"⚠️ [Retry] Superati {max_retries} tentativi per errore: {e}")
                raise

            match = RETRY_IN_RE.search(str(e))
            if match:
                delay = float(match.group(1)) + 0.5
            else:
                delay = min(base_delay * (2 ** (attempt - 1)), 60.0)
            print(f"⏳ [Retry] Errore transitorio ({e}). Attesa {delay:.1f}s, tentativo {attempt}/{max_retries}...")
            time.sleep(delay)

# ==========================================
# 2. SETUP MEMORIA LOCALE (llama-server)
# ==========================================


if not os.path.exists(KNOWLEDGE_FILE):
    with open(KNOWLEDGE_FILE, "w", encoding="utf-8") as f:
        f.write("Procedura di login: usare admin/admin.\nPolicy server: spegnere alle 23:00.")

with open(KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
    knowledge_base = f.read()

SYSTEM_PROMPT_LLAMA = f"""<system_instructions>
Sei l'Unità di Memoria Esterna (EMU). Fornisci risposte tecniche chiare e strutturate ma sintetiche e mirate, basandoti ESCLUSIVAMENTE sulla knowledge base.
Evita divagazioni o risposte eccessivamente lunghe; spiega i punti chiave in modo ordinato.
Se l'informazione non c'è, rispondi SOLO: "404_SKILL_NOT_FOUND".
</system_instructions>

<knowledge_base>
{knowledge_base}
</knowledge_base>"""


def llama_server_url(path: str, port: int = LLAMA_PORT, host: str = LLAMA_HOST) -> str:
    return f"http://{host}:{port}{path}"


def build_llama_server_cmd(*, model_path=MODEL_PATH, server_exe=LLAMA_SERVER_EXE,
                           host=LLAMA_HOST, port=LLAMA_PORT,
                           ctx_size=LLAMA_CTX, n_gpu_layers=-1, reasoning="off",
                           parallel=LLAMA_PARALLEL, flash_attn=LLAMA_FLASH_ATTN, spec_type=None,
                           spec_draft_n_max=None, cache_type_k=LLAMA_CACHE_TYPE_K, cache_type_v=LLAMA_CACHE_TYPE_V,
                           batch_size=LLAMA_BATCH_SIZE, ubatch_size=LLAMA_UBATCH_SIZE,
                           load_mode=LLAMA_LOAD_MODE, threads=LLAMA_THREADS, threads_batch=LLAMA_THREADS_BATCH,
                           prio=LLAMA_PRIO, prio_batch=LLAMA_PRIO_BATCH,
                           poll=LLAMA_POLL, poll_batch=LLAMA_POLL_BATCH,
                           cpu_mask=LLAMA_CPU_MASK, cpu_strict=LLAMA_CPU_STRICT,
                           cpu_mask_batch=LLAMA_CPU_MASK_BATCH, cpu_strict_batch=LLAMA_CPU_STRICT_BATCH,
                           log_verbosity=LLAMA_LOG_VERBOSITY,
                           temperature=LLAMA_TEMPERATURE, top_p=LLAMA_TOP_P, top_k=LLAMA_TOP_K,
                           min_p=LLAMA_MIN_P, presence_penalty=LLAMA_PRESENCE_PENALTY,
                           repeat_penalty=LLAMA_REPEAT_PENALTY,
                           extra_flags=()):
    """Costruisce la command line di llama-server. I flag opzionali vengono
    aggiunti solo se valorizzati (not None)."""
    cmd = [
        server_exe,
        "--model", model_path,
        "--host", host,
        "--port", str(port),
        "--n-gpu-layers", str(n_gpu_layers),
        "--ctx-size", str(ctx_size),
    ]
    if log_verbosity is not None:
        cmd += ["-lv", str(log_verbosity)]
    if reasoning is not None:
        cmd += ["--reasoning", reasoning]
    if parallel is not None:
        cmd += ["--parallel", str(parallel)]
    if flash_attn is not None:
        cmd += ["--flash-attn", str(flash_attn)]
    if spec_type is not None:
        cmd += ["--spec-type", spec_type]
    if spec_draft_n_max is not None:
        cmd += ["--spec-draft-n-max", str(spec_draft_n_max)]
    if cache_type_k is not None:
        cmd += ["--cache-type-k", cache_type_k]
    if cache_type_v is not None:
        cmd += ["--cache-type-v", cache_type_v]
    if batch_size is not None:
        cmd += ["--batch-size", str(batch_size)]
    if ubatch_size is not None:
        cmd += ["--ubatch-size", str(ubatch_size)]
    if load_mode is not None:
        cmd += ["--load-mode", load_mode]
    if threads is not None:
        cmd += ["--threads", str(threads)]
    if threads_batch is not None:
        cmd += ["--threads-batch", str(threads_batch)]
    if prio is not None:
        cmd += ["--prio", str(prio)]
    if prio_batch is not None:
        cmd += ["--prio-batch", str(prio_batch)]
    if poll is not None:
        cmd += ["--poll", str(poll)]
    if poll_batch is not None:
        cmd += ["--poll-batch", str(poll_batch)]
    if cpu_mask is not None:
        cmd += ["--cpu-mask", str(cpu_mask)]
    if cpu_strict is not None:
        cmd += ["--cpu-strict", str(cpu_strict)]
    if cpu_mask_batch is not None:
        cmd += ["--cpu-mask-batch", str(cpu_mask_batch)]
    if cpu_strict_batch is not None:
        cmd += ["--cpu-strict-batch", str(cpu_strict_batch)]
    if temperature is not None:
        cmd += ["--temp", str(temperature)]
    if top_p is not None:
        cmd += ["--top-p", str(top_p)]
    if top_k is not None:
        cmd += ["--top-k", str(top_k)]
    if min_p is not None:
        cmd += ["--min-p", str(min_p)]
    if presence_penalty is not None:
        cmd += ["--presence-penalty", str(presence_penalty)]
    if repeat_penalty is not None:
        cmd += ["--repeat-penalty", str(repeat_penalty)]
    if extra_flags:
        cmd += list(extra_flags)
    return cmd


_OPEN_LOGS = {}
_CONSOLE_LOGGING_ENABLED = True
_WINDOWS_JOB = None


def log_llama_output(line: str, log_file: str = LLAMA_LOG_FILE):
    """Funzione di log centralizzata: scrive sempre su file (append) e se attivo, stampa su console."""
    with open(log_file, "a", encoding="utf-8") as f:
        f.write(line + "\n")
    if _CONSOLE_LOGGING_ENABLED:
        print(line)


def assign_to_job(proc):
    if sys.platform == "win32":
        try:
            hJob = ctypes.windll.kernel32.CreateJobObjectW(None, None)
            info = ctypes.wintypes.JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
            info.BasicLimitInformation.LimitFlags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
            ctypes.windll.kernel32.SetInformationJobObject(
                hJob,
                9,  # JobObjectExtendedLimitInformation
                ctypes.byref(info),
                ctypes.sizeof(info)
            )
            ctypes.windll.kernel32.AssignProcessToJobObject(hJob, ctypes.c_void_p(proc._handle))
            global _WINDOWS_JOB
            _WINDOWS_JOB = hJob
        except Exception:
            pass


def _read_output_stream(proc, log_file):
    while True:
        line = proc.stdout.readline()
        if not line and proc.poll() is not None:
            break
        if line:
            decoded = line.decode("utf-8", errors="replace").rstrip("\r\n")
            log_llama_output(decoded, log_file)


def start_llama_server(log_file=LLAMA_LOG_FILE, log_mode="w", register_exit=True,
                       console_logging=None, **overrides):
    """Avvia llama-server con stdout piped e thread di log in background.

    log_mode: "w" tronca il file di log (default), "a" lo appende al contenuto
    precedentemente presente (utile per sessioni consecutive sullo stesso file).
    console_logging: se False non stampa i log nella console corrente
    (default: comportamento modulare _CONSOLE_LOGGING_ENABLED).
    """
    global _CONSOLE_LOGGING_ENABLED
    if console_logging is not None:
        _CONSOLE_LOGGING_ENABLED = console_logging

    with open(log_file, log_mode, encoding="utf-8"):
        pass

    cmd = build_llama_server_cmd(**overrides)
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    assign_to_job(proc)

    t = threading.Thread(target=_read_output_stream, args=(proc, log_file), daemon=True)
    t.start()
    _OPEN_LOGS[proc.pid] = (proc, t)

    if register_exit:
        atexit.register(stop_llama_server, proc)
    return proc


def stop_llama_server(proc):
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            proc.kill()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                pass
    _OPEN_LOGS.pop(proc.pid, None)


def spawn_log_console(log_file=LLAMA_LOG_FILE):
    """Apre una finestra console separata che mostra in tempo reale il log del server."""
    if sys.platform != "win32":
        return None
    abs_path = os.path.abspath(log_file)
    if not os.path.exists(abs_path):
        open(abs_path, "a", encoding="utf-8").close()
    escaped = abs_path.replace("'", "''")
    ps_command = (
        "$f = Get-Item -LiteralPath '" + escaped + "';"
        "Get-Content -LiteralPath $f.FullName -Wait -Tail 50"
    )
    return subprocess.Popen(
        ["powershell", "-NoExit", "-Command", ps_command],
        creationflags=subprocess.CREATE_NEW_CONSOLE,
    )


def gpu_memory_used_mb():
    """Restituisce la VRAM attualmente usata (MB) letta da nvidia-smi (0 se non disponibile)."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        line = (out.stdout or "").strip()
        if line:
            return int(line.splitlines()[0])
    except Exception:
        pass
    return 0


def port_in_use(port=LLAMA_PORT, host=LLAMA_HOST):
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.5)
            return s.connect_ex((host, port)) == 0
    except Exception:
        return False


def wait_for_llama_stop(proc, port=LLAMA_PORT, host=LLAMA_HOST, timeout=60,
                        vram_baseline_mb=None, vram_tolerance_mb=256, silent=False):
    """Verifica che il server sia stato chiuso correttamente: processo terminato,
    porta liberata e VRAM tornata ai livelli di baseline (se indicata)."""
    deadline = time.time() + timeout

    while time.time() < deadline and proc.poll() is None:
        time.sleep(0.5)
    if proc.poll() is None:
        raise RuntimeError("llama-server non è terminato dopo la richiesta di stop.")

    while time.time() < deadline and port_in_use(port, host):
        time.sleep(1)

    if vram_baseline_mb is not None:
        while time.time() < deadline:
            used = gpu_memory_used_mb()
            if used <= vram_baseline_mb + vram_tolerance_mb:
                break
            time.sleep(1)
        else:
            if not silent:
                print(f"⚠️ VRAM non tornata a baseline dopo {timeout}s "
                      f"({vram_baseline_mb} MB baseline, attuale {used} MB)")
    if not silent:
        print("Server chiuso correttamente, porta e VRAM liberate.")


def wait_for_llama_server(proc, port=LLAMA_PORT, host=LLAMA_HOST, timeout=180, silent=False):
    if not silent:
        print("Avvio llama-server (attesa prontezza)...")
    deadline = time.time() + timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError("llama-server è terminato inaspettatamente. Vedi llama-server.log")
        try:
            with urllib.request.urlopen(llama_server_url("/health", port=port, host=host), timeout=2) as resp:
                if resp.status == 200:
                    if not silent:
                        print("llama-server pronto.")
                    return
        except Exception:
            time.sleep(1)
    raise RuntimeError(f"Timeout: llama-server non pronto dopo {timeout}s. Vedi llama-server.log")


def chat_completion_raw(messages, max_tokens, temperature=LLAMA_TEMPERATURE,
                        top_p=LLAMA_TOP_P, top_k=LLAMA_TOP_K, min_p=LLAMA_MIN_P,
                        presence_penalty=LLAMA_PRESENCE_PENALTY, repeat_penalty=LLAMA_REPEAT_PENALTY,
                        port=LLAMA_PORT, host=LLAMA_HOST, timeout=600, cache_prompt=True):
    payload = {
        "messages": messages,
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "presence_penalty": presence_penalty,
        "frequency_penalty": 0.0,
        "repeat_penalty": repeat_penalty,
        "cache_prompt": cache_prompt,
    }
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        llama_server_url("/v1/chat/completions", port=port, host=host),
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def chat_completion(messages, max_tokens, temperature=LLAMA_TEMPERATURE,
                    top_p=LLAMA_TOP_P, top_k=LLAMA_TOP_K, min_p=LLAMA_MIN_P,
                    presence_penalty=LLAMA_PRESENCE_PENALTY, repeat_penalty=LLAMA_REPEAT_PENALTY,
                    port=LLAMA_PORT, host=LLAMA_HOST, cache_prompt=True):
    data = chat_completion_raw(messages, max_tokens, temperature, top_p, top_k, min_p,
                               presence_penalty, repeat_penalty, port, host, cache_prompt=cache_prompt)
    return data["choices"][0]["message"]["content"]


def extract_from_local_memory(query: str, port=LLAMA_PORT, host=LLAMA_HOST,
                              max_tokens=LLAMA_MAX_OUTPUT_TOKENS) -> str:
    """Funzione helper che interroga il modello locale via llama-server."""
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT_LLAMA},
        {"role": "user", "content": f"<query>\n{query}\n</query>"},
    ]
    return chat_completion(messages=messages, max_tokens=max_tokens, port=port, host=host)


# ==========================================
# 3. DEFINIZIONE DEL TOOL TRAMITE SCHEMA
# ==========================================
search_skill_function = {
    "type": "function",
    "name": "search_skill",
    "description": "Cerca nella knowledge base aziendale/locale informazioni, procedure o direttive specifiche.",
    "parameters": {
        "type": "object",
        "properties": {
            "query": {
                "type": "string",
                "description": "La stringa di ricerca chiara e concisa (es. 'Descrivi la procedura di reset password dell account utente', 'Come connettersi a Gemini usando le API genai')."
            }
        },
        "required": ["query"],
    },
}

GEMINI_MODEL = "gemini-flash-lite-latest"
SYSTEM_PROMPT_GEMINI = "Sei l'Assistente Principale. Prima di dare indicazioni tecniche usa sempre il tool 'search_skill' per verificare le direttive aziendali."

GEMINI_TOOLS = [{"type": "function", **search_skill_function}]

GEMINI_CALL_INTERVAL = 31
_last_gemini_call_time = None


def _wait_gemini_rate_limit():
    """Forza un intervallo minimo (GEMINI_CALL_INTERVAL) tra chiamate Gemini consecutive."""
    global _last_gemini_call_time
    now = time.time()
    if _last_gemini_call_time is not None:
        elapsed = now - _last_gemini_call_time
        if elapsed < GEMINI_CALL_INTERVAL:
            time.sleep(GEMINI_CALL_INTERVAL - elapsed)
    _last_gemini_call_time = time.time()


def gemini_interaction(previous_id, input_value):
    return create_interaction_with_retry(
        model=GEMINI_MODEL,
        system_instruction=SYSTEM_PROMPT_GEMINI,
        input_value=input_value,
        previous_interaction_id=previous_id,
        tools=GEMINI_TOOLS,
    )


def print_gemini_response(interaction):
    text = getattr(interaction, "output_text", None) or ""
    if text:
        print(f"\n🤖 Gemini: {text}")
        return
    for step in interaction.steps or []:
        if step.type == "model_output" and step.content:
            for block in step.content:
                if getattr(block, "type", None) == "text":
                    print(f"\n🤖 Gemini: {block.text}")


# ==========================================
# 4. LOOP CONSOLE
# ==========================================
def run_console():
    print("\n✅ Ecosistema Multi-Agente pronto! (Premi Ctrl+C per uscire)")
    print("-" * 50)

    try:
        while True:
            user_input = input("\n👤 Tu: ")
            if not user_input.strip():
                continue

            interaction = gemini_interaction(None, user_input)
            previous_id = interaction.id

            while any(s.type == "function_call" for s in (interaction.steps or [])):
                function_results = []
                for step in interaction.steps or []:
                    if step.type != "function_call":
                        continue

                    print(f"\n[⚙️  Gemini richiede l'esecuzione della funzione: {step.name}]")
                    print(f"[⚙️  Argomenti passati: {step.arguments}]")

                    if step.name == "search_skill":
                        query_arg = (step.arguments or {}).get("query", "")

                        memory_result = extract_from_local_memory(query_arg)
                        print(f"[🧠 Risposta Memoria: {memory_result[:60]}...]")

                        os.makedirs("query", exist_ok=True)
                        sanitized_query = "".join(c if c.isalnum() or c in (" ", "_", "-") else "_" for c in query_arg).strip()
                        if not sanitized_query:
                            sanitized_query = "query"
                        query_file_path = os.path.join("query", f"{sanitized_query}.txt")
                        try:
                            with open(query_file_path, "w", encoding="utf-8") as qf:
                                qf.write(memory_result)
                        except Exception as e:
                            print(f"[Errore salvataggio query file: {e}]")

                        function_results.append({
                            "type": "function_result",
                            "name": step.name,
                            "call_id": step.id,
                            "result": [{"type": "text", "text": memory_result}],
                        })

                interaction = gemini_interaction(previous_id, function_results)
                previous_id = interaction.id

            print_gemini_response(interaction)

    except KeyboardInterrupt:
        print("\n\nChiusura dell'ecosistema. Arrivederci!")
        sys.exit(0)
    except EOFError:
        print("\n\nChiusura dell'ecosistema. Arrivederci!")
        sys.exit(0)


if __name__ == "__main__":
    _CONSOLE_LOGGING_ENABLED = True
    print("Caricamento Memoria Locale in VRAM...")
    llama_proc = start_llama_server()
    try:
        wait_for_llama_server(llama_proc)

        print("Warm-up della memoria (Prefill)...")
        chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT_LLAMA},
                {"role": "user", "content": "WARMUP"},
            ],
            max_tokens=1,
        )

        _CONSOLE_LOGGING_ENABLED = False

        run_console()
    finally:
        stop_llama_server(llama_proc)
