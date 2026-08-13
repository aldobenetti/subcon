# aggiorna-readme.md — Istruzioni per tenere il README allineato al codice

File interno, scritto in **italiano**. Serve al copilota (ed a chi riprende il
progetto) come promemoria dell'idea e come procedura per riallineare il
`README.md` ogni volta che `server.py` (o la struttura del repository) cambia.

## 1. L'idea (nel dettaglio)

Lo scopo del progetto **subcon** è tenere scarico di contesto un modello di
grandi dimensioni (o a pagamento) usando un modello molto piccolo come
**"subconscio"**.

- Il modello grande è stato istruito a chiedere al modello piccolo se ci sono
  indicazioni per il task da svolgere, **prima di iniziare**.
- Il modello piccolo, alla partenza, carica in **prefill** un grosso file di
  conoscenza (es. `skills-small.txt`, `skills-medium.txt`, `skills.txt`) in modo
  da avere tutte le informazioni già caricate.
- Sfruttando la **cache** (`cache_prompt=true` su llama-server), quando viene
  interrogato risponde velocemente: il costo maggiore (il parsing della KB) è
  pagato una sola volta nel warm-up.
- Se l'informazione non è presente, risponde `404_SKILL_NOT_FOUND`.

Il ponte tra i due modelli è `server.py`, che è sia **eseguibile** (loop
console) sia **libreria** riusata da `bench_eval.py` e `bench_params.py`.

## 2. Procedura quando viene chiesto "segui le istruzioni di aggiorna-readme.md"

1. **Esamina `server.py`** (ultima versione) e annota:
   - sezione di configurazione: costanti EMU/llama-server (ctx, cache KV,
     flash-attn, sampling, rate-limit Gemini, `KNOWLEDGE_FILE`, `LLAMA_MAX_OUTPUT_TOKENS`, …);
   - funzioni pubbliche e il loro scopo (es. `extract_from_local_memory`,
     `start_llama_server`, `chat_completion(_raw)`, wrapper retry, …);
   - schema del tool (`search_skill`), system prompt e loop di function-call;
   - eventuali **nuove** funzionalità/parametri introdotti dopo l'ultimo sync.
2. **Leggi il `README.md` attuale** e confrontalo con quanto trovato al punto 1
   e con la struttura reale del repository.
3. **Allinea il README** alle new funzionalità/struttura di `server.py`.
4. Segnala in coda le modifiche fatte (breve changelog/note).

## 3. Checklist delle sezioni da verificare

- [ ] **Project layout** — tabella dei file: rispecchia i file *realmente*
      presenti in root? Nomi rinominati, aggiunti o rimossi (es. `test_eval.py`
      → `bench_eval.py`, `benchmark_params.py` → `bench_params.py`, spostati in
      `artifacts/`)? I launcher `.bat` chiamano i nomi giusti?
- [ ] **Configuration** — tabella costanti: i valori in `server.py` sono ancora
      quelli documentati? Ci sono nuovi flag nel builder di llama-server?
- [ ] **Usage / boot sequence** — flow reale di `run.bat` / `server.py`:
      warm-up, prefill, loop console, tool-call.
- [ ] **Benchmarking & evaluation** — `bench_eval.py` / `bench_params.py`:
      output e comandi documentati corretti?
- [ ] **Caching notes** — ancora coerente con la KB/cache configurata.
- [ ] **artifacts/** — citati genericamente come *utility e test usati nello
      sviluppo* (NON elencare ogni script in dettaglio).

## 4. Regole di stile

- `README.md` resta in **inglese**; questo file resta in **italiano**.
- Nel README **non** si scrivono:
  - nomi specifici dei modelli locali GGUF;
  - path assoluti/personali (`T:\...`, ecc.);
  - dettagli di configurazione personale: nel setup citare solo `config.json`
    (da creare con la chiave) e `llama-bin/llama-server.exe`.
- `artifacts/` è descritto in una o due righe come contenitore di utility/test di
  sviluppo.
- Non toccare sezioni che non sono cambiate; modifiche minime quando basta.
- Se qualcosa è ambiguo (struttura nuova inaspettata, costante con significato
  poco chiaro), **chiedere** invece di inventare.