import json
import os
import sys
import urllib.request
import server

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

def extract_json_from_text(text: str):
    """Estrae un blocco JSON da una risposta testuale (anche se racchiuso in markdown ```json ... ```)."""
    text = text.strip()
    if "```json" in text:
        parts = text.split("```json")
        if len(parts) > 1:
            sub = parts[1].split("```")[0].strip()
            try:
                return json.loads(sub)
            except Exception:
                pass
    elif "```" in text:
        parts = text.split("```")
        if len(parts) > 1:
            sub = parts[1].strip()
            try:
                return json.loads(sub)
            except Exception:
                pass
    try:
        return json.loads(text)
    except Exception as e:
        raise ValueError(f"Impossibile parsare il JSON dalla risposta del modello: {e}\nTesto ricevuto:\n{text}")

def check_llama_server_connection():
    """Verifica che l'istanza di llama-server sia attiva ed raggiungibile."""
    health_url = server.llama_server_url("/health")
    print(f"Verifica connessione a llama-server su {health_url}...")
    try:
        with urllib.request.urlopen(health_url, timeout=5) as resp:
            if resp.status == 200:
                print("✅ Connessione a llama-server riuscita.")
                return True
    except Exception as e:
        print(f"❌ Errore: Impossibile connettersi a llama-server ({e}).")
        print("Assicurati di aver avviato 'server.py' in un altro terminale prima di eseguire questo script.")
        sys.exit(1)

def run_inquisitor(skills_content: str, num_questions: int = 10) -> list:
    """Inquisitor (Agente 1): legge skills.txt e genera N quesiti di test in formato JSON."""
    print(f"\n🔍 [Inquisitor] Generazione di {num_questions} quesiti di test basati su skills.txt...")
    
    system_instruction = (
        "Sei Inquisitor, un ingegnere di test esperto. Il tuo compito è analizzare la knowledge base fornita "
        f"ed elaborare esattamente {num_questions} quesiti rigorosi (tecnici, procedurali e relativi a casi limite o policy) "
        "per testare le capacità di un'Unità di Memoria Esterna.\n"
        "Devi restituire UNICAMENTE un array JSON valido composto da oggetti con la seguente struttura:\n"
        "[\n  {\"id\": 1, \"question\": \"...\"},\n  ...\n]"
    )
    
    prompt = f"<knowledge_base>\n{skills_content}\n</knowledge_base>\n\nGenera esattamente {num_questions} quesiti di test in formato JSON puro."
    
    response = server.create_interaction_with_retry(
        model=server.GEMINI_MODEL,
        system_instruction=system_instruction,
        input_value=prompt
    )
    
    output_text = getattr(response, "output_text", None)
    if not output_text and response.steps:
        for step in response.steps:
            if step.type == "model_output" and step.content:
                for block in step.content:
                    if getattr(block, "type", None) == "text":
                        output_text = block.text
                        break
            if output_text:
                break
                
    questions_data = extract_json_from_text(output_text or "")
    if not isinstance(questions_data, list) or len(questions_data) == 0:
        raise ValueError("Inquisitor non ha restituito una lista JSON valida di quesiti.")
    
    print(f"✅ Inquisitor ha generato {len(questions_data)} quesiti con successo.")
    return questions_data

def run_judge_evaluation(skills_content: str, question: str, response_text: str) -> dict:
    """Judge (Agente 2): valuta la risposta di llama-server in base a skills.txt."""
    system_instruction = (
        "Sei Judge, un valutatore AI rigoroso e imparziale. "
        "Ti viene fornita una knowledge base di riferimento (skills.txt). "
        "Il tuo compito è valutare una risposta prodotta da un modello locale (llama-server) a una specifica domanda. "
        "Devi restituire UNICAMENTE un oggetto JSON con ESCLUSIVAMENTE queste due chiavi:\n"
        "1. \"voto\": intero da 1 a 100 che rappresenta il punteggio di accuratezza, aderenza alle skill e completezza.\n"
        "2. \"valutazione_estesa\": analisi critica dettagliata che giustifica il voto assegnato.\n"
        "Non includere 'domanda' o 'risposta_llama' nel JSON di output."
    )
    
    input_payload = (
        f"<knowledge_base>\n{skills_content}\n</knowledge_base>\n\n"
        f"<domanda>\n{question}\n</domanda>\n\n"
        f"<risposta_llama>\n{response_text}\n</risposta_llama>\n\n"
        "Fornisci la valutazione in formato JSON puro con le chiavi 'voto' e 'valutazione_estesa'."
    )
    
    resp = server.create_interaction_with_retry(
        model=server.GEMINI_MODEL,
        system_instruction=system_instruction,
        input_value=input_payload
    )
    
    out_text = getattr(resp, "output_text", None)
    if not out_text and resp.steps:
        for step in resp.steps:
            if step.type == "model_output" and step.content:
                for block in step.content:
                    if getattr(block, "type", None) == "text":
                        out_text = block.text
                        break
            if out_text:
                break
                
    eval_data = extract_json_from_text(out_text or "")
    if not isinstance(eval_data, dict) or "voto" not in eval_data or "valutazione_estesa" not in eval_data:
        raise ValueError(f"Judge ha restituito un formato non valido: {eval_data}")
    return eval_data

def run_god_summary(evaluations: list) -> str:
    """God (Agente 3): analizza tutti i risultati e produce un resoconto dettagliato con tabelle e statistiche."""
    print("\n👑 [God] Elaborazione del resoconto globale e delle statistiche...")
    
    system_instruction = (
        "Sei God, l'entità di supervisione suprema dell'ecosistema multi-agente. "
        "Ricevi i risultati delle valutazioni dei test effettuati su llama-server. "
        "Il tuo compito è elaborare un report dettagliato in formato Markdown che includa:\n"
        "1. Una tabella riepilogativa con ID Test, Voto (1-100) e Sintesi del giudizio.\n"
        "2. Punteggio Globale (media aritmetica di tutti i voti).\n"
        "3. Punteggio Minimo e Massimo registrati.\n"
        "4. Un'analisi complessiva delle performance del modello locale e della prompt cache."
    )
    
    # Prepariamo un payload pulito senza duplicazioni eccessive per God
    summary_input = json.dumps([{
        "id": item.get("id"),
        "voto": item.get("voto"),
        "valutazione_estesa": item.get("valutazione_estesa")
    } for item in evaluations], ensure_ascii=False, indent=2)
    
    resp = server.create_interaction_with_retry(
        model=server.GEMINI_MODEL,
        system_instruction=system_instruction,
        input_value=f"Ecco i dati delle valutazioni dei test:\n{summary_input}\n\nGenera il resoconto Markdown dettagliato."
    )
    
    report_text = getattr(resp, "output_text", None)
    if not report_text and resp.steps:
        for step in resp.steps:
            if step.type == "model_output" and step.content:
                for block in step.content:
                    if getattr(block, "type", None) == "text":
                        report_text = block.text
                        break
            if report_text:
                break
                
    return report_text or "Impossibile generare il report da God."

def main():
    print("=" * 60)
    print("🚀 AVVIO ECOSISTEMA DI VALUTAZIONE MULTI-AGENTE (bench_eval.py)")
    print("=" * 60)
    
    # 1. Verifica connessione a llama-server attivo
    check_llama_server_connection()
    
    # 2. Caricamento knowledge base
    if not os.path.exists(server.KNOWLEDGE_FILE):
        print(f"❌ Errore: File knowledge base '{server.KNOWLEDGE_FILE}' non trovato.")
        sys.exit(1)
        
    with open(server.KNOWLEDGE_FILE, "r", encoding="utf-8") as f:
        skills_content = f.read()
        
    # 3. Caricamento dei risultati preesistenti (per una eventuale ripresa)
    output_json_path = "eval_results.json"
    full_evaluations = []
    if os.path.exists(output_json_path):
        try:
            with open(output_json_path, "r", encoding="utf-8") as jf:
                loaded = json.load(jf)
                if isinstance(loaded, list):
                    full_evaluations = loaded
        except Exception as e:
            print(f"⚠️ File '{output_json_path}' non leggibile ({e}). Si riparte da zero.")

    if full_evaluations:
        print(f"\n📂 Il file '{output_json_path}' contiene già {len(full_evaluations)} domande elaborate.")
        proseguire = input("Vuoi proseguire aggiungendo nuove domande? [s/N]: ").strip().lower()
        if proseguire in ("s", "si", "y", "yes"):
            num_questions = ask_number("Quante domande aggiuntive vuoi elaborare? [default 10]: ")
        else:
            print("OK, si riparte da zero con un nuovo set di domande.")
            full_evaluations = []
            num_questions = ask_number("Quante domande vuoi elaborare? [default 10]: ")
    else:
        num_questions = ask_number("Quante domande vuoi elaborare? [default 10]: ")
        
    # 4. Inquisitor genera i nuovi quesiti
    questions = run_inquisitor(skills_content, num_questions=num_questions)
    
    # 5. Esecuzione dei quesiti su llama-server e valutazione iterativa con Judge
    print("\n⚙️ [Execution & Judge] Interrogazione di llama-server e valutazione iterativa...")
    already_evaluated = len(full_evaluations)
    total_tests = already_evaluated + len(questions)
    next_id = max((item.get("id", 0) for item in full_evaluations), default=0) + 1
    
    for i, q_item in enumerate(questions, start=1):
        question_text = (q_item.get("question") or "").strip()
        if not question_text:
            continue
        q_id = next_id
        next_id += 1
        print(f"\n--- Test {already_evaluated + i}/{total_tests} (ID: {q_id}) ---")
        print(f"Domanda: {question_text}")
        
        # Interrogazione llama-server (sfruttando prompt cache in server.py)
        try:
            llama_response = server.extract_from_local_memory(question_text)
            print(f"🤖 Llama-Server Risposta (anteprima): {llama_response[:120].strip()}...")
        except Exception as e:
            print(f"❌ Errore durante l'interrogazione di llama-server: {e}")
            llama_response = f"ERRORE DI ESECUZIONE: {e}"
            
        # Judge valuta la risposta
        print(f"⚖️ [Judge] Valutazione in corso...")
        judge_ok = False
        try:
            judge_res = run_judge_evaluation(skills_content, question_text, llama_response)
            voto = judge_res.get("voto", 0)
            valutazione = judge_res.get("valutazione_estesa", "")
            print(f"⭐ Voto assegnato: {voto}/100")
            judge_ok = True
        except Exception as e:
            print(f"❌ Errore nella valutazione di Judge: {e}")

        if not judge_ok:
            print(f"⛔ Domanda ID {q_id} NON salvata: la valutazione non è andata a buon fine.")
            continue

        # Aggiornamento del file JSON completo ad ogni step
        full_evaluations.append({
            "id": q_id,
            "domanda": question_text,
            "risposta_llama": llama_response,
            "voto": voto,
            "valutazione_estesa": valutazione
        })
        with open(output_json_path, "w", encoding="utf-8") as jf:
            json.dump(full_evaluations, jf, ensure_ascii=False, indent=2)
        print(f"💾 Stato aggiornato su '{output_json_path}' ({len(full_evaluations)} domande totali).")

    print(f"\n💾 Risultati completi salvati su '{output_json_path}'.")
    
    # 6. God genera il resoconto globale sull'intero file (senza domande e risposte)
    god_report = run_god_summary(full_evaluations)
    
    print("\n" + "=" * 60)
    print("👑 RESOCONTO GLOBALE - GOD")
    print("=" * 60)
    print(god_report)
    print("=" * 60)
    print("✅ Processo di valutazione completato con successo!")

def ask_number(prompt: str, default: int = 10) -> int:
    """Chiede all'utente un numero di domande; in assenza di input usa il default."""
    try:
        raw = input(prompt).strip()
        if not raw:
            return default
        value = int(raw)
        return value if value > 0 else default
    except ValueError:
        return default

if __name__ == "__main__":
    main()
