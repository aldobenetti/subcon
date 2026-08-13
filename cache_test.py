import json
import os
import sys
import time

import server
from google.genai import types

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8")

MODEL = server.GEMINI_MODEL
KB_FILE = server.KNOWLEDGE_FILE


def usage_row(tag, interaction, elapsed=None):
    usage = getattr(interaction, "usage", None)
    if usage is None:
        print(f"{tag}: usage=None")
        return {}
    data = {}
    for f in ("total_input_tokens", "total_cached_tokens",
              "total_output_tokens", "total_tokens"):
        v = getattr(usage, f, None)
        data[f] = v
    extra = f" [{(elapsed or 0):.1f}s]" if elapsed is not None else ""
    print(f"{tag}: {json.dumps(data, ensure_ascii=False)}{extra}")
    return data


def part_a_explicit():
    """Sonda: prova il caching esplicito e il suo aggancio alle Interactions."""
    print("\n" + "=" * 60)
    print("PARTE A - SONDA CACHING ESPLICITO")
    print("=" * 60)
    with open(KB_FILE, "r", encoding="utf-8") as f:
        kb = f.read()

    cache_name = None
    try:
        created = server.client.caches.create(
            model=MODEL,
            config=types.CreateCachedContentConfig(
                display_name="kb-cache-test",
                contents=[types.Content(role="user", parts=[types.Part(text=kb)])],
                ttl="1800s",
            ),
        )
    except Exception as e:
        print(f"❌ caches.create NON disponibile: {e}")
        return ["explicit_create_KO"]

    cache_name = getattr(created, "name", None)
    print(f"✅ caches.create riuscita: name={cache_name}")
    print(f"   usage_metadata={dict(getattr(created, 'usage_metadata', None) or {})}")

    results = ["explicit_create_OK"]
    try:
        fetched = server.client.caches.get(name=cache_name)
        print(f"✅ caches.get riuscita: {getattr(fetched, 'name', None)}")
    except Exception as e:
        print(f"❌ caches.get fallita: {e}")

    try:
        resp = server.client.interactions.create(
            model=MODEL,
            system_instruction=kb,
            input="Prova aggancio cache esplicita.",
            extra_body={"cached_content": cache_name},
        )
        print(f"✅ interactions.create con extra_body cached_content accettata (inatteso): {getattr(resp, 'id', None)}")
    except Exception as e:
        print(f"ℹ️ interactions.create con extra_body cached_content rifiutata (atteso): {e}")

    try:
        server.client.caches.delete(name=cache_name)
        print("✅ caches.delete effettuata (cleanup)")
    except Exception as e:
        print(f"⚠️ caches.delete fallita: {e}")
    return results


def part_b_implicit():
    """Test decisivo: 4 chiamate ravvicinate con system_instruction=KB costante,
    senza previous_interaction_id e senza retry."""
    print("\n" + "=" * 60)
    print("PARTE B - CACHING IMPLICITO (4 chiamate ravvicinate, no retry)")
    print("=" * 60)
    with open(KB_FILE, "r", encoding="utf-8") as f:
        kb = f.read()

    prompts = [
        "Sei Inquisitor, prepara le domande di test. Rispondi: OK.",
        "Sei Judge, giudica la risposta. Domanda: cos'e la policy server? Rispondi: OK.",
        "Sei Judge, giudica la risposta. Domanda: come si fa login? Rispondi: OK.",
        "Sei God, riepiloga le valutazioni. Rispondi: OK.",
    ]
    rows = []
    for i, p in enumerate(prompts, start=1):
        t0 = time.time()
        try:
            inter = server.client.interactions.create(
                model=MODEL,
                system_instruction=kb,
                input=p,
            )
            d = usage_row(f"CALL {i}", inter, elapsed=time.time() - t0)
            d["status"] = "ok"
            rows.append(d)
        except Exception as e:
            print(f"CALL {i}: ❌ ERRORE: {e} [{(time.time() - t0):.1f}s]")
            rows.append({"status": "error", "error": str(e)[:300]})

    print("\n--- RIEPILOGO ---")
    total_input = 0
    total_cached = 0
    for i, r in enumerate(rows, start=1):
        pin = r.get("total_input_tokens") or 0
        cc = r.get("total_cached_tokens") or 0
        total_input += pin
        total_cached += cc
        print(f"CALL {i}: status={r.get('status')} input={pin} cached={cc}")
    print(f"Totale total_input_tokens={total_input}")
    print(f"Totale total_cached_tokens={total_cached}")

    hits = sum(1 for r in rows[1:] if (r.get("total_cached_tokens") or 0) > 1000)
    ok = all(r.get("status") == "ok" for r in rows)
    ok_input = [r.get("total_input_tokens") or 0 for r in rows if r.get("status") == "ok"]
    tot_ok = sum(ok_input)
    print(f"\nVerdetto:")
    if hits >= 1:
        print(f"  - La cache implicita E' attiva (hit tot. {total_cached} token).")
        print(f"  - Ma total_input_tokens resta ~{ok_input[0] if ok_input else 0}/chiamata: la quota input CONTA ANCHE i token cached.")
        print(f"  - Burst: {len(ok_input)} chiamate riuscite = ~{tot_ok} input tokens prima del 429 ({'oltre' if tot_ok > 250000 and not ok else 'sotto'} 250k/min).")
        print(f"  - Conclusione free tier: max ~2 chiamate da {ok_input[0] if ok_input else 107000} token/min -> serve spacing o contesto ridotto.")
    elif ok:
        print("  - cache FUNZIONA senza problemi.")
    else:
        print("  - cache INSUFFICIENTE/ERRORE (vedi errori).")


def main():
    print("CACHE TEST - modello:", MODEL, "| knowledge base:", KB_FILE)
    r_a = part_a_explicit()
    part_b_implicit()
    print("\nEsiti Parte A:", r_a)


if __name__ == "__main__":
    main()