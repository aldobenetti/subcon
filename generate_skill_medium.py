import re

def process_skills():
    input_path = "skills.txt"
    output_path = "skill-medium.txt"
    
    with open(input_path, "r", encoding="utf-8") as f:
        content = f.read()
        
    lines = content.splitlines()
    new_lines = []
    
    i = 0
    non_python_languages = {"javascript", "rest", "curl", "node.js", "go", "swift", "kotlin", "typescript", "php", "java", "c#"}
    
    while i < len(lines):
        line = lines[i]
        # Controlla se la linea è un'intestazione di linguaggio es. "### JavaScript" o "### REST"
        match = re.match(r"^###\s+([A-Za-z0-9#\.\+\-\s]+)$", line)
        if match:
            lang_name = match.group(1).strip().lower()
            # Se è un linguaggio non Python (es. javascript, rest, curl, ecc.)
            if any(lang in lang_name for lang in non_python_languages) and "python" not in lang_name:
                # Salta questa intestazione e il blocco di codice associato fino al prossimo heading o blocco vuoto/separatore
                i += 1
                # Salta linee finché non incontriamo un altro heading (###, ##, #) o separatore o fine file
                while i < len(lines):
                    next_line = lines[i]
                    if re.match(r"^(#+)\s+", next_line) or "=== " in next_line or "***" in next_line:
                        break
                    i += 1
                continue
        
        new_lines.append(line)
        i += 1
        
    # Pulizia di righe vuote multiple consecutive
    cleaned_lines = []
    blank_count = 0
    for l in new_lines:
        if not l.strip():
            blank_count += 1
            if blank_count <= 2:
                cleaned_lines.append(l)
        else:
            blank_count = 0
            cleaned_lines.append(l)
            
    final_content = "\n".join(cleaned_lines)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write(final_content)
        
    print(f"Generato {output_path} con successo ({len(cleaned_lines)} righe).")

if __name__ == "__main__":
    process_skills()
