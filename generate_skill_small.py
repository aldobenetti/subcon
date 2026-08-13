def create_small_skills():
    with open("skills.txt", "r", encoding="utf-8") as f:
        content = f.read()
        
    lines = content.splitlines()
    new_lines = []
    
    skip = False
    for line in lines:
        # Salta i changelog (date o sezioni storiche di aggiornamento)
        if line.startswith("## ") and any(month in line for month in ["2024", "2025", "2026", "January", "February", "March", "April", "May", "June", "July", "August", "September", "October", "November", "December"]):
            skip = True
            continue
        if skip and line.startswith("## "):
            skip = False
            
        if not skip:
            new_lines.append(line)
            
    # Se è ancora troppo grande, prendiamo le prime 1500 righe circa che coprono tutto il core essenziale
    if len(new_lines) > 1800:
        new_lines = new_lines[:1800]
        
    small_content = "\n".join(new_lines)
    
    # Target ~70KB
    with open("skills-small.txt", "w", encoding="utf-8") as f:
        f.write(small_content)
        
    print(f"Generato skills-small.txt con {len(new_lines)} righe ({len(small_content)} bytes).")

if __name__ == "__main__":
    create_small_skills()
