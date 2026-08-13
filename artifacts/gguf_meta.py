import struct

p = r"T:\llm\models\Qwen3.5-0.8B-Q8_0.gguf"
f = open(p, "rb")
assert f.read(4) == b"GGUF"
ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))


def read_str():
    ln = struct.unpack("<Q", f.read(8))[0]
    return f.read(ln).decode()


def read_val():
    t = struct.unpack("<I", f.read(4))[0]
    if t == 8:
        return read_str()
    if t == 9:
        at, n = struct.unpack("<IQ", f.read(12))
        if at == 8:
            return [read_str() for _ in range(n)]
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f",
               7: "?", 10: "Q", 11: "q", 12: "d"}.get(at)
        if fmt:
            return list(struct.unpack(f"<{fmt}" * n, f.read(sizes[at] * n)))
        f.seek(n, 1)
        return f"[array t={at}]"
    fmt = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f",
           7: "<?", 10: "<Q", 11: "<q", 12: "<d"}.get(t)
    if fmt:
        return struct.unpack(fmt, f.read(struct.calcsize(fmt)))[0]
    f.seek(1, 1)
    return f"[t{t}]"


for _ in range(n_kv):
    k = read_str()
    try:
        v = read_val()
        if not any(s in k for s in ("rope.dimension_sections", "tokenizer.ggml.tokens", "tokenizer.ggml.merges")):
            print(f"{k} = {v}")
    except Exception as e:
        print(f"{k} = ERR {e}")
        break
f.close()