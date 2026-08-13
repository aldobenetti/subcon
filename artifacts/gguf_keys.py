import struct

p = r"T:\llm\models\Qwen3.5-0.8B-Q8_0.gguf"
f = open(p, "rb")
assert f.read(4) == b"GGUF"
ver, n_tensors, n_kv = struct.unpack("<IQQ", f.read(20))


def read_str():
    ln = struct.unpack("<Q", f.read(8))[0]
    return f.read(ln).decode()


def skip_val():
    t = struct.unpack("<I", f.read(4))[0]
    if t == 8:
        read_str()
    elif t == 9:
        at, n = struct.unpack("<IQ", f.read(12))
        if at == 8:
            for _ in range(n):
                read_str()
        elif at in (0, 1, 7):
            f.seek(n, 1)
        elif at in (2, 3):
            f.seek(2 * n, 1)
        elif at in (4, 5, 6):
            f.seek(4 * n, 1)
        elif at in (10, 11, 12):
            f.seek(8 * n, 1)
    elif t in (0, 1, 7):
        f.seek(1, 1)
    elif t in (2, 3):
        f.seek(2, 1)
    elif t in (4, 5, 6):
        f.seek(4, 1)
    elif t in (10, 11, 12):
        f.seek(8, 1)


for _ in range(n_kv):
    k = read_str()
    skip_val()
    if any(s in k for s in ("attention", "block_count", "context", "head_dim",
                            "embedding", "quantization", "rope", "tensor_count")):
        print(k)
f.close()