import ctypes

try:
    nvml = ctypes.windll.nvml
except AttributeError:
    raise SystemExit("nvml non disponibile")

NVML_SUCCESS = 0
NVML_FI_DEV_MEMORY_TOTAL = 1


def check(res, what):
    if res != NVML_SUCCESS:
        raise OSError(f"{what}: nvml err {res}")
    return res


check(nvml.nvmlInit_v2(), "init")

n = ctypes.c_uint()
check(nvml.nvmlDeviceGetCount_v2(ctypes.byref(n)), "getCount")
print("n_device", n.value)

for i in range(n.value):
    h = ctypes.c_void_p()
    check(nvml.nvmlDeviceGetHandleByIndex_v2(i, ctypes.byref(h)), f"handle{i}")
    name = ctypes.create_string_buffer(256)
    check(nvml.nvmlDeviceGetName(h, name, 256), "name")
    print(f"--- GPU {i}: {name.value.decode()} ---")

    # nvmlDeviceGetComputeRunningProcesses_v2 -> array of struct fatto a mano
    # struct: unsigned int pid; unsigned long long usedGpuMemory; int gpuInstanceId;
    #         int computeInstanceId;
    NPROC = ctypes.c_uint(256)
    bufsize = NPROC.value * 24
    buf = ctypes.create_string_buffer(bufsize)
    res = nvml.nvmlDeviceGetComputeRunningProcesses_v2(h, ctypes.byref(NPROC), buf)
    if res == NVML_SUCCESS:
        nproc = NPROC.value
        if nproc > 256:
            nproc = 256
        for j in range(nproc):
            base = j * 24
            pid = int.from_bytes(buf[base:base+4], "little")
            used = int.from_bytes(buf[base+8:base+16], "little")
            if pid:
                print(f"  PID {pid}: used_gpu_mem = {used // (1024*1024)} MiB")
    else:
        print(f"  compute proc: nvml err {res}")

check(nvml.nvmlShutdown(), "shutdown")