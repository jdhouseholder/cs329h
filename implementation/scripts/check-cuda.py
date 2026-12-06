"""Small CUDA probes: initialization, allocation, transfers, kernels and BF16."""

from contextlib import contextmanager
from datetime import datetime, timezone
import argparse
import ctypes
import faulthandler
import os
from pathlib import Path
import subprocess
import sysconfig
import time

STARTED = time.monotonic()


def report(message):
    timestamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    print(f"[{timestamp} +{time.monotonic() - STARTED:.3f}s] {message}", flush=True)


@contextmanager
def step(name):
    report(f"START {name}")
    started = time.monotonic()
    yield
    report(f"PASS {name} ({time.monotonic() - started:.3f}s)")


def check_runtime():
    """Call the same bundled CUDA runtime without importing PyTorch."""
    library = Path(sysconfig.get_paths()["purelib"]) / "nvidia/cuda_runtime/lib/libcudart.so.12"
    report(f"Direct CUDA runtime: {library}; PyTorch is not imported")
    with step("load CUDA runtime library"):
        runtime = ctypes.CDLL(str(library))
        signatures = {
            "cudaSetDevice": [ctypes.c_int],
            "cudaMalloc": [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t],
            "cudaFree": [ctypes.c_void_p],
            "cudaRuntimeGetVersion": [ctypes.POINTER(ctypes.c_int)],
        }
        for name, arguments in signatures.items():
            function = getattr(runtime, name)
            function.argtypes = arguments
            function.restype = ctypes.c_int
        runtime.cudaGetErrorString.argtypes = [ctypes.c_int]
        runtime.cudaGetErrorString.restype = ctypes.c_char_p

    def checked(name, *args):
        code = getattr(runtime, name)(*args)
        if code:
            description = runtime.cudaGetErrorString(code)
            raise RuntimeError(f"{name} returned {code}: {description.decode() if description else 'unknown CUDA error'}")

    version = ctypes.c_int()
    checked("cudaRuntimeGetVersion", ctypes.byref(version))
    report(f"CUDA runtime version={version.value}")
    with step("direct cudaSetDevice(0) / context initialization"):
        checked("cudaSetDevice", 0)
    pointer = ctypes.c_void_p()
    with step("direct cudaMalloc(4096)"):
        checked("cudaMalloc", ctypes.byref(pointer), 4096)
    with step("direct cudaFree"):
        checked("cudaFree", pointer)
    report("DIRECT CUDA RUNTIME CHECK PASSED")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runtime-only", action="store_true", help="Bypass PyTorch and call the bundled CUDA runtime directly.")
    args = parser.parse_args()
    faulthandler.dump_traceback_later(10, repeat=True)
    report(f"PID={os.getpid()}; no models or datasets are loaded")
    for name in ("CUDA_VISIBLE_DEVICES", "CUDA_MODULE_LOADING", "CUDA_FORCE_PTX_JIT", "PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_ALLOC_CONF"):
        report(f"{name}={os.environ.get(name, '<unset>')}")
    report("Device files: " + ", ".join(str(path) for path in sorted(Path('/dev').glob('nvidia*'))))
    try:
        result = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total,memory.used,utilization.gpu", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=5,
        )
        report(f"nvidia-smi exit={result.returncode}: {(result.stdout + result.stderr).strip()}")
    except (OSError, subprocess.TimeoutExpired) as error:
        report(f"nvidia-smi: {error}")

    if args.runtime_only:
        check_runtime()
        faulthandler.cancel_dump_traceback_later()
        return

    with step("import PyTorch"):
        import torch
        import torch.nn.functional as functional
    report(f"PyTorch={torch.__version__}; CUDA build={torch.version.cuda}")
    with step("CUDA initialization and device properties"):
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable in this terminal/environment.")
        torch.cuda.init()
        properties = torch.cuda.get_device_properties(0)
        report(f"GPU={properties.name}; capability={properties.major}.{properties.minor}; compiled architectures={torch.cuda.get_arch_list()}")
    with step("allocate 4 KiB on CUDA"):
        device = torch.empty(1024, dtype=torch.float32, device="cuda")
        torch.cuda.synchronize()
    with step("copy 4 KiB CPU to CUDA"):
        device.copy_(torch.ones(1024))
        torch.cuda.synchronize()
    with step("small CUDA kernel and copy back"):
        result = device + 1
        torch.cuda.synchronize()
        assert result[0].item() == 2.0
    with step("copy 64 MiB CPU to CUDA"):
        host = torch.ones(32 * 1024 * 1024, dtype=torch.bfloat16)
        large = host.to("cuda")
        torch.cuda.synchronize()
        assert large[-1].item() == 1.0
        del host, large
    with step("BF16 matrix multiplication"):
        matrix = torch.ones((128, 128), device="cuda", dtype=torch.bfloat16)
        result = matrix @ matrix
        torch.cuda.synchronize()
        assert result[0, 0].item() == 128.0
    with step("BF16 attention forward and backward"):
        query = torch.randn(1, 2, 16, 32, device="cuda", dtype=torch.bfloat16, requires_grad=True)
        result = functional.scaled_dot_product_attention(query, query, query)
        result.float().square().mean().backward()
        torch.cuda.synchronize()
        assert torch.isfinite(query.grad).all().item()
    report(f"ALL CHECKS PASSED; allocated={torch.cuda.memory_allocated() / 1024**2:.1f} MiB; reserved={torch.cuda.memory_reserved() / 1024**2:.1f} MiB")
    faulthandler.cancel_dump_traceback_later()


if __name__ == "__main__":
    main()
