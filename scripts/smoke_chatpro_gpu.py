"""Small opt-in CUDA smoke test used by the AutoDL doctor and final gate."""

from __future__ import annotations

import gc
import json
import time

import torch


def main() -> int:
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is unavailable")
    device = torch.device("cuda:0")
    output: dict[str, object] = {
        "torch": torch.__version__,
        "cuda_runtime": torch.version.cuda,
        "device": torch.cuda.get_device_name(device),
        "compute_capability": list(torch.cuda.get_device_capability(device)),
        "bf16_supported": torch.cuda.is_bf16_supported(),
    }
    matrix: dict[str, object] = {}
    for dtype in (torch.float16, torch.bfloat16):
        torch.cuda.reset_peak_memory_stats(device)
        left = torch.randn((4096, 4096), device=device, dtype=dtype)
        started = time.perf_counter()
        product = left @ left
        torch.cuda.synchronize(device)
        matrix[str(dtype).split(".")[-1]] = {
            "finite": bool(torch.isfinite(product).all().item()),
            "elapsed_ms": (time.perf_counter() - started) * 1000,
            "peak_memory_bytes": torch.cuda.max_memory_allocated(device),
        }
        del left, product
        gc.collect()
        torch.cuda.empty_cache()
    output["matrix"] = matrix
    output["allocated_after_release_bytes"] = torch.cuda.memory_allocated(device)
    print(json.dumps(output, ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
