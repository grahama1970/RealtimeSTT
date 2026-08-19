#!/usr/bin/env python3
"""Assert the RealtimeSTT GPU image can actually use the GPU (run INSIDE the container).

Guards the regression where the STT silently falls back to CPU. The cause seen
2026-08-19 was a torch build compiled for a NEWER CUDA than the installed driver
(the A5000 driver supports CUDA 12.8; a `+cu130` torch reports "driver too old"
and torch.cuda.is_available() goes False, so RealtimeSTT/faster-whisper run on
CPU at ~786% instead of the GPU). This fails closed if the container is not
GPU-capable.

Run: docker run --rm --gpus all -v <dir>:/check --entrypoint python3 \
       live-evidence-realtimestt-gpu:local /check/gpu_ready_check.py
Exit 0 and prints GPU-READY when torch's CUDA build matches the driver, CUDA is
available, and CTranslate2 (faster-whisper's engine) sees a CUDA device.
"""

import sys


def main() -> int:
    errs = []
    try:
        import torch
    except Exception as exc:
        print(f"GPU-NOT-READY: torch import failed: {exc}", file=sys.stderr)
        return 1

    cuda_build = torch.version.cuda or ""
    # The A5000 driver supports CUDA 12.8; a torch built for cu13x reports the
    # driver as too old and disables CUDA. Require a 12.x build.
    if not cuda_build.startswith("12"):
        errs.append(
            f"torch CUDA build {cuda_build!r} is not 12.x -- a cu13x build is too new for the "
            f"CUDA 12.8 driver and forces the CPU fallback (torch {torch.__version__})"
        )
    if not torch.cuda.is_available():
        errs.append("torch.cuda.is_available() is False -> STT runs on CPU")

    try:
        import ctranslate2
        if ctranslate2.get_cuda_device_count() < 1:
            errs.append("ctranslate2 (faster-whisper engine) sees 0 CUDA devices")
    except Exception as exc:
        errs.append(f"ctranslate2 import/cuda check failed: {exc}")

    if errs:
        print("GPU-NOT-READY: " + "; ".join(errs), file=sys.stderr)
        return 1
    print(f"GPU-READY torch={torch.__version__} cuda_build={cuda_build} cuda_available=True "
          f"ctranslate2_cuda_devices>=1")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
