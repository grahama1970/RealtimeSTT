#!/usr/bin/env python3
"""Guard the Dockerfile `gpu` stage against a torch/CUDA build that breaks the driver.

Deterministic (no GPU needed). The `gpu` stage must pin torch to a +cu12x build
and base on nvidia/cuda:12.x, so it matches the A5000 driver (CUDA 12.8). A bump
to a cu13x torch build is exactly the regression that silently forces CPU: this
rejects it before it ships.

Usage: dockerfile_gpu_pin_check.py <path/to/Dockerfile>
Exit 0 + DOCKERFILE-PIN-OK when the gpu stage is safe; exit 1 naming the problem.
"""

import re
import sys
from pathlib import Path


def main() -> int:
    text = Path(sys.argv[1]).read_text(encoding="utf-8")
    # Isolate the `gpu` build stage (from 'FROM ... as gpu' to the next FROM/EOF).
    # Capture the `FROM ... as gpu` line AND the stage body after it (up to the
    # next FROM or EOF), so the base-image check can see the FROM line.
    match = re.search(r"(FROM[^\n]*\bas\s+gpu\b.*?)(?:\nFROM[^\n]*\bas\s+\w+|\Z)", text, re.S | re.I)
    gpu_stage = match.group(1) if match else ""
    errs = []
    if not gpu_stage:
        errs.append("no `FROM ... as gpu` stage found")
    if re.search(r"cu13\d", gpu_stage):
        errs.append("gpu stage installs a cu13x torch build -- too new for the CUDA 12.8 driver, "
                    "forces the CPU fallback")
    if not re.search(r"torch==[\d.]+\+cu12\d", gpu_stage):
        errs.append("gpu stage does not pin torch to a +cu12x build matching the driver")
    base = re.search(r"FROM\s+nvidia/cuda:(\d+)\.[^\n]*\bas\s+gpu\b", gpu_stage, re.I)
    if not base or base.group(1) != "12":
        errs.append("gpu base image is not nvidia/cuda:12.x")
    if errs:
        print("DOCKERFILE-PIN-BAD: " + "; ".join(errs), file=sys.stderr)
        return 1
    print("DOCKERFILE-PIN-OK gpu stage pins +cu12x torch on nvidia/cuda:12.x")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
