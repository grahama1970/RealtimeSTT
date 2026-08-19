#!/usr/bin/env python3
"""Assert the GPU has enough free VRAM for RealtimeSTT, and show what holds it.

The RealtimeSTT-on-CPU symptom is a runtime CUDA OOM at launch: the bridge does
`if "out of memory" in exc: device = "cpu"`, so a starved GPU silently drops the
STT to CPU (~786%). This guards the operational side: it reports the top VRAM
consumers and fails closed when free VRAM is below what the recorder needs
(measured ~360 MB for the full tiny.en int8 recorder; default floor 700 MB for
margin, override with STT_MIN_FREE_VRAM_MB).

Exit 0 + HEADROOM-OK when free VRAM >= floor; exit 1 + HEADROOM-LOW otherwise,
listing the consumers so the culprit is named, never guessed.
"""

import os
import subprocess
import sys


def _smi(query: str) -> list[str]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-{query}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=15,
    )
    return [row.strip() for row in out.stdout.splitlines() if row.strip()]


def main() -> int:
    floor_mb = int(os.environ.get("STT_MIN_FREE_VRAM_MB", "700"))
    try:
        free_mb = int(_smi("gpu=memory.free")[0])
        util = _smi("gpu=utilization.gpu")[0]
    except Exception as exc:
        print(f"HEADROOM-UNKNOWN: nvidia-smi failed: {exc}", file=sys.stderr)
        return 3
    # Note: utilization.gpu is COMPUTE %, NOT memory -- do not conflate them.
    print(f"compute_util={util}% (NOT memory) | free_vram={free_mb}MiB | floor={floor_mb}MiB")
    print("top VRAM consumers:")
    for row in _smi("compute-apps=used_memory,pid,process_name"):
        print(f"  {row}")
    if free_mb < floor_mb:
        print(f"HEADROOM-LOW: {free_mb}MiB free < {floor_mb}MiB floor -- the STT would OOM to CPU; "
              f"free a consumer above.", file=sys.stderr)
        return 1
    print(f"HEADROOM-OK: {free_mb}MiB free >= {floor_mb}MiB -- RealtimeSTT fits on the GPU")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
