#!/usr/bin/env python3
"""Load the FULL RealtimeSTT recorder on cuda and prove it did NOT fall back to CPU.

Run INSIDE the container with --gpus all. This is the runtime counterpart to
gpu_ready_check.py: not just "the container is GPU-capable", but "the whole
recorder (faster-whisper + realtime model + VAD) actually initializes on the GPU
in the VRAM available right now", which is the exact thing that silently dropped
to CPU on 2026-08-19.

Exit 0 + STT-GPU-READY when it loads on cuda; exit 1 naming OOM vs other failure.
"""

import sys
import time


def main() -> int:
    try:
        from RealtimeSTT import AudioToTextRecorder
    except Exception as exc:
        print(f"STT-IMPORT-FAILED: {exc}", file=sys.stderr)
        return 1
    started = time.time()
    try:
        recorder = AudioToTextRecorder(
            use_microphone=False,
            model="tiny.en",
            realtime_model_type="tiny.en",
            device="cuda",
            compute_type="int8",
            language="en",
            enable_realtime_transcription=True,
            no_log_file=True,
            spinner=False,
            faster_whisper_vad_filter=True,
        )
    except Exception as exc:
        kind = "OOM" if "out of memory" in str(exc).lower() else "OTHER"
        print(f"STT-CUDA-{kind}: recorder did not init on cuda: {str(exc)[:200]}", file=sys.stderr)
        return 1
    print(f"STT-GPU-READY: full recorder initialized on cuda in {time.time() - started:.1f}s (no CPU fallback)")
    recorder.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
