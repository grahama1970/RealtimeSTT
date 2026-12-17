"""Semantic end-of-turn predictor (Pipecat Smart Turn v3.x ONNX).

Used as recorder.end_of_turn_predictor: given the recording's int16 PCM frames
(16 kHz mono) it returns P(turn complete). Features come from faster-whisper's
FeatureExtractor, verified equal to the HF WhisperFeatureExtractor the model
was trained with (max abs diff 3.6e-06 on a real clip).
"""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np

SAMPLE_RATE = 16000
WINDOW_SECONDS = 8


class SmartTurnPredictor:
    def __init__(self, model_path: str | Path) -> None:
        import onnxruntime as ort
        from faster_whisper.feature_extractor import FeatureExtractor

        path = Path(model_path)
        if not path.is_file():
            raise FileNotFoundError(f"smart_turn_model_missing:{path}")
        options = ort.SessionOptions()
        options.inter_op_num_threads = 1
        options.intra_op_num_threads = 1
        self.model_path = path
        self._session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        self._input_name = self._session.get_inputs()[0].name
        self._features = FeatureExtractor(feature_size=80, chunk_length=WINDOW_SECONDS)
        self._lock = threading.Lock()
        self.last_score: float | None = None

    def score_pcm(self, pcm: np.ndarray) -> float:
        """pcm: float32 mono 16 kHz. Returns P(turn complete) in [0, 1]."""
        window = WINDOW_SECONDS * SAMPLE_RATE
        pcm = np.asarray(pcm, dtype=np.float32)[-window:]
        pcm = np.pad(pcm, (0, window - len(pcm)))
        feats = self._features(pcm, padding=0)[:, : WINDOW_SECONDS * 100]
        batch = feats[np.newaxis].astype(np.float32)
        with self._lock:
            out = self._session.run(None, {self._input_name: batch})[0]
        score = float(np.asarray(out).ravel()[0])
        self.last_score = score
        return score

    def __call__(self, frames: list[Any]) -> float:
        """Recorder hook: frames are int16 PCM byte chunks."""
        if not frames:
            return 0.0
        raw = b"".join(frames)
        pcm = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        return self.score_pcm(pcm)
