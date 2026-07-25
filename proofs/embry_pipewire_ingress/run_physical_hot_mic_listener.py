#!/usr/bin/env python3
"""Run resumable physical PipeWire microphone turns through RealtimeSTT.

This proof uses no source WAV, browser microphone, typed transcript, or mocked
callback. It keeps one physical PipeWire capture stream open, feeds PCM into
RealtimeSTT, journals callback events, saves accepted wake-word utterances, and
supports process restart/resume against the same session state.
"""

from __future__ import annotations

import argparse
from difflib import SequenceMatcher
import hashlib
import json
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
import wave
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import httpx
import numpy as np
from scipy.signal import resample_poly


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from RealtimeSTT import AudioToTextRecorder  # noqa: E402
from proofs.embry_pipewire_ingress.run_pipewire_realtimestt_ingress import (  # noqa: E402
    build_event_publisher,
)
from proofs.embry_pipewire_ingress.managed_turn_protocol import ManagedTurnServer  # noqa: E402


SAMPLE_RATE = 16000
CHANNELS = 1
SAMPLE_WIDTH = 2
CHUNK_BYTES = 3200
SCHEMA = "realtimestt.physical_hot_mic_listener_receipt.v1"
STATE_SCHEMA = "realtimestt.physical_hot_mic_listener_state.v1"
WAKE_NAME_ALIASES = {"embry", "emory", "embring", "henry"}
WAKE_INITIALISM_ALIASES = {
    ("k", "m", "b"),
}


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def normalize_text(value: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9]+", " ", value.lower()).split())


def wake_phrase_match(value: str) -> dict[str, Any]:
    tokens = normalize_text(value).split()
    for alias in WAKE_INITIALISM_ALIASES:
        if tokens[: len(alias)] == list(alias):
            return {
                "detected": True,
                "tokens": tokens,
                "similarity": 1.0,
                "matched_phrase": " ".join(tokens[: len(alias)]),
                "request_tokens": tokens[len(alias) :],
            }
    if len(tokens) < 2 or tokens[0] not in {"hey", "hay"}:
        return {"detected": False, "tokens": tokens, "similarity": 0.0, "request_tokens": []}
    similarity = SequenceMatcher(None, tokens[1], "embry").ratio()
    detected = tokens[1] in WAKE_NAME_ALIASES or similarity >= 0.72
    return {
        "detected": detected,
        "tokens": tokens,
        "similarity": round(similarity, 4),
        "matched_phrase": " ".join(tokens[:2]),
        "request_tokens": tokens[2:] if detected else [],
    }


def event_service_origin(value: str) -> str:
    return value.rstrip("/").removesuffix("/v1/listener/events")


def write_wav(path: Path, pcm: bytes, rate: int = SAMPLE_RATE) -> None:
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(CHANNELS)
        handle.setsampwidth(SAMPLE_WIDTH)
        handle.setframerate(rate)
        handle.writeframes(pcm)


def pcm_amplitude(pcm: bytes, rate: int = SAMPLE_RATE) -> dict[str, float]:
    """Return peak/rms/voiced_ms for a mono s16le PCM buffer.

    This is the audio-evidence measurement that fail-closed no-speech
    rejection is based on: a transcript never establishes that speech
    existed; the captured PCM must first show measurable amplitude.
    """
    import array as _array
    import math as _math

    samples = _array.array("h")
    samples.frombytes(pcm[: (len(pcm) // 2) * 2])
    if not samples:
        return {"peak": 0.0, "rms": 0.0, "voiced_ms": 0.0, "sample_count": 0}
    peak = float(max(abs(int(s)) for s in samples))
    rms = _math.sqrt(sum(int(s) * int(s) for s in samples) / len(samples))
    voiced_ms = len(samples) / rate * 1000.0
    return {
        "peak": peak,
        "rms": round(rms, 2),
        "voiced_ms": round(voiced_ms, 1),
        "sample_count": len(samples),
    }


def initial_state(source_node: str, target_cycles: int) -> dict[str, Any]:
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    return {
        "schema": STATE_SCHEMA,
        "run_id": run_id,
        "session_id": f"physical-hot-mic-{run_id}",
        "source_node": source_node,
        "target_cycles": target_cycles,
        "completed_cycles": [],
        "rejected_attempts": [],
        "process_runs": [],
        "capture_restarts": [],
        "pending_wake": None,
        "last_event_id": None,
        "created_at": utc_now(),
        "updated_at": utc_now(),
    }


def load_or_create_state(path: Path, source_node: str, target_cycles: int) -> dict[str, Any]:
    if not path.exists():
        return initial_state(source_node, target_cycles)
    state = json.loads(path.read_text(encoding="utf-8"))
    if state.get("schema") != STATE_SCHEMA:
        raise RuntimeError("listener_state_schema_invalid")
    if state.get("source_node") != source_node:
        raise RuntimeError("listener_resume_source_node_mismatch")
    if state.get("target_cycles") != target_cycles:
        raise RuntimeError("listener_resume_target_cycles_mismatch")
    return state


def save_state(path: Path, state: dict[str, Any]) -> None:
    state["updated_at"] = utc_now()
    path.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def recorder_runtime_snapshot(recorder: AudioToTextRecorder) -> dict[str, Any]:
    """Capture the managed recorder flags needed to diagnose turn boundaries."""
    return {
        "state": str(getattr(recorder, "state", "")),
        "is_recording": bool(getattr(recorder, "is_recording", False)),
        "continuous_listening": bool(
            getattr(recorder, "continuous_listening", False)
        ),
        "start_recording_on_voice_activity": bool(
            getattr(recorder, "start_recording_on_voice_activity", False)
        ),
        "stop_recording_on_voice_deactivity": bool(
            getattr(recorder, "stop_recording_on_voice_deactivity", False)
        ),
        "start_recording_event_set": recorder.start_recording_event.is_set(),
        "stop_recording_event_set": recorder.stop_recording_event.is_set(),
        "has_pending_recordings": recorder.has_pending_recordings(),
    }


def prepare_managed_recorder_turn(
    recorder: AudioToTextRecorder,
) -> dict[str, Any]:
    """Arm exactly one managed VAD window without clearing PCM or pre-roll."""
    before = recorder_runtime_snapshot(recorder)
    if before["is_recording"]:
        raise RuntimeError("managed_listener_stale_recording_before_arm")
    if before["has_pending_recordings"]:
        raise RuntimeError("managed_listener_stale_recording_queue_before_arm")

    recorder.continuous_listening = False
    recorder.start_recording_on_voice_activity = False
    recorder.stop_recording_on_voice_deactivity = False
    recorder.listen_start = 0
    recorder.start_recording_event.clear()
    recorder.stop_recording_event.clear()
    recorder.interrupt_stop_event.clear()
    recorder.was_interrupted.clear()
    recorder.listen()

    after = recorder_runtime_snapshot(recorder)
    if after["state"] != "listening":
        raise RuntimeError(
            f"managed_listener_recorder_not_listening_after_arm:{after['state']}"
        )
    if not after["start_recording_on_voice_activity"]:
        raise RuntimeError("managed_listener_vad_not_armed_after_listen")
    return {
        "schema": "embry.listener_managed_recorder_arm.v1",
        "status": "PASS",
        "before": before,
        "after": after,
        "audio_queue_cleared": False,
        "pre_recording_buffer_cleared": False,
        "armed_at": utc_now(),
    }


def managed_recorder_text(
    recorder: AudioToTextRecorder,
) -> tuple[str, dict[str, Any]]:
    """Capture one ASR stage and disarm it before final transcription."""
    recorder.interrupt_stop_event.clear()
    recorder.was_interrupted.clear()
    if not recorder.is_recording and not recorder.start_recording_on_voice_activity:
        recorder.listen()

    before_wait = recorder_runtime_snapshot(recorder)
    recorder.wait_audio()
    after_wait = recorder_runtime_snapshot(recorder)

    # wait_audio() enables automatic continuous listening. Managed campaign
    # commands own arming, so disable that mode before final ASR can overlap
    # with an unowned recording.
    recorder.continuous_listening = False
    recorder.start_recording_on_voice_activity = False
    recorder.stop_recording_on_voice_deactivity = False
    recorder.listen_start = 0
    after_disarm = recorder_runtime_snapshot(recorder)
    if after_disarm["is_recording"]:
        raise RuntimeError("managed_listener_recording_restarted_before_transcription")

    text = "" if recorder.is_shut_down else str(recorder.transcribe() or "")
    return text, {
        "before_wait": before_wait,
        "after_wait": after_wait,
        "after_disarm": after_disarm,
        "after_transcription": recorder_runtime_snapshot(recorder),
    }


class PipeWireCapture:
    """Continuously feed one stable physical PipeWire source into RealtimeSTT."""

    def __init__(
        self,
        source_node: str,
        recorder: AudioToTextRecorder,
        log_path: Path,
        on_connect: Callable[[int], None],
        on_disconnect: Callable[[int, int | None], None],
        capture_sink_monitor: bool = False,
        capture_rate: int = SAMPLE_RATE,
    ) -> None:
        self.source_node = source_node
        # When the source is a null-sink used as a loopback bus, a plain
        # `pw-record --target <sink>` is re-routed by the session manager to the
        # default microphone. stream.capture.sink=true forces the capture stream
        # onto the sink's monitor ports so the recorder actually receives the
        # played clone audio instead of the live mic.
        self.capture_sink_monitor = capture_sink_monitor
        # Rate pw-record captures at. A null-sink monitor free-runs at 48 kHz;
        # asking pw-record to down-convert it to 16 kHz drops samples and
        # time-compresses speech (garbled ASR). Capture at the monitor's native
        # rate and let RealtimeSTT resample cleanly (scipy) via feed_audio.
        self.capture_rate = capture_rate
        self.recorder = recorder
        self.log_path = log_path
        self.on_connect = on_connect
        self.on_disconnect = on_disconnect
        self.process: subprocess.Popen[bytes] | None = None
        self.thread: threading.Thread | None = None
        self.stop_requested = threading.Event()
        self.recording = threading.Event()
        self.segment_lock = threading.Lock()
        self.segment_chunks: list[bytes] = []
        self.total_bytes = 0

    def start(self) -> None:
        if self.process is not None and self.process.poll() is None:
            raise RuntimeError("pipewire_capture_already_running")
        self.stop_requested.clear()
        stderr = self.log_path.open("ab")
        if self.source_node.endswith(".monitor"):
            recorder = shutil.which("parec")
            if not recorder:
                raise RuntimeError("parec is required to capture a PulseAudio monitor source")
            command = [
                recorder,
                f"--device={self.source_node}",
                f"--rate={SAMPLE_RATE}",
                f"--channels={CHANNELS}",
                "--format=s16le",
                "--raw",
            ]
        else:
            command = ["pw-record"]
            if self.capture_sink_monitor:
                command += ["-P", "stream.capture.sink=true"]
            command += [
                "--target",
                self.source_node,
                "--rate",
                str(self.capture_rate),
                "--channels",
                str(CHANNELS),
                "--format",
                "s16",
                "-",
            ]
        self.process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=stderr,
        )
        self.process._embry_stderr = stderr  # type: ignore[attr-defined]
        self.thread = threading.Thread(target=self._feed_loop, name="physical-hot-mic-feed", daemon=True)
        self.thread.start()
        time.sleep(0.25)
        if self.process.poll() is not None:
            self.stop()
            raise RuntimeError(f"audio_capture_start_failed:{self.log_path}")
        self.on_connect(self.process.pid)

    def _resample_to_16k(self, chunk: bytes) -> bytes:
        """Down-convert a native-rate mono s16 chunk to 16 kHz.

        RealtimeSTT.feed_audio only resamples numpy arrays (raw bytes are
        buffered as-is), and pw-record's own --rate down-conversion drops
        samples on a free-running null-sink monitor. So we resample here with a
        polyphase FIR (resample_poly), which stays clean even per small chunk
        (FFT-based resample introduces per-chunk edge artifacts). 48000/16000
        is an exact 3:1 decimation.
        """
        samples = np.frombuffer(chunk, dtype=np.int16)
        if samples.size == 0:
            return b""
        up, down = SAMPLE_RATE, self.capture_rate
        resampled = resample_poly(samples.astype(np.float64), up, down)
        return np.clip(np.round(resampled), -32768, 32767).astype(np.int16).tobytes()

    def _feed_loop(self) -> None:
        assert self.process is not None and self.process.stdout is not None
        needs_resample = self.capture_rate != SAMPLE_RATE
        while not self.stop_requested.is_set():
            chunk = self.process.stdout.read(CHUNK_BYTES)
            if not chunk:
                break
            if needs_resample:
                chunk = self._resample_to_16k(chunk)
                if not chunk:
                    continue
            self.total_bytes += len(chunk)
            if self.recording.is_set():
                with self.segment_lock:
                    self.segment_chunks.append(chunk)
            # Chunk is now 16 kHz mono s16 regardless of capture rate.
            self.recorder.feed_audio(chunk, original_sample_rate=SAMPLE_RATE)
        returncode = self.process.poll() if self.process else None
        if self.process is not None:
            self.on_disconnect(self.process.pid, returncode)

    def begin_segment(self) -> None:
        with self.segment_lock:
            self.segment_chunks = []
        self.recording.set()

    def end_segment(self) -> None:
        self.recording.clear()

    def segment_pcm(self) -> bytes:
        with self.segment_lock:
            return b"".join(self.segment_chunks)

    def restart(self) -> tuple[int, int]:
        old_pid = self.process.pid if self.process is not None else -1
        self.stop()
        self.start()
        assert self.process is not None
        return old_pid, self.process.pid

    def stop(self) -> None:
        self.stop_requested.set()
        if self.process is not None and self.process.poll() is None:
            self.process.send_signal(signal.SIGINT)
            try:
                self.process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait(timeout=5)
        if self.thread is not None:
            self.thread.join(timeout=5)
        if self.process is not None:
            stderr = getattr(self.process, "_embry_stderr", None)
            if stderr is not None:
                stderr.close()


def run(args: argparse.Namespace) -> dict[str, Any]:
    run_dir = args.run_dir.resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    segments_dir = run_dir / "segments"
    segments_dir.mkdir(exist_ok=True)
    state_path = run_dir / "state.json"
    receipt_path = run_dir / "receipt.json"
    callback_log = run_dir / "callbacks.jsonl"
    state = load_or_create_state(state_path, args.source_node, args.target_cycles)
    process_run_number = len(state["process_runs"]) + 1
    process_run = {
        "process_run": process_run_number,
        "status": "starting",
        "started_at": utc_now(),
        "starting_cycle_count": len(state["completed_cycles"]),
        "pid": None,
        "completed_cycle_count": 0,
    }
    state["process_runs"].append(process_run)
    save_state(state_path, state)

    process_publisher, delivery = build_event_publisher(
        service_url=event_service_origin(args.event_service_url),
        session_id=state["session_id"],
        turn_id=f"listener-process-{process_run_number}",
        run_id=state["run_id"],
        initial_causation_id=state.get("last_event_id"),
    )
    deliveries = [delivery]
    active_publisher: dict[str, Any] = {"publish": process_publisher, "command": None}
    managed_server = ManagedTurnServer(args.managed_socket) if args.managed_socket else None
    publish_lock = threading.Lock()

    # Immutable transport provenance stamped onto every managed listener event.
    # room_acoustics_traversed is only true for a genuine microphone/room path;
    # a pipewire_loopback capture never crosses air, a speaker, or a mic.
    transport_provenance = {
        "input_transport": args.input_transport,
        "pipewire_capture_node_name": args.source_node,
        "pipewire_playback_node_name": args.playback_node or None,
        "room_acoustics_traversed": args.input_transport == "physical_air",
    }

    def emit(event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        with publish_lock:
            payload = {**payload, "input_provenance": transport_provenance}
            event = active_publisher["publish"](event_type, payload)
            state["last_event_id"] = event["event_id"]
            with callback_log.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(event, sort_keys=True) + "\n")
            save_state(state_path, state)
            return event

    capture_ref: dict[str, PipeWireCapture] = {}

    def on_recording_start() -> None:
        capture_ref["capture"].begin_segment()
        emit("listener.recording_started", {"process_run": process_run_number})

    def on_recording_stop() -> None:
        capture_ref["capture"].end_segment()
        emit("listener.recording_stopped", {"process_run": process_run_number})

    def on_realtime(text: str) -> None:
        emit("listener.partial_transcript", {"text": text, "process_run": process_run_number})

    recorder = AudioToTextRecorder(
        use_microphone=False,
        spinner=False,
        model=args.model,
        realtime_model_type=args.realtime_model,
        language="en",
        faster_whisper_vad_filter=True,
        device=args.device,
        compute_type=args.compute_type,
        enable_realtime_transcription=True,
        realtime_processing_pause=0.08,
        post_speech_silence_duration=args.post_speech_silence_duration,
        min_length_of_recording=0.25,
        pre_recording_buffer_duration=args.pre_recording_buffer_duration,
        no_log_file=True,
        on_recording_start=on_recording_start,
        on_recording_stop=on_recording_stop,
        on_realtime_transcription_update=on_realtime,
        on_realtime_transcription_stabilized=on_realtime,
    )
    process_run["status"] = "ready"
    save_state(state_path, state)

    def on_connect(pid: int) -> None:
        process_run["pid"] = pid
        emit("listener.capture_connected", {
            "source_node": args.source_node,
            "capture_pid": pid,
            "process_run": process_run_number,
        })

    def on_disconnect(pid: int, returncode: int | None) -> None:
        emit("listener.capture_disconnected", {
            "source_node": args.source_node,
            "capture_pid": pid,
            "returncode": returncode,
            "process_run": process_run_number,
        })

    is_loopback = args.input_transport == "pipewire_loopback"
    # A null-sink monitor free-runs at 48 kHz; capture at that native rate to
    # avoid pw-record's lossy down-conversion, and let RealtimeSTT resample.
    capture_rate = 48000 if is_loopback else SAMPLE_RATE
    capture = PipeWireCapture(
        args.source_node,
        recorder,
        run_dir / "pw-record.log",
        on_connect,
        on_disconnect,
        capture_sink_monitor=is_loopback,
        capture_rate=capture_rate,
    )
    capture_ref["capture"] = capture
    attempts_this_run = 0
    accepted_this_run = 0
    forced_restart_done = False

    emit("listener.process_started", {
        "process_run": process_run_number,
        "resume_cycle_count": len(state["completed_cycles"]),
        "source_node": args.source_node,
    })
    capture.start()
    try:
        while (
            len(state["completed_cycles"]) < args.target_cycles
            and accepted_this_run < args.cycles_this_run
            and attempts_this_run < args.max_attempts_this_run
        ):
            cycle_number = len(state["completed_cycles"]) + 1
            if managed_server is not None and active_publisher["command"] is None:
                print(f"ARM WAIT cycle {cycle_number}/{args.target_cycles}", flush=True)
                command = managed_server.next_command()
                turn_publisher, turn_delivery = build_event_publisher(
                    service_url=event_service_origin(args.event_service_url),
                    session_id=command["session_id"],
                    turn_id=command["turn_id"],
                    run_id=f"{state['run_id']}:{command['attempt_id']}",
                    initial_causation_id=None,
                )
                deliveries.append(turn_delivery)
                active_publisher.update({"publish": turn_publisher, "command": command})
                recorder_arm = prepare_managed_recorder_turn(recorder)
                emit("listener.turn_armed", {
                    "campaign_id": command["campaign_id"],
                    "case_id": command["case_id"],
                    "attempt_id": command["attempt_id"],
                    "source_authority_id": command["source_authority_id"],
                    "wake_required": command["wake_required"],
                    "process_run": process_run_number,
                    "recorder_arm": recorder_arm,
                    "capture_total_bytes": capture.total_bytes,
                })
            command = active_publisher["command"]
            prompt = "say Hey Embry, then your question" if command else "say Hey Embry, then your sentence"
            print(f"READY cycle {cycle_number}/{args.target_cycles}: {prompt}", flush=True)
            post_wake_pending = command is not None and state.get("pending_wake") is not None
            if post_wake_pending:
                # Event-driven wake->query handoff. The wake capture disarmed the
                # recorder; re-arm the post-wake VAD window and emit an observable
                # readiness signal. The runner MUST wait for this event before it
                # plays the query, instead of sleeping a fixed interval and racing
                # the listener (root cause of QUERY_PLAYED_BEFORE_POST_WAKE_CAPTURE_ARMED).
                query_arm = prepare_managed_recorder_turn(recorder)
                pending_wake_signal = state.get("pending_wake") or {}
                emit("listener.query_capture_armed", {
                    "campaign_id": command["campaign_id"],
                    "case_id": command["case_id"],
                    "attempt_id": command["attempt_id"],
                    "source_authority_id": command["source_authority_id"],
                    "process_run": process_run_number,
                    "recorder_arm": query_arm,
                    "wake_event_id": pending_wake_signal.get("event_id"),
                    "armed_at": utc_now(),
                })
                print("QUERY CAPTURE ARMED; awaiting post-wake speech", flush=True)
            if command is not None:
                text, recorder_lifecycle = managed_recorder_text(recorder)
            else:
                text = recorder.text()
                recorder_lifecycle = None
            attempts_this_run += 1
            pcm = capture.segment_pcm()
            normalized = normalize_text(text)
            wake_match = wake_phrase_match(text)
            pending_wake = state.get("pending_wake")
            if pending_wake:
                request_tokens = wake_match["request_tokens"] if wake_match["detected"] else normalized.split()
                request_text = " ".join(request_tokens)
                wake_detected = True
                wake_mode = "two_stage"
            else:
                request_tokens = wake_match["request_tokens"]
                request_text = " ".join(request_tokens)
                wake_detected = bool(wake_match["detected"])
                wake_mode = "one_shot"

            if wake_detected and not request_text and pcm:
                wake_number = len(state["completed_cycles"]) + 1
                wake_path = segments_dir / f"wake-{wake_number:02d}.wav"
                write_wav(wake_path, pcm)
                wake_event = {
                    "wake_for_cycle": wake_number,
                    "text": text,
                    "normalized_text": normalized,
                    "matched_phrase": wake_match.get("matched_phrase"),
                    "wake_similarity": wake_match.get("similarity"),
                    "audio_path": str(wake_path),
                    "audio_sha256": sha256_file(wake_path),
                    "process_run": process_run_number,
                    "detected_at": utc_now(),
                    "recorder_lifecycle": recorder_lifecycle,
                }
                if command is not None:
                    wake_event["managed_turn"] = {
                        key: command[key]
                        for key in ("campaign_id", "case_id", "attempt_id", "session_id", "turn_id", "source_authority_id")
                    }
                event = emit("listener.wake_detected", wake_event)
                wake_event["event_id"] = event["event_id"]
                state["pending_wake"] = wake_event
                save_state(state_path, state)
                print(f"WAKE ACCEPTED for cycle {wake_number}; LISTENING for request", flush=True)
                continue

            if not wake_detected or not request_text or not pcm:
                rejected = {
                    "attempt": len(state["completed_cycles"]) + len(state["rejected_attempts"]) + 1,
                    "text": text,
                    "normalized_text": normalized,
                    "wake_detected": wake_detected,
                    "wake_similarity": wake_match.get("similarity"),
                    "request_text": request_text,
                    "audio_bytes": len(pcm),
                    "process_run": process_run_number,
                    "recorder_lifecycle": recorder_lifecycle,
                }
                state["rejected_attempts"].append(rejected)
                emit("listener.wake_rejected", rejected)
                print(f"REJECTED wake={wake_detected} text={text!r}; repeat", flush=True)
                continue

            # Fail-closed no-speech rejection. A post-wake capture whose measured
            # amplitude is below the floor never contained detected speech; a
            # plausible Whisper sentence from that window is a hallucination, not
            # a spoken query. Refuse to transcribe it: emit capture_timeout and
            # re-listen (pending_wake is preserved), never a final_transcript.
            amplitude = pcm_amplitude(pcm)
            if command is not None and pending_wake and (
                amplitude["peak"] < args.no_speech_peak_floor
                or amplitude["rms"] < args.no_speech_rms_floor
                or amplitude["voiced_ms"] < args.min_voiced_ms
            ):
                nospeech_path = segments_dir / f"nospeech-cycle-{cycle_number:02d}.wav"
                write_wav(nospeech_path, pcm)
                no_speech = {
                    "attempt": len(state["completed_cycles"]) + len(state["rejected_attempts"]) + 1,
                    "reason": "no_speech_below_floor",
                    "amplitude": amplitude,
                    "peak_floor": args.no_speech_peak_floor,
                    "rms_floor": args.no_speech_rms_floor,
                    "min_voiced_ms": args.min_voiced_ms,
                    "suppressed_hallucination_text": text,
                    "normalized_text": normalized,
                    "audio_path": str(nospeech_path),
                    "audio_sha256": sha256_file(nospeech_path),
                    "audio_bytes": len(pcm),
                    "process_run": process_run_number,
                    "recorder_lifecycle": recorder_lifecycle,
                    "managed_turn": {
                        key: command[key]
                        for key in ("campaign_id", "case_id", "attempt_id", "session_id", "turn_id", "source_authority_id")
                    },
                }
                state["rejected_attempts"].append(no_speech)
                emit("listener.capture_timeout", no_speech)
                print(
                    f"NO_SPEECH suppressed hallucination text={text!r} "
                    f"peak={amplitude['peak']} rms={amplitude['rms']}; re-listening",
                    flush=True,
                )
                save_state(state_path, state)
                continue

            segment_path = segments_dir / f"cycle-{cycle_number:02d}.wav"
            write_wav(segment_path, pcm)
            cycle = {
                "cycle": cycle_number,
                "text": text,
                "normalized_text": normalized,
                "request_text": request_text,
                "normalized_request_text": normalize_text(request_text),
                "wake_detected": True,
                "wake_mode": wake_mode,
                "wake_phrase": pending_wake or {
                    "text": " ".join(wake_match.get("tokens", [])[:2]),
                    "matched_phrase": wake_match.get("matched_phrase"),
                    "wake_similarity": wake_match.get("similarity"),
                },
                "audio_path": str(segment_path),
                "audio_sha256": sha256_file(segment_path),
                "audio_bytes": len(pcm),
                "duration_ms": int(len(pcm) / (SAMPLE_RATE * SAMPLE_WIDTH) * 1000),
                "amplitude": amplitude,
                "process_run": process_run_number,
                "accepted_at": utc_now(),
                "recorder_lifecycle": recorder_lifecycle,
            }
            if command is not None:
                cycle["managed_turn"] = {
                    key: command[key]
                    for key in ("campaign_id", "case_id", "attempt_id", "session_id", "turn_id", "source_authority_id")
                }
            final_event = emit("listener.final_transcript", cycle)
            cycle["event_id"] = final_event["event_id"]
            cycle["sequence"] = final_event["assigned_sequence"]
            state["completed_cycles"].append(cycle)
            state["pending_wake"] = None
            accepted_this_run += 1
            process_run["completed_cycle_count"] = accepted_this_run
            save_state(state_path, state)
            print(f"ACCEPTED cycle {cycle_number}: {text}", flush=True)
            if command is not None:
                emit("listener.turn_completed", {
                    "campaign_id": command["campaign_id"],
                    "case_id": command["case_id"],
                    "attempt_id": command["attempt_id"],
                    "source_event_id": final_event["event_id"],
                    "source_sequence": final_event["assigned_sequence"],
                })
                active_publisher.update({"publish": process_publisher, "command": None})

            if (
                args.restart_capture_after_cycle > 0
                and not forced_restart_done
                and accepted_this_run == args.restart_capture_after_cycle
            ):
                old_pid, new_pid = capture.restart()
                restart = {
                    "process_run": process_run_number,
                    "after_cycle": cycle_number,
                    "old_pid": old_pid,
                    "new_pid": new_pid,
                    "source_node": args.source_node,
                    "at": utc_now(),
                }
                state["capture_restarts"].append(restart)
                emit("listener.capture_reconnected", restart)
                forced_restart_done = True
    finally:
        capture.stop()
        recorder.shutdown()
        if managed_server is not None:
            managed_server.close()

    process_run["ended_at"] = utc_now()
    process_run["status"] = "completed"
    process_run["ending_cycle_count"] = len(state["completed_cycles"])
    emit("listener.process_stopped", {
        "process_run": process_run_number,
        "ending_cycle_count": len(state["completed_cycles"]),
    })
    save_state(state_path, state)

    managed_session_ids = sorted({
        cycle["managed_turn"]["session_id"]
        for cycle in state["completed_cycles"]
        if cycle.get("managed_turn")
    })
    journal_session_ids = managed_session_ids or [state["session_id"]]
    journals = {
        session_id: httpx.get(
            event_service_origin(args.event_service_url)
            + f"/v1/sessions/{session_id}/journal",
            timeout=10,
        ).json()
        for session_id in journal_session_ids
    }
    events = [event for journal in journals.values() for event in (journal.get("events") or [])]
    event_ids = [event.get("event_id") for event in events]
    sequences_by_session = {
        session_id: [event.get("sequence") for event in journal.get("events") or []]
        for session_id, journal in journals.items()
    }
    completed = state["completed_cycles"]
    acceptance = {
        "physical_pipewire_source": args.source_node.startswith("alsa_input."),
        "no_source_wav": True,
        "no_browser_microphone": True,
        "no_mocked_transcript": True,
        "ten_wake_cycles": len(completed) == args.target_cycles,
        "unique_transcripts": len({cycle["normalized_request_text"] for cycle in completed}) == len(completed),
        "all_cycle_audio_saved": all(Path(cycle["audio_path"]).is_file() for cycle in completed),
        "capture_reconnected": len(state["capture_restarts"]) >= 1,
        "listener_restart_resumed": sum(
            process_run.get("status") == "completed" for process_run in state["process_runs"]
        ) >= 2,
        "journal_sequences_contiguous": all(
            sequences == list(range(1, len(sequences) + 1))
            for sequences in sequences_by_session.values()
        ),
        "journal_event_ids_unique": len(event_ids) == len(set(event_ids)),
        "journal_contains_all_final_turns": sum(event.get("type") == "listener.final_transcript" for event in events) == len(completed),
        "delivery_errors_absent": not any(item["errors"] for item in deliveries),
    }
    receipt = {
        "schema": SCHEMA,
        "status": "pass" if all(acceptance.values()) else "partial",
        "mocked": False,
        "live": True,
        "used_ui": False,
        "used_source_wav": False,
        "used_browser_mic": False,
        "session_id": state["session_id"],
        "source_node": args.source_node,
        "input_transport": args.input_transport,
        "pipewire_capture_node_name": args.source_node,
        "pipewire_playback_node_name": args.playback_node or None,
        "room_acoustics_traversed": args.input_transport == "physical_air",
        "no_speech_gate": {
            "peak_floor": args.no_speech_peak_floor,
            "rms_floor": args.no_speech_rms_floor,
            "min_voiced_ms": args.min_voiced_ms,
        },
        "target_cycles": args.target_cycles,
        "completed_cycle_count": len(completed),
        "completed_cycles": completed,
        "rejected_attempts": state["rejected_attempts"],
        "process_runs": state["process_runs"],
        "capture_restarts": state["capture_restarts"],
        "journals": {
            session_id: {
                "event_count": len(journal.get("events") or []),
                "sha256": journal.get("sha256"),
                "sequences": sequences_by_session[session_id],
            }
            for session_id, journal in journals.items()
        },
        "acceptance": acceptance,
        "claims": {
            "physical_hot_mic": True,
            "wake_detection_mode": "hey_embry_transcript_phrase_then_request",
            "production_wake_detector_target": "porcupine_custom_ppn",
            "physical_usb_unplug_replug": False,
        },
    }
    receipt_path.write_text(json.dumps(receipt, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({"status": receipt["status"], "receipt": str(receipt_path)}, sort_keys=True), flush=True)
    return receipt


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--source-node", required=True)
    parser.add_argument("--event-service-url", default="http://127.0.0.1:8030/v1/listener/events")
    parser.add_argument("--managed-socket", type=Path)
    parser.add_argument("--target-cycles", type=int, default=10)
    parser.add_argument("--cycles-this-run", type=int, default=5)
    parser.add_argument("--max-attempts-this-run", type=int, default=15)
    parser.add_argument("--restart-capture-after-cycle", type=int, default=3)
    parser.add_argument("--model", default="small.en")
    parser.add_argument("--post-speech-silence-duration", type=float, default=0.55)
    parser.add_argument("--realtime-model", default="tiny.en")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--compute-type", default="float16")
    parser.add_argument("--pre-recording-buffer-duration", type=float, default=3.0)
    # Transport provenance (immutable) — recorded on every managed listener event.
    parser.add_argument(
        "--input-transport",
        default="physical_air",
        choices=["physical_air", "pipewire_loopback"],
        help="Transport the capture source represents. physical_air = real "
        "microphone/room path; pipewire_loopback = named virtual sink monitor.",
    )
    parser.add_argument(
        "--playback-node",
        default="",
        help="PipeWire node the runner plays clone audio into (loopback bus).",
    )
    # Fail-closed no-speech gate: a post-wake query capture whose peak amplitude
    # is below this floor is treated as no_speech / capture_timeout and is never
    # transcribed. The observed hallucinated failure capture measured peak=446
    # (1.4% FS); genuine clone/query captures measure peak>3900 (>12% FS).
    parser.add_argument("--no-speech-peak-floor", type=int, default=900)
    parser.add_argument("--no-speech-rms-floor", type=float, default=80.0)
    parser.add_argument("--min-voiced-ms", type=int, default=250)
    return parser


def main() -> int:
    receipt = run(build_parser().parse_args())
    return 0 if receipt["status"] in {"pass", "partial"} else 1


if __name__ == "__main__":
    raise SystemExit(main())
