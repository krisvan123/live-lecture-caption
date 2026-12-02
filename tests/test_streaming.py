"""Tests for the streaming logic and metrics, using a fake model (no Whisper download).

Run:  python -m pytest -q
"""
import threading

import numpy as np

from app.audio_sources import FileSource
from app.config import SAMPLE_RATE, StreamConfig
from app.streaming import StreamingRecognizer, run_stream
from app.transcriber import FakeTranscriber
from app.vad import EnergyVAD
from evaluation.metrics import normalize, score


def synth(pattern):
    """pattern = [(seconds, is_speech), ...] -> noise bursts separated by near-silence."""
    rng = np.random.default_rng(0)
    parts = []
    for sec, speech in pattern:
        n = int(sec * SAMPLE_RATE)
        parts.append(rng.normal(0, 0.2 if speech else 0.002, n).astype(np.float32))
    return np.concatenate(parts)


def run(audio, cfg=None):
    events = []
    rec = StreamingRecognizer(FakeTranscriber(), EnergyVAD(), cfg or StreamConfig())
    run_stream(FileSource("synthetic", realtime=False, audio=audio), rec, events.append,
               threading.Event())
    return events


def test_two_utterances_give_two_finals():
    events = run(synth([(1, False), (2, True), (1.5, False), (2, True), (1, False)]))
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) == 2
    assert finals[0]["start"] < finals[1]["start"]
    # final text covers roughly the spoken duration (fake model: ~2 words/second)
    assert 3 <= len(finals[0]["text"].split()) <= 6


def test_partials_appear_before_final_in_realtime():
    # In real-time mode the queue is empty, so partials are produced during speech.
    events = []
    rec = StreamingRecognizer(FakeTranscriber(), EnergyVAD(), StreamConfig())
    audio = synth([(0.5, False), (3, True), (1, False)])
    run_stream(FileSource("synthetic", realtime=True, audio=audio), rec, events.append,
               threading.Event())
    kinds = [e["type"] for e in events]
    assert "partial" in kinds and "final" in kinds
    assert kinds.index("partial") < kinds.index("final")
    for e in events:
        if e["type"] in ("partial", "final"):
            assert 0 <= e["latency"] < 1.5


def test_long_speech_is_split_at_max_segment():
    cfg = StreamConfig(max_segment=4.0)
    events = run(synth([(0.5, False), (10, True), (1, False)]), cfg)
    finals = [e for e in events if e["type"] == "final"]
    assert len(finals) >= 2
    assert any(f["forced"] for f in finals)


def test_short_click_is_discarded():
    events = run(synth([(1, False), (0.1, True), (1.5, False)]))
    assert not [e for e in events if e["type"] == "final"]


def test_silence_gives_no_text():
    assert not [e for e in run(synth([(3, False)])) if e["type"] in ("partial", "final")]


def test_normalize_and_wer():
    assert normalize("Halo, Dunia!  Neural-Network") == "halo dunia neural network"
    s = score("natural language processing itu penting",
              "natural processing itu penting sekali")
    # 1 deletion (language) + 1 insertion (sekali) over 5 reference words
    assert s["deletions"] == 1 and s["insertions"] == 1
    assert abs(s["wer"] - 0.4) < 1e-9
