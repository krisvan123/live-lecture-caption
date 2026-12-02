"""Shared configuration for the live caption system.

All audio inside the system is 16 kHz, mono, float32 in [-1, 1],
because that is the input format Whisper models expect.
"""
from dataclasses import dataclass

SAMPLE_RATE = 16000
# 1536 samples = 96 ms. A multiple of 512 so the Silero VAD can use it directly.
BLOCK_SIZE = 1536
BLOCK_SEC = BLOCK_SIZE / SAMPLE_RATE


@dataclass
class StreamConfig:
    # How much new audio (seconds) must arrive before the next partial decode.
    partial_interval: float = 1.0
    # Silence (seconds) after speech that ends an utterance -> final decode.
    endpoint_silence: float = 0.7
    # Long sentences: every partial re-decodes the whole utterance, so cost grows
    # with its length. After `soft_max_segment` seconds we end the utterance at the
    # next short pause (`soft_endpoint_silence`) instead of waiting for a full pause.
    soft_max_segment: float = 8.0
    soft_endpoint_silence: float = 0.25
    # Hard limit: force a final decode even without any pause.
    max_segment: float = 15.0
    # The partial interval grows automatically if decoding is slow:
    # interval = max(partial_interval, adaptive_factor * last partial inference time)
    adaptive_factor: float = 1.5
    # Audio kept from before speech starts, so the first syllable is not cut.
    preroll: float = 0.3
    # Utterances with less voiced audio than this are ignored (clicks, coughs).
    min_speech: float = 0.25
    # Characters of previous final text passed to Whisper as context prompt.
    context_chars: int = 200
