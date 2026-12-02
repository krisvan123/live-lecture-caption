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
    # Force a final decode if one utterance gets this long (keeps decoding fast).
    max_segment: float = 12.0
    # Audio kept from before speech starts, so the first syllable is not cut.
    preroll: float = 0.3
    # Utterances with less voiced audio than this are ignored (clicks, coughs).
    min_speech: float = 0.25
    # Characters of previous final text passed to Whisper as context prompt.
    context_chars: int = 200
