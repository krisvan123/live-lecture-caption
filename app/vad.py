"""Voice Activity Detection (VAD): decides whether an audio block contains speech.

VAD matters for real-time ASR because:
  * we only send speech to Whisper (silence wastes compute and makes Whisper
    hallucinate text such as "Terima kasih telah menonton"), and
  * silence after speech tells us an utterance has ended (endpointing).

Two implementations:
  * SileroVAD  - small neural VAD bundled with faster-whisper (runs locally,
                 ONNX). Robust to background noise. Default.
  * EnergyVAD  - simple loudness threshold with an adaptive noise floor.
                 Easy to explain, used as a baseline/fallback and in tests.
"""
from collections import deque

import numpy as np

from .config import SAMPLE_RATE


class EnergyVAD:
    def __init__(self, ratio: float = 3.0, min_rms: float = 0.01):
        self.ratio = ratio          # speech must be this many times above noise
        self.min_rms = min_rms      # absolute floor so pure digital silence is not speech
        self.noise = None           # running estimate of background noise level

    def is_speech(self, block: np.ndarray) -> bool:
        rms = float(np.sqrt(np.mean(block ** 2)) + 1e-9)
        if self.noise is None:
            self.noise = rms
        speech = rms > max(self.min_rms, self.noise * self.ratio)
        # Update the noise floor only on non-speech blocks; fall fast, rise slowly.
        if not speech:
            alpha = 0.5 if rms < self.noise else 0.05
            self.noise = (1 - alpha) * self.noise + alpha * rms
        return speech


class SileroVAD:
    WINDOW = 512  # Silero works on 32 ms windows at 16 kHz

    def __init__(self, threshold: float = 0.5, history_sec: float = 0.5):
        from faster_whisper.vad import get_vad_model

        self.model = get_vad_model()
        self.threshold = threshold
        # Silero is stateless per call here, so we give it a short rolling
        # history to provide context, and read the probabilities of the newest windows.
        n = int(history_sec * SAMPLE_RATE) // self.WINDOW * self.WINDOW
        self.history = deque(maxlen=n)

    def is_speech(self, block: np.ndarray) -> bool:
        self.history.extend(block.tolist())
        audio = np.asarray(self.history, dtype=np.float32)
        audio = audio[len(audio) % self.WINDOW:]  # keep a multiple of 512
        probs = np.asarray(self.model(audio)).ravel()
        n_new = max(1, len(block) // self.WINDOW)
        return float(probs[-n_new:].max()) >= self.threshold


def make_vad(kind: str):
    if kind == "energy":
        return EnergyVAD()
    if kind == "silero":
        return SileroVAD()
    raise ValueError(f"Unknown VAD: {kind}")
