"""Local ASR inference with faster-whisper (CTranslate2 implementation of Whisper).

No audio leaves the computer: the model weights are downloaded once from
Hugging Face on first run, then everything runs offline on CPU or GPU.
"""
import os
import sys
import time
from pathlib import Path

import numpy as np

from .config import SAMPLE_RATE
from .textfilter import clean

# Windows has no symlinks without Developer Mode; the Hugging Face cache still works.
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")


def add_cuda_dll_paths():
    """Windows: make CUDA 12 DLLs from pip packages (nvidia-cublas-cu12,
    nvidia-cudnn-cu12) visible to CTranslate2, so no system-wide CUDA install
    or manual PATH edit is needed."""
    if sys.platform != "win32":
        return
    for base in map(Path, sys.path):
        nvidia = base / "nvidia"
        if not nvidia.is_dir():
            continue
        for lib in ("cublas", "cudnn", "cuda_runtime"):
            bin_dir = nvidia / lib / "bin"
            if bin_dir.is_dir():
                os.add_dll_directory(str(bin_dir))
                os.environ["PATH"] = str(bin_dir) + os.pathsep + os.environ.get("PATH", "")


add_cuda_dll_paths()


def pick_device(device: str, compute_type: str):
    """'auto' -> CUDA GPU with float16 if available, otherwise CPU with int8."""
    if device == "auto":
        try:
            import ctranslate2

            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if compute_type == "auto":
        compute_type = "float16" if device == "cuda" else "int8"
    return device, compute_type


class WhisperTranscriber:
    def __init__(self, model_size="small", device="auto", compute_type="auto",
                 language="id", vocab_hint="", cpu_threads=0):
        from faster_whisper import WhisperModel

        self.device, self.compute_type = pick_device(device, compute_type)
        self.model_size = model_size
        self.language = None if language in (None, "", "auto") else language
        # Domain words (e.g. course terms) shown to Whisper as a prompt to bias spelling.
        self.vocab_hint = vocab_hint.strip()
        self.model = WhisperModel(model_size, device=self.device,
                                  compute_type=self.compute_type,
                                  cpu_threads=cpu_threads)
        if self.device == "cuda":
            # A GPU can be detected while the CUDA libraries are missing; that only
            # fails at the first decode. Test once now and fall back to CPU if so.
            try:
                segs, _ = self.model.transcribe(np.zeros(SAMPLE_RATE, dtype=np.float32),
                                                language="en", without_timestamps=True)
                list(segs)
            except RuntimeError as e:
                if device == "cuda":  # GPU was requested explicitly: report it
                    raise
                print(f"! GPU unavailable ({e}). Falling back to CPU int8.\n"
                      "  For GPU: pip install nvidia-cublas-cu12 \"nvidia-cudnn-cu12==9.*\"")
                self.device, self.compute_type = "cpu", "int8"
                self.model = WhisperModel(model_size, device="cpu", compute_type="int8",
                                          cpu_threads=cpu_threads)

    def set_language(self, language):
        self.language = None if language in (None, "", "auto") else language

    def describe(self):
        return f"whisper-{self.model_size} ({self.device}, {self.compute_type})"

    def transcribe(self, audio: np.ndarray, final: bool, context: str = ""):
        """Return (text, inference_seconds).

        Partial decodes use greedy search (beam 1) for speed; final decodes use
        beam search (beam 5) with temperature fallback for accuracy.
        """
        prompt = " ".join(p for p in (self.vocab_hint, context) if p) or None
        t0 = time.perf_counter()
        segments, _info = self.model.transcribe(
            audio,
            language=self.language,
            beam_size=5 if final else 1,
            temperature=[0.0, 0.2, 0.4] if final else 0.0,
            initial_prompt=prompt,
            condition_on_previous_text=False,
            without_timestamps=True,
            vad_filter=False,  # we already run our own VAD in the stream
        )
        texts = []
        for seg in segments:  # generator: decoding actually happens here
            # Drop segments Whisper itself thinks are not speech (hallucination guard).
            if seg.no_speech_prob > 0.6 and seg.avg_logprob < -1.0:
                continue
            texts.append(seg.text.strip())
        return clean(" ".join(texts)), time.perf_counter() - t0


class FakeTranscriber:
    """Dummy model for tests and for checking the UI without downloading Whisper."""

    model_size = "fake"
    language = "id"

    def set_language(self, language):
        self.language = language

    def describe(self):
        return "fake transcriber (no ASR)"

    def transcribe(self, audio, final, context=""):
        n = max(1, int(len(audio) / SAMPLE_RATE * 2))  # ~2 words per second
        word = "final" if final else "partial"
        return " ".join([word] * n), 0.01
