"""Audio sources. Each yields float32 mono 16 kHz blocks of BLOCK_SIZE samples.

  * LoopbackSource - captures what the laptop is PLAYING (Zoom/Teams lecture audio).
                     Windows (WASAPI) and Linux (PulseAudio). Not available on macOS
                     without a virtual device such as BlackHole.
  * MicSource      - captures the microphone.
  * FileSource     - plays a WAV/MP3 file as if it were live (for demos, user-testing
                     simulations and experiments). realtime=True keeps real-time pace.
"""
import sys
import time
from pathlib import Path

import numpy as np

from .config import BLOCK_SIZE, SAMPLE_RATE


def _to_mono(x):
    x = np.asarray(x, dtype=np.float32)
    return x.mean(axis=1) if x.ndim == 2 else x


class _Rechunker:
    """Collects arbitrary-length audio and returns exact BLOCK_SIZE blocks."""

    def __init__(self):
        self.buf = np.zeros(0, dtype=np.float32)

    def push(self, x):
        self.buf = np.concatenate([self.buf, x])
        out = []
        while len(self.buf) >= BLOCK_SIZE:
            out.append(self.buf[:BLOCK_SIZE].copy())
            self.buf = self.buf[BLOCK_SIZE:]
        return out


class LoopbackSource:
    CAPTURE_RATE = 48000  # typical output device rate; resampled 3:1 to 16 kHz

    def __init__(self):
        import soundcard as sc

        self.sc = sc
        speaker = sc.default_speaker()
        self.device = sc.get_microphone(id=str(speaker.name), include_loopback=True)
        self.name = f"Loopback: {speaker.name}"
        self._closed = False

    def blocks(self):
        from scipy.signal import resample_poly

        if sys.platform == "win32":  # WASAPI needs COM initialised in this thread
            try:
                import ctypes
                ctypes.windll.ole32.CoInitializeEx(None, 0)
            except Exception:
                pass
        chunker = _Rechunker()
        frames = BLOCK_SIZE * 3
        with self.device.recorder(samplerate=self.CAPTURE_RATE, blocksize=frames) as rec:
            while not self._closed:
                data = _to_mono(rec.record(numframes=frames))
                audio16k = resample_poly(data, 1, 3).astype(np.float32)
                yield from chunker.push(audio16k)

    def close(self):
        self._closed = True


class MicSource:
    def __init__(self, device=None):
        import sounddevice as sd

        self.sd = sd
        self.device = device
        info = sd.query_devices(device, "input")
        self.name = f"Mic: {info['name']}"
        self._closed = False

    def blocks(self):
        import queue

        from scipy.signal import resample_poly

        q = queue.Queue()

        def callback(indata, frames, t, status):
            q.put(indata.copy())

        rate = SAMPLE_RATE
        try:
            stream = self.sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                         blocksize=BLOCK_SIZE, device=self.device,
                                         callback=callback)
        except Exception:
            # Device does not support 16 kHz: record at its native rate and resample.
            rate = int(self.sd.query_devices(self.device, "input")["default_samplerate"])
            stream = self.sd.InputStream(samplerate=rate, channels=1, dtype="float32",
                                         device=self.device, callback=callback)
        chunker = _Rechunker()
        with stream:
            while not self._closed:
                try:
                    data = _to_mono(q.get(timeout=0.5))
                except queue.Empty:
                    continue
                if rate != SAMPLE_RATE:
                    from math import gcd
                    g = gcd(rate, SAMPLE_RATE)
                    data = resample_poly(data, SAMPLE_RATE // g, rate // g).astype(np.float32)
                yield from chunker.push(data)

    def close(self):
        self._closed = True


class FileSource:
    def __init__(self, path, realtime=True, audio=None):
        if audio is None:
            from faster_whisper import decode_audio

            audio = decode_audio(str(path), sampling_rate=SAMPLE_RATE)
        self.audio = np.asarray(audio, dtype=np.float32)
        self.realtime = realtime
        self.name = f"File: {Path(str(path)).name}"
        self.duration = len(self.audio) / SAMPLE_RATE
        self._closed = False

    def blocks(self):
        start = time.monotonic()
        # Pad the end with 1.5 s of silence so the last utterance gets endpointed.
        audio = np.concatenate([self.audio, np.zeros(int(1.5 * SAMPLE_RATE), np.float32)])
        for i in range(0, len(audio) - BLOCK_SIZE + 1, BLOCK_SIZE):
            if self._closed:
                return
            if self.realtime:
                # Wait until this block would have been "recorded" in real life.
                due = start + (i + BLOCK_SIZE) / SAMPLE_RATE
                delay = due - time.monotonic()
                if delay > 0:
                    time.sleep(delay)
            yield audio[i:i + BLOCK_SIZE]

    def close(self):
        self._closed = True


def list_sources():
    """Which live sources work on this machine (shown in the UI)."""
    available = []
    try:
        if sys.platform == "darwin":
            raise RuntimeError("macOS has no native loopback capture")
        import soundcard as sc
        sc.default_speaker()
        available.append("loopback")
    except Exception:
        pass
    try:
        import sounddevice as sd
        sd.query_devices(None, "input")
        available.append("mic")
    except Exception:
        pass
    return available
