"""Real-time streaming recognition.

Pipeline (one block = 96 ms of audio):

    audio source --> queue --> VAD --> utterance buffer --> Whisper
                                           |                   |
                       every ~1 s of new audio  -> PARTIAL text (greedy, may change)
                       ~0.7 s silence / 12 s max -> FINAL text   (beam search, fixed)

Whisper is not a streaming model by itself, so we make it stream by
re-decoding the growing utterance buffer every `partial_interval` seconds
("growing window" decoding). When the speaker pauses, the utterance is
decoded once more with higher-quality settings and committed as final.

Latency measured (all wall-clock, seconds):
  * partial_latency: newest audio in the buffer was captured -> partial shown
  * final_latency:   last voiced audio captured -> final text shown
  * rtf (real-time factor): inference time / audio duration decoded (<1 = faster than real time)
"""
import queue
import threading
import time
from collections import deque

import numpy as np

from .config import BLOCK_SEC, StreamConfig


class StreamingRecognizer:
    def __init__(self, transcriber, vad, cfg: StreamConfig = None):
        self.asr = transcriber
        self.vad = vad
        self.cfg = cfg or StreamConfig()
        self.audio_time = 0.0          # seconds of audio consumed so far
        self.context = ""              # recent final text, used as Whisper prompt
        self.preroll = deque(maxlen=max(1, round(self.cfg.preroll / BLOCK_SEC)))
        self._reset_segment()

    def _reset_segment(self):
        self.in_speech = False
        self.seg = []                  # blocks of the current utterance
        self.seg_start = 0.0           # audio time where utterance starts
        self.voiced = 0.0              # voiced seconds inside the utterance
        self.last_voiced_idx = -1      # index of last voiced block in self.seg
        self.last_voiced_wall = None   # wall time that block was captured
        self.silence = 0.0
        self.new_audio = 0.0           # audio since the last partial decode

    # ------------------------------------------------------------------ #
    def process_block(self, block, capture_wall, more_pending=False):
        """Feed one audio block. Returns a list of event dicts to show/log.

        `more_pending` = more blocks are already waiting in the queue. Then we
        skip partial decodes so the system catches up instead of lagging further.
        """
        events = []
        speech = self.vad.is_speech(block)
        self.audio_time += BLOCK_SEC

        if not self.in_speech:
            self.preroll.append(block)
            if speech:
                self.in_speech = True
                self.seg = list(self.preroll)
                self.preroll.clear()
                self.seg_start = self.audio_time - len(self.seg) * BLOCK_SEC
                self._mark_voiced(capture_wall)
                self.new_audio = len(self.seg) * BLOCK_SEC
            return events

        self.seg.append(block)
        self.new_audio += BLOCK_SEC
        if speech:
            self._mark_voiced(capture_wall)
            self.silence = 0.0
        else:
            self.silence += BLOCK_SEC

        seg_dur = len(self.seg) * BLOCK_SEC
        if self.silence >= self.cfg.endpoint_silence or seg_dur >= self.cfg.max_segment:
            forced = self.silence < self.cfg.endpoint_silence
            events.extend(self._finalize(forced))
        elif self.new_audio >= self.cfg.partial_interval and not more_pending:
            events.append(self._partial(capture_wall))
        return events

    def flush(self):
        """Call at end of stream so the last utterance is not lost."""
        if self.in_speech and self.seg:
            return self._finalize(forced=False)
        return []

    # ------------------------------------------------------------------ #
    def _mark_voiced(self, capture_wall):
        self.voiced += BLOCK_SEC
        self.last_voiced_idx = len(self.seg) - 1
        self.last_voiced_wall = capture_wall

    def _partial(self, newest_capture_wall):
        audio = np.concatenate(self.seg)
        text, infer = self.asr.transcribe(audio, final=False, context=self.context)
        self.new_audio = 0.0
        return {
            "type": "partial",
            "text": text,
            "latency": time.monotonic() - newest_capture_wall,
            "infer_time": infer,
            "audio_dur": len(audio) / 16000,
        }

    def _finalize(self, forced):
        if self.voiced < self.cfg.min_speech:
            self._reset_segment()
            return [{"type": "discard"}]
        # Trim trailing silence (keep 0.2 s) so we do not decode useless audio.
        keep = min(len(self.seg), self.last_voiced_idx + 1 + round(0.2 / BLOCK_SEC))
        audio = np.concatenate(self.seg[:keep])
        text, infer = self.asr.transcribe(audio, final=True, context=self.context)
        event = {
            "type": "final",
            "text": text,
            "start": round(self.seg_start, 2),
            "end": round(self.seg_start + keep * BLOCK_SEC, 2),
            "latency": time.monotonic() - self.last_voiced_wall,
            "infer_time": infer,
            "audio_dur": len(audio) / 16000,
            "forced": forced,
        }
        if text:
            self.context = (self.context + " " + text)[-self.cfg.context_chars:].strip()
        was_speaking = forced
        self._reset_segment()
        if was_speaking:
            # Long utterance cut while the speaker is still talking: keep listening.
            self.in_speech = True
            self.seg_start = self.audio_time
        return [event]


def run_stream(source, recognizer, emit, stop_event: threading.Event):
    """Run capture and recognition concurrently.

    A reader thread pulls blocks from the audio source into a queue, so audio is
    never dropped while Whisper is busy. This thread consumes the queue.
    """
    q = queue.Queue()
    reader_done = threading.Event()
    reader_error = []

    def reader():
        try:
            for block in source.blocks():
                if stop_event.is_set():
                    break
                q.put((block, time.monotonic()))
        except Exception as e:  # surface capture errors to the UI
            reader_error.append(e)
        finally:
            reader_done.set()

    t = threading.Thread(target=reader, daemon=True)
    t.start()
    while not stop_event.is_set():
        try:
            block, wall = q.get(timeout=0.1)
        except queue.Empty:
            if reader_done.is_set():
                break
            continue
        for ev in recognizer.process_block(block, wall, more_pending=not q.empty()):
            ev["queue"] = q.qsize()
            emit(ev)
    # Process what is still buffered (e.g. file sources at end), then flush.
    if not stop_event.is_set():
        while not q.empty():
            block, wall = q.get()
            for ev in recognizer.process_block(block, wall, more_pending=True):
                emit(ev)
    for ev in recognizer.flush():
        emit(ev)
    source.close()
    if reader_error:
        raise reader_error[0]
