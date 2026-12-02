"""Live Lecture Caption - local web app.

Run:   python server.py --model small
Open:  http://localhost:8000

Flask serves the page; a WebSocket (/ws) pushes partial/final captions and
latency stats to the browser while the recognizer runs in a background thread.
Everything runs on this computer; no audio is sent to any external service.
"""
import argparse
import csv
import json
import queue
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

from flask import Flask, Response, render_template
from flask_sock import Sock
from simple_websocket import ConnectionClosed

from app.audio_sources import FileSource, LoopbackSource, MicSource, list_sources
from app.config import StreamConfig
from app.streaming import StreamingRecognizer, run_stream
from app.transcriber import FakeTranscriber, WhisperTranscriber
from app.vad import make_vad

ROOT = Path(__file__).parent
SAMPLES_DIR = ROOT / "samples"
TRANSCRIPTS_DIR = ROOT / "transcripts"
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}

app = Flask(__name__)
sock = Sock(app)


class CaptionSession:
    """One captioning session at a time (single-user local app)."""

    def __init__(self, transcriber, vad_kind, cfg):
        self.asr = transcriber
        self.vad_kind = vad_kind
        self.cfg = cfg
        self.clients = set()
        self.lock = threading.Lock()
        self.thread = None
        self.stop_event = threading.Event()
        self.finals = []
        self.events = []
        self.source_name = ""
        self.started_at = None
        self._reset_stats()

    def _reset_stats(self):
        self.partial_lat = deque(maxlen=50)
        self.final_lat = deque(maxlen=50)
        self.infer_total = 0.0
        self.audio_total = 0.0

    @property
    def running(self):
        return self.thread is not None and self.thread.is_alive()

    # -- messaging --------------------------------------------------------
    def broadcast(self, msg):
        data = json.dumps(msg)
        with self.lock:
            for q in list(self.clients):
                q.put(data)

    def stats(self):
        avg = lambda d: round(sum(d) / len(d), 3) if d else None
        return {
            "type": "stats",
            "partial_latency_last": round(self.partial_lat[-1], 3) if self.partial_lat else None,
            "partial_latency_avg": avg(self.partial_lat),
            "final_latency_avg": avg(self.final_lat),
            "rtf": round(self.infer_total / self.audio_total, 3) if self.audio_total else None,
        }

    def on_event(self, ev):
        if ev["type"] == "discard":
            self.broadcast({"type": "partial", "text": ""})
            return
        self.events.append({"t": round(time.time() - self.started_at, 2), **ev})
        self.infer_total += ev["infer_time"]
        self.audio_total += ev["audio_dur"]
        if ev["type"] == "partial":
            self.partial_lat.append(ev["latency"])
        else:
            self.final_lat.append(ev["latency"])
            if ev["text"]:
                self.finals.append(ev)
        self.broadcast(ev)
        self.broadcast(self.stats())

    # -- control ------------------------------------------------------------
    def start(self, source_kind, sample=None):
        if self.running:
            return
        if source_kind == "loopback":
            source = LoopbackSource()
        elif source_kind == "mic":
            source = MicSource()
        elif source_kind == "file":
            path = (SAMPLES_DIR / Path(sample or "").name)
            if not path.is_file():
                raise FileNotFoundError(f"Sample not found: {sample}")
            source = FileSource(path, realtime=True)
        else:
            raise ValueError(source_kind)

        recognizer = StreamingRecognizer(self.asr, make_vad(self.vad_kind), self.cfg)
        self.finals, self.events = [], []
        self._reset_stats()
        self.source_name = source.name
        self.started_at = time.time()
        self.stop_event = threading.Event()

        def worker():
            self.broadcast({"type": "status", "running": True, "source": source.name})
            error = None
            try:
                run_stream(source, recognizer, self.on_event, self.stop_event)
            except Exception as e:
                error = str(e)
            saved = self.save()
            self.broadcast({"type": "status", "running": False, "error": error,
                            "saved": saved})

        self.thread = threading.Thread(target=worker, daemon=True)
        self.thread.start()

    def stop(self):
        self.stop_event.set()

    # -- output --------------------------------------------------------------
    def transcript_text(self):
        lines = []
        for f in self.finals:
            m, s = divmod(int(f["start"]), 60)
            lines.append(f"[{m:02d}:{s:02d}] {f['text']}")
        return "\n".join(lines) + "\n"

    def save(self):
        """Save transcript + per-event metrics (evidence for the report)."""
        if not self.events:
            return None
        TRANSCRIPTS_DIR.mkdir(exist_ok=True)
        stamp = datetime.fromtimestamp(self.started_at).strftime("%Y%m%d_%H%M%S")
        (TRANSCRIPTS_DIR / f"{stamp}.txt").write_text(self.transcript_text(), encoding="utf-8")
        fields = ["t", "type", "text", "latency", "infer_time", "audio_dur", "queue"]
        with open(TRANSCRIPTS_DIR / f"{stamp}_events.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
            w.writeheader()
            w.writerows(self.events)
        return f"transcripts/{stamp}.txt"


session = None


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/transcript.txt")
def transcript():
    return Response(session.transcript_text(), mimetype="text/plain",
                    headers={"Content-Disposition": "attachment; filename=transcript.txt"})


@sock.route("/ws")
def ws_handler(ws):
    outbox = queue.Queue()
    with session.lock:
        session.clients.add(outbox)
    samples = sorted(p.name for p in SAMPLES_DIR.glob("*") if p.suffix.lower() in AUDIO_EXT) \
        if SAMPLES_DIR.is_dir() else []
    ws.send(json.dumps({
        "type": "hello",
        "model": session.asr.describe(),
        "sources": list_sources() + (["file"] if samples else []),
        "samples": samples,
        "running": session.running,
        "finals": session.finals,
    }))
    try:
        while True:
            raw = ws.receive(timeout=0.05)
            if raw:
                msg = json.loads(raw)
                try:
                    if msg.get("action") == "start":
                        session.start(msg.get("source"), msg.get("sample"))
                    elif msg.get("action") == "stop":
                        session.stop()
                except Exception as e:
                    ws.send(json.dumps({"type": "status", "running": False, "error": str(e)}))
            while not outbox.empty():
                ws.send(outbox.get())
    except ConnectionClosed:
        pass
    finally:
        with session.lock:
            session.clients.discard(outbox)


def main():
    p = argparse.ArgumentParser(description="Live lecture captions with local Whisper")
    p.add_argument("--model", default="small", help="tiny | base | small | medium | large-v3 ...")
    p.add_argument("--device", default="auto", help="auto | cpu | cuda")
    p.add_argument("--compute-type", default="auto", help="auto | int8 | float16 | float32")
    p.add_argument("--language", default="id", help="id | en | auto")
    p.add_argument("--vad", default="silero", choices=["silero", "energy"])
    p.add_argument("--vocab-file", help="text file with course terms to bias recognition")
    p.add_argument("--partial-interval", type=float, default=StreamConfig.partial_interval)
    p.add_argument("--endpoint-silence", type=float, default=StreamConfig.endpoint_silence)
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--fake", action="store_true", help="dev only: dummy model to test the UI")
    args = p.parse_args()

    vocab = Path(args.vocab_file).read_text(encoding="utf-8") if args.vocab_file else ""
    if args.fake:
        asr = FakeTranscriber()
    else:
        print(f"Loading Whisper '{args.model}' (first run downloads the model)...")
        asr = WhisperTranscriber(args.model, args.device, args.compute_type,
                                 args.language, vocab.replace("\n", ", "))
    print(f"Model ready: {asr.describe()}")
    cfg = StreamConfig(partial_interval=args.partial_interval,
                       endpoint_silence=args.endpoint_silence)

    global session
    session = CaptionSession(asr, args.vad, cfg)
    print(f"Open http://localhost:{args.port}")
    app.run(host="127.0.0.1", port=args.port, threaded=True)


if __name__ == "__main__":
    main()
