"""Technical evaluation: WER/CER + latency + real-time factor per experiment condition.

Data layout (one folder per condition, audio + reference transcript with same name):

    data/
      baseline/        lecture01.wav  lecture01.txt   (clean audio)
      noise/           lecture01.wav  lecture01.txt   (same speech + classroom noise)
      zoom/            ...                            (audio recorded from Zoom/Teams)

Run (from the project root):

    python -m evaluation.evaluate data --model small
    python -m evaluation.evaluate data --model small --offline     # + non-streaming comparison
    python -m evaluation.evaluate data --model small --fast        # WER only, no real-time pacing

By default every clip is streamed at REAL-TIME speed through exactly the same
StreamingRecognizer used by the app, so the latency numbers match what a user
experiences. Results go to evaluation/results/<timestamp>/.
"""
import argparse
import csv
import json
import statistics
import threading
from datetime import datetime
from pathlib import Path

from app.audio_sources import FileSource
from app.config import StreamConfig
from app.streaming import StreamingRecognizer, run_stream
from app.transcriber import FakeTranscriber, WhisperTranscriber
from app.vad import make_vad
from evaluation.metrics import score

AUDIO_EXT = {".wav", ".mp3", ".m4a", ".flac", ".ogg"}


def pct(values, q):
    if not values:
        return None
    values = sorted(values)
    return values[min(len(values) - 1, int(round(q * (len(values) - 1))))]


def mean(values):
    return statistics.fmean(values) if values else None


def find_clips(data_dir: Path):
    for cond in sorted(p for p in data_dir.iterdir() if p.is_dir()):
        for audio in sorted(p for p in cond.iterdir() if p.suffix.lower() in AUDIO_EXT):
            ref = audio.with_suffix(".txt")
            if ref.exists():
                yield cond.name, audio, ref.read_text(encoding="utf-8")
            else:
                print(f"  ! skipped {audio} (no {ref.name})")


def stream_clip(asr, args, audio_path):
    source = FileSource(audio_path, realtime=not args.fast)
    cfg = StreamConfig(partial_interval=args.partial_interval,
                       endpoint_silence=args.endpoint_silence)
    events = []
    run_stream(source, StreamingRecognizer(asr, make_vad(args.vad), cfg),
               events.append, threading.Event())
    return source.duration, events


def main():
    p = argparse.ArgumentParser()
    p.add_argument("data_dir", type=Path)
    p.add_argument("--model", default="small")
    p.add_argument("--device", default="auto")
    p.add_argument("--compute-type", default="auto")
    p.add_argument("--language", default="id")
    p.add_argument("--vad", default="silero", choices=["silero", "energy"])
    p.add_argument("--vocab-file")
    p.add_argument("--partial-interval", type=float, default=StreamConfig.partial_interval)
    p.add_argument("--endpoint-silence", type=float, default=StreamConfig.endpoint_silence)
    p.add_argument("--offline", action="store_true", help="also decode each whole file at once")
    p.add_argument("--fast", action="store_true", help="no real-time pacing (latency not valid)")
    p.add_argument("--tag", default="", help="label added to the results folder name")
    p.add_argument("--fake", action="store_true", help="dev only: dummy model")
    args = p.parse_args()

    vocab = Path(args.vocab_file).read_text(encoding="utf-8").replace("\n", ", ") \
        if args.vocab_file else ""
    asr = FakeTranscriber() if args.fake else WhisperTranscriber(
        args.model, args.device, args.compute_type, args.language, vocab)
    print(f"Model: {asr.describe()}")

    name = datetime.now().strftime("%Y%m%d_%H%M%S") + (f"_{args.tag}" if args.tag else "")
    out_dir = Path(__file__).parent / "results" / name
    out_dir.mkdir(parents=True)
    (out_dir / "config.json").write_text(json.dumps(
        {**{k: str(v) for k, v in vars(args).items()}, "model_desc": asr.describe()}, indent=2))

    rows, align_log = [], []
    for cond, audio, ref in find_clips(args.data_dir):
        print(f"[{cond}] {audio.name} ...", flush=True)
        duration, events = stream_clip(asr, args, audio)
        finals = [e for e in events if e["type"] == "final" and e["text"]]
        partials = [e for e in events if e["type"] == "partial"]
        decoded = [e for e in events if e["type"] in ("partial", "final")]
        hyp = " ".join(e["text"] for e in finals)
        s = score(ref, hyp)
        p_lat = [e["latency"] for e in partials]
        f_lat = [e["latency"] for e in finals]
        row = {
            "condition": cond, "clip": audio.name, "duration_s": round(duration, 2),
            "wer": round(s["wer"], 4), "cer": round(s["cer"], 4),
            "S": s["substitutions"], "D": s["deletions"], "I": s["insertions"],
            "ref_words": s["ref_words"],
            "partial_latency_mean": mean(p_lat), "partial_latency_p90": pct(p_lat, 0.9),
            "final_latency_mean": mean(f_lat), "final_latency_p90": pct(f_lat, 0.9),
            "rtf": sum(e["infer_time"] for e in decoded) / max(1e-9, sum(e["audio_dur"] for e in decoded)),
            "n_partials": len(partials), "n_finals": len(finals),
        }
        if args.fast:  # latencies are meaningless without real-time pacing
            for k in ("partial_latency_mean", "partial_latency_p90",
                      "final_latency_mean", "final_latency_p90"):
                row[k] = None
        align_log.append(f"===== [{cond}] {audio.name}  WER={s['wer']:.3f}\n{s['alignment']}")
        if args.offline and not args.fake:
            text, t = asr.transcribe(FileSource(audio, realtime=False).audio, final=True)
            o = score(ref, text)
            row.update(offline_wer=round(o["wer"], 4), offline_cer=round(o["cer"], 4),
                       offline_rtf=round(t / duration, 4))
            align_log.append(f"----- offline  WER={o['wer']:.3f}\n{o['alignment']}")
        rows.append(row)
        print(f"   WER={row['wer']:.3f}  CER={row['cer']:.3f}  RTF={row['rtf']:.2f}")

    if not rows:
        print("No clips found. See the docstring for the expected folder layout.")
        return

    fields = list(dict.fromkeys(k for r in rows for k in r))
    with open(out_dir / "clips.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)

    # Corpus-level WER per condition = total errors / total reference words
    # (more correct than averaging per-clip WER when clips differ in length).
    summary = []
    for cond in dict.fromkeys(r["condition"] for r in rows):
        rs = [r for r in rows if r["condition"] == cond]
        n = sum(r["ref_words"] for r in rs)
        errs = sum(r["S"] + r["D"] + r["I"] for r in rs)
        agg = lambda k: mean([r[k] for r in rs if r.get(k) is not None])
        summary.append({
            "condition": cond, "clips": len(rs), "ref_words": n,
            "wer": round(errs / n, 4), "cer_mean": round(agg("cer"), 4),
            "partial_latency_mean": agg("partial_latency_mean"),
            "final_latency_mean": agg("final_latency_mean"),
            "rtf_mean": agg("rtf"),
            "offline_wer_mean": agg("offline_wer"),
        })
    with open(out_dir / "summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0]))
        w.writeheader()
        w.writerows(summary)
    (out_dir / "alignments.txt").write_text("\n\n".join(align_log), encoding="utf-8")

    print("\nSummary")
    for s in summary:
        lat = s["partial_latency_mean"]
        print(f"  {s['condition']:<15} WER={s['wer']:.3f}  "
              f"partial latency={'n/a' if lat is None else f'{lat:.2f}s'}  RTF={s['rtf_mean']:.2f}")
    print(f"\nSaved to {out_dir}")


if __name__ == "__main__":
    main()
