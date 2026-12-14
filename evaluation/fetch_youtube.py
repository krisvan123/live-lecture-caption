"""Download test clips from YouTube for the evaluation (audio + draft reference).

    python -m evaluation.fetch_youtube                       # example lecture, 3 clips x 2 min
    python -m evaluation.fetch_youtube --clips 5 --length 90
    python -m evaluation.fetch_youtube --url URL --segments "1:00-3:00,10:30-12:00"

For every clip it writes, in --out (default data/baseline):
    clipNN.wav          16 kHz mono audio
    clipNN_draft.txt    YouTube subtitles for that part (DRAFT, not a valid reference)
    sources.csv         video title, URL and time range of each clip (cite it in the report)

IMPORTANT: the draft comes from YouTube's own captions (often automatic speech
recognition). Listen to the clip, correct the text, then save it as clipNN.txt.
evaluation.evaluate only reads clipNN.txt, so uncorrected drafts are never scored.
"""
import argparse
import csv
import json
import re
import tempfile
import wave
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

SR = 16000
EXAMPLE_URL = "https://www.youtube.com/watch?v=UYp32dGr5X8"  # Kuliah AI #01 (Bahasa Indonesia)


def to_sec(t: str) -> float:
    sec = 0.0
    for part in t.strip().split(":"):
        sec = sec * 60 + float(part)
    return sec


def fmt(sec: float) -> str:
    return f"{int(sec // 60)}:{sec % 60:04.1f}"


def write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def caption_words(json3_path):
    """(time_sec, word) pairs from a YouTube json3 subtitle file."""
    data = json.loads(Path(json3_path).read_text(encoding="utf-8"))
    words = []
    for ev in data.get("events", []):
        segs = ev.get("segs")
        if not segs or "tStartMs" not in ev:
            continue
        start = ev["tStartMs"]
        dur = ev.get("dDurationMs", 0)
        timed = any("tOffsetMs" in s for s in segs)
        if timed:  # automatic captions: every piece has its own offset
            for s in segs:
                for w in s.get("utf8", "").split():
                    words.append(((start + s.get("tOffsetMs", 0)) / 1000, w))
        else:      # manual captions: spread the words over the event duration
            toks = " ".join(s.get("utf8", "") for s in segs).split()
            for i, w in enumerate(toks):
                words.append(((start + dur * i / max(len(toks), 1)) / 1000, w))
    words.sort(key=lambda x: x[0])
    return words


def auto_segments(duration, n, length, skip=30.0):
    """n segments spread evenly over the video, skipping the intro and outro."""
    usable = duration - 2 * skip
    if usable < length:
        return [(0.0, min(duration, length))]
    n = max(1, min(n, int(usable // length)))
    gap = (usable - n * length) / n
    return [(skip + gap / 2 + i * (length + gap), skip + gap / 2 + i * (length + gap) + length)
            for i in range(n)]


def download(url, workdir, lang):
    import yt_dlp
    opts = {
        "format": "bestaudio/best",
        "outtmpl": str(Path(workdir) / "audio.%(ext)s"),
        "writesubtitles": True,
        "writeautomaticsub": True,
        "subtitleslangs": [lang],
        "subtitlesformat": "json3",
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
    }
    with yt_dlp.YoutubeDL(opts) as ydl:
        info = ydl.extract_info(url, download=True)
    audio = next(p for p in Path(workdir).iterdir()
                 if p.name.startswith("audio.") and not p.name.endswith(".json3"))
    subs = next(Path(workdir).glob("*.json3"), None)
    return info, audio, subs


def next_index(out: Path) -> int:
    nums = [int(m.group(1)) for p in out.glob("clip*.wav")
            if (m := re.match(r"clip(\d+)", p.stem))]
    return max(nums, default=0) + 1


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--url", action="append", help="YouTube URL (can repeat). Default: example lecture")
    p.add_argument("--out", type=Path, default=Path("data/baseline"))
    p.add_argument("--clips", type=int, default=3, help="clips per video (auto segments)")
    p.add_argument("--length", type=float, default=120, help="seconds per clip (auto segments)")
    p.add_argument("--segments", help='manual time ranges, e.g. "1:00-3:00,5:00-7:00"')
    p.add_argument("--lang", default="id", help="subtitle language")
    a = p.parse_args()

    a.out.mkdir(parents=True, exist_ok=True)
    idx = next_index(a.out)
    src_csv = a.out / "sources.csv"
    new_csv = not src_csv.exists()

    with open(src_csv, "a", newline="", encoding="utf-8") as fcsv:
        log = csv.writer(fcsv)
        if new_csv:
            log.writerow(["clip", "title", "url", "start", "end", "draft_source"])
        for url in a.url or [EXAMPLE_URL]:
            with tempfile.TemporaryDirectory() as tmp:
                print(f"Downloading {url} ...")
                info, audio_file, subs = download(url, tmp, a.lang)
                audio = decode_audio(str(audio_file), sampling_rate=SR)
                duration = len(audio) / SR
                words = caption_words(subs) if subs else []
                kind = ("automatic" if subs and lang_is_auto(info, a.lang) else "manual") if subs else "none"
                print(f"  '{info.get('title')}'  {fmt(duration)}  subtitles: {kind}")

                if a.segments:
                    segs = [tuple(to_sec(x) for x in r.split("-")) for r in a.segments.split(",")]
                else:
                    segs = auto_segments(duration, a.clips, a.length)

                for start, end in segs:
                    end = min(end, duration)
                    if end - start < 5:
                        print(f"  ! skipped {fmt(start)}-{fmt(end)} (outside the video)")
                        continue
                    name = f"clip{idx:02d}"
                    write_wav(a.out / f"{name}.wav", audio[int(start * SR):int(end * SR)])
                    text = " ".join(w for t, w in words if start <= t < end)
                    (a.out / f"{name}_draft.txt").write_text(text + "\n", encoding="utf-8")
                    log.writerow([name, info.get("title"), url, fmt(start), fmt(end), kind])
                    print(f"  {name}.wav  {fmt(start)}-{fmt(end)}  draft: {len(text.split())} words")
                    idx += 1

    print(f"\nDone -> {a.out}\nNext: listen to each clip, correct clipNN_draft.txt, "
          f"save it as clipNN.txt, then run python -m evaluation.evaluate data")


def lang_is_auto(info, lang):
    return lang not in (info.get("subtitles") or {})


if __name__ == "__main__":
    main()
