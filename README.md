# Live Lecture Caption

Real-time captions for students attending **streaming (remote) lectures**, built with a
**local** Whisper model. The audio of the online class (Zoom/Teams) is captured
directly from the laptop, transcribed while the lecturer is still speaking, and shown
as live captions that can be scrolled back and saved as notes.

Final project for **COMP6822001 – Speech Recognition**, BINUS University.

- Runs fully on the user's computer: no external speech recognition API.
- Partial captions update about every second; sentences become final after a short pause.
- Shows latency and real-time factor live, and logs them for evaluation.

## How it works

```mermaid
flowchart LR
    A[Audio source<br>loopback / mic / file] -->|96 ms blocks, 16 kHz| B[Queue]
    B --> C[VAD<br>Silero or energy]
    C -->|speech| D[Utterance buffer]
    D -->|every ~1 s| E[Whisper greedy<br>PARTIAL]
    D -->|pause or 15 s max| F[Whisper beam 5<br>FINAL]
    E --> G[WebSocket]
    F --> G
    G --> H[Browser UI<br>captions + latency]
    F --> I[transcripts/*.txt + events.csv]
```

Whisper is not a streaming model, so the app makes it stream by **re-decoding the
growing utterance buffer** every `partial_interval` seconds (fast greedy decoding,
the text may still change). When the speaker pauses, the utterance is decoded once
more with beam search and committed as **final** text. The previous final text is
given to Whisper as a prompt, so the next sentence keeps context. A reader thread
fills a queue so no audio is lost while the model is busy; if the model falls
behind, partial decodes are skipped until it catches up.

Extra steps that make the captions usable in a real lecture:

- **Stable partials (local agreement):** a word is locked once two consecutive partial
  decodes agree on it. Locked words stay put on screen (darker); only the tail after
  them (grey, italic) can still change. This reduces flickering text.
- **Bounded latency on long sentences:** every partial re-decodes the whole utterance,
  so cost grows with its length. After 8 s the utterance ends at the next short pause
  (0.25 s instead of 0.7 s); 15 s is a hard limit. The partial interval also adapts:
  it is at least 1.5 × the last partial inference time, so slow hardware does not
  fall further behind.
- **Hallucination filter:** Whisper sometimes outputs text that was never spoken
  (e.g. "Terima kasih telah menonton") or loops on repeated words. Those outputs are
  removed or collapsed (`app/textfilter.py`).

| Metric | Meaning |
|---|---|
| Partial latency | newest captured audio → partial caption on screen |
| Final latency | end of speech → final caption (includes the 0.7 s pause used to detect the end) |
| Real-time factor (RTF) | inference time ÷ audio duration decoded (< 1 = faster than real time) |
| WER / CER | (substitutions + deletions + insertions) ÷ reference words / characters |

## Setup

Python 3.10+ recommended.

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
```

The Whisper model is downloaded once on the first run, then works offline.
An NVIDIA GPU is used automatically when the CUDA 12 libraries are available;
otherwise the model runs on CPU with int8 quantisation. On Windows the libraries can be
installed into the venv (no system-wide CUDA needed, the app finds them by itself):

```bash
pip install nvidia-cublas-cu12 "nvidia-cudnn-cu12==9.*"
```

If a GPU is found but the libraries are missing, the app prints a warning and falls
back to CPU. Use `--device cpu` or `--device cuda` to force one.

## Run the app

```bash
python server.py --model small
# then open http://localhost:8000
```

Useful options:

| Option | Default | |
|---|---|---|
| `--model` | `small` | `tiny`, `base`, `small`, `medium`, `large-v3-turbo` (bigger = more accurate, slower) |
| `--language` | `id` | `id`, `en`, or `auto` |
| `--vad` | `silero` | `silero` (neural, robust to noise) or `energy` (simple threshold) |
| `--vocab-file` | – | course terms to bias recognition, e.g. `vocab/intelligent_systems.txt` (keep it under ~50 words: Whisper's prompt is limited to ~224 tokens and also holds the previous sentence) |
| `--partial-interval` | `1.0` | seconds of new audio between partial updates |
| `--endpoint-silence` | `0.7` | pause length that ends a sentence |

The model and language can also be changed in the app's side panel (when not captioning).

Audio sources in the UI:

- **Loopback** – captures what the laptop is playing (the online class). Windows and Linux.
  On macOS, install a virtual device such as BlackHole and use the mic source instead.
- **Mikrofon** – the microphone.
- **File demo** – plays an audio file from `samples/` at real-time speed (demos and
  user-testing sessions with a recorded lecture).

Each session is saved in `transcripts/`: the transcript (`.txt`) and every partial/final
event with its latency (`_events.csv`).

## Evaluation

Put audio clips with a **manually written** reference transcript in one folder per
experiment condition:

```
data/
  baseline/     clip01.wav  clip01.txt
  zoom_audio/   clip01.wav  clip01.txt
  noise_10db/   ...
```

Test clips can also be taken from a YouTube lecture. This downloads the audio, cuts it
into clips and saves YouTube's subtitles for each clip as a **draft** reference
(`clipNN_draft.txt`). Correct the draft while listening and save it as `clipNN.txt`;
only `clipNN.txt` is scored. `sources.csv` records the video and time range of each clip.

```bash
python -m evaluation.fetch_youtube                                   # example lecture, 3 x 2 min
python -m evaluation.fetch_youtube --url URL --clips 5 --length 90
python -m evaluation.fetch_youtube --url URL --segments "1:00-3:00,10:30-12:00"
```

```bash
# streamed at real-time speed through the same recognizer as the app
python -m evaluation.evaluate data --model small --tag small

# also compare with decoding each whole file at once (non-streaming upper bound)
python -m evaluation.evaluate data --model small --offline

# create a noisy condition from real recorded classroom noise
python -m evaluation.add_noise data/baseline data/noise_10db --noise kelas.wav --snr 10
```

Results are written to `evaluation/results/<timestamp>/`: `summary.csv` (per condition),
`clips.csv` (per clip) and `alignments.txt` (word-level alignment for error analysis).

## Tests

```bash
python -m pytest -q
```

The tests use a dummy model, so they run without downloading Whisper.
`python server.py --fake` also starts the UI with the dummy model.

## Project structure

```
app/
  audio_sources.py   loopback / mic / file capture -> 16 kHz blocks
  vad.py             Silero and energy-based voice activity detection
  transcriber.py     local faster-whisper inference
  textfilter.py      hallucination / repetition clean-up
  streaming.py       partial/final streaming logic + latency measurement
  config.py          audio format and streaming parameters
server.py            Flask + WebSocket web app
templates/, static/  browser UI
evaluation/          WER/CER, latency, RTF experiments, noise mixing, YouTube clips
vocab/               domain vocabulary prompts
docs/                AI usage log
tests/
```
