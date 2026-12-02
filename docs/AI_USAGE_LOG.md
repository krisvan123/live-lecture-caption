# AI Usage Log

Required by the final project guidelines (section 21.2). Keep adding a row every time AI
is used for something material, and fill in the verification column with what you
actually tested, measured or changed.

| No. | Date | AI Tool | Purpose | Prompt/Instruction Summary | Output Used | Student Verification |
|---|---|---|---|---|---|---|
| 1 | 2026-12-03 | Claude (LLM) | Understanding the assignment, choosing the problem | Asked to summarise the brief and suggest real-world problems | Chose "live captions for streaming-class students" from the suggestions | _to fill: e.g. confirmed the problem by asking N classmates_ |
| 2 | 2026-12-03 | Claude (LLM) | Initial implementation | Asked for a real-time local ASR app (faster-whisper, VAD, Flask + WebSocket UI) and an evaluation script | Initial version of `app/`, `server.py`, `static/`, `templates/`, `evaluation/`, `tests/` | _to fill: tested on my laptop with loopback/mic, measured latency, what I changed_ |
| 3 | 2026-12-03 | Claude (LLM) | Improve caption stability and latency | Asked to fix known weaknesses: flickering partials, latency growth on long sentences, hallucinations, no settings in UI | Local agreement, soft endpoint + adaptive partial interval, hallucination filter, model/language selector | _to fill: compare before/after (flicker, latency) on real lectures_ |

## Notes on verification

Write down where the AI output was wrong or needed changes, and what you decided, e.g.
"chunk interval 1.0 s gave X s latency on my CPU, changed to Y because ...".
