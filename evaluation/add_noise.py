"""Create a noisy copy of a clean condition folder at a chosen SNR (signal-to-noise ratio).

Example: mix real classroom noise you recorded into every clip of data/baseline:

    python -m evaluation.add_noise data/baseline data/noise_10db --noise kelas_ramai.wav --snr 10

Lower SNR = louder noise (20 dB mild, 10 dB noticeable, 5 dB heavy, 0 dB equal loudness).
Reference .txt files are copied unchanged, because the spoken words are the same.
"""
import argparse
import shutil
import wave
from pathlib import Path

import numpy as np
from faster_whisper import decode_audio

SR = 16000


def write_wav(path, audio):
    pcm = (np.clip(audio, -1, 1) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(SR)
        w.writeframes(pcm.tobytes())


def mix(clean, noise, snr_db):
    reps = int(np.ceil(len(clean) / len(noise)))
    noise = np.tile(noise, reps)[:len(clean)]
    p_clean = np.mean(clean ** 2) + 1e-12
    p_noise = np.mean(noise ** 2) + 1e-12
    gain = np.sqrt(p_clean / (p_noise * 10 ** (snr_db / 10)))
    return clean + gain * noise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("src", type=Path)
    p.add_argument("dst", type=Path)
    p.add_argument("--noise", type=Path, required=True)
    p.add_argument("--snr", type=float, default=10)
    a = p.parse_args()
    noise = decode_audio(str(a.noise), sampling_rate=SR)
    a.dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(a.src.iterdir()):
        if f.suffix.lower() == ".txt":
            shutil.copy(f, a.dst / f.name)
        elif f.suffix.lower() in {".wav", ".mp3", ".m4a", ".flac", ".ogg"}:
            write_wav(a.dst / (f.stem + ".wav"), mix(decode_audio(str(f), sampling_rate=SR), noise, a.snr))
            print("mixed", f.name)


if __name__ == "__main__":
    main()
