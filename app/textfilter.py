"""Clean-up of Whisper output.

Whisper was trained on internet video subtitles, so on silence, music or noise it
sometimes "hallucinates" text that was never spoken (typical YouTube endings), or
gets stuck repeating the same words. These helpers remove those cases.
"""
import re
import string

_PUNCT = str.maketrans({c: " " for c in string.punctuation})

# Whole-output phrases that are almost always hallucinations in a lecture.
# (A bare "terima kasih" is NOT listed: lecturers really say it.)
HALLUCINATIONS = {
    "terima kasih telah menonton",
    "terima kasih sudah menonton",
    "terima kasih telah menyaksikan",
    "terima kasih sudah menyaksikan",
    "sampai jumpa di video berikutnya",
    "sampai jumpa di video selanjutnya",
    "jangan lupa like comment dan subscribe",
    "jangan lupa subscribe",
    "thank you for watching",
    "thanks for watching",
    "please subscribe",
    "subtitles by the amara org community",
}


def norm_word(w: str) -> str:
    return w.lower().translate(_PUNCT).strip()


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().translate(_PUNCT)).strip()


def collapse_repeats(text: str, max_n: int = 4, min_repeats: int = 3) -> str:
    """'ya ya ya ya ya' -> 'ya'; 'oke jadi oke jadi oke jadi' -> 'oke jadi'.

    Only collapses an n-gram repeated `min_repeats`+ times in a row, so normal
    speech like 'sangat sangat penting' is kept.
    """
    words = text.split()
    changed = True
    while changed:
        changed = False
        for n in range(1, max_n + 1):
            i = 0
            while i + n * min_repeats <= len(words):
                gram = [norm_word(w) for w in words[i:i + n]]
                reps = 1
                while words[i + reps * n:i + (reps + 1) * n] and \
                        [norm_word(w) for w in words[i + reps * n:i + (reps + 1) * n]] == gram:
                    reps += 1
                if reps >= min_repeats:
                    del words[i + n:i + reps * n]
                    changed = True
                i += 1
    return " ".join(words)


def clean(text: str) -> str:
    text = collapse_repeats(text.strip())
    n = normalize(text)
    if not n or n in HALLUCINATIONS or n.startswith(("subtitle", "subtitles", "teks oleh")):
        return ""
    return text
