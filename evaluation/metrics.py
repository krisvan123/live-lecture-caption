"""Accuracy metrics.

WER = (S + D + I) / N
  S = substituted words, D = deleted words, I = inserted words,
  N = number of words in the reference (ground-truth) transcript.
CER is the same at character level (useful for Indonesian affixes like
"di-", "-kan", where one wrong letter makes a whole word wrong).
"""
import re
import string

import jiwer


def normalize(text: str) -> str:
    """Lowercase, remove punctuation, collapse spaces, so that formatting
    differences (capital letters, commas) are not counted as recognition errors."""
    text = text.lower()
    text = text.translate(str.maketrans({c: " " for c in string.punctuation}))
    return re.sub(r"\s+", " ", text).strip()


def score(reference: str, hypothesis: str) -> dict:
    ref, hyp = normalize(reference), normalize(hypothesis)
    if not ref:
        raise ValueError("Reference transcript is empty")
    out = jiwer.process_words(ref, hyp or "<empty>")
    return {
        "wer": out.wer,
        "cer": jiwer.cer(ref, hyp or "<empty>"),
        "substitutions": out.substitutions,
        "deletions": out.deletions,
        "insertions": out.insertions,
        "ref_words": len(ref.split()),
        "alignment": jiwer.visualize_alignment(out, show_measures=False),
    }
