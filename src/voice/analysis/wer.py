"""Normalized WER/CER scoring and phonological feature attribution."""

from __future__ import annotations

import re
from typing import Sequence

import jiwer

from voice.types import WordErrorDetail

_PUNCT_RE = re.compile(r"[^\w\s']", re.UNICODE)
_MULTI_SPACE_RE = re.compile(r"\s+")

_DIGIT_TO_WORD: dict[str, str] = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
    "10": "ten",
    "13": "thirteen",
    "15": "fifteen",
    "16": "sixteen",
    "30": "thirty",
    "50": "fifty",
    "60": "sixty",
}

_NUMERAL_WORDS = frozenset(
    {
        "zero",
        "one",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "eleven",
        "twelve",
        "thirteen",
        "thirteenth",
        "fourteen",
        "fifteen",
        "sixteen",
        "sixth",
        "third",
        "thirty",
        "fifty",
        "sixty",
    }
)

_VOWELS = frozenset("aeiouy")
_S_ONSET_RE = re.compile(r"^s[bcdfghjklmnpqrtvwxz]")
_DENTAL_RE = re.compile(r"th")


def normalize_text(text: str, normalize_numerals: bool = True) -> str:
    """Applies deterministic normalization prior to WER/CER alignment.

    Args:
        text: Raw reference or hypothesis transcript.
        normalize_numerals: If True, converts standalone digits ('6' -> 'six') to
            avoid penalizing formatting differences across ASR engines.

    Returns:
        Lowercased, punctuation-stripped, whitespace-normalized string.
    """
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    cleaned = cleaned.replace("'", "")
    tokens = _MULTI_SPACE_RE.sub(" ", cleaned).strip().split()
    if normalize_numerals:
        tokens = [_DIGIT_TO_WORD.get(tok, tok) for tok in tokens]
    return " ".join(tokens)


def word_has_coda_cluster(word: str) -> bool:
    """Returns True if an English orthographic word ends in a consonant cluster.

    Captures final CC/CCC codas such as 'things', 'spoons', 'slabs', 'bags', 'kids',
    'six' (/ks/), 'ask', 'drafts', 'logs', 'flights', 'tests', 'scripts', 'receipts'.
    """
    w = re.sub(r"[^a-z]", "", word.lower())
    if len(w) < 3:
        return False
    if w.endswith("x"):  # /ks/ coda cluster (six, tax, box)
        return True
    if w.endswith(("ng", "ck", "sh", "ch", "th", "gh", "ph", "ll", "ss", "ff", "zz")):
        return False
    return w[-1] not in _VOWELS and w[-2] not in _VOWELS


def word_has_dental_fricative(word: str) -> bool:
    """Returns True if word contains English dental fricative digraph 'th'."""
    w = re.sub(r"[^a-z]", "", word.lower())
    # Exclude non-dental proper nouns / 'thomas' / 'lighthouse' edge cases if needed.
    return bool(_DENTAL_RE.search(w)) and w not in {"thomas", "thailand", "thai"}


def word_has_s_onset_cluster(word: str) -> bool:
    """Returns True if word begins with /s/ + consonant onset cluster (stella, spoons, store)."""
    w = re.sub(r"[^a-z]", "", word.lower())
    return bool(_S_ONSET_RE.match(w)) and not w.startswith("sh")


def annotate_word(ref_word: str, hyp_word: str, op: str) -> WordErrorDetail:
    """Attaches phonological feature flags to one aligned word pair."""
    probe = ref_word or hyp_word
    return WordErrorDetail(
        ref_word=ref_word,
        hyp_word=hyp_word,
        op=op,
        has_coda_cluster=word_has_coda_cluster(probe),
        has_dental_fricative=word_has_dental_fricative(probe),
        has_s_onset_cluster=word_has_s_onset_cluster(probe),
        is_numeral_or_quantity=probe.lower() in _NUMERAL_WORDS,
    )


def score_transcript(
    reference: str,
    hypothesis: str,
    normalize_numerals: bool = True,
) -> dict[str, object]:
    """Computes WER, CER, accuracy, edit counts, and word-level phonological errors."""
    ref_norm = normalize_text(reference, normalize_numerals=normalize_numerals)
    hyp_norm = normalize_text(hypothesis, normalize_numerals=normalize_numerals)
    if not ref_norm:
        raise ValueError("Reference text is empty after normalization.")

    out = jiwer.process_words(ref_norm, hyp_norm)
    cer = float(jiwer.cer(ref_norm, hyp_norm))
    wer = float(out.wer)
    accuracy_pct = max(0.0, (1.0 - wer) * 100.0)

    ref_words = ref_norm.split()
    hyp_words = hyp_norm.split()
    details: list[WordErrorDetail] = []
    wrong_words: list[str] = []

    for chunk in out.alignments[0]:
        if chunk.type == "equal":
            for r_idx, h_idx in zip(
                range(chunk.ref_start_idx, chunk.ref_end_idx),
                range(chunk.hyp_start_idx, chunk.hyp_end_idx),
            ):
                details.append(
                    annotate_word(ref_words[r_idx], hyp_words[h_idx], "equal")
                )
        elif chunk.type == "substitute":
            r_slice = ref_words[chunk.ref_start_idx : chunk.ref_end_idx]
            h_slice = hyp_words[chunk.hyp_start_idx : chunk.hyp_end_idx]
            for i in range(max(len(r_slice), len(h_slice))):
                rw = r_slice[i] if i < len(r_slice) else ""
                hw = h_slice[i] if i < len(h_slice) else ""
                if rw:
                    wrong_words.append(rw)
                details.append(annotate_word(rw, hw, "substitute"))
        elif chunk.type == "delete":
            for r_idx in range(chunk.ref_start_idx, chunk.ref_end_idx):
                rw = ref_words[r_idx]
                wrong_words.append(rw)
                details.append(annotate_word(rw, "", "delete"))
        elif chunk.type == "insert":
            for h_idx in range(chunk.hyp_start_idx, chunk.hyp_end_idx):
                details.append(annotate_word("", hyp_words[h_idx], "insert"))

    return {
        "ref_norm": ref_norm,
        "hyp_norm": hyp_norm,
        "wer": wer,
        "cer": cer,
        "accuracy_pct": accuracy_pct,
        "substitutions": int(out.substitutions),
        "deletions": int(out.deletions),
        "insertions": int(out.insertions),
        "num_ref_words": len(ref_words),
        "wrong_words": tuple(wrong_words),
        "word_details": details,
    }


def summarize_phonological_error_profile(
    wrong_word_lists: Sequence[Sequence[str]],
) -> dict[str, float]:
    """Computes normalized phonological feature error shares across utterances."""
    counts = {
        "coda_cluster": 0.0,
        "dental_fricative": 0.0,
        "s_onset_cluster": 0.0,
        "other": 0.0,
    }
    for words in wrong_word_lists:
        for word in words:
            matched = False
            if word_has_coda_cluster(word):
                counts["coda_cluster"] += 1.0
                matched = True
            if word_has_dental_fricative(word):
                counts["dental_fricative"] += 1.0
                matched = True
            if word_has_s_onset_cluster(word):
                counts["s_onset_cluster"] += 1.0
                matched = True
            if not matched:
                counts["other"] += 1.0
    total = sum(counts.values())
    if total <= 0:
        return {k: 0.25 for k in counts}
    return {k: v / total for k, v in counts.items()}
