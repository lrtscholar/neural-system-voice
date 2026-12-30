"""Exact WER/CER metrics and closed-loop TTS → Whisper accuracy verifier."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from .catalog import LatencyProfile, ModelSpec, STTModelSpec
from .chunker import ChunkBudget
from .engine import NeuralVoiceEngine
from .ssml import AccuracyOptions, normalize_input
from .stt_engine import NeuralSTTEngine

_PUNCT_STRIP_RE = re.compile(r"[^\w\s']")
_WS_COLLAPSE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class AccuracyMetrics:
    """Word/character error rate and structured word-level alignment diffs."""

    wer_pct: float
    cer_pct: float
    accuracy_pct: float
    substitutions: int
    deletions: int
    insertions: int
    ref_words: int
    hyp_words: int
    word_diffs: list[dict[str, str]]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def normalize_for_wer(text: str) -> list[str]:
    """Lowercase, strip punctuation, normalize hyphens, and split into word tokens."""
    if not text:
        return []
    cleaned = text.lower().replace("-", " ").replace("–", " ").replace("—", " ")
    cleaned = _PUNCT_STRIP_RE.sub("", cleaned)
    cleaned = _WS_COLLAPSE_RE.sub(" ", cleaned).strip()
    return cleaned.split(" ") if cleaned else []


def _levenshtein_align(
    ref: list[str],
    hyp: list[str],
) -> tuple[int, int, int, list[dict[str, str]]]:
    """Compute exact DP edit counts and word diff operations between ref and hyp."""
    n, m = len(ref), len(hyp)
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    bt = [[""] * (m + 1) for _ in range(n + 1)]

    for i in range(1, n + 1):
        dp[i][0] = i
        bt[i][0] = "del"
    for j in range(1, m + 1):
        dp[0][j] = j
        bt[0][j] = "ins"

    for i in range(1, n + 1):
        r = ref[i - 1]
        for j in range(1, m + 1):
            h = hyp[j - 1]
            if r == h:
                dp[i][j] = dp[i - 1][j - 1]
                bt[i][j] = "ok"
            else:
                sub = dp[i - 1][j - 1] + 1
                dele = dp[i - 1][j] + 1
                ins = dp[i][j - 1] + 1
                best = min(sub, dele, ins)
                dp[i][j] = best
                if best == sub:
                    bt[i][j] = "sub"
                elif best == dele:
                    bt[i][j] = "del"
                else:
                    bt[i][j] = "ins"

    subs = dels = inss = 0
    diffs: list[dict[str, str]] = []
    i, j = n, m
    while i > 0 or j > 0:
        op = bt[i][j]
        if op == "ok":
            i -= 1
            j -= 1
        elif op == "sub":
            subs += 1
            diffs.append({"op": "sub", "expected": ref[i - 1], "heard": hyp[j - 1]})
            i -= 1
            j -= 1
        elif op == "del":
            dels += 1
            diffs.append({"op": "del", "expected": ref[i - 1], "heard": ""})
            i -= 1
        else:
            inss += 1
            diffs.append({"op": "ins", "expected": "", "heard": hyp[j - 1]})
            j -= 1

    diffs.reverse()
    return subs, dels, inss, diffs


def _char_edit_distance(ref: str, hyp: str) -> int:
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_wer_cer(reference: str, hypothesis: str) -> AccuracyMetrics:
    """Compute exact Word Error Rate (WER) and Character Error Rate (CER)."""
    ref_words = normalize_for_wer(reference)
    hyp_words = normalize_for_wer(hypothesis)

    if not ref_words and not hyp_words:
        return AccuracyMetrics(
            wer_pct=0.0,
            cer_pct=0.0,
            accuracy_pct=100.0,
            substitutions=0,
            deletions=0,
            insertions=0,
            ref_words=0,
            hyp_words=0,
            word_diffs=[],
        )

    subs, dels, inss, diffs = _levenshtein_align(ref_words, hyp_words)
    ref_count = max(len(ref_words), 1)
    wer = (subs + dels + inss) / float(ref_count)

    ref_chars = " ".join(ref_words)
    hyp_chars = " ".join(hyp_words)
    cer = _char_edit_distance(ref_chars, hyp_chars) / float(max(len(ref_chars), 1))

    return AccuracyMetrics(
        wer_pct=round(wer * 100.0, 2),
        cer_pct=round(cer * 100.0, 2),
        accuracy_pct=round(max(0.0, (1.0 - wer) * 100.0), 2),
        substitutions=subs,
        deletions=dels,
        insertions=inss,
        ref_words=len(ref_words),
        hyp_words=len(hyp_words),
        word_diffs=diffs,
    )


def verify_tts_accuracy(
    text: str,
    *,
    tts_engine: NeuralVoiceEngine,
    stt_engine: NeuralSTTEngine,
    tts_model: ModelSpec,
    stt_model: STTModelSpec,
    profile: LatencyProfile,
    voice_spec: str,
    speed: float = 1.0,
    budget: ChunkBudget | None = None,
    accuracy_options: AccuracyOptions | None = None,
    stt_settings: dict[str, Any] | None = None,
    expected_text: str | None = None,
    force_preview: bool = False,
) -> dict[str, Any]:
    """Synthesize `text` via TTS, transcribe back via STT, and compute WER/CER."""
    normalized = normalize_input(text, accuracy=accuracy_options)
    tts_result = tts_engine.synthesize(
        text,
        model=tts_model,
        profile=profile,
        voice_spec=voice_spec,
        speed=speed,
        budget=budget,
        accuracy=accuracy_options,
        force_preview=force_preview,
    )
    stt_result = stt_engine.transcribe_array(
        tts_result.audio,
        sample_rate=tts_result.sample_rate,
        model=stt_model,
        settings=stt_settings,
        reference_hint=normalized.text,
        force_preview=force_preview,
    )
    reference = expected_text if expected_text is not None else text
    metrics = compute_wer_cer(reference, stt_result.text)
    return {
        **metrics.to_dict(),
        "expected_text": reference,
        "normalized_tts_text": normalized.text,
        "transcribed_text": stt_result.text,
        "tts_metrics": tts_result.metrics.to_dict(),
        "stt_metrics": stt_result.to_dict(),
        "audio_wav_base64": tts_result.to_wav_base64(),
    }
