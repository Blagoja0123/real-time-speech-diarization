"""RTTM I/O, DER and latency statistics (ported from diarization_comparison.ipynb)."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .base import Turn


def write_rttm(turns: list[Turn], uri: str, path: Path) -> None:
    path.write_text("".join(
        f"SPEAKER {uri} 1 {t.start:.3f} {t.end - t.start:.3f} <NA> <NA> {t.speaker} <NA> <NA>\n"
        for t in turns))


def load_rttm(path: Path) -> list[Turn]:
    turns = []
    for line in Path(path).read_text().splitlines():
        p = line.split()
        if p and p[0] == "SPEAKER":
            start, dur = float(p[3]), float(p[4])
            turns.append(Turn(start, start + dur, p[7]))
    return sorted(turns, key=lambda t: t.start)


def to_annotation(turns: list[Turn], uri: str):
    from pyannote.core import Annotation, Segment
    ann = Annotation(uri=uri)
    for i, t in enumerate(turns):
        ann[Segment(t.start, t.end), i] = t.speaker
    return ann


def der(reference: list[Turn], hypothesis: list[Turn], uri: str, duration: float,
        collar: float = 0.0) -> dict[str, float]:
    """DER and its components, each as % of reference speech."""
    from pyannote.core import Segment, Timeline
    from pyannote.metrics.diarization import DiarizationErrorRate
    c = DiarizationErrorRate(collar=collar, skip_overlap=False)(
        to_annotation(reference, uri), to_annotation(hypothesis, uri),
        uem=Timeline([Segment(0, duration)]), detailed=True)
    total = c["total"] or 1.0
    return {"DER %": 100 * c["diarization error rate"],
            "miss %": 100 * c["missed detection"] / total,
            "false alarm %": 100 * c["false alarm"] / total,
            "confusion %": 100 * c["confusion"] / total}


def latency_stats(compute_s: list[float], step_s: float, latency_s: float,
                  lag_s: list[float] | None = None) -> dict[str, float]:
    """compute_s: time spent in process() per step.
    lag_s: when paced in real time, how long after its audio arrived each step's output was ready
    (compute + any backlog). Effective latency = algorithmic latency + p95 of lag (or of compute)."""
    a = np.asarray(compute_s) if compute_s else np.zeros(1)
    lag = np.asarray(lag_s) if lag_s else a
    return {
        "steps": len(compute_s),
        "compute p50 (ms)": 1000 * float(np.median(a)),
        "compute p95 (ms)": 1000 * float(np.percentile(a, 95)),
        "compute max (ms)": 1000 * float(a.max()),
        "RTF": float(a.mean() / step_s),
        "algorithmic latency (s)": latency_s,
        "lag p95 (s)": float(np.percentile(lag, 95)),
        "effective latency (s)": latency_s + float(np.percentile(lag, 95)),
    }
