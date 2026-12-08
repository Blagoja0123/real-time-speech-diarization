"""Shared types for streaming diarization backends."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol

import numpy as np

SR = 16_000


@dataclass
class Turn:
    start: float
    end: float
    speaker: str


@dataclass
class StepOutput:
    """What a backend returns for one step of audio.

    `scores` is a (frames, speakers) activity matrix in [0, 1] for the region starting at
    `start` seconds, with one row every `hop` seconds. Column i is global speaker i.
    """

    start: float
    hop: float
    scores: np.ndarray


class StreamingDiarizer(Protocol):
    name: str
    step_s: float       # audio consumed per process() call
    latency_s: float    # algorithmic latency: how far behind "now" the emitted region ends

    def process(self, chunk: np.ndarray) -> StepOutput | None:
        """Consume exactly step_s seconds of 16 kHz mono float32 audio."""
        ...


@dataclass
class TurnBuilder:
    """Turns per-frame activity into speaker turns, bridging gaps shorter than min_off."""

    threshold: float = 0.5
    min_off: float = 0.15
    min_on: float = 0.1
    open: dict[int, list[float]] = field(default_factory=dict)   # speaker -> [start, last_active_end]
    closed: list[Turn] = field(default_factory=list)

    def push(self, out: StepOutput) -> list[str]:
        """Add one step's scores. Returns the speakers active at the end of the region."""
        active_now: list[str] = []
        n_frames, n_spk = out.scores.shape
        for t in range(n_frames):
            t0 = out.start + t * out.hop
            t1 = t0 + out.hop
            if t0 < 0:   # region before the stream started (left padding)
                continue
            for s in range(n_spk):
                if out.scores[t, s] >= self.threshold:
                    cur = self.open.get(s)
                    if cur is not None and t0 - cur[1] <= self.min_off:
                        cur[1] = t1
                    else:
                        if cur is not None:
                            self._close(s)
                        self.open[s] = [t0, t1]
        if n_frames:
            end = out.start + n_frames * out.hop
            for s, (_, last) in list(self.open.items()):
                if end - last > self.min_off:
                    self._close(s)
            active_now = [label(s) for s in range(n_spk) if out.scores[-1, s] >= self.threshold]
        return active_now

    def _close(self, s: int) -> None:
        start, end = self.open.pop(s)
        if end - start >= self.min_on:
            self.closed.append(Turn(start, end, label(s)))

    def flush(self) -> list[Turn]:
        for s in list(self.open):
            self._close(s)
        return sorted(self.closed, key=lambda t: (t.start, t.end))


def label(i: int) -> str:
    return f"SPEAKER_{i:02d}"
