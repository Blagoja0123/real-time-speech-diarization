"""Diart-style online diarization: rolling-window segmentation + embeddings + incremental clustering.

Every `step` seconds the newest `window` seconds of audio are segmented into up to 3 local speakers
(pyannote segmentation-3.0). Each active local speaker gets an embedding, local speakers are matched
to global speaker centroids, and the per-window scores are overlap-added on a 10 ms grid. The region
ending `latency` seconds before "now" is emitted.

Backends only provide a Segmenter and an Embedder, so pyannote and sherpa-onnx share this logic.

Reference: Coria et al., "Overlap-aware low-latency online speaker diarization based on end-to-end
local segmentation" (2021), the algorithm behind diart.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

import numpy as np
from scipy.optimize import linear_sum_assignment

from .base import SR, StepOutput

GRID_HOP = 0.01   # output grid, seconds


class Segmenter(Protocol):
    frame_step: int    # samples between frames
    frame_size: int    # receptive field, samples

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        """(samples,) float32 -> (frames, 3) per-speaker activity probabilities."""
        ...


class Embedder(Protocol):
    def __call__(self, audio: np.ndarray, weights: np.ndarray, seg: Segmenter) -> np.ndarray:
        """audio (samples,), weights (speakers, frames) in [0, 1] -> (speakers, dim) embeddings.

        Rows may be NaN when a speaker has too little clean speech to embed."""
        ...


# Powerset (3 speakers, at most 2 at once) -> multilabel, the output format of segmentation-3.0:
# classes = {}, {0}, {1}, {2}, {0,1}, {0,2}, {1,2}
POWERSET_MAPPING = np.array(
    [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [0, 1, 1]], dtype=np.float32)


def powerset_to_multilabel(logits: np.ndarray) -> np.ndarray:
    """(frames, 7) log-probabilities (or logits) -> (frames, 3) soft speaker probabilities."""
    z = logits - logits.max(axis=-1, keepdims=True)
    p = np.exp(z)
    p /= p.sum(axis=-1, keepdims=True)
    return p @ POWERSET_MAPPING


def overlap_penalty(seg: np.ndarray, gamma: float = 3.0, beta: float = 10.0) -> np.ndarray:
    """Down-weight frames where several speakers overlap (diart's overlapped_speech_penalty).

    seg: (frames, speakers) -> weights (speakers, frames)."""
    e = np.exp(beta * (seg - seg.max(axis=1, keepdims=True)))
    probs = e / e.sum(axis=1, keepdims=True)
    return np.maximum(seg ** gamma * probs ** gamma, 1e-8).T


@dataclass
class ClusteringConfig:
    tau_active: float = 0.6    # local speaker is active if its max probability in the window >= this
    rho_update: float = 0.3    # ... and its centroid is updated only if mean activity >= this
    delta_new: float = 1.0     # cosine distance above which a speaker is considered new (0..2)
    max_speakers: int = 20


class OnlineClustering:
    def __init__(self, cfg: ClusteringConfig):
        self.cfg = cfg
        self.centroids: np.ndarray | None = None   # (global speakers, dim), sums of unit embeddings

    @property
    def num_speakers(self) -> int:
        return 0 if self.centroids is None else len(self.centroids)

    def _add(self, emb: np.ndarray) -> int:
        emb = emb[None]
        self.centroids = emb.copy() if self.centroids is None else np.vstack([self.centroids, emb])
        return len(self.centroids) - 1

    def __call__(self, seg: np.ndarray, emb: np.ndarray) -> dict[int, int]:
        """seg (frames, local), emb (local, dim) -> {local speaker: global speaker}."""
        cfg = self.cfg
        valid = ~np.isnan(emb).any(axis=1)
        active = np.where((seg.max(axis=0) >= cfg.tau_active) & valid)[0]
        long_enough = set(np.where(seg.mean(axis=0) >= cfg.rho_update)[0])
        if len(active) == 0:
            return {}
        e = emb[active] / np.linalg.norm(emb[active], axis=1, keepdims=True)

        if self.centroids is None:
            mapping = {}
            for i, loc in enumerate(active):
                if loc in long_enough or self.num_speakers == 0:
                    mapping[int(loc)] = self._add(e[i])
            return mapping

        c = self.centroids / np.linalg.norm(self.centroids, axis=1, keepdims=True)
        dist = 1.0 - e @ c.T                          # cosine distance, (active, global)
        rows, cols = linear_sum_assignment(dist)
        mapping: dict[int, int] = {}
        for r, col in zip(rows, cols):
            if dist[r, col] < cfg.delta_new:
                mapping[int(active[r])] = int(col)
        for i, loc in enumerate(active):
            if loc in mapping:
                continue
            if self.num_speakers < cfg.max_speakers and loc in long_enough:
                mapping[int(loc)] = self._add(e[i])
            else:   # no room or too little speech: attach to the nearest global speaker not used yet
                taken = set(mapping.values())
                for g in np.argsort(dist[i]):
                    if int(g) not in taken:
                        mapping[int(loc)] = int(g)
                        break
        for loc, g in mapping.items():
            if loc in long_enough:
                self.centroids[g] += e[list(active).index(loc)]
        return mapping


class OnlineDiarizer:
    """Rolling-window streaming diarizer. Call process() with exactly `step_s` seconds of audio."""

    def __init__(self, name: str, segmenter: Segmenter, embedder: Embedder,
                 window_s: float = 5.0, step_s: float = 0.5, latency_s: float = 0.5,
                 clustering: ClusteringConfig | None = None):
        if not step_s <= latency_s <= window_s:
            raise ValueError("need step <= latency <= window")
        self.name, self.seg, self.emb = name, segmenter, embedder
        self.window_s, self.step_s, self.latency_s = window_s, step_s, latency_s
        self.window = int(round(window_s * SR))
        self.step = int(round(step_s * SR))
        self.buffer = np.zeros(self.window, dtype=np.float32)
        self.clustering = OnlineClustering(clustering or ClusteringConfig())
        self.consumed = 0                                   # samples seen so far
        n_grid = int(round(window_s / GRID_HOP))
        self.grid_hop_frames = int(round(step_s / GRID_HOP))
        self.lat_frames = int(round(latency_s / GRID_HOP))
        self.hamming = np.hamming(n_grid).astype(np.float32) + 1e-3
        # running overlap-add accumulators over the last `window` of grid frames
        self.acc = np.zeros((n_grid, 0), dtype=np.float32)
        self.wsum = np.zeros(n_grid, dtype=np.float32)

    def _to_grid(self, seg: np.ndarray) -> np.ndarray:
        """Model frames -> GRID_HOP frames covering the whole window. (frames, spk) -> (grid, spk)."""
        n_grid = len(self.wsum)
        centers = (np.arange(len(seg)) * self.seg.frame_step + self.seg.frame_size / 2) / SR
        grid = (np.arange(n_grid) + 0.5) * GRID_HOP
        return np.stack([np.interp(grid, centers, seg[:, k]) for k in range(seg.shape[1])], axis=1)

    def process(self, chunk: np.ndarray) -> StepOutput:
        assert len(chunk) == self.step, f"expected {self.step} samples, got {len(chunk)}"
        self.buffer = np.concatenate([self.buffer[self.step:], chunk.astype(np.float32)])
        self.consumed += self.step

        local = self.seg(self.buffer)                                   # (frames, 3)
        active = np.where(local.max(axis=0) >= self.clustering.cfg.tau_active)[0]
        mapping = {}
        if len(active):   # only embed speakers that are actually talking in this window
            sub = self.emb(self.buffer, overlap_penalty(local)[active], self.seg)
            embs = np.full((local.shape[1], sub.shape[1]), np.nan, dtype=np.float32)
            embs[active] = sub
            mapping = self.clustering(local, embs)

        n_glob = self.clustering.num_speakers
        glob = np.zeros((local.shape[0], n_glob), dtype=np.float32)
        for loc, g in mapping.items():
            glob[:, g] = np.maximum(glob[:, g], local[:, loc])
        glob = self._to_grid(glob) if n_glob else np.zeros((len(self.wsum), 0), np.float32)

        # shift accumulators left by one step, grow speaker columns, then overlap-add this window
        h = self.grid_hop_frames
        if self.acc.shape[1] < n_glob:
            self.acc = np.pad(self.acc, ((0, 0), (0, n_glob - self.acc.shape[1])))
        self.acc = np.concatenate([self.acc[h:], np.zeros((h, self.acc.shape[1]), np.float32)])
        self.wsum = np.concatenate([self.wsum[h:], np.zeros(h, np.float32)])
        self.acc[:, :n_glob] += glob * self.hamming[:, None]
        self.wsum += self.hamming

        # emit [now - latency, now - latency + step]
        end = len(self.wsum) - self.lat_frames + h
        region = slice(end - h, end)
        scores = self.acc[region] / self.wsum[region, None]
        now = self.consumed / SR
        return StepOutput(start=now - self.latency_s, hop=GRID_HOP, scores=scores)
