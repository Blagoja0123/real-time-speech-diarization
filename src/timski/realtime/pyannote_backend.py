"""pyannote backend: community-1's segmentation-3.0 and WeSpeaker ResNet34 (PyTorch) in the online loop."""

from __future__ import annotations

import os

import numpy as np

from .online import ClusteringConfig, OnlineDiarizer, powerset_to_multilabel

PIPELINE_ID = "pyannote/speaker-diarization-community-1"


class PyannoteSegmenter:
    def __init__(self, model, device):
        import torch
        self.torch, self.device = torch, device
        self.model = model.eval().to(device)
        rf = model.receptive_field          # SlidingWindow in seconds
        self.frame_step = int(round(rf.step * 16_000))
        self.frame_size = int(round(rf.duration * 16_000))

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        with self.torch.inference_mode():
            x = self.torch.from_numpy(audio)[None, None].to(self.device)
            y = self.model(x)[0].float().cpu().numpy()          # (frames, 7) log-probabilities
        return powerset_to_multilabel(y)


class PyannoteEmbedder:
    """WeSpeaker ResNet34 with frame weights passed to its statistics pooling (no audio cropping)."""

    def __init__(self, model, device):
        import torch
        self.torch, self.device = torch, device
        self.model = model.eval().to(device)

    def __call__(self, audio: np.ndarray, weights: np.ndarray, seg) -> np.ndarray:
        torch = self.torch
        k = weights.shape[0]
        with torch.inference_mode():
            x = torch.from_numpy(audio)[None, None].expand(k, 1, -1).to(self.device)
            w = torch.from_numpy(weights.astype(np.float32)).to(self.device)
            return self.model(x, weights=w).float().cpu().numpy()


def build(step_s: float, latency_s: float, window_s: float, device: str, max_speakers: int,
          delta_new: float | None = None) -> OnlineDiarizer:
    import torch
    from pyannote.audio import Model

    token = os.environ.get("HF_TOKEN")    # None falls back to `hf auth login`
    seg = Model.from_pretrained(PIPELINE_ID, subfolder="segmentation", token=token)
    emb = Model.from_pretrained(PIPELINE_ID, subfolder="embedding", token=token)
    if seg is None or emb is None:
        raise RuntimeError(f"could not load {PIPELINE_ID}. Accept its conditions on Hugging Face and set HF_TOKEN")
    dev = torch.device(device)
    cfg = ClusteringConfig(max_speakers=max_speakers)
    if delta_new is not None:
        cfg.delta_new = delta_new
    return OnlineDiarizer("pyannote", PyannoteSegmenter(seg, dev), PyannoteEmbedder(emb, dev),
                          window_s=window_s, step_s=step_s, latency_s=latency_s, clustering=cfg)
