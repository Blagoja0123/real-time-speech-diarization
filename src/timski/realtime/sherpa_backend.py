"""sherpa-onnx backend: segmentation-3.0 (ONNX) + TitaNet-small (ONNX) in the online loop. No torch needed."""

from __future__ import annotations

import os
import tarfile
import urllib.request
from pathlib import Path

import numpy as np

from .base import SR
from .online import ClusteringConfig, OnlineDiarizer, powerset_to_multilabel

SEGMENTATION_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
                    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
EMBEDDING_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
                 "nemo_en_titanet_small.onnx")


def fetch(url: str, dest_dir: Path) -> Path:
    """Download url into dest_dir once. .tar.bz2 archives are extracted."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    name = url.rsplit("/", 1)[-1]
    target = dest_dir / name.removesuffix(".tar.bz2")
    if target.exists():
        return target
    print(f"downloading {name} ...")
    tmp = dest_dir / (name + ".part")
    urllib.request.urlretrieve(url, tmp)
    if name.endswith(".tar.bz2"):
        with tarfile.open(tmp, "r:bz2") as tar:
            tar.extractall(dest_dir, filter="data")
        tmp.unlink()
    else:
        tmp.rename(target)
    return target


def _providers(device: str) -> list[str]:
    return ["CUDAExecutionProvider", "CPUExecutionProvider"] if device == "cuda" else ["CPUExecutionProvider"]


class OnnxSegmenter:
    def __init__(self, path: Path, device: str, threads: int):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(str(path), opts, providers=_providers(device))
        meta = self.sess.get_modelmeta().custom_metadata_map
        self.frame_step = int(meta["receptive_field_shift"])
        self.frame_size = int(meta["receptive_field_size"])
        self.input = self.sess.get_inputs()[0].name

    def __call__(self, audio: np.ndarray) -> np.ndarray:
        y = self.sess.run(None, {self.input: audio[None, None].astype(np.float32)})[0][0]
        return powerset_to_multilabel(y)


class SherpaEmbedder:
    """sherpa's extractor takes raw audio, so each speaker's embedding is computed on the samples
    where that speaker dominates (overlap-penalised weight >= 0.5)."""

    def __init__(self, path: Path, device: str, threads: int, min_speech_s: float = 0.4):
        import sherpa_onnx
        cfg = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(path), num_threads=threads, provider=device)
        if not cfg.validate():
            raise RuntimeError(f"invalid sherpa-onnx embedding config: {path}")
        self.ex = sherpa_onnx.SpeakerEmbeddingExtractor(cfg)
        self.min_samples = int(min_speech_s * SR)

    def __call__(self, audio: np.ndarray, weights: np.ndarray, seg) -> np.ndarray:
        out = np.full((weights.shape[0], self.ex.dim), np.nan, dtype=np.float32)
        n_frames = weights.shape[1]
        for k in range(weights.shape[0]):
            mask = np.zeros(len(audio), dtype=bool)
            for f in np.where(weights[k] >= 0.5)[0]:
                a = f * seg.frame_step
                mask[a: a + seg.frame_step if f < n_frames - 1 else len(audio)] = True
            if mask.sum() < self.min_samples:
                continue
            stream = self.ex.create_stream()
            stream.accept_waveform(SR, audio[mask])
            stream.input_finished()
            out[k] = self.ex.compute(stream)
        return out


def build(step_s: float, latency_s: float, window_s: float, device: str, max_speakers: int,
          delta_new: float | None = None, models_dir: Path = Path("models"),
          embedding_url: str = EMBEDDING_URL) -> OnlineDiarizer:
    threads = min(4, os.cpu_count() or 1)
    seg_dir = fetch(SEGMENTATION_URL, models_dir)
    emb_path = fetch(embedding_url, models_dir)
    cfg = ClusteringConfig(max_speakers=max_speakers)
    if delta_new is not None:
        cfg.delta_new = delta_new
    return OnlineDiarizer("sherpa", OnnxSegmenter(seg_dir / "model.onnx", device, threads),
                          SherpaEmbedder(emb_path, device, threads),
                          window_s=window_s, step_s=step_s, latency_s=latency_s, clustering=cfg)
