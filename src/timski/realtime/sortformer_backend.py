"""NVIDIA Streaming Sortformer backend (NeMo). Runs in .venv-nemo (CUDA torch + nemo_toolkit[asr]).

The model consumes 80 ms frames (mel features at 10 ms, subsampled x8) in chunks of `chunk_len` frames,
looking `chunk_right_context` frames ahead. A speaker cache + FIFO carry speaker identity across chunks,
so its 4 output columns are already consistent global speakers (ordered by arrival time).

Here mel features are computed incrementally on a short tail of the live audio, and each chunk is fed
to `forward_streaming_step` as soon as its right context has arrived. Latency = (chunk + right context) x 80 ms.
"""

from __future__ import annotations

import numpy as np

from .base import SR, StepOutput

FEAT_HOP = 160          # samples per mel frame (10 ms)
MARGIN = 4              # extra mel frames on each side so STFT edge effects don't touch the frames we use

# name: (chunk_len, right_context, fifo_len, spkcache_update_period, spkcache_len), in 80 ms frames
PRESETS = {
    "ultra-low": (3, 3, 188, 144, 188),    # 0.48 s
    "sub-1s": (6, 4, 188, 144, 188),       # 0.80 s
    "low": (6, 7, 188, 144, 188),          # 1.04 s, the model card's low-latency setting
    "high": (340, 40, 40, 300, 188),       # 30.4 s, the model card's high-accuracy setting (not live)
}


class SortformerDiarizer:
    name = "sortformer"

    def __init__(self, model, preset: str, device: str):
        import torch
        self.torch = torch
        self.model = model
        sm = model.sortformer_modules
        chunk, rc, fifo, upd, cache = PRESETS[preset]
        sm.chunk_len, sm.chunk_right_context, sm.fifo_len = chunk, rc, fifo
        sm.spkcache_update_period, sm.spkcache_len = upd, cache
        sm._check_streaming_parameters()
        self.sub = model.encoder.subsampling_factor                       # 8
        self.frame_s = self.sub * FEAT_HOP / SR                           # 0.08 s
        self.chunk_feats = chunk * self.sub
        self.rc_feats = rc * self.sub
        self.lc_feats = sm.chunk_left_context * self.sub
        self.step_s = chunk * self.frame_s
        self.latency_s = (chunk + rc) * self.frame_s
        self.state = sm.init_streaming_state(batch_size=1, async_streaming=model.async_streaming,
                                             device=model.device)
        self.audio = np.zeros(0, dtype=np.float32)   # tail of the stream
        self.audio_offset = 0                        # global sample index of self.audio[0]
        self.next_chunk = 0                          # index of the next model chunk to run

    def _features(self, f0: int, f1: int):
        """Mel features for global frames [f0, f1) as (1, frames, 128)."""
        torch = self.torch
        a0 = max(0, (f0 - MARGIN) * FEAT_HOP)
        a1 = (f1 + MARGIN) * FEAT_HOP
        seg = self.audio[a0 - self.audio_offset: a1 - self.audio_offset]
        x = torch.from_numpy(seg)[None].to(self.model.device)
        feats, _ = self.model.preprocessor(input_signal=x, length=torch.tensor([len(seg)], device=x.device))
        j0 = f0 - a0 // FEAT_HOP
        return feats[:, :, j0: j0 + (f1 - f0)].transpose(1, 2)

    def process(self, chunk: np.ndarray) -> StepOutput | None:
        torch = self.torch
        self.audio = np.concatenate([self.audio, chunk.astype(np.float32)])
        available = self.audio_offset + len(self.audio)
        outputs = []
        while True:
            stt = self.next_chunk * self.chunk_feats
            end = stt + self.chunk_feats
            if (end + self.rc_feats + MARGIN) * FEAT_HOP > available:
                break
            left = min(self.lc_feats, stt)
            feats = self._features(stt - left, end + self.rc_feats)
            with torch.inference_mode():
                self.state, preds = self.model.forward_streaming_step(
                    processed_signal=feats,
                    processed_signal_length=torch.tensor([feats.shape[1]], device=feats.device),
                    streaming_state=self.state,
                    total_preds=torch.zeros((1, 0, self.model.sortformer_modules.n_spk), device=feats.device),
                    left_offset=left, right_offset=self.rc_feats)
            outputs.append(preds[0].float().cpu().numpy())
            self.next_chunk += 1
            # keep only the audio still needed for the next chunk's left context and STFT margin
            keep_from = max(0, (end - self.lc_feats - MARGIN) * FEAT_HOP)
            if keep_from > self.audio_offset:
                self.audio = self.audio[keep_from - self.audio_offset:]
                self.audio_offset = keep_from
        if not outputs:
            return None
        scores = np.concatenate(outputs)
        start = (self.next_chunk - len(outputs)) * self.step_s
        return StepOutput(start=start, hop=self.frame_s, scores=scores)


def build(step_s: float, latency_s: float, device: str, max_speakers: int, preset: str = "sub-1s",
          model_id: str = "nvidia/diar_streaming_sortformer_4spk-v2.1") -> SortformerDiarizer:
    """step_s/latency_s/max_speakers are fixed by the preset and the model (4 speakers) and are ignored."""
    try:
        from nemo.collections.asr.models import SortformerEncLabelModel
    except ImportError as exc:
        raise RuntimeError("NeMo is not installed in this environment. Run the sortformer backend from "
                           ".venv-nemo (see README)") from exc
    model = SortformerEncLabelModel.from_pretrained(model_id, map_location=device).eval()
    return SortformerDiarizer(model, preset, device)
