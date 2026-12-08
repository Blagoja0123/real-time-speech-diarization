# timski

## Real-time speaker diarization

`python -m timski.realtime` diarizes a live microphone (or a file replayed at real-time pace) and compares three streaming backends:

| backend | models | env | default latency |
|---|---|---|---|
| `pyannote` | segmentation-3.0 + WeSpeaker ResNet34 (community-1), online clustering | `.venv` | 0.5 s (`--step`, `--latency`) |
| `sherpa` | segmentation-3.0 ONNX + TitaNet-small ONNX, same online clustering | `.venv` | 0.5 s |
| `sortformer` | NVIDIA Streaming Sortformer 4spk-v2.1 (end-to-end, max 4 speakers) | `.venv-nemo` | 0.8 s (`--sortformer-preset ultra-low / sub-1s / low / high`) |

```bash
# live mic (Ctrl+C to stop). Saves <name>.wav, <name>.<backend>.rttm and <name>.<backend>.json in diarization_out/realtime/
.venv/bin/python -m timski.realtime run --backend sherpa --source mic --name meeting1
.venv/bin/python -m timski.realtime devices                       # pick --mic-device

# replay the same recording through the other backends (real-time pace; --fast to skip pacing)
.venv/bin/python -m timski.realtime run --backend pyannote --source diarization_out/realtime/meeting1.wav
.venv-nemo/bin/python -m timski.realtime run --backend sortformer --device cuda --source diarization_out/realtime/meeting1.wav

# DER + latency table for every run named meeting1 (add --reference ref.rttm for DER)
.venv/bin/python -m timski.realtime compare meeting1 --reference ref.rttm
```

pyannote needs `HF_TOKEN` (or `hf auth login`) and the community-1 conditions accepted.

**Sortformer environment** (NeMo pins clash with pyannote 4.1, so it gets its own venv):

```bash
uv venv .venv-nemo --python 3.12
VIRTUAL_ENV=.venv-nemo uv pip install "torch==2.8.*" "torchaudio==2.8.*" --index-url https://download.pytorch.org/whl/cu128
VIRTUAL_ENV=.venv-nemo uv pip install "nemo_toolkit[asr]" sounddevice soundfile rich scipy pyannote.metrics \
    "torch==2.8.*" "torchaudio==2.8.*" --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
VIRTUAL_ENV=.venv-nemo uv pip install --no-deps -e .
```

Latency columns: *algorithmic* = how far behind "now" the emitted labels are by design; *effective* = algorithmic + p95 of how long each step's output arrived after its audio (compute + backlog).
