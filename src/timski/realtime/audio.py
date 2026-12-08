"""Audio sources that yield fixed-size chunks of 16 kHz mono float32 audio."""

from __future__ import annotations

import queue
import shutil
import subprocess
import time
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import soundfile as sf

from .base import SR


def load_16k_mono(path: Path) -> np.ndarray:
    """Read any audio file as 16 kHz mono float32 (ffmpeg if available, else soundfile for WAV/FLAC at 16 kHz)."""
    info = sf.info(str(path)) if path.suffix.lower() in {".wav", ".flac", ".ogg"} else None
    if info and info.samplerate == SR and info.channels == 1:
        return sf.read(str(path), dtype="float32")[0]
    if not shutil.which("ffmpeg"):
        raise RuntimeError(f"{path} is not 16 kHz mono and ffmpeg is not on PATH to convert it")
    raw = subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(path), "-ac", "1", "-ar", str(SR),
                          "-f", "f32le", "-"], check=True, capture_output=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


class FileSource:
    """Replays a file in chunks. realtime=True paces chunks at wall-clock speed, like a live mic."""

    def __init__(self, path: Path, chunk_s: float, realtime: bool = True):
        self.path, self.realtime = path, realtime
        self.audio = load_16k_mono(path)
        self.chunk = int(round(chunk_s * SR))

    @property
    def duration(self) -> float:
        return len(self.audio) / SR

    def __iter__(self) -> Iterator[np.ndarray]:
        t_start = time.perf_counter()
        n = len(self.audio) // self.chunk
        for i in range(n):
            if self.realtime:   # chunk i is "available" once its last sample has been played
                wait = t_start + (i + 1) * self.chunk / SR - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
            yield self.audio[i * self.chunk:(i + 1) * self.chunk]


class MicSource:
    """Live microphone via sounddevice. Everything captured is also kept for saving to WAV."""

    def __init__(self, chunk_s: float, device: int | str | None = None, block_s: float = 0.04):
        import sounddevice as sd
        self.sd, self.device = sd, device
        self.chunk = int(round(chunk_s * SR))
        self.block = int(round(block_s * SR))
        self.q: queue.Queue[np.ndarray] = queue.Queue()
        self.recorded: list[np.ndarray] = []
        self.overflows = 0

    def _callback(self, indata, frames, time_info, status):
        if status.input_overflow:
            self.overflows += 1
        self.q.put(indata[:, 0].copy())

    def __iter__(self) -> Iterator[np.ndarray]:
        pending = np.zeros(0, dtype=np.float32)
        with self.sd.InputStream(samplerate=SR, channels=1, dtype="float32", blocksize=self.block,
                                 device=self.device, callback=self._callback):
            while True:
                block = self.q.get()
                self.recorded.append(block)
                pending = np.concatenate([pending, block])
                while len(pending) >= self.chunk:
                    yield pending[:self.chunk]
                    pending = pending[self.chunk:]

    def save(self, path: Path) -> None:
        if self.recorded:
            sf.write(str(path), np.concatenate(self.recorded), SR, subtype="PCM_16")
