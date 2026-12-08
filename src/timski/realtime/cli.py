"""Real-time diarization CLI.

    python -m timski.realtime run --backend sherpa --source mic
    python -m timski.realtime run --backend pyannote --source recording.wav
    python -m timski.realtime compare recording --reference ref.rttm
    python -m timski.realtime devices
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from .base import SR, StreamingDiarizer, Turn, TurnBuilder

BACKENDS = ("pyannote", "sherpa", "sortformer")
COLORS = ["blue", "dark_orange", "green", "yellow", "magenta", "dark_green", "purple", "red"]


def build_backend(args) -> StreamingDiarizer:
    common = dict(step_s=args.step, latency_s=args.latency, device=args.device, max_speakers=args.max_speakers)
    if args.backend == "pyannote":
        from . import pyannote_backend
        return pyannote_backend.build(window_s=args.window, delta_new=args.delta_new, **common)
    if args.backend == "sherpa":
        from . import sherpa_backend
        return sherpa_backend.build(window_s=args.window, delta_new=args.delta_new, **common)
    from . import sortformer_backend
    return sortformer_backend.build(preset=args.sortformer_preset, model_id=args.sortformer_model, **common)


def resolve_device(device: str) -> str:
    if device != "auto":
        return device
    try:
        import torch
        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def cmd_run(args) -> None:
    from rich.console import Console
    from rich.live import Live
    from rich.text import Text

    from .audio import FileSource, MicSource
    from .metrics import latency_stats, write_rttm

    console = Console()
    args.device = resolve_device(args.device)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    t = time.perf_counter()
    diarizer = build_backend(args)
    load_s = time.perf_counter() - t
    console.print(f"[bold]{args.backend}[/] loaded in {load_s:.1f} s on {args.device} | "
                  f"step {diarizer.step_s} s, algorithmic latency {diarizer.latency_s} s")

    mic = args.source == "mic"
    if mic:
        source = MicSource(diarizer.step_s, device=args.mic_device)
        name = args.name or time.strftime("mic-%Y%m%d-%H%M%S")
        console.print("Listening. Press Ctrl+C to stop.")
    else:
        source = FileSource(Path(args.source), diarizer.step_s, realtime=not args.fast)
        name = args.name or Path(args.source).stem
        console.print(f"Replaying {args.source} ({source.duration:.1f} s, "
                      f"{'as fast as possible' if args.fast else 'real-time pace'})")

    turns, compute, lag = TurnBuilder(), [], []
    consumed, t_stream0 = 0, None

    def render(active: list[str]) -> Text:
        txt = Text(f"{consumed / SR:7.1f} s  ")
        if not active:
            return txt.append("(silence)", style="dim")
        for spk in active:
            txt.append(f" {spk} ", style=f"bold white on {COLORS[int(spk[-2:]) % len(COLORS)]}").append(" ")
        return txt

    try:
        with Live(render([]), console=console, refresh_per_second=20, transient=False) as live:
            for chunk in source:
                if t_stream0 is None:   # wall-clock time at which the stream's first sample arrived
                    t_stream0 = time.perf_counter() - diarizer.step_s
                t0 = time.perf_counter()
                out = diarizer.process(chunk)
                t1 = time.perf_counter()
                consumed += len(chunk)
                compute.append(t1 - t0)
                lag.append(t1 - (t_stream0 + consumed / SR))
                active = turns.push(out) if out is not None else []
                live.update(render(active))
    except KeyboardInterrupt:
        pass

    if mic:
        wav = out_dir / f"{name}.wav"
        source.save(wav)
        console.print(f"saved recording to {wav}" + (f" ({source.overflows} input overflows)" if source.overflows else ""))

    # End of stream: feed silence so the last `latency` seconds (still waiting for look-ahead) get emitted.
    # Not timed, and turns are clipped to the real stream length.
    end_s = consumed / SR
    step = int(round(diarizer.step_s * SR))
    for _ in range(int(np.ceil(diarizer.latency_s / diarizer.step_s)) + 1):
        out = diarizer.process(np.zeros(step, dtype=np.float32))
        if out is not None:
            turns.push(out)
    final = [Turn(t.start, min(t.end, end_s), t.speaker) for t in turns.flush() if t.start < end_s]
    rttm = out_dir / f"{name}.{args.backend}.rttm"
    write_rttm(final, name, rttm)
    stats = {"backend": args.backend, "device": args.device, "source": str(args.source),
             "duration (s)": consumed / SR, "load (s)": load_s, "step (s)": diarizer.step_s,
             "speakers": len({t.speaker for t in final}), "turns": len(final),
             **latency_stats(compute, diarizer.step_s, diarizer.latency_s, None if (args.fast and not mic) else lag)}
    (out_dir / f"{name}.{args.backend}.json").write_text(json.dumps(stats, indent=2))
    console.print(f"wrote {rttm}")
    console.print(" | ".join(f"{k}: {v:.3f}" if isinstance(v, float) else f"{k}: {v}" for k, v in stats.items()))


def cmd_compare(args) -> None:
    from rich.console import Console
    from rich.table import Table

    from .audio import load_16k_mono
    from .metrics import der, load_rttm

    out_dir = Path(args.out)
    runs = sorted(out_dir.glob(f"{args.name}.*.json"))
    if not runs:
        raise SystemExit(f"no runs named {args.name!r} in {out_dir}")
    reference = load_rttm(Path(args.reference)) if args.reference else None
    duration = None
    if args.audio:
        duration = len(load_16k_mono(Path(args.audio))) / SR

    table = Table(title=f"{args.name}" + (f" vs {args.reference}" if reference else " (no reference: DER skipped)"))
    headers = {"backend": "backend", "device": "dev", "speakers": "spk", "DER %": "DER%", "miss %": "miss%",
               "false alarm %": "FA%", "confusion %": "conf%", "compute p95 (ms)": "p95 ms", "RTF": "RTF",
               "algorithmic latency (s)": "algo lat s", "effective latency (s)": "eff lat s"}
    cols = list(headers)
    for c in cols:
        table.add_column(headers[c], justify="left" if c in ("backend", "device") else "right", no_wrap=True)
    for path in runs:
        stats = json.loads(path.read_text())
        row = dict(stats)
        if reference:
            hyp = load_rttm(path.with_suffix(".rttm"))
            row |= der(reference, hyp, args.name, duration or stats["duration (s)"], collar=args.collar)
        table.add_row(*[f"{row[c]:.2f}" if isinstance(row.get(c), float) else str(row.get(c, "-")) for c in cols])
    Console().print(table)


def cmd_devices(_args) -> None:
    import sounddevice as sd
    print(sd.query_devices())


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="python -m timski.realtime", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="diarize a live mic or a file replayed in real time")
    r.add_argument("--backend", choices=BACKENDS, required=True)
    r.add_argument("--source", default="mic", help="'mic' or path to an audio file")
    r.add_argument("--name", help="output name (default: file stem or mic-<timestamp>)")
    r.add_argument("--out", default="diarization_out/realtime")
    r.add_argument("--device", default="cpu", help="cpu, cuda or auto")
    r.add_argument("--step", type=float, default=0.5, help="seconds of audio per update")
    r.add_argument("--latency", type=float, default=0.5, help="algorithmic latency, step <= latency <= window")
    r.add_argument("--window", type=float, default=5.0, help="rolling window (pyannote/sherpa)")
    r.add_argument("--max-speakers", type=int, default=8)
    r.add_argument("--delta-new", type=float, default=None,
                   help="cosine distance for opening a new speaker (pyannote/sherpa, default 1.0). Lower = more speakers")
    r.add_argument("--sortformer-preset", default="sub-1s", choices=("ultra-low", "sub-1s", "low", "high"),
                   help="sortformer latency: ultra-low 0.48 s, sub-1s 0.8 s, low 1.04 s, high 30.4 s")
    r.add_argument("--sortformer-model", default="nvidia/diar_streaming_sortformer_4spk-v2.1")
    r.add_argument("--fast", action="store_true", help="file source: don't pace in real time")
    r.add_argument("--mic-device", default=None, help="sounddevice input device index or name (see `devices`)")
    r.set_defaults(func=cmd_run)

    c = sub.add_parser("compare", help="table of DER and latency for every backend run with the same name")
    c.add_argument("name")
    c.add_argument("--reference", help="ground-truth RTTM")
    c.add_argument("--audio", help="audio file, to score over its exact duration")
    c.add_argument("--collar", type=float, default=0.0)
    c.add_argument("--out", default="diarization_out/realtime")
    c.set_defaults(func=cmd_compare)

    d = sub.add_parser("devices", help="list audio input devices")
    d.set_defaults(func=cmd_devices)

    args = p.parse_args(argv)
    if getattr(args, "mic_device", None) and str(args.mic_device).isdigit():
        args.mic_device = int(args.mic_device)
    args.func(args)
