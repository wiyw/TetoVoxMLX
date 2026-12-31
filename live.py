#!/usr/bin/env python3
"""Live microphone -> Teto voice changer.

Captures your microphone, converts it to Teto in chunks, and plays the result
to an output device. By default the output is BlackHole 2ch, so you can pick
"BlackHole 2ch" as the microphone in Discord/OBS/Zoom/etc.

Examples:
    .venv/bin/python live.py --list-devices
    .venv/bin/python live.py
    .venv/bin/python live.py --pitch 12 --index-rate 0.5
    .venv/bin/python live.py --output "MacBook Air Speakers"

To also hear the converted voice while routing it to apps, create a
Multi-Output Device (BlackHole 2ch + your speakers/headphones) in
"Audio MIDI Setup" and pass that as --output.
"""

from __future__ import annotations

import argparse
import logging
import queue
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import sounddevice as sd
import soxr
from rich.console import Console
from rich.live import Live

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))

from tetovox.logs import get_logger  # noqa: E402
from tetovox.pipeline import SAMPLE_RATE, PipelineConfig, VoiceConverter  # noqa: E402
from tetovox.realtime import StreamConfig, StreamConverter  # noqa: E402
from tetovox.tui import (  # noqa: E402
    DashboardInfo,
    Monitor,
    MonitorLogHandler,
    Transcriber,
    build_dashboard,
)

ROOT = Path(__file__).resolve().parent


def print_devices() -> None:
    devices = sd.query_devices()
    default_in, default_out = sd.default.device
    for i, d in enumerate(devices):
        tags = []
        if i == default_in:
            tags.append("default input")
        if i == default_out:
            tags.append("default output")
        if "blackhole" in d["name"].lower():
            tags.append("BlackHole")
        tag = f"  [{', '.join(tags)}]" if tags else ""
        print(
            f"{i:2d}  {d['name']}  "
            f"({d['max_input_channels']} in / {d['max_output_channels']} out, "
            f"{int(d['default_samplerate'])} Hz){tag}"
        )


def resolve_device(spec, kind: str, devices) -> int:
    channels_key = "max_input_channels" if kind == "input" else "max_output_channels"
    if spec is None:
        idx = sd.default.device[0 if kind == "input" else 1]
        if idx is None or int(idx) < 0:
            raise RuntimeError(f"no default {kind} device; pass --{kind} or see --list-devices")
        return int(idx)
    text = str(spec).strip()
    if text.isdigit():
        idx = int(text)
        if not 0 <= idx < len(devices):
            raise RuntimeError(f"no {kind} device with index {idx}")
        if devices[idx][channels_key] <= 0:
            raise RuntimeError(f"device {idx} ({devices[idx]['name']}) has no {kind} channels")
        return idx
    needle = text.lower()
    matches = [
        i
        for i, d in enumerate(devices)
        if needle in d["name"].lower() and d[channels_key] > 0
    ]
    if not matches:
        raise RuntimeError(
            f"no {kind} device matching {spec!r}; use --list-devices to see options"
        )
    exact = [i for i in matches if devices[i]["name"].lower() == needle]
    return (exact or matches)[0]


def default_blackhole_output(devices) -> int | None:
    for i, d in enumerate(devices):
        if "blackhole" in d["name"].lower() and d["max_output_channels"] > 0:
            return i
    return None


class AudioFifo:
    """Thread-safe mono float32 FIFO; reads pad with silence on underrun."""

    def __init__(self):
        self._buf = np.zeros(0, dtype=np.float32)
        self._lock = threading.Lock()
        self._started = False
        self.underruns = 0

    def write(self, chunk: np.ndarray) -> None:
        with self._lock:
            self._started = True
            self._buf = np.concatenate([self._buf, chunk])

    def buffered(self) -> int:
        with self._lock:
            return int(self._buf.size)

    def read(self, frames: int) -> np.ndarray:
        with self._lock:
            if self._buf.size >= frames:
                out = self._buf[:frames]
                self._buf = self._buf[frames:]
                return out.copy()
            out = np.zeros(frames, dtype=np.float32)
            if self._buf.size:
                out[: self._buf.size] = self._buf
            self._buf = np.zeros(0, dtype=np.float32)
            if self._started:
                self.underruns += 1
            return out


class LiveProcessor(threading.Thread):
    def __init__(
        self,
        converter: StreamConverter,
        fifo: AudioFifo,
        in_rate: int,
        out_rate: int,
        input_gain: float,
        output_gain: float,
        log,
        monitor: Monitor | None = None,
        transcriber: Transcriber | None = None,
    ):
        super().__init__(name="tetovox-live", daemon=True)
        self.converter = converter
        self.fifo = fifo
        self.input_gain = float(input_gain)
        self.output_gain = float(output_gain)
        self.log = log
        self.monitor = monitor
        self.transcriber = transcriber
        self.out_rate = out_rate
        self.step_seconds = converter.step_in / SAMPLE_RATE
        self.in_rs = soxr.ResampleStream(in_rate, SAMPLE_RATE, 1, dtype="float32", quality="HQ")
        self.out_rs = soxr.ResampleStream(
            converter.sr, out_rate, 1, dtype="float32", quality="HQ"
        )
        self.queue: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=64)
        self._stop = threading.Event()
        self._windows = 0
        self._busy = 0.0
        self._window_max = 0.0
        self._total_busy = 0.0
        self._in_peak = 0.0
        self._out_peak = 0.0
        self._last_report = time.monotonic()
        self._started_at = time.monotonic()
        self._cum_windows = 0
        self._cum_conv = 0.0
        self._cum_max = 0.0
        self._cum_busy = 0.0

    def submit(self, mono: np.ndarray) -> None:
        try:
            self.queue.put_nowait(mono)
        except queue.Full:
            pass

    def stop(self) -> None:
        self._stop.set()

    def run(self) -> None:
        self._started_at = time.monotonic()
        try:
            while not self._stop.is_set():
                try:
                    chunk = self.queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self._process(chunk)
        finally:
            self._flush()

    def _process(self, chunk: np.ndarray) -> None:
        started = time.perf_counter()
        try:
            raw = np.asarray(chunk, dtype=np.float32).reshape(-1)
            if self.monitor is not None:
                self.monitor.push_input(raw)
            x = raw * self.input_gain
            self._in_peak = max(self._in_peak, float(np.max(np.abs(x))) if x.size else 0.0)
            x16 = self.in_rs.resample_chunk(x[:, None], last=False)[:, 0]
            if self.transcriber is not None:
                self.transcriber.feed(x16)
            push_start = time.perf_counter()
            blocks = self.converter.push(x16)
            push_time = time.perf_counter() - push_start
            if blocks:
                self._windows += len(blocks)
                self._busy += push_time
                self._window_max = max(self._window_max, push_time)
                self._cum_windows += len(blocks)
                self._cum_conv += push_time
                self._cum_max = max(self._cum_max, push_time)
            for block in blocks:
                y = self.out_rs.resample_chunk(
                    np.ascontiguousarray(block[:, None], dtype=np.float32), last=False
                )[:, 0]
                y = y * self.output_gain
                self._out_peak = max(
                    self._out_peak, float(np.max(np.abs(y))) if y.size else 0.0
                )
                clipped = np.clip(y, -1.0, 1.0)
                if self.monitor is not None:
                    self.monitor.push_output(clipped)
                self.fifo.write(clipped)
            elapsed = time.perf_counter() - started
            self._total_busy += elapsed
            self._cum_busy += elapsed
            if self.monitor is not None:
                now = time.monotonic()
                wall = max(now - self._started_at, 1e-3)
                avg_ms = (
                    1000.0 * self._cum_conv / self._cum_windows if self._cum_windows else 0.0
                )
                self.monitor.set_stats(
                    load=min(1.0, self._cum_busy / wall),
                    avg_ms=avg_ms,
                    max_ms=1000.0 * self._cum_max,
                    step_ms=1000.0 * self.step_seconds,
                    underruns=self.fifo.underruns,
                    buffered_ms=1000.0 * self.fifo.buffered() / self.out_rate,
                )
            self._report()
        except Exception:
            self.log.exception("conversion failed; dropping input block")

    def _flush(self) -> None:
        try:
            for block in self.converter.flush():
                y = self.out_rs.resample_chunk(
                    np.ascontiguousarray(block[:, None], dtype=np.float32), last=True
                )[:, 0]
                self.fifo.write(np.clip(y * self.output_gain, -1.0, 1.0))
        except Exception:
            self.log.exception("flush failed")

    def _report(self) -> None:
        if self.monitor is not None:
            return
        now = time.monotonic()
        if now - self._last_report < 2.0 or not self._windows:
            return

        def db(value: float) -> str:
            return f"{20 * np.log10(value):6.1f}" if value > 1e-6 else "  -inf"

        avg_ms = 1000.0 * self._busy / self._windows
        busy_frac = self._total_busy / max(now - self._last_report, 1e-6)
        self.log.info(
            "in %s dBFS | out %s dBFS | %.0f ms/%.0f ms window (max %.0f) | load %3.0f%% | underruns %d",
            db(self._in_peak),
            db(self._out_peak),
            avg_ms,
            1000.0 * self.step_seconds,
            1000.0 * self._window_max,
            100.0 * busy_frac,
            self.fifo.underruns,
        )
        self._windows = 0
        self._busy = 0.0
        self._window_max = 0.0
        self._total_busy = 0.0
        self._in_peak = 0.0
        self._out_peak = 0.0
        self._last_report = now


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--list-devices", action="store_true", help="list audio devices and exit")
    parser.add_argument("--input", help="input device name or index (default: system microphone)")
    parser.add_argument(
        "--output",
        help='output device name or index (default: "BlackHole 2ch", else system output)',
    )
    parser.add_argument("--model", default=str(ROOT / "models/teto/teto.safetensors"))
    parser.add_argument("--index", help="FAISS .index file (default: models/teto/KasaneTeto.index)")
    parser.add_argument("--no-index", action="store_true", help="disable FAISS index blending")
    parser.add_argument("--embedder", help="ContentVec/HuBERT safetensors (default: auto)")
    parser.add_argument("--rmvpe", default=str(ROOT / "models/rmvpe/rmvpe.safetensors"))
    parser.add_argument("--pitch", type=float, default=12.0, help="pitch shift in semitones (default 12)")
    parser.add_argument(
        "--index-rate", type=float, default=0.5, help="FAISS blend ratio 0..1 (default 0.5)"
    )
    parser.add_argument(
        "--dtype", choices=("float32", "float16"), default="float32", help="model dtype"
    )
    parser.add_argument(
        "--step", type=float, default=0.2, help="chunk hop in seconds (default 0.2)"
    )
    parser.add_argument(
        "--context", type=float, default=0.5, help="past context in seconds (default 0.5)"
    )
    parser.add_argument(
        "--fade", type=float, default=0.04, help="crossfade in seconds (default 0.04)"
    )
    parser.add_argument("--input-gain", type=float, default=0.0, help="input gain in dB (default 0)")
    parser.add_argument(
        "--output-gain", type=float, default=0.0, help="output gain in dB (default 0)"
    )
    parser.add_argument(
        "--tui",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="show the live transcript and level dashboard (default: on in a terminal)",
    )
    parser.add_argument(
        "--no-transcribe",
        action="store_true",
        help="do not run the local Whisper model for live captions",
    )
    parser.add_argument(
        "--whisper-model",
        default="mlx-community/whisper-base-mlx",
        help="MLX Whisper model for live captions (default: mlx-community/whisper-base-mlx)",
    )
    parser.add_argument("--language", help="Whisper language code (default: auto-detect)")
    parser.add_argument(
        "--prebuffer",
        type=float,
        default=0.35,
        help="seconds of converted audio buffered before playback starts (default 0.35)",
    )
    return parser.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    log = get_logger("live")
    if args.list_devices:
        print_devices()
        return 0

    use_tui = args.tui if args.tui is not None else sys.stdout.isatty()

    devices = sd.query_devices()
    try:
        in_dev = resolve_device(args.input, "input", devices)
        if args.output is None:
            out_dev = default_blackhole_output(devices)
            if out_dev is None:
                out_dev = resolve_device(None, "output", devices)
                log.warning("BlackHole not found; using system output instead")
        else:
            out_dev = resolve_device(args.output, "output", devices)
    except RuntimeError as exc:
        log.error("%s", exc)
        return 1

    in_info = devices[in_dev]
    out_info = devices[out_dev]
    in_rate = int(round(float(in_info["default_samplerate"])))
    out_rate = int(round(float(out_info["default_samplerate"])))
    out_channels = 2 if out_info["max_output_channels"] >= 2 else 1

    model = Path(args.model).expanduser()
    if not model.exists():
        log.error("model not found: %s", model)
        return 1
    index = None
    if not args.no_index:
        candidate = (
            Path(args.index).expanduser() if args.index else model.parent / "KasaneTeto.index"
        )
        if candidate.exists():
            index = str(candidate)
        elif args.index:
            log.error("index not found: %s", candidate)
            return 1
        else:
            log.warning("index not found at %s; running without it", candidate)
    rmvpe = Path(args.rmvpe).expanduser()
    if not rmvpe.exists():
        log.error("RMVPE model not found: %s", rmvpe)
        return 1

    log.info("loading model %s", model)
    vc = VoiceConverter(
        PipelineConfig(
            model=str(model),
            index=index,
            embedder=str(Path(args.embedder).expanduser()) if args.embedder else None,
            rmvpe=str(rmvpe),
            pitch_shift=args.pitch,
            index_rate=args.index_rate,
            dtype=args.dtype,
        )
    )
    try:
        converter = StreamConverter(
            vc,
            StreamConfig(args.step, args.context, args.fade),
            pitch_shift=args.pitch,
            index_rate=args.index_rate,
        )
    except ValueError as exc:
        log.error("%s", exc)
        return 1
    log.info("warming up the model...")
    converter.warmup()

    monitor: Monitor | None = Monitor() if use_tui else None
    transcriber: Transcriber | None = None
    transcribe_label = "off"
    note = ""
    if monitor is not None and not args.no_transcribe:
        transcriber = Transcriber(monitor, args.whisper_model, args.language, log)
        log.info("loading caption model %s...", args.whisper_model)
        if transcriber.prepare():
            name = args.whisper_model.rsplit("/", 1)[-1].removesuffix("-mlx")
            transcribe_label = name + (f" · {args.language}" if args.language else "")
        else:
            note = f"Captions unavailable: {transcriber.error}"
            log.warning("live captions disabled: %s", transcriber.error)
            transcriber = None
            transcribe_label = "unavailable"
        if monitor is not None and note:
            monitor.set_note(note)

    info = DashboardInfo(
        input_name=in_info["name"],
        output_name=out_info["name"],
        input_rate=in_rate,
        output_rate=out_rate,
        pitch=args.pitch,
        index_rate=args.index_rate,
        has_index=index is not None,
        dtype=args.dtype,
        step_ms=args.step * 1000,
        context_ms=args.context * 1000,
        fade_ms=args.fade * 1000,
        routing_blackhole="blackhole" in out_info["name"].lower(),
        transcribe_label=transcribe_label,
    )

    fifo = AudioFifo()
    processor = LiveProcessor(
        converter,
        fifo,
        in_rate,
        out_rate,
        10.0 ** (args.input_gain / 20.0),
        10.0 ** (args.output_gain / 20.0),
        log,
        monitor=monitor,
        transcriber=transcriber,
    )

    def input_callback(indata, _frames, _time_info, status):
        if status:
            log.warning("input: %s", status)
        processor.submit(indata[:, 0].copy())

    def output_callback(outdata, frames, _time_info, status):
        if status:
            log.warning("output: %s", status)
        mono = fifo.read(frames)
        if out_channels == 1:
            outdata[:, 0] = mono
        else:
            outdata[:] = mono[:, None]

    log.info("input:  %s (%d Hz, mono)", in_info["name"], in_rate)
    log.info(
        "output: %s (%d Hz, %s)",
        out_info["name"],
        out_rate,
        "stereo" if out_channels == 2 else "mono",
    )
    log.info(
        "settings: pitch %+g st | index rate %.2f%s | %s | step %.0f ms, context %.0f ms, fade %.0f ms",
        args.pitch,
        args.index_rate,
        "" if index else " (no index)",
        args.dtype,
        args.step * 1000,
        args.context * 1000,
        args.fade * 1000,
    )

    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())

    root_logger = logging.getLogger("tetovox")
    saved_handlers = list(root_logger.handlers)
    if monitor is not None:
        for handler in saved_handlers:
            root_logger.removeHandler(handler)
        root_logger.addHandler(MonitorLogHandler(monitor))

    in_stream = None
    out_stream = None
    output_started = False
    failure: str | None = None
    started_at = time.monotonic()
    prebuffer_frames = max(0, int(round(args.prebuffer * out_rate)))

    def start_output() -> None:
        nonlocal output_started
        if output_started:
            return
        if out_stream is not None:
            out_stream.start()
        output_started = True
        if monitor is not None:
            monitor.mark_started()
        log.info(
            'live! pick "%s" as the microphone in your app; Ctrl+C to stop',
            out_info["name"],
        )

    try:
        processor.start()
        if transcriber is not None:
            transcriber.start()
        out_stream = sd.OutputStream(
            device=out_dev,
            channels=out_channels,
            samplerate=out_rate,
            dtype="float32",
            callback=output_callback,
        )
        in_stream = sd.InputStream(
            device=in_dev,
            channels=1,
            samplerate=in_rate,
            dtype="float32",
            callback=input_callback,
        )
        in_stream.start()
        if monitor is not None:
            monitor.set_status("buffering")
            console = Console()
            with Live(
                console=console,
                screen=True,
                auto_refresh=False,
                redirect_stdout=True,
                redirect_stderr=True,
            ) as live:
                while not stop.is_set():
                    if not output_started:
                        buffered = fifo.buffered()
                        if buffered >= prebuffer_frames or time.monotonic() - started_at > 10.0:
                            start_output()
                    snap = monitor.snapshot()
                    size = console.size
                    live.update(
                        build_dashboard(snap, info, size.width, size.height), refresh=True
                    )
                    stop.wait(1.0 / 15.0)
        else:
            deadline = time.monotonic() + 10.0
            while not stop.is_set() and not output_started:
                if fifo.buffered() >= prebuffer_frames or time.monotonic() > deadline:
                    start_output()
                else:
                    stop.wait(0.01)
            while not stop.wait(0.25):
                pass
    except KeyboardInterrupt:
        pass
    except Exception as exc:
        failure = str(exc)
    finally:
        stop.set()
        if in_stream is not None:
            try:
                in_stream.stop()
                in_stream.close()
            except Exception:
                pass
        processor.stop()
        if out_stream is not None:
            try:
                out_stream.stop()
                out_stream.close()
            except Exception:
                pass
        processor.join(timeout=5)
        if transcriber is not None:
            transcriber.stop()
        if monitor is not None:
            for handler in list(root_logger.handlers):
                root_logger.removeHandler(handler)
            for handler in saved_handlers:
                root_logger.addHandler(handler)
        if failure is not None:
            log.error("audio stream failed: %s", failure)
        log.info("stopped")
    return 1 if failure is not None else 0


if __name__ == "__main__":
    raise SystemExit(main())
