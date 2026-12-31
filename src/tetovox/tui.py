"""Terminal dashboard for the live voice changer.

Contains the shared :class:`Monitor` (levels, waveform history, transcript),
the optional Whisper :class:`Transcriber` for live captions, and the Rich
rendering code for the full-screen TUI.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, field

import numpy as np
from rich.console import Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

WAVE_CHARS = " ▁▂▃▄▅▆▇█"


def to_db(linear: float) -> float:
    return 20.0 * math.log10(linear) if linear > 1e-7 else -120.0


def fmt_db(linear: float) -> str:
    db = to_db(linear)
    return "-inf" if db <= -100.0 else f"{db:.1f}"


@dataclass
class TranscriptEntry:
    text: str
    final: bool = True


@dataclass
class Snapshot:
    in_wave: list[float]
    out_wave: list[float]
    in_peak: float
    out_peak: float
    in_hold: float
    out_hold: float
    in_rms: float
    out_rms: float
    load: float
    avg_ms: float
    max_ms: float
    step_ms: float
    underruns: int
    buffered_ms: float
    status: str
    elapsed: float
    transcript: list[TranscriptEntry]
    partial: str
    note: str
    messages: list[str]


class Monitor:
    """Thread-safe state shared by the audio threads, transcriber and TUI."""

    def __init__(self, wave_columns: int = 64, bar_seconds: float = 0.03):
        self._lock = threading.Lock()
        self.wave_columns = wave_columns
        self.bar_seconds = bar_seconds
        self.in_wave: deque[float] = deque([0.0] * wave_columns, maxlen=wave_columns)
        self.out_wave: deque[float] = deque([0.0] * wave_columns, maxlen=wave_columns)
        self._in_acc = 0.0
        self._out_acc = 0.0
        self._in_bar_time = 0.0
        self._out_bar_time = 0.0
        self._in_peak = 0.0
        self._out_peak = 0.0
        self._in_rms = 0.0
        self._out_rms = 0.0
        self._in_hold = 0.0
        self._out_hold = 0.0
        self._hold_time = time.monotonic()
        self.load = 0.0
        self.avg_ms = 0.0
        self.max_ms = 0.0
        self.step_ms = 200.0
        self.underruns = 0
        self.buffered_ms = 0.0
        self.status = "starting"
        self.started = time.monotonic()
        self.transcript: list[TranscriptEntry] = []
        self.partial = ""
        self.note = ""
        self.messages: deque[str] = deque(maxlen=3)

    def mark_started(self) -> None:
        with self._lock:
            self.started = time.monotonic()
            self.status = "live"

    def set_status(self, status: str) -> None:
        with self._lock:
            self.status = status

    def set_note(self, note: str) -> None:
        with self._lock:
            self.note = note

    def record_log(self, message: str) -> None:
        with self._lock:
            self.messages.append(message)

    def set_stats(
        self,
        load: float,
        avg_ms: float,
        max_ms: float,
        step_ms: float,
        underruns: int,
        buffered_ms: float,
    ) -> None:
        with self._lock:
            self.load = load
            self.avg_ms = avg_ms
            self.max_ms = max_ms
            self.step_ms = step_ms
            self.underruns = underruns
            self.buffered_ms = buffered_ms

    @staticmethod
    def _level(peak: float) -> float:
        db = to_db(peak)
        return max(0.0, min(1.0, (db + 60.0) / 60.0))

    def push_input(self, chunk: np.ndarray) -> None:
        self._push("in", chunk)

    def push_output(self, chunk: np.ndarray) -> None:
        self._push("out", chunk)

    def _push(self, side: str, chunk: np.ndarray) -> None:
        if chunk.size == 0:
            return
        now = time.monotonic()
        data = np.asarray(chunk, dtype=np.float32).reshape(-1)
        peak = float(np.max(np.abs(data)))
        rms = float(np.sqrt(np.mean(data * data)))
        with self._lock:
            if side == "in":
                self._in_peak = max(peak, self._in_peak * 0.90)
                self._in_rms = max(rms, self._in_rms * 0.85)
                self._in_hold = max(self._in_hold, peak)
                self._in_acc = max(self._in_acc, peak)
                if now - self._in_bar_time >= self.bar_seconds:
                    self.in_wave.append(self._level(self._in_acc))
                    self._in_acc = 0.0
                    self._in_bar_time = now
            else:
                self._out_peak = max(peak, self._out_peak * 0.90)
                self._out_rms = max(rms, self._out_rms * 0.85)
                self._out_hold = max(self._out_hold, peak)
                self._out_acc = max(self._out_acc, peak)
                if now - self._out_bar_time >= self.bar_seconds:
                    self.out_wave.append(self._level(self._out_acc))
                    self._out_acc = 0.0
                    self._out_bar_time = now

    def set_partial(self, text: str) -> None:
        with self._lock:
            self.partial = text

    def add_transcript(self, text: str) -> None:
        if not text:
            return
        with self._lock:
            if self.transcript and self.transcript[-1].final and self.transcript[-1].text == text:
                return
            self.transcript.append(TranscriptEntry(text))
            del self.transcript[:-200]
            self.partial = ""

    def snapshot(self) -> Snapshot:
        now = time.monotonic()
        with self._lock:
            dt = max(now - self._hold_time, 0.0)
            self._hold_time = now
            decay = 10.0 ** (-(6.0 * dt) / 20.0)
            self._in_hold *= decay
            self._out_hold *= decay
            return Snapshot(
                in_wave=list(self.in_wave),
                out_wave=list(self.out_wave),
                in_peak=self._in_peak,
                out_peak=self._out_peak,
                in_hold=self._in_hold,
                out_hold=self._out_hold,
                in_rms=self._in_rms,
                out_rms=self._out_rms,
                load=self.load,
                avg_ms=self.avg_ms,
                max_ms=self.max_ms,
                step_ms=self.step_ms,
                underruns=self.underruns,
                buffered_ms=self.buffered_ms,
                status=self.status,
                elapsed=now - self.started,
                transcript=list(self.transcript[-6:]),
                partial=self.partial,
                note=self.note,
                messages=list(self.messages),
            )


class MonitorLogHandler(logging.Handler):
    """Sends log warnings/errors to the TUI footer instead of the terminal."""

    def __init__(self, monitor: Monitor):
        super().__init__()
        self.monitor = monitor

    def emit(self, record: logging.LogRecord) -> None:
        try:
            if record.levelno >= logging.WARNING:
                self.monitor.record_log(record.getMessage())
        except Exception:
            pass


class Transcriber:
    """Captures speech from the mic stream and transcribes it with Whisper via MLX."""

    FRAME = 320  # 20 ms at 16 kHz
    FRAME_SECONDS = FRAME / 16000

    def __init__(
        self,
        monitor: Monitor,
        model: str = "mlx-community/whisper-base-mlx",
        language: str | None = None,
        log: logging.Logger | None = None,
    ):
        self.monitor = monitor
        self.model = model
        self.language = language
        self.log = log
        self._mlx_whisper = None
        self._cond = threading.Condition()
        self._incoming: deque[np.ndarray] = deque()
        self._leftover = np.zeros(0, dtype=np.float32)
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.available = False
        self.error = ""

        self._pre_roll: deque[np.ndarray] = deque(maxlen=15)
        self._segment: list[np.ndarray] = []
        self._segment_samples = 0
        self._active = False
        self._silence = 0
        self._speech_seconds = 0.0
        self._last_partial = 0.0
        self._noise_floor = -52.0

    def prepare(self) -> bool:
        """Load the Whisper model (downloading on first run). Returns availability."""
        try:
            import mlx_whisper

            self._mlx_whisper = mlx_whisper
            self._mlx_whisper.transcribe(
                np.zeros(8000, dtype=np.float32),
                path_or_hf_repo=self.model,
                language=self.language,
                temperature=0.0,
                condition_on_previous_text=False,
                verbose=False,
            )
            self.available = True
        except Exception as exc:  # offline, missing model, unsupported platform, ...
            self.available = False
            self.error = str(exc)
        return self.available

    def start(self) -> None:
        if not self.available:
            return
        self._thread = threading.Thread(target=self._run, name="tetovox-whisper", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        with self._cond:
            self._cond.notify_all()
        if self._thread is not None:
            self._thread.join(timeout=5)

    def feed(self, samples16k: np.ndarray) -> None:
        if not self.available or self._stop.is_set():
            return
        with self._cond:
            self._incoming.append(np.asarray(samples16k, dtype=np.float32).reshape(-1))
            self._cond.notify()

    # -- worker -----------------------------------------------------------

    def _run(self) -> None:
        while not self._stop.is_set():
            with self._cond:
                if not self._incoming:
                    self._cond.wait(timeout=0.1)
                chunks = list(self._incoming)
                self._incoming.clear()
            if chunks:
                data = np.concatenate([self._leftover, *chunks])
                n_frames = data.size // self.FRAME
                for i in range(n_frames):
                    frame = data[i * self.FRAME : (i + 1) * self.FRAME]
                    self._process_frame(frame)
                self._leftover = data[n_frames * self.FRAME :].copy()
            if self._active:
                now = time.monotonic()
                if (
                    self._speech_seconds >= 0.45
                    and self._segment_samples >= 8000
                    and now - self._last_partial >= 0.9
                ):
                    self._last_partial = now
                    audio = self._segment_audio()[-16000 * 10 :]
                    text = self._transcribe(audio)
                    if text:
                        self.monitor.set_partial(text)

    def _process_frame(self, frame: np.ndarray) -> None:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        db = to_db(rms)
        start_threshold = max(-45.0, self._noise_floor + 10.0)
        keep_threshold = max(-50.0, self._noise_floor + 6.0)

        if not self._active:
            self._pre_roll.append(frame.copy())
            if db > start_threshold:
                self._active = True
                self._segment = list(self._pre_roll)
                self._segment_samples = self.FRAME * len(self._segment)
                self._speech_seconds = self.FRAME_SECONDS
                self._silence = 0
                self._last_partial = 0.0
            else:
                capped = min(db, self._noise_floor + 6.0)
                self._noise_floor += 0.03 * (capped - self._noise_floor)
                self._noise_floor = max(-65.0, min(-35.0, self._noise_floor))
            return

        self._segment.append(frame.copy())
        self._segment_samples += self.FRAME
        if db > keep_threshold:
            self._silence = 0
            self._speech_seconds += self.FRAME_SECONDS
        else:
            self._silence += 1

        if self._silence >= 35 or self._segment_samples >= 16000 * 15:
            self._finalize()
            return

        now = time.monotonic()
        if (
            self._speech_seconds >= 0.45
            and self._segment_samples >= 8000
            and self._last_partial == 0.0
        ):
            self._last_partial = now

    def _segment_audio(self) -> np.ndarray:
        return np.concatenate(self._segment) if self._segment else np.zeros(0, dtype=np.float32)

    def _finalize(self) -> None:
        audio = self._segment_audio()
        if audio.size >= 3200:
            text = self._transcribe(audio[-16000 * 20 :])
            if text:
                self.monitor.add_transcript(text)
        self._active = False
        self._segment = []
        self._segment_samples = 0
        self._speech_seconds = 0.0
        self._silence = 0
        self._last_partial = 0.0
        self._pre_roll.clear()
        self.monitor.set_partial("")

    def _transcribe(self, audio: np.ndarray) -> str:
        try:
            result = self._mlx_whisper.transcribe(
                np.ascontiguousarray(audio, dtype=np.float32),
                path_or_hf_repo=self.model,
                language=self.language,
                temperature=0.0,
                condition_on_previous_text=False,
                verbose=False,
            )
        except Exception as exc:
            if self.log is not None:
                self.log.warning("transcription failed: %s", exc)
            return ""
        text = " ".join(str(result.get("text", "")).split())
        segments = result.get("segments") or []
        if text and segments:
            no_speech = max(float(s.get("no_speech_prob", 0.0)) for s in segments)
            if no_speech > 0.85:
                return ""
        if len(text) < 2:
            return ""
        return text


@dataclass
class DashboardInfo:
    input_name: str
    output_name: str
    input_rate: int
    output_rate: int
    pitch: float
    index_rate: float
    has_index: bool
    dtype: str
    step_ms: float
    context_ms: float
    fade_ms: float
    routing_blackhole: bool
    transcribe_label: str


def _wave_text(wave: list[float], columns: int, style: str) -> Text:
    bars = wave[-columns:]
    chars = "".join(WAVE_CHARS[int(round(min(1.0, max(0.0, v)) * 8))] for v in bars)
    return Text(chars, style=style, no_wrap=True)


def _level_color(peak: float) -> str:
    db = to_db(peak)
    if db >= -1.0:
        return "red"
    if db >= -12.0:
        return "yellow"
    return "green"


def _channel_panel(
    title: str,
    subtitle: str,
    wave: list[float],
    peak: float,
    hold: float,
    rms: float,
    columns: int,
    wave_style: str,
    border_style: str,
) -> Panel:
    inner = max(16, columns - 4)
    meter_db = to_db(peak)
    filled = int(round(max(0.0, min(1.0, (meter_db + 60.0) / 60.0)) * inner))
    color = _level_color(peak)
    meter = Text()
    if filled:
        meter.append("█" * filled, style=color)
    if filled < inner:
        meter.append("░" * (inner - filled), style="grey30")
    readout = Text()
    readout.append("pk ", style="dim")
    readout.append(f"{fmt_db(peak):>5}", style=color)
    readout.append("  rms ", style="dim")
    readout.append(f"{fmt_db(rms):>5}", style="white")
    readout.append("  hold ", style="dim")
    readout.append(f"{fmt_db(hold):>5}", style="white")
    body = Group(
        _wave_text(wave, inner, wave_style),
        Text(""),
        meter,
        readout,
    )
    return Panel(
        body,
        title=title,
        subtitle=subtitle,
        border_style=border_style,
        padding=(0, 1),
        expand=True,
    )


def _header(info: DashboardInfo, snap: Snapshot, width: int = 120) -> Panel:
    status = snap.status
    if status == "live":
        status_text = Text("● live", style="bold green")
    elif status == "buffering":
        status_text = Text("◌ buffering", style="bold yellow")
    else:
        status_text = Text(f"◌ {status}", style="bold yellow")

    elapsed = int(snap.elapsed)
    clock = f"{elapsed // 60:02d}:{elapsed % 60:02d}"

    top = Table.grid(expand=True)
    top.add_column(ratio=1)
    top.add_column(justify="right")
    title = Text()
    title.append("TetoVoxMLX", style="bold bright_magenta")
    title.append("  real-time Teto voice changer", style="dim")
    top.add_row(title, Text.assemble(status_text, ("  ", ""), (clock, "bold")))

    devices = Text()
    devices.append("mic  ", style="dim")
    devices.append(f"{info.input_name} ({info.input_rate / 1000:g} kHz)", style="bold cyan")
    devices.append("   →   out  ", style="dim")
    devices.append(f"{info.output_name} ({info.output_rate / 1000:g} kHz)", style="bold bright_magenta")

    params = Text()
    params.append("pitch ", style="dim")
    params.append(f"{info.pitch:+g} st", style="white")
    params.append("  ·  index ", style="dim")
    params.append(f"{info.index_rate:.2f}" if info.has_index else "off", style="white")
    params.append("  ·  ", style="dim")
    params.append(f"{info.dtype}", style="white")
    if width < 100:
        params.append("  ·  step/ctx/fade ", style="dim")
        params.append(
            f"{info.step_ms:g}/{info.context_ms:g}/{info.fade_ms:g} ms", style="white"
        )
    else:
        params.append("  ·  step ", style="dim")
        params.append(f"{info.step_ms:g} ms", style="white")
        params.append("  ·  context ", style="dim")
        params.append(f"{info.context_ms:g} ms", style="white")
        params.append("  ·  fade ", style="dim")
        params.append(f"{info.fade_ms:g} ms", style="white")

    return Panel(Group(top, devices, params), padding=(0, 1), border_style="bright_black")


def _visualizer(info: DashboardInfo, snap: Snapshot, width: int) -> Table:
    columns = max(26, min(58, (width - 8) // 2))
    left = _channel_panel(
        "MIC INPUT",
        f"{info.input_name} · dBFS",
        snap.in_wave,
        snap.in_peak,
        snap.in_hold,
        snap.in_rms,
        columns,
        "bold cyan",
        "cyan",
    )
    right = _channel_panel(
        "OUTPUT",
        f"Teto → {info.output_name} · dBFS",
        snap.out_wave,
        snap.out_peak,
        snap.out_hold,
        snap.out_rms,
        columns,
        "bold bright_magenta",
        "bright_magenta",
    )
    grid = Table.grid(expand=True, padding=(0, 0))
    grid.add_column(ratio=1)
    grid.add_column(ratio=1)
    grid.add_row(left, right)
    return grid


def _transcript_panel(info: DashboardInfo, snap: Snapshot, max_lines: int = 5) -> Panel:
    lines: list[Text] = []
    if snap.transcript or snap.partial:
        for entry in snap.transcript[-max_lines:]:
            lines.append(Text(entry.text, style="white"))
        if snap.partial:
            lines.append(Text("▸ " + snap.partial, style="italic bold cyan"))
    elif snap.note:
        lines.append(Text(snap.note, style="yellow"))
    elif info.transcribe_label == "off":
        lines.append(Text("Transcription is disabled (--no-transcribe).", style="dim"))
    else:
        lines.append(Text("Listening for speech… speak into the microphone.", style="dim"))
    return Panel(
        Group(*lines),
        title="LIVE TRANSCRIPT",
        subtitle=info.transcribe_label,
        border_style="blue",
        padding=(0, 1),
    )


def _footer(info: DashboardInfo, snap: Snapshot, width: int) -> Panel:
    load_pct = 100.0 * snap.load
    load_style = "green" if load_pct < 75.0 else "yellow" if load_pct < 95.0 else "red"
    under_style = "green" if snap.underruns == 0 else "yellow" if snap.underruns < 10 else "red"
    buf_style = "green" if snap.buffered_ms >= 100 else "red"

    line = Text()
    line.append("load ", style="dim")
    line.append(f"{load_pct:3.0f}%", style=load_style)
    line.append("  window ", style="dim")
    line.append(f"{snap.avg_ms:.0f}/{snap.step_ms:g} ms", style="white")
    if width >= 100:
        line.append(" (max ", style="dim")
        line.append(f"{snap.max_ms:.0f}", style="white")
        line.append(")", style="white")
    line.append("  buffer ", style="dim")
    line.append(f"{snap.buffered_ms:.0f} ms", style=buf_style)
    line.append("  underruns ", style="dim")
    line.append(f"{snap.underruns}", style=under_style)
    line.append("  ·  Ctrl+C quit" if width < 100 else "  ·  Ctrl+C to quit", style="dim")

    if info.routing_blackhole and info.output_name.lower().find("blackhole") >= 0:
        hint = Text()
        hint.append("Routing  ", style="dim")
        if width >= 100:
            hint.append(
                "pick “BlackHole 2ch” as the mic in OBS/Discord. OBS: + → Audio Input Capture → "
                "BlackHole 2ch; Monitor and Output to hear it.",
                style="white",
            )
        else:
            hint.append(
                "pick “BlackHole 2ch” as the mic in OBS/Discord (OBS: Audio Input Capture).",
                style="white",
            )
    else:
        hint = Text(
            "Routing  output is not BlackHole 2ch: pick it with --output so other apps can hear.",
            style="yellow",
        )

    lines: list[Text] = [line, hint]
    for message in snap.messages[-1:]:
        lines.append(Text(message, style="yellow"))
    return Panel(Group(*lines), padding=(0, 1), border_style="bright_black")


def build_dashboard(
    snap: Snapshot, info: DashboardInfo, width: int = 120, height: int = 40
):
    max_lines = 5 if height >= 28 else 3
    return Group(
        _header(info, snap, width),
        _visualizer(info, snap, width),
        _transcript_panel(info, snap, max_lines),
        _footer(info, snap, width),
    )
