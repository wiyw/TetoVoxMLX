# TetoVoxMLX

Real-time RVC v2 voice changer on Apple Silicon. Speak into your microphone and
hear Kasane Teto through BlackHole 2ch, so Discord, OBS, Zoom or any other app
can use "BlackHole 2ch" as its microphone. In a terminal it shows a live
dashboard with input/output levels and a transcript of what you say.

Everything runs locally on MLX: the voice conversion and the optional Whisper
captions both run on Apple Silicon, nothing is sent to the cloud.

## Requirements

- macOS on Apple Silicon
- [uv](https://docs.astral.sh/uv/)
- [BlackHole 2ch](https://existential.audio/blackhole/) for routing into other apps
- Optional: a Multi-Output Device in Audio MIDI Setup (BlackHole 2ch + your
  speakers/headphones) if you also want to hear the converted voice live

## Quick start

```bash
git clone https://github.com/wiyw/TetoVoxMLX.git
cd TetoVoxMLX
./start.sh
```

On the first run `start.sh` will:

1. Install the Python dependencies with `uv`.
2. Download the voice and helper models (~1.1 GB) from Hugging Face, verify
   their SHA-256 checksums and convert them to MLX safetensors.
3. Warm up the model and start converting.

Then choose **BlackHole 2ch** as the microphone in the app you want to talk
through. Press `Ctrl+C` to stop.

### Live dashboard

In a terminal you will see a full-screen dashboard:

- **MIC INPUT** and **OUTPUT** — scrolling waveforms, level meters and peak,
  RMS and peak-hold readings in dBFS. If the meters move, audio is flowing; if
  the output meter moves but the mic meter is flat, the input device is wrong.
- **LIVE TRANSCRIPT** — your speech transcribed locally with Whisper as you
  talk (partial lines in cyan while you speak, finalized lines in white). The
  first TUI run downloads the small `whisper-base` MLX model (~140 MB).
- **Status bar** — conversion load, window time, output buffer and underrun
  count (`0` means clean playback), plus a routing reminder.

Use `--no-transcribe` to skip captions (and their model/CPU cost), or
`--no-tui` to get the classic line logger instead. The dashboard is also
disabled automatically when stdout is not a terminal.

### Using it in OBS

1. Start `./start.sh` and leave it running.
2. In OBS, under **Sources**, click `+` → **Audio Input Capture** → add a new
   source and pick **BlackHole 2ch** as its device.
3. Make sure the source is not muted and its track is enabled (check the
   speaker icon and **Advanced Audio Properties** → Tracks).
4. To hear the voice through your own speakers while streaming/recording, open
   the source's **Properties** → **Audio Monitoring** → **Monitor and Output**
   (enable **Advanced Audio Properties** if needed), or use a Multi-Output
   Device as described below. **Monitor Off** sends the voice only to the
   stream/recording, so you will not hear it yourself.

If OBS shows no audio: check the source is not muted, that its volume is up,
check the output meter in the dashboard is moving, and grant microphone access
to your terminal under **System Settings → Privacy & Security → Microphone**.
Pick a non-Bluetooth input (e.g. `--input "MacBook Air Microphone"`) if your
Bluetooth headset is asleep or at a different sample rate.

### Hearing it yourself

By default the converted audio only goes to BlackHole. To monitor it while
still routing it to apps:

1. Open **Audio MIDI Setup** → `+` → **Create Multi-Output Device**.
2. Check **BlackHole 2ch** and your speakers/headphones.
3. Run `./start.sh --output "Multi-Output Device"`.

Or, for a quick test without other apps:

```bash
./start.sh --output "MacBook Air Speakers"
```

## Pulling the models

The model files are not stored in git. To download and convert them without
starting the app:

```bash
uv run download_models.py
```

The script resumes interrupted downloads, skips files that already match their
checksum, and skips conversion when the safetensors are up to date. Use
`--force` to re-download and reconvert everything, or `--models-dir DIR` to use
another folder.

| Local file | Source | Size |
| :--- | :--- | ---: |
| `models/teto/KasaneTeto.pth` | [SinsuSquid/Kasane-Teto-UTAU-RVC-v2](https://huggingface.co/SinsuSquid/Kasane-Teto-UTAU-RVC-v2) | 53 MB |
| `models/teto/KasaneTeto.index` | same | 128 MB |
| `models/contentvec/pytorch_model.bin`, `config.json` | [lengyue233/content-vec-best](https://huggingface.co/lengyue233/content-vec-best) | 361 MB |
| `models/rmvpe/rmvpe.pt` | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI) | 173 MB |

Each file is pinned by size and SHA-256 in `download_models.py`. The following
MLX files are generated next to the downloads:

- `models/teto/teto.safetensors`
- `models/contentvec/contentvec.safetensors`
- `models/rmvpe/rmvpe.safetensors`

## Usage

```bash
./start.sh [options]          # or: uv run live.py [options]
./start.sh --list-devices
```

Common options:

| Option | Default | Meaning |
| :--- | :--- | :--- |
| `--input DEVICE` | system microphone | input device name (substring) or index |
| `--output DEVICE` | BlackHole 2ch, else system output | output device name or index |
| `--pitch SEMITONES` | `12` | pitch shift; use `0` for voice-to-voice, `+12` for a male voice into Teto's range |
| `--index-rate 0..1` | `0.5` | FAISS timbre blending; higher is more distinctly Teto |
| `--no-index` | off | disable the FAISS index |
| `--dtype float32\|float16` | `float32` | model compute dtype |
| `--step SECONDS` | `0.2` | audio processed per hop (lower = lower latency, more CPU) |
| `--context SECONDS` | `0.5` | past audio included with each hop |
| `--fade SECONDS` | `0.04` | crossfade between hops |
| `--input-gain DB` | `0` | input gain in dB |
| `--output-gain DB` | `0` | output gain in dB |
| `--prebuffer SECONDS` | `0.35` | converted audio buffered before playback starts; prevents underruns |
| `--tui` / `--no-tui` | on in a terminal | show the dashboard / classic log lines |
| `--no-transcribe` | off | disable the live transcript |
| `--whisper-model REPO` | `mlx-community/whisper-base-mlx` | Whisper model for captions (`tiny` is faster) |
| `--language CODE` | auto | caption language, e.g. `en` |
| `--model`, `--index`, `--embedder`, `--rmvpe` | standard paths | override model files |

With `--no-tui` the app logs input/output levels, CPU load and underruns every
two seconds instead. With the defaults it uses about half of one CPU core and
adds roughly 0.6–0.8 s of latency (the prebuffer accounts for ~0.35 s). If CPU
load is too high, try `--context 0.3 --step 0.15`; if it is still choppy, raise
`--prebuffer 0.5`. A higher prebuffer means more latency but fewer dropouts.

## How it works

- `live.py` captures the microphone at its native rate, resamples to 16 kHz,
  converts in overlapping windows, and plays the 40 kHz result to the output
  device through a small audio FIFO.
- `src/tetovox/realtime.py` splits the stream into hops and crossfades each
  converted hop into the next one.
- `src/tetovox/tui.py` renders the terminal dashboard and runs the optional
  Whisper caption thread over the mic stream.
- `src/tetovox/pipeline.py` runs ContentVec features, RMVPE pitch, FAISS
  retrieval and the RVC v2 generator in MLX.
- `src/tetovox/rvc/` contains the MLX ports of the RVC networks.
- `convert_model.py` converts PyTorch checkpoints to safetensors without
  requiring PyTorch; `download_models.py` runs it for the default models.

## Models and credits

- **Kasane Teto** RVC v2 model by [SinsuSquid](https://huggingface.co/SinsuSquid/Kasane-Teto-UTAU-RVC-v2)
  (trained on the official Twindrill studio voicebank). Character and voice
  by Twindrill / Oyamano Mayo. The model is distributed under the
  [Twindrill Voice License Guidelines](https://kasaneteto.jp/guideline/voice.html):
  non-commercial fan works with attribution. It is not included in this
  repository; `download_models.py` fetches it from its original host.
- **ContentVec** checkpoint from [lengyue233/content-vec-best](https://huggingface.co/lengyue233/content-vec-best).
- **RMVPE** pitch estimator from [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI) (RVC project).
- **Whisper** live captions via [mlx-whisper](https://github.com/ml-explore/mlx-examples/tree/main/whisper) and the MLX conversion of OpenAI's Whisper models (`mlx-community/whisper-base-mlx`).
