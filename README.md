# TetoVoxMLX

Real-time RVC v2 voice changer on Apple Silicon. Speak into your microphone and
hear Kasane Teto through BlackHole 2ch, so Discord, OBS, Zoom or any other app
can use "BlackHole 2ch" as its microphone.

Everything runs locally on MLX (no PyTorch at runtime).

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

```text
input:  MacBook Air Microphone (44100 Hz, mono)
output: BlackHole 2ch (48000 Hz, stereo)
live! pick "BlackHole 2ch" as the microphone in your app; Ctrl+C to stop
```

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
| `--model`, `--index`, `--embedder`, `--rmvpe` | standard paths | override model files |

The app logs input/output levels, CPU load and underruns every two seconds.
With the defaults it uses about half of one CPU core and adds roughly 0.3–0.4 s
of latency. If CPU load is too high, try `--context 0.3 --step 0.15`.

## How it works

- `live.py` captures the microphone at its native rate, resamples to 16 kHz,
  converts in overlapping windows, and plays the 40 kHz result to the output
  device through a small audio FIFO.
- `src/tetovox/realtime.py` splits the stream into hops and crossfades each
  converted hop into the next one.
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
