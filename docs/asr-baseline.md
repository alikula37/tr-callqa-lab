# ASR baseline on public Turkish speech

## What is run

- Eight utterances from `atasoglu/turkish-emotional-speech-11h` (public, Apache-2.0, synthetic/read speech).
- `faster-whisper small` and `large-v3-turbo`, CPU, int8, in a Docker container.
- Wideband (48 kHz FLAC) and an **8 kHz μ-law round-trip** variant.
- Turkish normalization and WER/CER from `src/tr_callqa/asr/metrics.py`.

This is a **plumbing and sanity baseline**, not a call-center benchmark. The audio is read speech, the sample is eight utterances, and the 8 kHz variant models quantization only, not packet loss or codec delay.

## Reproduce

```bash
python scripts/prepare_asr_samples.py --n 8
docker run --rm \
  -v "$PWD:/repo" \
  -v "$PWD/data/processed/asr_samples:/data" \
  -v "C:/path/to/asr_cache:/cache" \
  -e HF_HOME=/cache \
  python:3.12-slim sh -c \
  "pip install faster-whisper 'av<19' --quiet && PYTHONPATH=/repo/src python /repo/scripts/run_asr_clips.py --manifest /data/manifest.jsonl --audio-root /data --model small --out /data/results_small.json"
```

For the telephone-channel variant:

```bash
docker run --rm \
  -v "$PWD:/repo" \
  -v "$PWD/data/processed/asr_samples:/data" \
  -v "C:/path/to/asr_cache:/cache" \
  -e HF_HOME=/cache \
  python:3.12-slim sh -c \
  "pip install faster-whisper 'av<19' --quiet && PYTHONPATH=/repo/src python /repo/scripts/make_telephone_clips.py --manifest /data/manifest.jsonl --audio-root /data --out-dir /data/telephone && PYTHONPATH=/repo/src python /repo/scripts/run_asr_clips.py --manifest /data/telephone/manifest.jsonl --audio-root /data/telephone --model small --out /data/results_small_8k.json"
```

## Result (v0.1.3/v0.1.4)

| Condition | Model | n | WER | CER |
|---|---|---:|---:|---:|
| Wideband FLAC | `faster-whisper small`, CPU, int8 | 8 | 7.95% | 1.32% |
| Wideband FLAC | `faster-whisper large-v3-turbo`, CPU, int8, 2 threads | 8 | **1.79%** | **0.38%** |
| 8 kHz μ-law round-trip | `faster-whisper small`, CPU, int8 | 8 | 11.76% | 2.73% |
| 8 kHz μ-law round-trip | `faster-whisper large-v3-turbo`, CPU, int8, 2 threads | 8 | **3.87%** | **1.36%** |

Artifacts:

- `docs/results/asr_baseline_v0.1.3.json`
- `docs/results/asr_baseline_8k_v0.1.3.json`
- `docs/results/asr_baseline_large_v3_turbo_v0.1.4.json`
- `docs/results/asr_baseline_large_v3_turbo_8k_v0.1.4.json`

`large-v3-turbo` cuts wideband WER from **7.95% to 1.79%** and 8 kHz WER from **11.76% to 3.87%** on this sample. Telephony quantization still roughly doubles WER. This is a read-speech sanity baseline, not a call-center result.

## What it measures

- corpus-level WER and CER on eight utterances,
- per-utterance hypothesis/reference pairs.

## What it does not measure

- Call-center audio, accents, background noise, packet loss, or jitter.
- Entity WER (tariff, TL amount, date, commitment period).
- Real agent–customer turn-taking.
- Diarization.

## Next

- Run a Turkish ASR fine-tune or `large-v3` and compare with the turbo baseline.
- Add codec delay/packet-loss simulation and entity-level WER on telecom scenarios.
- Move to a licensed Turkish call-center sample or the AppTek benchmark for a real ASR evaluation.
