# ASR baseline on public Turkish speech

## What is run

- Eight utterances from `atasoglu/turkish-emotional-speech-11h` (public, Apache-2.0, synthetic/read speech).
- `faster-whisper small`, CPU, int8, in a Docker container.
- Turkish normalization and WER/CER from `src/tr_callqa/asr/metrics.py`.

This is a **plumbing and sanity baseline**, not a call-center benchmark. The audio is read speech at 48 kHz, not 8 kHz telephony, and the sample is eight utterances.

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

## Result (v0.1.3)

| Model | n | WER | CER |
|---|---:|---:|---:|
| `faster-whisper small`, CPU, int8 | 8 | **7.95%** | **1.32%** |

Artifact: `docs/results/asr_baseline_v0.1.3.json`.

This is a read-speech sanity baseline, not a call-center result.

## What it measures

- corpus-level WER and CER on eight utterances,
- per-utterance hypothesis/reference pairs.

## What it does not measure

- Call-center audio, accents, background noise, or telephony codecs.
- Entity WER (tariff, TL amount, date, commitment period).
- Real agent–customer turn-taking.
- Diarization.

## Next

- Run the same clips through `large-v3-turbo` and a Turkish fine-tune.
- Add 8 kHz μ-law versions and compare WER.
- Move to a licensed Turkish call-center sample or the AppTek benchmark for a real ASR evaluation.
- Add entity-level WER on telecom scenarios.
