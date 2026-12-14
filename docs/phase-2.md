# Phase 2 — ASR and diarization baseline

## What

- `src/tr_callqa/asr/normalize.py`: Turkish lowercasing, number expansion, punctuation cleanup.
- `src/tr_callqa/asr/metrics.py`: WER, CER, entity extraction, entity recall.
- `src/tr_callqa/asr/base.py`: `ASRResult` and `ASRBackend`.
- `src/tr_callqa/asr/mock.py`: deterministic mock for tests.
- `src/tr_callqa/asr/faster_whisper.py`: lazy `faster-whisper` adapter.
- `src/tr_callqa/audio/vad.py`: dependency-free energy VAD for fixtures.
- `src/tr_callqa/audio/diarization.py`: oracle and lazy pyannote adapters.
- `scripts/run_asr_baseline.py`: end-to-end WER/CER/entity-recall runner.

## Why

The empathy/QA judge can only be as good as the transcript. Turkish ASR errors on names, prices, dates, and commitment periods are especially damaging, so overall WER is not enough. Entity recall is a first-class metric.

## Verification

```bash
python scripts/generate_calls.py --n 6 --audio-mode tone
python scripts/run_asr_baseline.py --backend mock
python -m pytest -q
```

The mock run must produce `wer=0`, `cer=0`, `entity_recall=1` because the mock returns the reference text. That is a plumbing check, not a model result.

## First public ASR run

Eight public Turkish utterances (`atasoglu/turkish-emotional-speech-11h`) were transcribed with `faster-whisper small` and `large-v3-turbo` in Docker. `small`: wideband **WER 7.95% / CER 1.32%**, 8 kHz μ-law **WER 11.76% / CER 2.73%**. `large-v3-turbo`: wideband **WER 1.79% / CER 0.38%**, 8 kHz μ-law **WER 3.87% / CER 1.36%**. See `docs/asr-baseline.md`. This is read speech, not call-center telephony.

## Open items

- Run `faster-whisper` on real Turkish speech (for example, a small licensed clip set) and record WER/CER/entity recall.
- Swap the energy VAD for Silero VAD and compare region boundaries.
- Run pyannote on mixed mono audio and measure diarization error rate against oracle turns.
- Add a speaker-role mapping strategy for pyannote labels (`SPEAKER_00` → agent/customer).
- Add checksums to the download manifest.
