# Phase 1 — data manifest and synthetic calls

## What

- `data/manifests/sources.yaml`: pinned revisions, license status, scope, and exclusions.
- `DATA_LICENSES.md`: a defensible license review.
- `scripts/download_data.py`: dry-run-first downloader that refuses excluded sources.
- `scripts/generate_calls.py`: reproducible synthetic Turkish calls.
- `src/tr_callqa/audio/`: WAV I/O, TTS adapters, telephone-channel simulation.
- `src/tr_callqa/data/`: scenario templates, defect injection, call schema.

## Why

The lab needs a controlled cold start without real customer data. Synthetic calls also give us known ground truth for defects, which is hard to obtain from real calls.

## Decisions

- The default is **no audio**. `--audio-mode tone` is an explicit deterministic plumbing signal, not a speech model and not a benchmark.
- Real speech can be plugged in through `WavClipTTS` or a future TTS adapter with a clear license.
- Three sources are excluded: `issai/Turkish_Speech_Corpus` (YouTube-sourced), `veripazari/tr-full-dataset` (88-source re-license), and `Anilosan15/Synthetic_Turkish_TTS_Data` (TTS service terms/non-commercial ambiguity).
- Defect injection is heuristic and labeled in `calls.jsonl`. It is not a substitute for human labels.

## Verification

```bash
python scripts/download_data.py --dry-run --source all
python scripts/generate_calls.py --n 12 --audio-mode tone
python -m pytest -q
python -m ruff check .
```

Expected: three downloadable sources, excluded sources refused, 12 calls generated, and all tests pass.

## Known limits

- Tone audio is not intelligible; it cannot validate ASR quality.
- Synthetic dialogues are templates, not natural Turkish conversation.
- The telephone simulation is approximate.
- No human labels yet; empathy/QA claims must wait for Phase 3–4.
