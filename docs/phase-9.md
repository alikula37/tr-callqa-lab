# Phase 9 — v0.1.4 extensions

## What changed

- **Prompt-variant semantic stability**: reworded prompt + reversed dimension order, and an irrelevant neutral prefix. Five pairs, both decision models. Mean absolute score movement **0.021–0.050**, Spearman **0.939–1.000**.
- **Local 4B scale-up**: 20 full-dialogue pairs (40 tasks) with the original single-slot configuration. Detection **15/20**, mean delta **0.350**; Gemini **19/20**, Jev **20/20** on the same tasks.
- **ASR `large-v3-turbo`**: wideband **WER 1.79% / CER 0.38%**; 8 kHz μ-law **WER 3.87% / CER 1.36%**.
- `--cpu-threads` for ASR and `--concurrency` for the pair judge.

## Engineering notes

- A four-slot `llama.cpp` configuration (`-np 4`, concurrency 4) improved aggregate throughput on a small test but changed scores (pair_0000 clean 2.25 → 2.00) and had worse per-task latency. The v0.1.4 comparison therefore uses the single-slot configuration; v0.1.5 extends the same configuration to all 40 pairs.
- The local 4B can show a larger mean clean−defect delta than Gemini while detecting fewer pairs. Detection rate and model agreement must be reported together; a large delta alone is not evidence of a better judge.
- Pusula-9B is still limited by CPU speed on this host (>20 minutes per task). No larger machine is available; the 9B result remains a runtime smoke test.

## Verification

```bash
python -m ruff check .
python -m pytest -q
```

## Limits

- Synthetic ground truth and model-to-model agreement only; no human validation.
- The ASR sample is read speech, not call-center telephony.
- Five prompt-stability pairs are a probe, not a full semantic-stability guarantee.
