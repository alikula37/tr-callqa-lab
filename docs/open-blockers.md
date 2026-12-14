# Open blockers (as of v0.1.7)

These are the items that cannot be completed honestly on the current machine or without external data.

## 1. Human empathy labels

- A 40-call labeling batch exists (157 response tasks, 10 shared calibration tasks).
- No labels have been collected, so there is no human E1, no human–judge ICC, and no human validity claim.
- `valid_for_inference` stays `false` for every synthetic judge artifact.
- Unblock: two independent native-Turkish raters, adjudication, and a reliability gate (see `docs/labeling-runbook.md`).

## 2. Licensed call-center ASR

- The ASR baseline uses eight public read utterances from `atasoglu/turkish-emotional-speech-11h`.
- There is no licensed Turkish call-center audio, no 8 kHz telephony corpus, and no entity-labeled telecom test set in this repository.
- The 8 kHz μ-law round-trip models quantization only; it does not model packet loss, jitter, background noise, or accents.
- Unblock: a licensed call-center sample or the AppTek benchmark, plus entity annotations for tariff, TL amount, date, and commitment period.

## 3. 9B-class local judge

- Pusula-9B Q3_K_M loads and runs with `llama.cpp` in Docker (`--jinja`, 4k context).
- On this host (Ryzen 7 7735HS, Docker VM limited to 7.36 GiB) it needs **>20 minutes per task** and needs at least 800 output tokens.
- One `missing_verification` pair was scored (clean 2.90 / defect 3.00) and was not detected. That is a runtime smoke test, not a model ranking.
- Unblock: a GPU or a host with more RAM/CPU, or a smaller 9B quant with a shorter prompt. No larger machine is available for this project right now.

## 4. What is *not* blocked

- 40-pair synthetic decision-model evaluation.
- Expanded 120-pair decision-model + rule evaluation.
- Local 4B evaluation on a 40-pair subset (30/40 detection); full 120 is CPU-limited.
- Hybrid judge ensemble and compliance-gated union (120/120 on the expanded synthetic pairs).
- Prompt-variant and repeat-consistency checks.
- Public read-speech ASR baselines with `small` and `large-v3-turbo`.
- Rule-based compliance checks on synthetic calls.
