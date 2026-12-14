# Experiments

One directory per experiment. Each experiment has:

- `config.yaml` — dataset, model, prompt version, decoding, seeds
- `run.py` — entry point
- `report.md` — hypothesis, result, effect size, limitations
- `metrics.json` — machine-readable result

## Planned experiments

| ID | Question |
|---|---|
| E1 | Does the LLM judge agree with human empathy ratings? |
| E2 | Does an empathy-aware prompt improve responses? |
| E3 | Do retrieved empathy exemplars improve personalization? |
| E4 | Does DPO/LoRA improve empathy without hurting helpfulness? |
| E5 | Does activation steering produce a controllable empathy trade-off? |
| E6 | Does a synthetic benchmark transfer to real calls? |
| E7 | Are judge scores biased across groups? |
