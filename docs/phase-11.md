# Phase 11 — v0.1.6 hybrid judges and interview dashboard

## What changed

- Hybrid evaluation of the three judges on the same 40 pairs.
- **3-model score mean**: 39/40; covers all 3 Jev misses and 9/10 local misses.
- **Mean + rule compliance**: 40/40 on synthetic pairs, 0/40 clean flags.
- **Majority vote**: 37/40 (worse than the best single model).
- **Consensus triage**: 29/40 auto, 11/40 human review, 0/40 all-miss.
- Plain-language interview dashboard with purpose block, glossary, guided tour, and hybrid panel.

## Key nuance

Gemini + compliance and Jev + compliance also reach 40/40. The ensemble does not beat the best single model on raw count; its value is reducing dependence on one provider's blind spot. The 40/40 result is synthetic and uses the same generator's compliance rules; clean-only false positives and real calls are still untested.

## Limits

- No human validation.
- No licensed call-center audio.
- No clean-only false-positive benchmark.
- 9B remains a one-pair CPU smoke test.
