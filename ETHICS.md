# Ethics and responsible use

This project evaluates call center conversations. That is a high-impact domain, especially when scores are attached to people.

## Non-negotiable rules

1. **Human in the loop.** Scores are decision support for coaching and QA triage. They must not automatically trigger firing, promotion, discipline, or pay decisions.
2. **No real customer data in this repository.** Use synthetic or publicly licensed data. Real pilots must be anonymized, consented, access-controlled, and kept outside git.
3. **Evidence over labels.** Every score should point to a transcript span and/or timestamp. A score without evidence is not reviewable.
4. **Abstain when uncertain.** The judge must be able to say "insufficient evidence" and route the call to a human.
5. **Measure bias.** Report score gaps across gender, age, accent, dialect, emotion, and call type. Do not deploy a judge without a bias audit.
6. **Localization.** Turkish empathy is not a translation of English empathy. Rubrics and anchors must be written and reviewed by native Turkish speakers.
7. **Privacy.** Redact PII before transcription or storage. Keep raw audio in a controlled environment. Log minimal metadata.
8. **Transparency.** Document model versions, prompts, decoding parameters, dataset versions, and known limitations.
9. **Appropriate empathy, not maximal empathy.** Over-apology, sycophancy, fake empathy, and empty promises are failures, not wins.
10. **No company affiliation.** This is a personal project. It does not use employer or client data, branding, or confidential information.

## Known risks

- ASR errors can change a score, especially for names, prices, dates, and commitment periods.
- LLM judges can be biased by verbosity, politeness, sentiment, and position.
- A synthetic benchmark can overestimate performance on real calls.
- Empathy ratings are culturally and individually variable.
- Automated scores can create a false sense of objectivity.

## Reporting

If you find a bias, privacy, or safety issue, open a private security advisory or contact the maintainer. Do not publish personal data in an issue.
