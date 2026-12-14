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

## Protected attributes

- Use **self-reported or human-annotated** gender, age band, accent, and region labels only.
- Do **not** infer protected attributes from voice. Voice-based gender/age/accent inference is itself a privacy and bias hazard.
- If a dataset does not provide a protected attribute, report "unknown" rather than guessing.
- Aggregate bias reports; never publish per-person attributes.

## Annotation welfare

- Call content can include anger, threats, or distress. Annotators must be told this before starting.
- Cap annotation sessions, provide a break path, and allow opting out of a sample.
- Do not use unpaid crowd labor for potentially distressing content.

## Retention and deletion

- Keep raw audio only as long as the experiment needs it; delete it after the metrics artifact is produced.
- Store derived transcripts separately from raw audio.
- Provide a deletion path for any pilot data and document it in the experiment report.

## PII redaction

- Redact names, phone numbers, TCKN, account/card numbers, addresses, and email before transcription or storage.
- Test the redaction step on synthetic strings; do not use real PII to test it.
- Keep a redaction log with counts, not values.

## Incident response

1. Stop the experiment.
2. Remove the exposed artifact from git history if needed.
3. Rotate any exposed credential.
4. Document the incident without personal data.
5. Add a regression test or policy check.

## Known risks

- ASR errors can change a score, especially for names, prices, dates, and commitment periods.
- LLM judges can be biased by verbosity, politeness, sentiment, and position.
- A synthetic benchmark can overestimate performance on real calls.
- Empathy ratings are culturally and individually variable.
- Automated scores can create a false sense of objectivity.

## Reporting

If you find a bias, privacy, or safety issue, open a private security advisory or contact the maintainer. Do not publish personal data in an issue.
