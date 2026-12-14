# Data licensing

This repository contains **code and manifests only**. No dataset files are redistributed, mirrored, or bundled. Every dataset is fetched at runtime by a script from its original host, under the terms set by that host's publisher. Running these scripts means you agree to the upstream terms, not to any license granted by this repository.

The code is Apache-2.0. **That license does not extend to any dataset.** Each source keeps its own license.

## Included in the manifest

| Source | Declared license | Status | Commercial use | Role |
|---|---|---|---|---|
| [Turkish Emotional Speech (11h)](https://huggingface.co/datasets/atasoglu/turkish-emotional-speech-11h) | Apache-2.0 | verified | yes | Clean synthetic speech/emotion corpus; primary audio fixture |
| [Turkish customer service conversations](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | CC BY 4.0 (declared) | declared_only | yes, per card | Text-only scenario seeds; attribute both layers |
| [Turkish ASR Benchmark](https://huggingface.co/datasets/RsGoksel/turkish-asr-benchmark-public) | mixed per subset: CC BY 4.0 / CC0; scripts MIT | mixed | per subset | ASR evaluation only; keep per-subset bookkeeping |

### Caveats

- `emreseyhan/...` is a ChatML reformat of a Kaggle dataset. The original Kaggle metadata says "Other (specified in description)" while the description says CC BY 4.0. Treat the license as **declared, not verified**. Attribute `emreseyhan` and Anıl Sevinç.
- `RsGoksel/...` mixes subsets. Common Voice carries a "do not attempt speaker identification" clause. Do not flatten the licenses into one.
- `atasoglu/...` is fully synthetic (TTS voices). Intended emotion labels and judged emotion can disagree; treat labels as noisy.

## Deliberately excluded

These were reviewed and are **not** used. They remain documented so a future contributor does not silently add them.

| Source | Why excluded |
|---|---|
| `issai/Turkish_Speech_Corpus` | Declared MIT, but the audio is third-party broadcast content collected from YouTube; the upstream rights do not support that grant. Do not redistribute or bundle. |
| `veripazari/tr-full-dataset` | A merge of 88 source datasets published under a single blanket CC BY 4.0. Per-source terms are not traceable. Duplicate of `Codyfederer/tr-full-dataset`. |
| `Anilosan15/Synthetic_Turkish_TTS_Data` | Audio was generated with a TTS service whose terms disallow commercial use without a separate agreement and require provider credit. The `cc` tag is not a valid SPDX identifier. Treat as non-commercial/experimental at best; do not make it the default. |

## Attribution

If you use or publish results from these datasets, cite the sources above and their originating papers, following each upstream card. CC BY 4.0 attribution must be preserved in derived artifacts, including model cards and papers.

## Operational rules

1. `data/manifests/sources.yaml` must record `license.status` (`verified`, `declared_only`, `mixed`, `conflicting`, `invalid`). Excluded sources use `conflicting` or `invalid`.
2. Pin a dataset revision/commit hash. Licenses and file contents change.
3. CI must reject commits containing `*.wav`, `*.flac`, `*.parquet`, or dataset JSON files.
4. Never put real customer calls or PII in this repository.
5. If a source looks misattributed, open an issue; it will be removed from the manifest.

Last reviewed: 2026-12-14.
