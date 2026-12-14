# Data licenses and provenance

No raw audio, transcripts, or model weights are committed to this repository. Download scripts fetch data into `data/`, which is gitignored.

Before using a dataset, verify its current license and terms on the source page. This table is a research note, not legal advice.

## Primary sources

| Source | What it provides | License | Used for |
|---|---|---|---|
| [Turkish customer service conversations](https://huggingface.co/datasets/emreseyhan/Turkish-customer-service-conversations) | 2,695 Turkish customer-service dialogues in ChatML format | CC BY 4.0 (derived from a Kaggle dataset) | Scenario seeds, empathy/QA patterns |
| [Synthetic Turkish TTS Data](https://huggingface.co/datasets/Anilosan15/Synthetic_Turkish_TTS_Data) | 13,000 synthetic Turkish TTS clips, ~28h50m, 4 speakers, 16 kHz | CC BY 4.0 | Synthetic call generation, ASR tests |
| [Turkish ASR Benchmark](https://huggingface.co/datasets/RsGoksel/turkish-asr-benchmark-public) | Public Turkish ASR test sets + normalizer + scorer | CC BY 4.0 | ASR model comparison |
| [ISSAI Turkish Speech Corpus](https://huggingface.co/datasets/issai/Turkish_Speech_Corpus) | 218.2 hours, 186,171 utterances | MIT | Turkish ASR training/evaluation |
| [TR-Full Dataset](https://huggingface.co/datasets/veripazari/tr-full-dataset) | 41,427 segments, 222 speakers, emotion labels | CC BY 4.0 | ASR + emotion experiments |
| [Turkish Emotional Speech (11h)](https://huggingface.co/datasets/atasoglu/turkish-emotional-speech-11h) | Synthetic emotional speech, 8 emotions, 5 speakers | Apache 2.0 | Empathy/prosody experiments |

## Notes

- The Turkish customer-service dialogue set appears to contain translated material. Clean and localize it before using it as a Turkish benchmark.
- Synthetic TTS is not a substitute for real call center audio. Report sim-to-real gaps.
- Do not mix licenses in a way that changes the terms of a third-party dataset.
- If a dataset is non-commercial, do not use it in a commercial deployment.
