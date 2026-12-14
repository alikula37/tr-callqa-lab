# Local judge models (3B–9B, Turkish-focused)

Goal: run an empathy judge locally, without sending call text to a hosted model. The machine has **RTX 3050 6 GB, 15.2 GB RAM**, so model size and context are constrained.

## Candidates (researched 2026-12-14)

| Model | Size / quant | VRAM | License | Notes |
|---|---|---|---|---|
| [BILGEM-AI/Bilge-9B-base](https://huggingface.co/BILGEM-AI/Bilge-9B-base) | 9.03B, BF16 | ~18 GB / 24 GB | Bilge Community License, gated | TÜBİTAK Turkish-first base; not instruction-tuned |
| [AlperKTS/KTS-Bilge-9B-Sohbet-GGUF](https://huggingface.co/AlperKTS/KTS-Bilge-9B-Sohbet-GGUF) | 9B, Q4_K_M ~5.97 GB | tight on 6 GB | other (Bilge terms) | community Turkish chat tune; CPU/partial offload |
| [mradermacher/Pusula-9B-GGUF](https://huggingface.co/mradermacher/Pusula-9B-GGUF) | 9B, Q3_K_M ~4.68 GB; Q4_K_M ~5.68 GB | 4.7–5.7 GB | Apache-2.0 | Turkish chat model; Q3 is the safer 6 GB choice |
| [OrkhonAI/Tigin-9B-Instruct-GGUF](https://huggingface.co/OrkhonAI/Tigin-9B-Instruct-GGUF) | 9B | ~5–6 GB | other (Bilge-derived) | Bilge-9B full fine-tune |
| [yusufbaykaloglu/qwen3.5-4b-turkish-sft-gguf](https://huggingface.co/yusufbaykaloglu/qwen3.5-4b-turkish-sft-gguf) | 4B, Q4_K_M ~2.71 GB | comfortable | Apache-2.0 | Turkish SFT; primary local judge |
| [icecubetr/Kumru-2B-GGUF](https://huggingface.co/icecubetr/Kumru-2B-GGUF) | 2B, Q4_K_M ~1.46 GB | comfortable | Apache-2.0 | Turkish-first small chat model; fallback |
| [mradermacher/Qwen2.5-3B-Instruct-Turkish-GRPO-GGUF](https://huggingface.co/mradermacher/Qwen2.5-3B-Instruct-Turkish-GRPO-GGUF) | 3B, Q4_K_M ~1.93 GB | comfortable | Apache-2.0 (base) | Turkish GRPO tune; fallback |

## Recommended order

1. **Qwen3.5-4B Turkish SFT Q4_K_M** — best speed/quality fit for 6 GB.
2. **Kumru-2B Q4_K_M** — fast sanity baseline.
3. **Pusula-9B Q3_K_M** — 9B class, still likely to fit with 2k context.
4. **KTS-Bilge-9B-Sohbet Q4_K_M** — only with partial CPU offload; slower, license review required.

Bilge-9B-base is gated and is a base model, so it is not a drop-in judge. Prefer an instruction-tuned derivative for scoring.

## Runtime

Ollama portable is the simplest Windows path:

```powershell
# after downloading ollama-windows-amd64.zip and extracting
.\ollama.exe serve
.\ollama.exe create qwen35-4b-tr -f Modelfile
.\ollama.exe run qwen35-4b-tr
```

`Modelfile`:

```text
FROM ./Qwen3.5-4B.Q4_K_M.gguf
PARAMETER temperature 0
PARAMETER num_ctx 2048
```

Then point `LocalLLMJudge` at the OpenAI-compatible endpoint:

```bash
python scripts/run_e1_judge_validation.py \
  --judge local \
  --model qwen35-4b-tr \
  --endpoint http://127.0.0.1:11434/v1/chat/completions
```

## Status

- The 4B Q4 and Ollama portable downloads were started in the background; the first attempt was interrupted.
- No local judge result is reported yet.
- The local adapter (`src/tr_callqa/judge/local_llm.py`) is implemented and tested with mocked responses.
- Once the model is running, compare it with `gemini-decision-1` / `jev-1.14` on the same synthetic clean/defect pairs.
