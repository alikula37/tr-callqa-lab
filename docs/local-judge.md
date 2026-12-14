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

Windows Application Control blocks local `.exe` and `.dll` inference (`llama-server.exe`, `llama_cpp` DLL), and Ollama portable was blocked or unavailable. The working path is the official `llama.cpp` server container under Docker Desktop:

```powershell
docker run -d --name callqa-llama -p 8080:8080 `
  -v "C:\path\to\models:/models" `
  ghcr.io/ggml-org/llama.cpp:server `
  -m /models/Qwen3.5-4B.Q4_K_M.gguf -c 4096 -t 8 --host 0.0.0.0 --port 8080
```

Point `LocalLLMJudge` at the OpenAI-compatible endpoint:

```bash
python scripts/run_pair_judge.py \
  --judge local \
  --model "/models/Qwen3.5-4B.Q4_K_M.gguf" \
  --endpoint http://127.0.0.1:8080/v1/chat/completions \
  --limit 20 \
  --out results/pair_judge/local_qwen35_4b_20.json
```

Qwen3.5 is a reasoning model. The adapter sends `chat_template_kwargs.enable_thinking=false` and `max_tokens=640`; without them the model spends the token budget on `reasoning_content`, returns empty `content`, and each call takes minutes. The server is healthy with 4k context on CPU.

## Status

- Qwen3.5-4B Q4_K_M (~2.7 GB) downloaded.
- Windows Application Control blocks local `.exe` and `.dll` inference (`llama-server.exe`, `llama_cpp` DLL).
- Workaround: official `ghcr.io/ggml-org/llama.cpp:server` container runs under Docker Desktop; model mounted from Windows.
- A four-pair **turn-level** local run completed on CPU:
  - billing: clean **2.65** vs defect **1.50** (delta 1.15)
  - outage: clean **2.85** vs defect **1.35** (delta 1.50)
  - cancellation: clean **2.50** vs defect **2.15** (delta 0.35)
  - device: clean **3.00** vs defect **1.90** (delta 1.10)
  - detection **4/4**, mean delta **1.025**
- A **40-pair full-dialogue** comparison (80 tasks) with the same single-slot configuration:

| Model | Mean clean | Mean defect | Mean delta | Detection |
|---|---:|---:|---:|---:|
| local Qwen3.5-4B Q4 | 2.616 | 2.185 | **0.431** | **30/40** |
| Gemini Decision 1 | 2.843 | 2.440 | 0.403 | 39/40 |
| Jev 1.14 | 3.025 | 2.555 | 0.470 | **37/40** |

- Local vs Gemini mean absolute difference **0.327**, Spearman **0.608**.
- Local vs Jev mean absolute difference **0.436**, Spearman **0.623**.
- All three models missed **0/40** pairs; 29 were detected by all and 11 by only the decision models.
- Local detection by defect: **8/8** `missing_empathy`, **7/8** `missing_verification`, **7/8** `premature_close`, **5/8** `overtalk`, **3/8** `wrong_policy`.
- The 20-pair subset gave 15/20 for the 4B, 19/20 for Gemini, and 20/20 for Jev; the 40-pair run is the primary result.
- **Caveat:** the 4B has a larger mean clean−defect gap than Gemini on this set (0.431 vs 0.403) while detecting fewer pairs (30/40 vs 39/40). Mean delta alone is not a sufficient judge metric.
- **v0.1.7 expansion:** the main decision-model + rule sample is 120 pairs; the local 4B was not expanded because 120-pair CPU inference is not practical on this host. The 40-pair local result remains a labeled subset.
- **Pusula-9B Q3_K_M** (~4.68 GB) was downloaded and loaded successfully with `--jinja` on CPU. It needs more output budget than the 4B: 400 tokens truncates the JSON, so use at least 800. A single-pair smoke test scored clean **2.90** vs defect **3.00** on a `missing_verification` pair, i.e. no detection on that pair. A second pair was stopped because 9B prompt processing plus generation exceeds ~20 minutes per task on this host; it is not suitable for a 40-pair sweep.

Pusula-9B server command:

```bash
docker run -d --name callqa-pusula -p 8081:8080 \
  -v "C:\path\to\models:/models" \
  ghcr.io/ggml-org/llama.cpp:server \
  -m /models/Pusula-9B.Q3_K_M.gguf -c 4096 -t 8 --jinja \
  --host 0.0.0.0 --port 8080
```

The Docker Desktop VM has a 7.36 GiB memory limit, so the 4B server is stopped before loading the 9B. Pusula uses ~5.1 GiB at 4k context.

A four-slot/parallel experiment (`-np 4`, concurrency 4) gave ~2.1× aggregate throughput on four tasks, but per-task latency was worse and scores were not identical to the single-slot configuration (pair_0000 clean moved 2.25 → 2.00). The 40-pair local comparison therefore uses the original single-slot `-c 4096` configuration for comparability.

Temperature 0.7 was tested against temperature 0.0 on 12 shared tasks (five complete pairs): mean absolute score difference **0.250**, max **0.600**, exact match **0.167**, Spearman **0.676**. Three of 15 attempts failed: one response omitted a rubric dimension and two connections dropped when the container exited 137 (OOM-killed). Temperature 0.0 remains the reproducible judging setting.

Artifacts:

- `docs/results/local_judge_qwen35_4b_v0.1.3.json`
- `docs/results/model_comparison_v0.1.3.json`
- `docs/results/pair_judge_local_10pairs_v0.1.3.json`
- `docs/results/pair_judge_local_analysis_v0.1.3.json`
- `docs/results/pair_judge_local_vs_decision_v0.1.3.json`
- `docs/results/pair_judge_local_20pairs_v0.1.4.json`
- `docs/results/pair_judge_local_20pairs_analysis_v0.1.4.json`
- `docs/results/pair_judge_local_vs_decision_20pairs_v0.1.4.json`
- `docs/results/pair_judge_local_20pairs_v0.1.4_rows.jsonl`
- `docs/results/pair_judge_local_40pairs_v0.1.5.json`
- `docs/results/pair_judge_local_40pairs_analysis_v0.1.5.json`
- `docs/results/pair_judge_local_vs_decision_40pairs_v0.1.5.json`
- `docs/results/pair_judge_local_40pairs_v0.1.5_rows.jsonl`
- `docs/results/temperature_stability_local_4b_v0.1.5.json`
- `docs/results/pusula_9b_smoke_v0.1.3.json`
