# Architecture

The lab separates **controlled measurement** from **expert judgment**.

```text
OpenCode (agent, experiment orchestration)
        │ MCP tools
        ▼
tr-callqa MCP server
  ├─ data + manifests
  ├─ audio / ASR / diarization
  ├─ empathy battery
  ├─ judge adapters (local + OpenCode decisions)
  └─ experiment registry
        │
        ▼
Inference
  ├─ local 3B/4B/7B (controlled decoding)
  └─ OpenCode Go models (expert judge, coaching)
```

## Design principles

1. **One interface per model provider.** Local and OpenCode judges implement the same protocol.
2. **Every score has evidence.** The judge returns spans, quotes, and confidence.
3. **Every experiment is a record.** Dataset hash, prompt hash, model, decoding, metrics, decisions.
4. **Mock-first tests.** Heavy dependencies are optional; unit tests use deterministic mocks.
5. **No data leakage.** Splits are explicit; counterfactual pairs stay together.
