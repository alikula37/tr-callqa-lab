# Results

Generated metrics, reports, and SQLite registries live here and are gitignored.
Only this README and `.gitkeep` are tracked.

Expected layout:

```text
results/
  E1_judge/
    mock/
    <run_id>/
      metrics.json
      judge_scores.jsonl
      errors.jsonl
      registry.sqlite
      run_meta.json
  compliance/
    reports.jsonl
```

Do not commit generated audio, raw transcripts, or large artifacts.
