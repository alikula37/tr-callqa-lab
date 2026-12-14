# Data directory

Raw data is **not** committed. This directory holds manifests, download scripts, and tiny fixtures only.

```text
data/
  manifests/        # dataset revision, checksums, split metadata
  policies/         # synthetic, generic policy corpus (tracked)
  exemplars/        # synthetic empathy exemplars for E3 (tracked)
  raw/              # gitignored
  processed/        # gitignored
```

## Rules

- Pin dataset revisions.
- Record checksums.
- Never put real customer calls or PII here.
- Keep generated audio out of git.
