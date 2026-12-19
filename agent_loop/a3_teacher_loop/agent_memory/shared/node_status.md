# Shared Node Status Template

- source: `template only; runtime values must come from loop.status`
- version_date: `2026-12-13`
- status: `template`

The host publishes versioned `node_status_YYYYMMDD_seqN.md` files from real `loop.status` output. Teacher-visible projection may include current stage/node/checkpoint, budget summary, pending failures, diagnosis queue, and blockers. Confirmation data, held-out/final exam results, official/final grades, per-seed final answers, and manager decision history must not be exposed to teacher memory.
