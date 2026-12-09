# NL+Sleep control-line review snapshot

This is a source-only review snapshot, not an approved production runner.

- `sleep_n0/`: selected model, consolidation, gating, scoring and pairing modules from the N0 candidate checked locally on GPU.
- `controls/`: EWC/Fisher and InCA implementation, shared CUDA scoring, and optional query-prefix cache from the signed V19 diagnostic source. These are a separate snapshot, not a single merged experiment tree.
- Existing `src/nested_sleep/` remains the portable reference library.

Private asset/protocol digests were replaced with zero placeholders. Local launchers, site configuration, data, weights, checkpoints, logs, and receipts are intentionally excluded. This copy cannot be used to authorize or reproduce a production submission; reviewers can inspect the code without those bindings.

## Readiness

No valid end-to-end three-arm Qwen DEV curves have been confirmed. Do not enable prefix KV caching by default: the CUDA diagnostic found non-identical scores for cached and full-prefix paths. InCA real-backend warm/cold and full DEV parity is not established. Shared frozen backbone plus teacher delta snapshots is the current design target, not an accepted implementation claim. Before a control run, bind approved assets and class order, prove teacher isolation and the three mechanism checkpoints with rollout checks, and compare No-Sleep, FakeSleep and Horizontal Sleep under paired seeds.

The Banking77 V13 lifecycle study already on main is separate; see [its protocol](../docs/banking-v13-controlled-protocol.md). It does not substitute for this Qwen control line.
