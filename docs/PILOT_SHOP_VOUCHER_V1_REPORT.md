# Shop / Voucher Pilot v1

## Scope

This pilot validates two additions before expanding training data:

1. Generate 20 Shop and 20 Voucher tasks with the ShoppingBench synthesizer and
   the SJTU DeepSeek endpoint.
2. Harden the raw tasks and evaluate the current harness with Qwen2.5-1.5B Base,
   the existing Product LoRA, and a bounded DeepSeek connectivity run.

All raw, accepted, rejected, and evaluation artifacts are versioned under
`data/raw-pilot-shop-voucher-v1` and `artifacts/eval-pilot-shop-voucher-v1`.

## Dataset results

| Type | Raw | Accepted | Rejected | Accepted target products |
|---|---:|---:|---:|---:|
| Shop | 20 | 11 | 9 | 34 |
| Voucher | 20 | 8 | 12 | 24 |

Shop rejection reasons: four full-title leaks, four protected-test product
overlaps, and one unretrievable target. Voucher rejection reasons: seven
protected-test product overlaps, four full-title leaks, and one unretrievable
target.

Strict hardening checks target products against the 2.7M-product source
catalog, checks decomposed per-product retrieval queries against the local
ShoppingBench search service, and excludes products present in official tests
or local validation/evaluation splits. Query/reward semantic consistency is
not LLM-judged in this pilot and is recorded as `false` in each manifest.

## Evaluation results

| Task | Model | Evaluated | Success | Mean reward | Infrastructure errors |
|---|---|---:|---:|---:|---:|
| Shop | Qwen2.5-1.5B Base | 11 | 0 | -0.2929 | 0 |
| Shop | Product LoRA | 11 | 0 | -0.1300 | 0 |
| Voucher | Qwen2.5-1.5B Base | 8 | 0 | -0.2270 | 0 |
| Voucher | Product LoRA | 8 | 0 | -0.1390 | 0 |
| Voucher | DeepSeek API | 8 | n/a | n/a | 8 |

The Product-only LoRA improves shaped reward on both unseen task families, but
does not solve any complete multi-product task. This supports task-specific or
mixed Shop/Voucher SFT rather than presenting the Product adapter as a working
cross-task model.

The DeepSeek run produced five 60-second task deadline failures and three
30-second request timeouts. These are infrastructure failures, not model
accuracy failures. Raw generation nevertheless completed by combining
per-record persistence, resume, short request timeouts, and reconnection.

## Harness and reliability changes

- Official Shop/Voucher synthesis now resumes from an append-only raw JSONL.
- OpenAI-compatible calls have configurable request timeouts and bounded
  retries, and malformed model JSON no longer aborts the entire batch.
- Strict Shop/Voucher hardening verifies targets against the source catalog
  rather than trusting search results as ground truth.
- Multi-product retrieval validation decomposes rewards into per-target search
  probes instead of requiring one broad query to retrieve every target.
- Local rollout uses the row task type, task-aware intent inference, task IDs,
  and task-specific scoring rather than assuming Product.
- Resume logic tolerates interrupted JSONL records.
- `scripts/sanitize_jsonl.py` audits parseability and unique keys. It reads
  physical JSONL lines so legal Unicode line separators inside model output do
  not create false corruption reports.

## Decision

The data/harness path is viable, but these samples should remain a pilot rather
than be merged directly into training. The next training dataset should add
task-specific successful teacher trajectories for Shop and Voucher, then train
and evaluate on frozen, non-overlapping splits. The immediate model bottleneck
is multi-product planning and memory, while the immediate external bottleneck
is SJTU API availability.
