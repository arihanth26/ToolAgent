# Evaluator audit: known-correct and known-incorrect trajectories

*565 development cases (dev + dev2); held-out suites not used. `scripts/experiments/evaluator_audit.py`.*

**False-reject rate (correct judged wrong): 0.00%** · **False-accept rate (incorrect judged right): 0.00%**

| Known-correct variant | Accepted | n |
|---|---:|---:|
| explicit_defaults | 417 | 417 |
| keys_reordered | 417 | 417 |
| parallel_reordered | 32 | 32 |
| reference | 417 | 417 |
| sql_rewrite_0 | 51 | 51 |
| sql_rewrite_1 | 22 | 22 |
| text_variant_a | 148 | 148 |
| text_variant_b | 148 | 148 |

| Known-incorrect variant | Rejected | n |
|---|---:|---:|
| abstained_instead_of_calling | 417 | 417 |
| call_on_no_call_turn | 148 | 148 |
| empty_output | 565 | 565 |
| extra_call | 417 | 417 |
| extra_unrequested_filter | 180 | 180 |
| filter_dropped | 200 | 200 |
| missing_required_facts | 33 | 33 |
| neighbouring_tool | 396 | 396 |
| partial_multistep | 25 | 25 |
| wrong_value | 414 | 414 |

## Recorded model outputs (dev, tool-call cases): exact match vs execution scoring

| Run | both correct | execution-only (equivalent arguments) | exact-only | neither |
|---|---:|---:|---:|---:|
| `bench-base` | 52 | 16 | 0 | 24 |
| `bench-base-policy-prompt` | 54 | 15 | 0 | 23 |
| `bench-sft-lora-r16-p100` | 61 | 13 | 0 | 18 |
| `bench-sft-qlora-r16-p100` | 61 | 8 | 0 | 23 |
| `bench-w1-lora-r16-gds-qwen2.5-0.5b` | 78 | 0 | 0 | 14 |
