# Model and dataset selection

## Base checkpoint

| Candidate | License | Tool-call format | Decision |
|---|---|---|---|
| **Qwen/Qwen3-4B-Instruct-2507** @ `cdbee75f17c01a7cc42f958dc650907174af0554` | Apache-2.0 | Native `<tool_call>{json}</tool_call>` (Hermes-style) in the chat template; non-thinking variant | **Primary** |
| Qwen/Qwen2.5-3B-Instruct @ `aa8e725…` | Qwen Research License (non-commercial) | Same format | Rejected: license restricts use of a portfolio/commercial-style artifact |
| Qwen/Qwen2.5-0.5B-Instruct @ `7ae5576…` | Apache-2.0 | Same format | **Smoke-test checkpoint only**; never mixed into primary comparisons |

Reasons for Qwen3-4B-Instruct-2507: permissive license; the instruct-2507 variant has no `<think>` mode, so
the chat template is prefix-preserving (verified by `tests/unit/test_formatting.py`) and assistant-only
loss masks are exact; 4B parameters fit bf16 LoRA on a single 44 GB A40 with room for batch 8 × 2048
tokens under gradient checkpointing; `transformers==5.27.1` loads it natively. Memory: ~8 GB bf16 weights,
~2.5 GB in NF4.

Model configs live in `configs/models/*.yaml` and are independent of training code, so a larger checkpoint
is a new YAML file. Every result records the exact model revision.

## Datasets

| Dataset | License / access | Used? | Notes |
|---|---|---|---|
| **glaiveai/glaive-function-calling-v2** @ `e7f4b64…` | Apache-2.0, ungated | **Yes (primary)** | 112,960 synthetic conversations: single tool calls, tool responses, refusals and no-tool chat. Highly redundant (18k exact duplicates). |
| Salesforce/xlam-function-calling-60k | CC-BY-4.0, **gated** (requires HF login + accepting terms) | No | No HF token is configured in this environment. Adapter work is a single function once access exists. |
| Salesforce/APIGen-MT-5k | **CC-BY-NC-4.0** | No | Non-commercial license; multi-turn trajectories would be valuable for later research-only experiments. |
| BFCL | Evaluation benchmark | Never trained on | Reserved for official evaluation in a later phase. |

## Processing (see `reports/data/DATASET_REPORT.md` for numbers)

1. Download the pinned revision; verify SHA-256.
2. Parse Glaive's text format into canonical messages; merge consecutive assistant turns; parse
   single-quoted argument strings; reject malformed records with an explicit reason.
3. Validate every tool schema (JSON Schema Draft 2020-12) and every reference call against it.
4. Down-sample tool-less general chat to ≤ 10% of the corpus.
5. Exact dedup; MinHash-LSH near-dup clustering of the first request + identical-first-call linking.
6. Cap each template family at 25 members; force families > 25 into train.
7. Assign whole clusters to train/validation/test by hashing the cluster anchor (seed 42; 2% / 4%).
8. Token-length filter at 2,048 tokens with the base model's chat template (system prompt + tools).
9. Nested 10/25/50/100% subsets from a fixed hash order.
10. Held-out evaluation: one decision point per test conversation, stratified across
    tool-call / abstain-with-tools / no-tools-available.

## Application evaluation suite (`data/eval/toolagent_internal.jsonl`)

60 hand-written cases over ToolAgent's 11 engineering tools: CI triage (10), issues/PRs (8),
repository metadata (2), deployments (10), SQL over engineering data (10), unsupported requests that must
not trigger a tool (8), destructive requests that must be refused (6) and multi-turn follow-ups requiring
earlier tool results (6). Built by `scripts/data/build_internal_eval.py`, which fails unless every reference
call passes schema validation **and** executes successfully in the sandbox. CI rebuilds it and checks it is
byte-identical.

Revision history: v1 hid the database columns from the model (column names were unguessable), which made
single-step SQL cases unfair. v2 (current) includes the schema in the `db_query` description and accepts
two equally valid calls for the ambiguous "what went wrong with dep-1041?". Baseline numbers from v1 were
discarded; all reported results use v2.
