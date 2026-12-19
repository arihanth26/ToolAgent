# Reproducing the end-to-end reliability investigation

## Provenance of the traced run (job 7827897, commit ebb5d5b, `runs/serving/forensics-before/` on PACE)

| Item | Value |
|---|---|
| Hardware | 1 x NVIDIA A40 (46,068 MiB), driver 615.71.10, partition coc-gpu |
| Serving | vLLM 0.35.0 (own venv `~/venv-vllm`; version taken from the install, not from `meta.json`), bf16, `--max-model-len 8192`, `--gpu-memory-utilization 0.85`, prefix caching, `--tool-call-parser hermes`, `--seed 0` |
| Base model | Qwen/Qwen3-4B-Instruct-2507, revision cdbee75f17c01a7cc42f958dc650907174af0554 |
| Adapters (sha256 of `adapter_model.safetensors`) | sft `f5472a7b...e54f` (w1-lora-r16-gds-s35); dpo `9c901a99...ec9bce` (w2-dpo-v3-b0.1); grpo `f73addb5...d8b8` (w2-grpo-execution-300) |
| Client stack | python 3.11.16, httpx 0.29.0, fastapi 0.168.1, pydantic 2.14.4 |
| System prompt | `DEFAULT_SYSTEM_PROMPT` (sha256 prefix 7e670a162ae40eb9), identical for every model and identical to the benchmark prompt |
| Tool schemas | 11 tools, hash 940e5e77b0ea1fd0 (13 tools with the two sandbox write tools for `wf-approval`, hash 9fb0dc3338491dd5); the same 11 as the benchmark cases |
| Generation | temperature 0, max_tokens 384, max_steps 6, max_calls_per_step 4, HTTP timeout 60 s |
| Workflows | 8 specs in `workflows.py` (hash of queries 7c4a582d889111af); the load test runs the 7 read-only ones |

The full per-attempt files (exact request body and raw response of every model call, every tool call and result,
termination reason, original and audited grading) are `inproc-*.jsonl`, `api-*.jsonl` and `stepwise-*.jsonl` in that
directory. Attempt ids are deterministic: `inproc|<model>|<variant>|<workflow>|r<repeat>` and
`api|<model>|c<concurrency>|<workflow>|r<repeat>`.

## Known gaps in the provenance record

* `meta.json` was written by the HF-side environment, so it has no vLLM version and no chat-template hash. The
  template is the one shipped with the pinned base-model revision and applied by vLLM; it is not separately hashed.
* Greedy decoding under vLLM batching is not bit-identical across concurrency levels: 12 of 32 (workflow, model)
  combinations produced more than one distinct final answer across repeats, concurrency levels and the in-process
  path. No outcome changed within that run. Across runs one did: GRPO scored 21/35 in job 7821307 and 20/35 at every
  concurrency level in job 7827897; the differing attempt was not identified.

## Commands

```bash
# on PACE, from a worktree of this branch (the venv has an editable install of another checkout: set PYTHONPATH)
cluster/slurm/submit.sh cluster/slurm/agent_forensics.sbatch --time 01:45:00 -- $HOME/scratch/toolagent/runs/serving/forensics-before
cluster/slurm/submit.sh cluster/slurm/agent_probe.sbatch     --time 01:30:00 -- $HOME/scratch/toolagent/runs/serving/probe-after
PYTHONPATH=$PWD/src python scripts/benchmark/forensics_report.py  --dir <run dir> --out <run dir>/SUMMARY.md
PYTHONPATH=$PWD/src python scripts/benchmark/forensics_analyze.py --dir <run dir>
PYTHONPATH=$PWD/src python scripts/benchmark/review_sheet_workflows.py --dir <run dir> --out <run dir>/review
```

Pass an absolute output path to `submit.sh`: a variable that is empty in the login shell sends the job's output to the
filesystem root (this happened once, job 7827893, and cost no GPU time).

## CPU tests

`pytest -q -o addopts=""` runs 262 tests (253 passed, 8 skipped, 1 failed at commit 588e18f plus this report set). One needs a Hugging Face download and fails behind a proxy
(`test_formatting.py::test_no_loss_turns_are_masked_with_real_template`); it is unrelated to this work.
