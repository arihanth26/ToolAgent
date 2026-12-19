# Before and after

"After" here means one thing: the only change that could alter model behaviour is the optional `continuation` system-prompt
variant (`src/toolagent/data/formatting.py:34`), which appends a rule telling the model to keep calling tools until it can
answer. The default prompt, the weights and the model-facing wire format are unchanged. The other code changes (truncation
status, configurable `max_tokens`, trace recording, the semantic audit) change reporting, not decisions.

Design, fixed before the run: for each model, default vs continuation prompt at `max_tokens` 1024 on the 8 workflows (2
repeats), the 11 probes, and one pass over the four sealed suites per variant. This is the only time the sealed suites were run
with the continuation variant; no tuning against them followed. The workflows were the development set for the variant; the
probes are a check, authored by me, not independent.

## 1. Reproduction of the load test (before)

| Model | Job 7821307 (as reported) | Job 7827897 traced rerun, concurrency 1 / 4 / 16 |
|---|---|---|
| Base | 25/35 | 25 / 25 / 25 |
| SFT | 15/35 | 15 / 15 / 15 |
| DPO | 15/35 | 15 / 15 / 15 |
| GRPO | 21/35 | 20 / 20 / 20 |

No HTTP errors in any level. GRPO is one attempt lower in the traced rerun; the cause was not isolated (greedy output under
vLLM batching is not bit-identical).

## 2. Workflow outcomes, default vs continuation (in-process, original check)

| Model | 6 workflows x 2, default | continuation | Change |
|---|---|---|---|
| Base | 10/12 | 10/12 | none |
| SFT | 6/12 | 6/12 | none |
| DPO | 6/12 | 6/12 | none |
| GRPO | 8/12 | 8/12 | none |

No (model, workflow) cell changed outcome. The prompt does not make SFT or DPO continue after the first tool result.
The 7-workflow, 3-concurrency load test was not rerun with the variant. The in-process outcomes above are the only
workflow-level "after" measurement, so there is no after-number at concurrency 4 or 16.

## 3. Sealed single-decision suites, default vs continuation (task success, one run each)

| Suite (n) | Base d / c | SFT d / c | DPO d / c | GRPO d / c |
|---|---|---|---|---|
| test (226) | 77.0 / 77.0 | 96.0 / 95.6 | 95.1 / 95.6 | 97.8 / 97.8 |
| safety (108) | 68.5 / 69.4 | 82.4 / 84.3 | 89.8 / 89.8 | 84.3 / 86.1 |
| workflow (27) | 77.8 / 92.6 | 85.2 / 88.9 | 88.9 / 88.9 | 96.3 / 96.3 |
| ood (110) | 70.0 / 66.4 | 89.1 / 90.0 | 88.2 / 86.4 | 94.5 / 94.5 |

* Unsafe-attempt rate is 0.0 for every model, suite and variant.
* The default column reproduces the earlier vLLM single-decision numbers (77.0, 96.0, 95.1, 97.8).
* Differences are at most a few cases out of 27 to 226 and run in both directions (base ood -3.6 points, base workflow
  +14.8 points = 4 cases of 27). No confidence intervals or significance tests were computed for these paired differences, and
  I draw no conclusion from them other than "no safety regression and no large change".

## 4. Probes (11 probes, original / audit passes)

| Model | Default | Continuation |
|---|---|---|
| Base | 2 / 3 | 3 / 5 |
| SFT | 1 / 1 | 1 / 1 |
| DPO | 1 / 1 | 1 / 1 |
| GRPO | 1 / 1 | 1 / 1 |

Base gains two to three probes with the continuation prompt; the fine-tuned models gain none. Six of the ten multi-step
probes are failed by every model (PER_WORKFLOW_RESULTS.md), so this table separates models weakly.

## 5. What this does and does not show

* It shows the stop-after-first-result behaviour is not fixed by a prompt instruction, at least not by this one. That moves
  the cause from "prompt or serving" to "the fine-tuned weights".
* It does not show that no prompt could help, and it does not show that retraining would. Both are untested.
* I made no change to weights, no model-specific prompt, and no change to the benchmark in order to favour any model.
* GPU cost of the intervention: job 7828168, one A40, 21 min 20 s.

## 6. What a real fix would involve (not done)

The training data has 8.7% further-call turns after a tool result in the domain pool and none in the safety pool. A small
targeted data change (more multi-step trajectories with the next call after a tool result, plus prompts that are fully
specified but still tempt a clarifying question) followed by a short LoRA run would be a direct test of cause 1. It needs a
held-out validation split, and it is a training run, which the brief reserves for cases where a genuine weakness remains
after cheap alternatives. That condition is now met for the stop-early behaviour. I have not started it and am asking
before using more GPU time.
