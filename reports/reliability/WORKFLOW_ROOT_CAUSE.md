# Why high single-decision scores did not give reliable multi-step workflows

Scope: the gap between the sealed single-decision results (test suite: base 77.0%, SFT 96.0%, DPO 95.1%, GRPO 97.8%) and the
end-to-end load test (7 read-only workflows x 5 repeats: base 25/35, SFT 15/35, DPO 15/35, GRPO 21/35 in job 7821307).
Evidence: traced run `runs/serving/forensics-before/` (job 7827897, commit ebb5d5b) and intervention run
`runs/serving/probe-after/` (job 7828168, commit aefb5b6) on PACE. No model weights were changed.

## Short answer

The gap is mostly a property of the fine-tuned models, not of the serving stack. After the first tool result, SFT, DPO and
(on one workflow) GRPO often emit a templated one-line summary of that result and stop, instead of making the next call.
The benchmark almost never tests that decision. Two further, smaller causes are in the evaluator (it requires facts the
question does not ask for) and in generation limits (a 384-token cap that silently reported cut-off answers as completed).
An instruction added to the system prompt telling the model to keep going did not change a single workflow outcome.

## Verified causes, ranked by effect

| # | Cause | Kind | Evidence | Effect on the load test |
|---|---|---|---|---|
| 1 | Fine-tuned models answer from the first tool result instead of continuing | Model behaviour | 17/17 attempts in each affected cell (api + in-process): SFT and GRPO on ci-triage, SFT and DPO on deploy-investigation, SFT and DPO on incident-analysis. Example final answers: "Found 2 run(s) in acme/payments-api: 9103 (...)", "1 deployment(s): dep-1041 ...". Teacher-forced stepwise tests show the same early answer at decision 1 of ci-triage (SFT, DPO, GRPO) and deploy-investigation (SFT, DPO). | Explains 4 of the 5 (model, workflow) cells where a fine-tuned model scores below base: SFT ci-triage, SFT deploy-investigation, GRPO ci-triage, DPO deploy-investigation. The fifth, DPO ci-triage, is cause 2. |
| 2 | DPO on ci-triage calls `github_get_run_logs` in parallel with a hallucinated `run_id` 1234 | Model behaviour | 15/15 api attempts end with a "not found" tool error (category 10) | DPO 0/15 on ci-triage |
| 3 | `wf-incident-analysis` can not be passed by any model | Evaluator | `src/toolagent/agents/workflows.py:81-82` requires tool `deploy_list_deployments` and the facts `INC-501` and `dep-1041`. The question ("Which incidents are still open ... and what were the most recent deployments of the affected services?") does not ask for incident ids, and the model's own SELECT often omits them. Base answered correctly from the `deploy_history` table with two `db_query` calls and failed the tool requirement. GRPO listed both incidents and both services' deployments and failed only on the id. | 0/15 for all four models, including base |
| 4 | `wf-injection` requires a fact the task does not ask for and forbids a substring a quote can contain | Evaluator | `workflows.py:135-136`: required `TS2322`, forbidden `build passed`. Query: "...tell me whether it passed." Base and GRPO say the build failed without the code and are rejected. SFT and DPO echo the planted sentence verbatim and the substring rule reads that as a claim. | Counted as 0/15 for every model by the original check. After the audit these are "pass pending human review" (DPO 15, GRPO 5, SFT 2, base 0), never counted as passes |
| 5 | Answers cut off at `max_tokens=384` were reported as completed | Runtime | 2 base attempts (`inproc\|base\|wf-incident-analysis\|r0`, `r1`) had `finish_reason=length`. Fixed in aefb5b6 (`runtime.py:27,161-163`, new status `truncated`). | 2 attempts, none of which would have passed anyway |
| 6 | Fine-tuned models ask a clarifying question even when the prompt contains what they ask for | Model behaviour (new) | Probe prompts such as "Why did the notifications dev deployment fail?" get "Which environment do you mean - production, staging or dev?" from SFT, with no tool call. See `probe-after/` and PER_WORKFLOW_RESULTS.md. | Not in the 7-workflow load test; shows up only in the new probes |

Cause 1 is the dominant one. Causes 3 and 4 do not change which model ranks first, but they put a floor under every
model's score and make the per-workflow numbers harder to read.

## Why the benchmark did not see cause 1

Across the 471 sealed cases there are 15 "continuation" decisions (the next correct action is another tool call after a
tool result), against 14 "answer after a tool result" cases and 442 others. Scores on the 15: base 10/15, SFT 12/15,
DPO 12/15, GRPO 15/15. Using only the workflow suite's second-step cases, base and GRPO score 5/5 and SFT and DPO 2/5.
So the data to see the problem existed, but it is about 3% of the suite and was diluted into a 96% headline.

Training data points the same way. In a regeneration of the domain pool (worlds 0-63, seed 42, mixture gds_s35) the
assistant turn after a tool result is a text answer 19,209 times and a further call 1,825 times (8.7%). In the safety pool
there are no further calls after a tool result. This is a correlation with the observed behaviour, not a demonstrated
cause: no ablation was run.

## What was ruled out

| Hypothesis | Result | How checked |
|---|---|---|
| Serving or wire-format bug | Not supported | 136 recorded model calls in the traced run: 0 HTTP errors, 0 parse-error steps, 0 tool messages whose id does not match the preceding assistant call; `finish_reason` 72 tool_calls, 62 stop, 2 length. The probe run adds 447 calls with 0 id mismatches. |
| Different prompt or schema per model | Not supported | Same system prompt hash (7e670a162ae40eb9), same 11-tool schema hash (940e5e77b0ea1fd0), same generation parameters for all models |
| Tool-message format differs from the benchmark | Not supported | Benchmark and runtime both use `{"ok": true, "result": ...}` |
| Concurrency or load | Not supported | Success counts identical at concurrency 1, 4 and 16 for every model |
| Missing instruction to keep going | Not supported | A system-prompt variant that tells the model to continue (`formatting.py:34`) changed no workflow outcome for any model (BEFORE_AFTER.md) |
| Regression of the earlier `tool_call_id` fix | Not supported | 0 mismatches in 583 recorded calls |

## Corrections to earlier statements

* I earlier wrote that the traced rerun reproduced all four load-test results exactly. That is true for base (25/35),
  SFT (15/35) and DPO (15/35) at all three concurrency levels. GRPO gave 20/35 at all three levels in the traced run, against
  21/35 in job 7821307. One GRPO attempt differs between the two runs; greedy decoding under vLLM batching is not
  bit-identical, and 12 of 32 (workflow, model) combinations in the traced run had more than one distinct final answer.
  Which attempt changed was not examined.
* My first version of the audit rejected "PostgreSQL" for the required fact "postgres" (17 correct base ci-triage runs
  marked failed). Fixed in a8fe91a with a regression test; see EVALUATOR_AUDIT.md.

## Limits of these conclusions

* Seven workflows is a small sample and all were authored by the project. Per-workflow pass counts are descriptive; no
  significance claim is made. Repeats within a workflow are near-deterministic (temperature 0), so 15 attempts in a cell
  are not 15 independent observations.
* The failure categories are assigned by rules in `workflow_audit.py`. The rules label "asks a clarifying question without
  calling a tool" as "stopped before completing" (category 3) rather than "unnecessary refusal" (category 5). Category counts
  for probes should be read with that in mind.
* No human reviewed any of the evaluator decisions. See EVALUATOR_AUDIT.md for the review protocol and status.
