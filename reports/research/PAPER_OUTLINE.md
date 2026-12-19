# Paper outline (draft; nothing here is a submitted or validated result)

**Working title:** Do Improvements in Tool-Calling Accuracy Translate to Reliable Multi-Step Agent Execution?

**Target:** a workshop paper (4 to 8 pages). The claim to support is a measurement-validity claim, not a model claim.

## Research questions

1. When a model's single-decision tool-calling accuracy rises under fine-tuning (SFT, DPO, GRPO), does multi-step
   workflow success rise with it?
2. Which decisions inside a workflow carry the loss: the first call, the continuation after a tool result, or the
   final answer?
3. How much of the single-decision / end-to-end gap is the benchmark's composition, how much the workflow
   checker, and how much model behaviour?
4. Does an inference-time change that targets the failing decision close the gap without regressing safety?

## Contributions (to be kept only if the evidence stands at submission)

* A decomposition of the gap: in our setting the benchmark has 15 continuation decisions in 471 cases (3.2%) and 442
  first-turn decisions (93.9%), so headline accuracy hardly measures continuation. (Measured.)
* A trace-level failure taxonomy (12 categories) applied to 4 models x 7 workflows, with first-divergence analysis. (Measured.)
* An evaluator audit showing that two of the seven workflows are decided by checker rules the task text does not state. (Measured.)
* A teacher-forced vs free-running comparison that separates "cannot make the decision" from "went wrong earlier". (Measured.)
* A negative result for an inference-time intervention: a system-prompt instruction to continue changed no workflow outcome for any of four models and caused no safety regression on the sealed suites; on developer-authored probes (six of ten multi-step probes failed by every model) it helped base only. (Measured; see `BEFORE_AFTER.md`. Whether retraining fixes it is untested.)

## Systems and baselines

Qwen3-4B-Instruct-2507 base; SFT (LoRA r16, domain+safety+generic mixture); SFT+DPO; SFT+GRPO (execution reward);
a prompted-base variant with a policy prompt. Same tools (11), same system prompt, same greedy decoding and same
runtime for every system.

## Methodology

* Single-decision benchmark (execution-v2.1 grading; 471 sealed cases, 226 test).
* End-to-end: the real agent loop, in-process and over HTTP at concurrency 1/4/16, full per-attempt traces.
* Teacher-forced decisions with the correct history and real tool results.
* Matched conditions and paired comparisons per workflow; the unit of analysis is the workflow, not the repeat.

## Statistics

Seven (plus eleven probe) distinct tasks. Repeats under greedy decoding are near-copies and are not independent
samples. Report counts per workflow, exact paired tests at the workflow level only descriptively, cluster bootstrap
over workflows with the caveat that n is tiny. No significance claim from seven workflows.

## Negative and unexpected findings to report

* The load test's 15/35 for SFT and DPO is not a load effect: results are identical at concurrency 1, 4 and 16.
* The base model beats every fine-tuned model on two of seven workflows although it loses 15 to 20 points on the
  single-decision benchmark.
* Two workflows (incident analysis, injection) fail for every model, including base, and the checker, not the models, decides them.
* On-policy DPO mining produced three pairs in 4,000; it is a second seed, not an on-policy effect.

## Threats to validity

Single base model and size; one fixture world; probes and workflows written by the system's authors; the training
mixture was designed by the same authors as the benchmark (shared generators and families, a documented 54-case
overlap with domain training targets); fixture tools, not live services; no independent human review yet; vLLM
batching makes greedy runs not bit-reproducible.

## Related-work gaps to cover

Tool-calling benchmarks that score single calls (BFCL-style) versus multi-turn and workflow benchmarks (tau-bench-style);
exposure-bias and teacher-forcing discussions in agent fine-tuning; training-data composition and stopping behaviour;
evaluation validity (checker false negatives) in agent benchmarks; prompt-injection resistance measurements. Citations to be
added and verified before submission.

## Workshop structure

1. Introduction and the puzzle (97% single-decision, 43% end to end). 2. Setting. 3. Decomposing the gap.
4. Checker audit. 5. Intervention and its limits. 6. Threats, negative results. 7. Conclusion.
