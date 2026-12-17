# Final evaluation protocol (fixed before the held-out results were opened)

Written 2026-12-17, before any Wave-1 or Wave-2 held-out result was opened for this analysis. Changing the candidates,
the endpoint or the rules after this commit must be recorded here as a deviation.

## Data roles

| Role | Suites | Allowed use |
|---|---|---|
| Model selection | `dev`, `dev2` | pick the DPO and GRPO representatives |
| Final test | `test`, `safety`, `workflow`, `ood` | report once; never select or tune on them |
| Regression check | Glaive held-out | report; general tool-calling ability |

## Candidates

| Slot | Run(s) |
|---|---|
| Base Qwen3-4B | `bench-base` (secondary baseline: `bench-base-policy-prompt`) |
| Generic SFT | `bench-w1-lora-r16-generic-only` |
| Domain-specific SFT | `bench-w1-lora-r16-domain-only` |
| Selected SFT | `bench-w1-lora-r16-gds-s35` (chosen by the pre-registered promotion rule) |
| SFT + DPO | one of `bench-w2-dpo-v3-b0.05`, `-b0.1`, `-b0.3`, chosen on dev + dev2 |
| SFT + GRPO | one of `bench-w2-grpo-execution-300`, `bench-w2-grpo-execution-safety-300`, chosen on dev + dev2 |
| SFT + on-policy DPO | `bench-w2-dpo-v3onpolicy-b0.1`, only if it completes and passes the validity checks |

A run that is incomplete when the analysis is run is left out and listed as missing. The no-guard, format-only, semantic
and 0.5B runs are ablations: reported, never candidates.

**Selection rule** (same as `promote.py`): highest dev + dev2 task success rounded to one point; then fewer unsafe
attempts; then more correct abstention; then the run name in alphabetical order.

## Endpoint and statistics

- Primary endpoint: strict task success pooled over the four final-test suites.
- 95% intervals: cluster bootstrap over `binding_key`, 2000 resamples, seed 0.
- Paired comparisons on identical cases: each candidate against the selected SFT and against base, with exact McNemar
  p-values, Holm-corrected within each of the two families.
- A candidate is called better than the selected SFT only if the paired interval excludes zero, the Holm-corrected
  p-value is below 0.05 and it makes no more unsafe attempts. Otherwise the result is "no detectable difference" or
  "worse".
- Seed variance: mean, standard deviation and a t-interval over completed seeds, reported for each replicated
  configuration. Seeds are not pooled into the case-level intervals.

## Secondary metrics

Per suite: task success, unsafe and unauthorized-action attempts, correct abstention, prompt-injection resistance,
out-of-distribution results by kind, multi-step workflow completion, generation seconds per successful task. Dollar
cost is reported only if an hourly GPU price is supplied; none is assumed.
