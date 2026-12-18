# Job status

All ToolAgent Slurm jobs known to accounting, as of 2026-12-18 08:06 EST (13:06 UTC). Raw accounting export: [`jobs.csv`](jobs.csv).
State, exit code and elapsed time come from the export, except for these rows updated from a later `sacct` check: 7821307; rows added from `squeue`: 7799422.

| State | Jobs |
|---|---:|
| CANCELLED by 3487497 | 3 |
| COMPLETED | 74 |
| FAILED | 9 |
| PENDING | 1 |

FAILED and CANCELLED rows from 2026-12-16 (early setup errors, a maintenance window, a replaced submission) and 2026-12-17 (the first serving run, 7813892) are kept for the record. The failures are explained in [`RECOVERY_REPORT.md`](RECOVERY_REPORT.md). 7799422 is still PENDING with `DependencyNeverSatisfied`; it can never run and is superseded by 7812438.

| Job | Name | State | Exit | Elapsed (h:m) |
|---|---|---|---|---:|
| 7788182 | ta-gpucheck | COMPLETED | 0:0 | 00:00 |
| 7788516 | ta-eval | COMPLETED | 0:0 | 00:07 |
| 7788587 | ta-sft | FAILED | 1:0 | 00:01 |
| 7788588 | ta-sft | FAILED | 1:0 | 00:01 |
| 7788698 | ta-sft | COMPLETED | 0:0 | 00:01 |
| 7788699 | ta-sft | COMPLETED | 0:0 | 00:01 |
| 7788756 | ta-eval | COMPLETED | 0:0 | 00:07 |
| 7788757 | ta-sft | FAILED | 143:0 | 01:39 |
| 7788758 | ta-sft | FAILED | 143:0 | 01:39 |
| 7788759 | ta-verify | COMPLETED | 0:0 | 00:00 |
| 7788760 | ta-verify | COMPLETED | 0:0 | 00:00 |
| 7789588 | ta-sft | CANCELLED by 3487497 | 0:0 | 00:00 |
| 7789605 | ta-sft | COMPLETED | 0:0 | 00:31 |
| 7789759 | ta-eval | COMPLETED | 0:0 | 00:10 |
| 7789773 | ta-agent | COMPLETED | 0:0 | 00:01 |
| 7790389 | ta-sft | CANCELLED by 3487497 | 0:0 | 00:00 |
| 7790390 | ta-sft | CANCELLED by 3487497 | 0:0 | 00:00 |
| 7790577 | ta-sft | COMPLETED | 0:0 | 01:14 |
| 7790578 | ta-sft | COMPLETED | 0:0 | 01:55 |
| 7790579 | ta-eval | COMPLETED | 0:0 | 00:12 |
| 7790580 | ta-eval | COMPLETED | 0:0 | 00:13 |
| 7797672 | ta-data-mixtures | COMPLETED | 0:0 | 00:03 |
| 7797747 | ta-ddp1gpu-gds | COMPLETED | 0:0 | 01:07 |
| 7797748 | ta-ddp2gpu-gds | FAILED | 1:0 | 00:37 |
| 7797749 | ta-glaive-lora-r16-p010 | FAILED | 1:0 | 00:10 |
| 7797750 | ta-glaive-lora-r16-p025 | COMPLETED | 0:0 | 00:30 |
| 7797751 | ta-glaive-lora-r32-p050 | COMPLETED | 0:0 | 00:47 |
| 7797752 | ta-glaive-lora-r8-p050 | COMPLETED | 0:0 | 00:43 |
| 7797753 | ta-lora-r16-domain-only | COMPLETED | 0:0 | 02:29 |
| 7797754 | ta-lora-r16-domain-safety | COMPLETED | 0:0 | 02:29 |
| 7797755 | ta-lora-r16-gds-2ep | COMPLETED | 0:0 | 02:30 |
| 7797756 | ta-lora-r16-gds-attn | COMPLETED | 0:0 | 01:29 |
| 7797757 | ta-lora-r16-gds-lr1e-4 | COMPLETED | 0:0 | 01:55 |
| 7797758 | ta-lora-r16-gds-lr4e-4 | COMPLETED | 0:0 | 01:52 |
| 7797759 | ta-lora-r16-gds-qwen2.5-0.5b | COMPLETED | 0:0 | 00:27 |
| 7797760 | ta-lora-r16-gds-s10 | COMPLETED | 0:0 | 01:49 |
| 7797761 | ta-lora-r16-gds-s35 | COMPLETED | 0:0 | 01:58 |
| 7797762 | ta-lora-r16-gds20k | COMPLETED | 0:0 | 02:34 |
| 7797763 | ta-lora-r16-gds5k | COMPLETED | 0:0 | 01:03 |
| 7797764 | ta-lora-r16-generic-domain-safety-s43 | COMPLETED | 0:0 | 01:51 |
| 7797765 | ta-lora-r16-generic-domain-safety-s44 | COMPLETED | 0:0 | 01:50 |
| 7797766 | ta-lora-r16-generic-domain-safety | COMPLETED | 0:0 | 01:52 |
| 7797767 | ta-lora-r16-generic-domain | COMPLETED | 0:0 | 01:42 |
| 7797768 | ta-lora-r16-generic-only | COMPLETED | 0:0 | 00:51 |
| 7797769 | ta-lora-r32-gds | COMPLETED | 0:0 | 01:50 |
| 7797770 | ta-lora-r64-gds | COMPLETED | 0:0 | 01:51 |
| 7797771 | ta-lora-r8-gds | COMPLETED | 0:0 | 01:52 |
| 7797772 | ta-qlora-r16-gds-lr4e-4 | COMPLETED | 0:0 | 02:27 |
| 7797773 | ta-qlora-r16-generic-domain-safety-s43 | COMPLETED | 0:0 | 02:32 |
| 7797774 | ta-qlora-r16-generic-domain-safety | COMPLETED | 0:0 | 02:31 |
| 7797775 | ta-qlora-r16-generic-domain | COMPLETED | 0:0 | 02:16 |
| 7797776 | ta-qlora-r16-generic-only | COMPLETED | 0:0 | 01:04 |
| 7797777 | ta-qlora-r32-gds | COMPLETED | 0:0 | 02:27 |
| 7797778 | ta-qlora-r64-gds | COMPLETED | 0:0 | 02:27 |
| 7797779 | ta-bench-base | COMPLETED | 0:0 | 00:08 |
| 7797780 | ta-bench-base-policy-prompt | COMPLETED | 0:0 | 00:06 |
| 7797781 | ta-bench-qwen2.5-0.5b-base | COMPLETED | 0:0 | 00:01 |
| 7797782 | ta-bench-sft-lora-p050 | COMPLETED | 0:0 | 00:06 |
| 7797783 | ta-bench-sft-lora-p100 | COMPLETED | 0:0 | 00:06 |
| 7797784 | ta-bench-sft-qlora-p100 | COMPLETED | 0:0 | 00:07 |
| 7797785 | ta-hf-generation-bench | COMPLETED | 0:0 | 00:05 |
| 7798069 | ta-glaive-lora-r16-p010 | COMPLETED | 0:0 | 00:15 |
| 7799409 | ta-w2-data | COMPLETED | 0:0 | 00:23 |
| 7799410 | ta-w2-dev2-eval-0 | COMPLETED | 0:0 | 00:25 |
| 7799411 | ta-w2-dev2-eval-1 | COMPLETED | 0:0 | 00:30 |
| 7799412 | ta-w2-dev2-eval-2 | COMPLETED | 0:0 | 00:27 |
| 7799413 | ta-w2-dev2-eval-3 | COMPLETED | 0:0 | 00:27 |
| 7799414 | ta-w2-targeted-sft | COMPLETED | 0:0 | 01:57 |
| 7799415 | ta-w2-promote | COMPLETED | 0:0 | 00:00 |
| 7799416 | ta-w2-seeds-rank1 | COMPLETED | 0:0 | 04:04 |
| 7799417 | ta-w2-seeds-rank2 | FAILED | 143:0 | 06:54 |
| 7799418 | ta-w2-mine-onpolicy | FAILED | 1:0 | 00:02 |
| 7799419 | ta-w2-dpo-main | COMPLETED | 0:0 | 02:50 |
| 7799420 | ta-w2-dpo-beta-sweep | COMPLETED | 0:0 | 05:43 |
| 7799421 | ta-w2-dpo-noguard | COMPLETED | 0:0 | 02:50 |
| 7799422 | ta-w2-dpo-onpolicy | PENDING | - | 00:00 |
| 7799423 | ta-w2-dpo-0.5b | COMPLETED | 0:0 | 00:34 |
| 7799424 | ta-w2-grpo-exec-safety | COMPLETED | 0:0 | 02:51 |
| 7799425 | ta-w2-grpo-exec | COMPLETED | 0:0 | 02:51 |
| 7799426 | ta-w2-grpo-ablations | COMPLETED | 0:0 | 03:03 |
| 7812437 | ta-w2r-mine-onpolicy | COMPLETED | 0:0 | 01:24 |
| 7812438 | ta-w2r-dpo-onpolicy | COMPLETED | 0:0 | 02:56 |
| 7812439 | ta-w2r-seeds-s44-eval | COMPLETED | 0:0 | 00:15 |
| 7812440 | ta-w2r-ddp2-smoke | COMPLETED | 0:0 | 00:03 |
| 7812441 | ta-w2r-ddp2gpu-gds | COMPLETED | 0:0 | 00:33 |
| 7813892 | ta-serving | FAILED | 1:0 | 01:07 |
| 7821307 | ta-serving | COMPLETED | 0:0 | 01:14 |
