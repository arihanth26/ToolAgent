# Real-world validation set

**Status: no tasks yet.** They must be written by people who did not build the benchmark or the training data, so this
folder ships only the harness.

1. Send the writer [`WORLD.md`](WORLD.md) and [`tasks.template.yaml`](tasks.template.yaml). Ask them not to look at
   `data/benchmark/`.
2. Save their tasks as `tasks.yaml` (30 to 50 of them).
3. `python scripts/data/validation_set.py build data/validation/tasks.yaml`
4. `python scripts/evaluate/run_benchmark.py --bench-dir data/validation --suites realworld --policy hf
   --adapter <adapter> --run-id val-<name>` for each model, on a GPU.

Run it once, after model selection. It is a test of transfer, not something to tune against.
