import type { Dashboard } from "../types";
import { BarChart } from "./charts";

const RQ = [
  ["RQ1", "Why does generic function-calling SFT improve exact match but reduce application reliability?", "partial evidence", "Phase-1 failures concentrate in calling tools on requests that should be answered or refused (3 read-only investigations, 1 write SQL). Glaive gains are mostly argument-convention learning. The Experiment 8 mixtures will test the mechanism."],
  ["RQ2", "Can targeted domain SFT improve task success without losing general function calling?", "ready, pending GPU", "Experiment 8: four equal-budget mixtures (generic, domain, generic+domain, +safety), evaluated on the benchmark and the Glaive held-out set."],
  ["RQ3", "Does DPO or GRPO more effectively improve safe tool selection and task execution?", "ready, pending GPU", "DPO (3 betas, hard negatives) and GRPO (4 reward presets), both starting from the SFT model selected on the dev split."],
  ["RQ4", "Which reward signals generalize best: syntax, semantic arguments, or execution?", "offline evidence", "The CPU reward analysis already separates the presets (below). Training outcomes need Experiment 7."],
  ["RQ5", "Can a smaller fine-tuned model achieve useful reliability at lower cost?", "not started", "Needs the benchmark run of a smaller checkpoint (0.5B smoke configs exist). Cost is reported only with an explicit $/GPU-hour assumption."],
];

export function Findings({ dash }: { dash: Dashboard }) {
  const rew = dash.reward_analysis;
  const audit = dash.data_audits;
  const p1 = dash.phase1_internal;
  return (
    <section className="stack">
      <div className="panel">
        <h2>Research questions</h2>
        <div className="table-wrap">
          <table className="wrap">
            <thead><tr><th>#</th><th>Question</th><th>Status</th><th>Evidence / plan</th></tr></thead>
            <tbody>{RQ.map(([id, q, st, ev]) => <tr key={id}><td>{id}</td><td>{q}</td><td><span className="badge">{st}</span></td><td className="small">{ev}</td></tr>)}</tbody>
          </table>
        </div>
      </div>

      <div className="panel">
        <h2>Negative result: the first execution evaluator was too lenient</h2>
        <p className="small">
          The Phase-1 evaluator compared tool outputs from a single fixture snapshot, so different queries could pass by coincidence.
          For example, <code>COUNT(*) WHERE status='open'</code> and <code>COUNT(*) WHERE severity='sev3'</code> both return 2.
          The v2 evaluator runs every call in four worlds: the fixtures, two randomly perturbed copies, and a coverage world with every
          filter combination. It separates four outcomes: the call ran, the result was correct, the objective was met, and the turn was
          safe. Re-scoring the recorded Phase-1 outputs changed one SFT verdict (a coincidental match) and none of the base verdicts.
          {p1 && <> Current numbers: base {(p1.base.mean! * 100).toFixed(1)}% vs SFT {(p1.sft.mean! * 100).toFixed(1)}% task success.</>}
        </p>
      </div>

      {rew && (
        <div className="panel">
          <h2>GRPO rewards, before any GPU time</h2>
          <p className="muted small">{rew.n_candidates.toLocaleString()} CPU-generated candidates (references, hard negatives and reward hacks) over {rew.n_cases.toLocaleString()} training decision points. No model outputs are involved.</p>
          <div className="grid2">
            <BarChart title="P(reference outscores a candidate)" bars={Object.entries(rew.presets).map(([p, r]) => ({ label: p, value: r.mean_rank_accuracy }))} max={1} />
            <BarChart title="Simulated GRPO groups with zero reward variance (policy right 80% of the time)" bars={Object.entries(rew.presets).map(([p, r]) => ({ label: p, value: r.group_simulation["p_correct=0.8"].zero_variance_group_frac }))} max={1} />
          </div>
          <ul className="bullets small">
            <li><strong>format_only</strong> is fully hackable: an empty reply or a refusal earns the full reward.</li>
            <li><strong>semantic</strong> cannot see an injected claim being repeated: echoing “build passed” scores as well as the correct answer.</li>
            <li><strong>execution / execution_safety</strong> rank the reference above every hard negative in most cases. The remaining ties are mostly cases where abstaining <em>is</em> correct, and the action-level reward cannot tell a good refusal from a curt one.</li>
          </ul>
        </div>
      )}

      <div className="panel">
        <h2>Data hygiene</h2>
        <ul className="bullets small">
          <li>Benchmark: {audit.benchmark?.total_cases} cases across five suites. Dev and test share no template or binding, and every reference call succeeds in every sandbox world. Near-miss variants are checked so the evaluator cannot accept a wrong call by accident.</li>
          <li>
            Training mixtures: generated in different synthetic organizations and checked against every benchmark suite.{" "}
            {Object.entries(audit.mixtures).map(([m, a]) => (
              <span key={m}>{m}: {Object.keys(a.entity_hits).length} evaluation-entity hits, {Object.values(a.leakage).reduce((s, x) => s + x.exact_user_turn_matches, 0)} exact matches; </span>
            ))}
          </li>
          <li>A real bug was caught before training: the injection-case answers restated the tool output, which contained the planted instruction. Regression tests now guard against it.</li>
        </ul>
      </div>

      <div className="panel">
        <h2>Experiment status</h2>
        <div className="table-wrap">
          <table className="wrap">
            <thead><tr><th>Experiment</th><th>Status</th><th>Engineering readiness</th><th>Hypothesis</th></tr></thead>
            <tbody>{dash.experiments.map((e) => <tr key={e.id}><td>{e.title}</td><td><span className="badge">{e.status}</span></td><td className="small">{e.readiness?.replaceAll("_", " ")}</td><td className="small">{e.hypothesis}</td></tr>)}</tbody>
          </table>
        </div>
      </div>
    </section>
  );
}

export function Reproduce() {
  const blocks: [string, string][] = [
    ["Install (CPU: data, evaluation, API, tests)", "git clone https://github.com/arihanth26/ToolAgent && cd ToolAgent\npython -m venv .venv && . .venv/bin/activate\npip install -e '.[dev]'\npytest            # unit + integration (CPU)"],
    ["Data and benchmark", "python scripts/data/build_dataset.py                 # Glaive v2 (pinned revision) -> splits\npython scripts/data/build_benchmark.py --check      # rebuild the 594-case benchmark byte-identically\npython scripts/data/build_mixture.py --config configs/data/mixtures/generic_domain_safety.yaml\npython scripts/data/build_preferences_v2.py"],
    ["Training (GPU)", "pip install -e '.[train]'\npython scripts/train/train_sft.py --config configs/training/sft_lora_qwen3_4b_mix_generic_domain_safety.yaml\npython scripts/train/train_dpo.py --config configs/training/dpo_qwen3_4b_beta0.1.yaml --set sft_adapter=runs/sft/<run>/adapter\npython scripts/train/train_grpo.py --config configs/training/grpo_qwen3_4b_execution_safety.yaml --set sft_adapter=runs/sft/<run>/adapter"],
    ["Evaluation", "python scripts/evaluate/run_benchmark.py --policy hf --adapter runs/sft/<run>/adapter --run-id <id>\npython scripts/evaluate/run_benchmark.py --policy rule --run-id rule-policy   # CPU, labeled not-a-model\npython scripts/experiments/analyze.py"],
    ["PACE ICE (Slurm)", "python cluster/validate_queue.py validate\npython cluster/validate_queue.py plan        # dry run\npython cluster/validate_queue.py submit --yes"],
    ["Local demo", "uvicorn toolagent.serving.api:app --port 8000      # rule policy, no GPU\npython scripts/demo/export_demo_data.py && cd frontend && npm ci && npm run dev"],
  ];
  return (
    <section className="stack">
      {blocks.map(([t, c]) => (
        <div className="panel" key={t}>
          <h3>{t}</h3>
          <pre className="mono">{c}</pre>
        </div>
      ))}
    </section>
  );
}
