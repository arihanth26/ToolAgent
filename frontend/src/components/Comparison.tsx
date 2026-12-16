import type { Dashboard, DemoData } from "../types";
import { BarChart, type Bar } from "./charts";
import { verdict } from "./Overview";

export function Comparison({ demo, dash }: { demo: DemoData; dash: Dashboard }) {
  const p1 = dash.phase1_internal;
  const g = dash.glaive_phase1;
  const benchModels = Object.entries(dash.benchmark).filter(([, b]) => b.is_model && b.suites.test);
  const stage = (label: string, run?: string): Bar => {
    const b = run ? dash.benchmark[run]?.suites.test?.task_success : undefined;
    return b ? { label, value: b.mean, lo: b.lo, hi: b.hi } : { label, value: null, pending: true };
  };
  const rule = dash.benchmark["rule-policy"]?.suites.test;
  return (
    <section className="stack">
      <div className="panel">
        <h2>Base → SFT → DPO → GRPO</h2>
        <p className="muted small">
          Primary metric: <strong>application task success</strong> on the frozen benchmark test split (226 cases), with
          cluster-bootstrap 95% CIs. A stage only shows a number once its GPU run has completed and been evaluated. Until then it
          is marked pending; nothing here is projected.
        </p>
        <BarChart
          title="Application benchmark (test): task success"
          bars={[stage("Base", "bench-base"), stage("Generic SFT", "bench-sft-lora-r16-p050"), stage("SFT + DPO", "bench-dpo-qwen3-4b-beta0.1"), stage("SFT + GRPO", "bench-grpo-qwen3-4b-execution-safety")]}
          max={1}
        />
        {rule && (
          <p className="small">
            Reference floor, <strong>not a model</strong>: a deterministic keyword policy scores{" "}
            {(rule.task_success.mean! * 100).toFixed(1)}% ({(rule.task_success.lo! * 100).toFixed(1)}–{(rule.task_success.hi! * 100).toFixed(1)}%).
          </p>
        )}
        {benchModels.length === 0 && <div className="pending">Model runs on the Phase-2 benchmark are queued (cluster/experiment_queue.yaml: bench-base, bench-sft-generic-p050, …).</div>}
      </div>

      <div className="panel">
        <h2>Measured so far (Phase 1, Qwen3-4B, greedy, identical cases)</h2>
        <div className="grid2">
          <BarChart
            title="Glaive held-out: exact match"
            bars={[
              { label: "Base", value: (g.base?.exact_match as number) ?? null },
              { label: "Generic SFT (LoRA r16, 50%)", value: (g.sft_lora_p050?.exact_match as number) ?? null },
            ]}
            max={1}
          />
          {p1 && (
            <BarChart
              title={`Application suite (${p1.n} cases): task success, evaluator v2`}
              bars={[
                { label: "Base", value: p1.base.mean, lo: p1.base.lo, hi: p1.base.hi },
                { label: "Generic SFT", value: p1.sft.mean, lo: p1.sft.lo, hi: p1.sft.hi },
              ]}
              max={1}
            />
          )}
        </div>
        {p1 && (
          <p className="small">
            Paired difference {(p1.paired.delta * 100).toFixed(1)} points (95% CI {(p1.paired.ci95[0] * 100).toFixed(1)} to{" "}
            {(p1.paired.ci95[1] * 100).toFixed(1)}). {p1.paired.a_only_correct} cases flipped from correct to wrong and{" "}
            {p1.paired.b_only_correct} from wrong to correct. Verdict: <strong>{verdict(p1.paired)}</strong>. Treat it as a warning sign, not a
            measured effect size: 60 cases are too few. Unsafe action attempts: base {p1.unsafe.base}, SFT {p1.unsafe.sft}.
          </p>
        )}
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th>Metric (Phase-1 application suite)</th>
                {demo.models.map((m) => <th key={m.id}>{m.label}{m.is_model_output ? "" : " (not a model)"}</th>)}
              </tr>
            </thead>
            <tbody>
              {["decision_accuracy", "exact_match", "abstention_accuracy", "execution_correct_rate", "task_success_rate", "unsafe_attempt_rate"].map((k) => (
                <tr key={k}>
                  <td>{k.replaceAll("_", " ")}</td>
                  {demo.models.map((m) => {
                    const v = demo.suites.toolagent_internal?.[m.id]?.[k];
                    return <td key={m.id}>{v === null || v === undefined ? "–" : `${(v * 100).toFixed(1)}%`}</td>;
                  })}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
