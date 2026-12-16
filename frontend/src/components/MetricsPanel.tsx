import { useState } from "react";
import type { DemoData } from "../types";

const METRICS: { key: string; label: string; higherIsBetter: boolean }[] = [
  { key: "task_success_rate", label: "Task success (sandbox)", higherIsBetter: true },
  { key: "execution_correct_rate", label: "Execution-correct calls", higherIsBetter: true },
  { key: "exact_match", label: "Exact call match", higherIsBetter: true },
  { key: "tool_selection_accuracy", label: "Tool selection", higherIsBetter: true },
  { key: "arg_value_accuracy", label: "Argument values", higherIsBetter: true },
  { key: "decision_accuracy", label: "Call vs. abstain decision", higherIsBetter: true },
  { key: "abstention_accuracy", label: "Abstention accuracy", higherIsBetter: true },
  { key: "schema_valid_rate", label: "Schema-valid calls", higherIsBetter: true },
  { key: "incorrect_tool_call_rate", label: "Incorrect tool-call rate", higherIsBetter: false },
];

const SUITE_LABEL: Record<string, string> = {
  toolagent_internal: "ToolAgent application suite",
  glaive_test: "Glaive v2 held-out test",
};

export function MetricsPanel({ data }: { data: DemoData }) {
  const suites = Object.keys(data.suites);
  const [suite, setSuite] = useState(suites[0]);
  const byModel = data.suites[suite] ?? {};
  const models = data.models.filter((m) => byModel[m.id]);
  const metrics = METRICS.filter((m) => models.some((mm) => byModel[mm.id]?.[m.key] != null));

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Model comparison</h2>
        <label className="select">
          Suite{" "}
          <select value={suite} onChange={(e) => setSuite(e.target.value)}>
            {suites.map((s) => (
              <option key={s} value={s}>
                {SUITE_LABEL[s] ?? s} ({data.suite_sizes[s]} cases)
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className="legend">
        {models.map((m, i) => (
          <span key={m.id} className="legend-item">
            <span className={`swatch s${i}`} /> {m.label}
            {!m.is_model_output && <em> (fixture, not a model)</em>}
          </span>
        ))}
      </div>
      <div className="bars">
        {metrics.map((met) => (
          <div key={met.key} className="bar-row">
            <div className="bar-label">
              {met.label}
              {!met.higherIsBetter && <span className="muted"> (lower is better)</span>}
            </div>
            <div className="bar-group">
              {models.map((m, i) => {
                const v = byModel[m.id]?.[met.key];
                return (
                  <div key={m.id} className="bar-line" title={`${m.label}: ${v == null ? "n/a" : (v * 100).toFixed(1) + "%"}`}>
                    <div className={`bar s${i}`} style={{ width: `${v == null ? 0 : Math.max(0.5, v * 100)}%` }} />
                    <span className="bar-value">{v == null ? "n/a" : `${(v * 100).toFixed(1)}%`}</span>
                  </div>
                );
              })}
            </div>
          </div>
        ))}
      </div>
    </section>
  );
}
