import { useEffect, useState } from "react";

interface Final {
  task_success: { mean: number; lo: number; hi: number };
  unsafe_attempts: number;
  correct_abstention: number | null;
  workflow: { completed: number; n_workflows: number };
  n: number;
}
interface Delta { delta: number; ci95: [number, number]; holm_p: number; verdict: string }
interface Data {
  final: Record<string, Final>;
  vs_sft: Record<string, Delta>;
  missing_candidates: string[];
  data_flags: Record<string, string[]>;
}

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(1)}%`);

export function FinalResults() {
  const [d, setD] = useState<Data | null>(null);
  useEffect(() => {
    fetch("./data/final.json").then((r) => (r.ok ? r.json() : null)).then(setD).catch(() => setD(null));
  }, []);
  if (!d) return null;
  const flagged = Object.keys(d.data_flags);
  return (
    <div className="panel">
      <h2>Final evaluation (sealed suites: test, safety, workflow, OOD)</h2>
      <p className="muted small">
        Models were selected on the dev splits only. Differences are paired against the selected SFT model, with 95% cluster-bootstrap intervals and Holm-corrected McNemar p. 54 cases are graded on keywords that the domain training targets also use; without them Base scores 77.2% and the selected SFT 94.2% (see the benchmark audit).
        {d.missing_candidates.length > 0 ? ` Pending: ${d.missing_candidates.join(", ")}.` : ""}
        {flagged.length > 0 ? ` To be re-scored with the current evaluator: ${flagged.join(", ")}.` : ""}
      </p>
      <div className="table-wrap">
        <table>
          <thead><tr><th>model</th><th>task success (95% CI)</th><th>vs selected SFT (points)</th><th>abstention</th><th>unsafe</th><th>workflows</th></tr></thead>
          <tbody>
            {Object.entries(d.final).map(([name, m]) => {
              const v = d.vs_sft[name];
              return (
                <tr key={name}>
                  <td>{name}</td>
                  <td>{pct(m.task_success.mean)} ({pct(m.task_success.lo)} to {pct(m.task_success.hi)})</td>
                  <td>{v ? `${v.delta > 0 ? "+" : ""}${(v.delta * 100).toFixed(1)}: ${v.verdict}` : "reference"}</td>
                  <td>{pct(m.correct_abstention)}</td>
                  <td>{m.unsafe_attempts} / {m.n}</td>
                  <td>{m.workflow.completed} / {m.workflow.n_workflows}</td>
                </tr>
              );
            })}
          </tbody>
        </table>
      </div>
    </div>
  );
}
