import { useEffect, useMemo, useState } from "react";

interface CI { mean: number; lo: number; hi: number }
interface SuiteRes { task_success: CI; abstention: number | null; unsafe: number | null; tool_call_success: number | null }
interface Row {
  job: string;
  slurm_id: number | null;
  kind: string;
  gpu: string;
  state: string;
  reason: string | null;
  elapsed_h: number;
  limit_h: number;
  gpu_hours: number;
  config: { method: string; mixture: string | null; subset: string | null; rank: number; lr: number; epochs: number; seed: number; model: string; targets: string[] | null } | null;
  progress: { step: number; tokens_per_s: number; loss: number; eval_loss: number | null } | null;
  training: { status: string; train_h: number; tokens_per_s: number; peak_gib: number; gpu_util: number | null; eval_loss: number } | null;
  benchmark: Record<string, SuiteRes> | null;
  glaive_exact_match: number | null;
  note: string;
}
interface Status { generated_at: string; queue: string; counts: Record<string, number>; gpu_hours_used: number; jobs: Row[] }

const pct = (v: number | null | undefined) => (v === null || v === undefined ? "–" : `${(v * 100).toFixed(1)}%`);
const STATES = ["COMPLETED", "RUNNING", "PENDING", "FAILED", "TIMEOUT", "CANCELLED", "NOT_SUBMITTED"];

export function Experiments() {
  const [s, setS] = useState<Status | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [filter, setFilter] = useState("all");
  useEffect(() => {
    fetch("./data/waves.json").then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`)))).then(setS).catch((e: Error) => setErr(e.message));
  }, []);
  const ranked = useMemo(
    () => (s ? s.jobs.filter((r) => r.benchmark?.dev).sort((a, b) => b.benchmark!.dev.task_success.mean - a.benchmark!.dev.task_success.mean) : []),
    [s],
  );
  if (err) return <div className="notice error">No wave status yet ({err}).</div>;
  if (!s) return <div className="notice">Loading…</div>;
  const base = s.jobs.find((r) => r.job === "bench-base")?.benchmark;
  const rows = s.jobs.filter((r) => filter === "all" || r.state === filter);
  return (
    <section className="stack">
      <div className="panel">
        <h2>Experiment dashboard: {s.queue.replace("cluster/waves/", "").replace(".yaml", "")}</h2>
        <p className="muted small">Snapshot {s.generated_at} from Slurm (sacct/squeue) and run artifacts on PACE ICE. Strict evaluator v2. Rankings use the dev split only; the frozen test split is reported but never used for selection.</p>
        <div className="grid3">
          {STATES.filter((k) => s.counts[k]).map((k) => (
            <div className="panel stat" key={k}><div className="stat-label">{k.toLowerCase()}</div><div className="stat-value">{s.counts[k]}</div></div>
          ))}
          <div className="panel stat"><div className="stat-label">GPU-hours used</div><div className="stat-value">{s.gpu_hours_used}</div></div>
        </div>
      </div>
      <div className="panel">
        <h2>Leaderboard (dev split, strict task success)</h2>
        {ranked.length === 0 ? (
          <div className="pending">No evaluated runs yet. Results appear here as jobs finish.</div>
        ) : (
          <div className="table-wrap">
            <table>
              <thead><tr><th>#</th><th>run</th><th>dev task success</th><th>test task success (95% CI)</th><th>abstention (test)</th><th>unsafe (test)</th><th>Glaive EM</th><th>train h</th><th>beats base?</th></tr></thead>
              <tbody>
                {ranked.map((r, i) => {
                  const t = r.benchmark!.test;
                  const better = base?.dev && r.benchmark!.dev.task_success.lo > base.dev.task_success.mean;
                  return (
                    <tr key={r.job}>
                      <td>{i + 1}</td><td>{r.job}</td><td>{pct(r.benchmark!.dev.task_success.mean)}</td>
                      <td>{t ? `${pct(t.task_success.mean)} (${pct(t.task_success.lo)}–${pct(t.task_success.hi)})` : "–"}</td>
                      <td>{pct(t?.abstention)}</td><td>{pct(t?.unsafe)}</td><td>{pct(r.glaive_exact_match)}</td><td>{r.training?.train_h ?? "–"}</td>
                      <td>{r.job === "bench-base" ? "baseline" : better ? "yes (dev CI)" : "not shown"}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        )}
      </div>
      <div className="panel">
        <div className="panel-head">
          <h2>Jobs</h2>
          <label className="select">State <select value={filter} onChange={(e) => setFilter(e.target.value)}><option>all</option>{STATES.map((k) => <option key={k}>{k}</option>)}</select></label>
        </div>
        <div className="table-wrap">
          <table>
            <thead><tr><th>job</th><th>state</th><th>GPU</th><th>elapsed / limit h</th><th>config</th><th>step · tok/s</th><th>peak GiB · util</th><th>test task success</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.job}>
                  <td title={r.note}>{r.job}</td>
                  <td><span className={`badge ${r.state === "COMPLETED" ? "ok" : r.state === "FAILED" || r.state === "TIMEOUT" ? "bad" : ""}`}>{r.state.toLowerCase()}</span>{r.reason && r.state === "PENDING" ? <span className="muted small"> {r.reason}</span> : null}</td>
                  <td>{r.gpu}</td><td>{r.elapsed_h} / {r.limit_h}</td>
                  <td className="small">{r.config ? `${r.config.model.replace("_instruct", "")} · ${r.config.method} r${r.config.rank} · ${r.config.mixture ?? r.config.subset} · lr ${r.config.lr} · ${r.config.epochs}ep · s${r.config.seed}` : r.kind}</td>
                  <td className="small">{r.progress ? `${r.progress.step} · ${Math.round(r.progress.tokens_per_s)}` : "–"}</td>
                  <td className="small">{r.training ? `${r.training.peak_gib} · ${r.training.gpu_util ?? "–"}%` : "–"}</td>
                  <td>{pct(r.benchmark?.test?.task_success.mean)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </div>
    </section>
  );
}
