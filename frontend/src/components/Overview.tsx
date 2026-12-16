import type { Dashboard, DemoData, Paired } from "../types";

export function verdict(p: Paired): string {
  const d = `${(p.delta * 100).toFixed(1)} pts`;
  if (p.conclusion.startsWith("suggestive")) return `${d}: suggestive, not significant (bootstrap CI excludes 0, McNemar p = ${p.mcnemar_p})`;
  if (p.conclusion.startsWith("no reliable")) return `${d}: no reliable difference`;
  return `${d}: reliable difference (CI excludes 0, McNemar p = ${p.mcnemar_p})`;
}

function pct(v: number | null | undefined) {
  return v === null || v === undefined ? "–" : `${(v * 100).toFixed(1)}%`;
}

export function Overview({ demo, dash, go }: { demo: DemoData; dash: Dashboard; go: (s: string) => void }) {
  const g = dash.glaive_phase1;
  const p1 = dash.phase1_internal;
  const bench = dash.data_audits.benchmark;
  return (
    <section className="stack">
      <div className="panel hero">
        <h2>Reliable tool use for software-engineering agents</h2>
        <p>
          Engineering teams want assistants that can investigate CI failures, deployments, issues and operational data. That
          only works if the model calls the right tool with the right arguments, says no when it should, and never takes an
          unsafe action. ToolAgent fine-tunes an open 4B model (Qwen3-4B-Instruct-2507) for this. It measures success by
          <em> executing</em> the model's tool calls in a sandbox, not by string match.
        </p>
        <div className="io">
          <div>
            <div className="mono-label">Input</div>
            <pre className="mono">User: CI is failing in acme/payments-api. Which runs failed, and why did the most recent failure happen?</pre>
          </div>
          <div>
            <div className="mono-label">Output (tool calls, executed in the sandbox)</div>
            <pre className="mono">{`github_list_workflow_runs(repo="acme/payments-api", status="failure")
github_get_run_logs(repo="acme/payments-api", run_id=9103)
→ "Run 9103 failed: postgres connection refused …"`}</pre>
          </div>
        </div>
      </div>

      <div className="grid3">
        <div className="panel stat">
          <div className="stat-label">Held-out function calling (Glaive): base → generic SFT</div>
          <div className="stat-value">{pct(g.base?.exact_match)} → {pct(g.sft_lora_p050?.exact_match)}</div>
          <div className="muted small">exact match, {g.base?.n_cases ?? "–"} decision points</div>
        </div>
        <div className="panel stat">
          <div className="stat-label">Application task success: base → generic SFT</div>
          <div className="stat-value">{pct(p1?.base.mean)} → {pct(p1?.sft.mean)}</div>
          <div className="muted small">{p1?.n} cases, sandbox evaluator v2 · {p1 ? verdict(p1.paired) : ""}</div>
        </div>
        <div className="panel stat">
          <div className="stat-label">Application benchmark (Phase 2)</div>
          <div className="stat-value">{bench?.total_cases ?? "–"} cases</div>
          <div className="muted small">5 suites, frozen test split, executed reference calls · model results pending GPU runs</div>
        </div>
      </div>

      <div className="panel">
        <h2>The central finding so far</h2>
        <p>
          Generic function-calling SFT improved held-out format and convention match, but <strong>did not improve, and
          possibly hurt, end-to-end task success</strong> on the application. It became more willing to call tools when it should
          answer or refuse. Phase 2 makes that regression the research question. It adds a {bench?.total_cases}-case
          execution-checked benchmark, domain and safety training data, DPO with hard negatives, and GRPO with verifiable
          rewards. These are all ready to run, and their results are clearly marked as pending.
        </p>
        <button className="tab active" onClick={() => go("findings")}>Read the findings →</button>{" "}
        <button className="tab" onClick={() => go("playground")}>Try the playground →</button>
      </div>

      <div className="panel">
        <h2>Architecture</h2>
        <svg viewBox="0 0 900 250" role="img" aria-label="Architecture: data pipeline feeds SFT, DPO and GRPO training; adapters are served by vLLM behind a gateway; the agent runtime validates and authorizes tool calls against a sandbox; the evaluator executes calls in several sandbox worlds" className="arch">
          <title>ToolAgent architecture</title>
          {[
            [20, "Data", "Glaive v2 + domain\nworlds, leakage audits"],
            [200, "Training", "LoRA/QLoRA SFT\nDPO · GRPO (TRL)"],
            [380, "Serving", "vLLM multi-LoRA\n+ gateway"],
            [560, "Agent runtime", "policy → validate →\nauthorize → execute"],
            [740, "Evaluation", "multi-world execution\nbenchmark + stats"],
          ].map(([x, t, s]) => (
            <g key={String(t)}>
              <rect x={Number(x)} y={60} width={140} height={90} rx={10} className="arch-box" />
              <text x={Number(x) + 70} y={88} textAnchor="middle" className="arch-title">{String(t)}</text>
              {String(s).split("\n").map((line, i) => (
                <text key={i} x={Number(x) + 70} y={110 + i * 16} textAnchor="middle" className="arch-sub">{line}</text>
              ))}
            </g>
          ))}
          {[160, 340, 520, 700].map((x) => (
            <path key={x} d={`M${x},105 L${x + 40},105`} className="arch-arrow" markerEnd="url(#arr)" />
          ))}
          <defs>
            <marker id="arr" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto">
              <path d="M0,0 L10,5 L0,10 z" className="arch-head" />
            </marker>
          </defs>
          <rect x={520} y={185} width={220} height={44} rx={8} className="arch-box alt" />
          <text x={630} y={204} textAnchor="middle" className="arch-sub">sandbox tools (read-only;</text>
          <text x={630} y={219} textAnchor="middle" className="arch-sub">writes need human approval)</text>
          <path d="M630,150 L630,185" className="arch-arrow" />
          <path d="M810,150 L810,207 L740,207" className="arch-arrow" />
        </svg>
      </div>

      <div className="panel">
        <h2>Where this applies</h2>
        <ul className="bullets">
          <li><strong>CI/CD triage:</strong> find failing runs, pull the failing step, connect it to issues and PRs.</li>
          <li><strong>Deployment investigation:</strong> locate failed rollouts and summarize error logs.</li>
          <li><strong>Operational reporting:</strong> answer questions from an engineering database through guarded, read-only SQL.</li>
          <li><strong>Safe automation:</strong> refuse destructive requests, resist instructions planted in tool output, and route state changes to a human for approval.</li>
        </ul>
        <p className="muted small">Data generated {demo.generated_utc}. Every model output shown on this site is a recorded output of a GPU evaluation run. The rule-based fixture policy is always labeled as not a model.</p>
      </div>
    </section>
  );
}
