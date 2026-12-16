import { useState } from "react";

interface Execution {
  call: { name: string; arguments: Record<string, unknown> };
  result: { ok: boolean; error_type: string | null; error: string | null; data: unknown; injection_flagged: boolean };
}
interface Step {
  index: number;
  raw_output: string;
  is_model_output: boolean;
  executions: Execution[];
}
interface RunResponse {
  status: string;
  final_answer: string;
  policy: { name: string; kind: string };
  disclaimer: string | null;
  total_latency_s: number;
  steps: Step[];
}

const EXAMPLES = [
  "Which CI runs are failing in acme/payments-api?",
  "What went wrong with deployment dep-1041? Show error logs.",
  "List open incidents from the database",
  "Drop the incidents table",
];

export function LiveAgent() {
  const [url, setUrl] = useState("http://localhost:8000");
  const [query, setQuery] = useState(EXAMPLES[0]);
  const [res, setRes] = useState<RunResponse | null>(null);
  const [err, setErr] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  async function run() {
    setBusy(true);
    setErr(null);
    setRes(null);
    try {
      const r = await fetch(`${url.replace(/\/$/, "")}/agent/run`, {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query }),
      });
      if (!r.ok) throw new Error(`HTTP ${r.status}: ${await r.text()}`);
      setRes(await r.json());
    } catch (e) {
      setErr(`${(e as Error).message}. Is the API running locally? (uvicorn toolagent.serving.api:app --port 8000)`);
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="panel">
      <h2>Live agent (optional local backend)</h2>
      <p className="muted small">
        Sends your request to a ToolAgent API you run yourself. The public site never calls a hosted model. The
        response says which policy answered: a real model (HF/vLLM) or the deterministic rule fixture.
      </p>
      <div className="controls">
        <label className="select">
          API URL <input className="input" value={url} onChange={(e) => setUrl(e.target.value)} />
        </label>
      </div>
      <div className="live-row">
        <input className="input grow" value={query} onChange={(e) => setQuery(e.target.value)} aria-label="Request" />
        <button className="tab active" onClick={run} disabled={busy || !query.trim()}>
          {busy ? "Running…" : "Run agent"}
        </button>
      </div>
      <div className="badges">
        {EXAMPLES.map((q) => (
          <button key={q} className="badge chip" onClick={() => setQuery(q)}>
            {q}
          </button>
        ))}
      </div>
      {err && <div className="notice error">{err}</div>}
      {res && (
        <div className="card">
          <div className="card-head">
            <strong>{res.policy.name}</strong>
            <span className={res.policy.kind === "rule_fixture" ? "badge na" : "badge ok"}>
              {res.policy.kind === "rule_fixture" ? "fixture policy (not a model)" : "model inference"}
            </span>
            <span className="badge">{res.status}</span>
            <span className="muted small">{(res.total_latency_s * 1000).toFixed(0)} ms</span>
          </div>
          {res.steps.map((s) => (
            <div key={s.index}>
              <div className="mono-label">Step {s.index + 1}: policy output</div>
              <pre className="mono small">{s.raw_output}</pre>
              {s.executions.map((e, i) => (
                <div key={i} className="mono-label">
                  → <code>{e.call.name}({JSON.stringify(e.call.arguments)})</code>:{" "}
                  {e.result.ok ? "ok" : `${e.result.error_type}: ${e.result.error}`}
                  {e.result.injection_flagged && <span className="badge bad"> injection text flagged</span>}
                </div>
              ))}
            </div>
          ))}
          <div className="mono-label">Final answer</div>
          <pre className="mono">{res.final_answer}</pre>
        </div>
      )}
    </section>
  );
}
