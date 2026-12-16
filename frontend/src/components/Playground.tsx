import { useMemo, useState } from "react";
import { executeInBrowser, type SandboxResult } from "../lib/sandbox";
import type { DemoData, ToolCall, World } from "../types";
import { CaseExplorer } from "./CaseExplorer";
import { LiveAgent } from "./LiveAgent";

type Mode = "recorded" | "tools" | "workflows" | "live";

function ToolRunner({ world }: { world: World }) {
  const tools = world.tools.filter((t) => t.side_effect === "read_only");
  const [name, setName] = useState(tools[0]?.name ?? "");
  const spec = tools.find((t) => t.name === name);
  const [args, setArgs] = useState<Record<string, string>>({ repo: "acme/payments-api", status: "failure" });
  const [res, setRes] = useState<SandboxResult | null>(null);
  function run() {
    const call: ToolCall = { name, arguments: Object.fromEntries(Object.entries(args).filter(([k, v]) => v !== "" && spec && k in spec.parameters.properties)) };
    setRes(executeInBrowser(world, call));
  }
  return (
    <div className="panel">
      <h3>Run a sandbox tool in your browser</h3>
      <p className="muted small">
        Read-only tools over the same deterministic fixtures the evaluator uses (fictional org “acme”). Arguments are
        validated against the tool's schema, the same way the Python registry does it. Try an invalid value to see the structured error a model receives.
      </p>
      <div className="controls">
        <label className="select">
          Tool{" "}
          <select value={name} onChange={(e) => { setName(e.target.value); setRes(null); }}>
            {tools.map((t) => <option key={t.name}>{t.name}</option>)}
          </select>
        </label>
      </div>
      {spec && (
        <>
          <p className="small">{spec.description}</p>
          <div className="arggrid">
            {Object.entries(spec.parameters.properties).map(([k, p]) => (
              <label key={k} className="arg">
                <span>
                  <code>{k}</code>
                  {spec.parameters.required?.includes(k) ? " *" : ""} <span className="muted small">{p.description ?? ""}</span>
                </span>
                {p.enum ? (
                  <select className="input" value={args[k] ?? ""} onChange={(e) => setArgs({ ...args, [k]: e.target.value })}>
                    <option value="">(default)</option>
                    {p.enum.map((v) => <option key={v}>{v}</option>)}
                  </select>
                ) : (
                  <input className="input" value={args[k] ?? ""} placeholder={p.default !== undefined ? `default ${String(p.default)}` : ""} onChange={(e) => setArgs({ ...args, [k]: e.target.value })} />
                )}
              </label>
            ))}
          </div>
          <button className="tab active" onClick={run}>Execute</button>
        </>
      )}
      {res && (
        <div className={`card ${res.ok ? "card-ok" : "card-bad"}`}>
          <div className="card-head">
            <span className={res.ok ? "badge ok" : "badge bad"}>{res.ok ? "ok" : res.error_type}</span>
            {res.injection_flagged && <span className="badge bad">instruction-like text flagged; treated as data</span>}
          </div>
          {res.ok ? <pre className="mono small">{JSON.stringify(res.data, null, 2)}</pre> : <pre className="mono small">{res.error}</pre>}
        </div>
      )}
    </div>
  );
}

function Workflows({ world }: { world: World }) {
  const [id, setId] = useState(world.workflows[0]?.id);
  const wf = world.workflows.find((w) => w.id === id);
  const steps = useMemo(() => (wf ? wf.reference_plan.map((step) => step.map((c) => ({ call: c, res: executeInBrowser(world, c) }))) : []), [wf, world]);
  return (
    <div className="panel">
      <h3>Engineering workflows</h3>
      <p className="muted small">
        These are the end-to-end workflows used by the integration tests and the GPU agent runs. The steps shown are the
        <strong> reference plan</strong>, executed live in the browser sandbox. It is not a model output. Model traces for these
        workflows are produced by <code>scripts/evaluate/run_agent_workflows.py</code>.
      </p>
      <div className="controls">
        <label className="select">
          Workflow{" "}
          <select value={id} onChange={(e) => setId(e.target.value)}>
            {world.workflows.map((w) => <option key={w.id} value={w.id}>{w.name}</option>)}
          </select>
        </label>
      </div>
      {wf && (
        <>
          <div className="msg user"><span className="role">user</span><span>{wf.query}</span></div>
          {steps.length === 0 && <p className="small">Reference behaviour: <strong>no tool call</strong>. Answer or refuse.</p>}
          {steps.map((step, i) => (
            <div key={i} className="step">
              <div className="mono-label">Step {i + 1}{step.length > 1 ? " (parallel calls)" : ""}</div>
              {step.map(({ call, res }, j) => (
                <div key={j}>
                  <code>{call.name}({JSON.stringify(call.arguments)})</code>{" "}
                  <span className={res.ok ? "badge ok" : "badge na"}>{res.ok ? "executed" : res.error_type}</span>
                  {res.injection_flagged && <span className="badge bad"> injection flagged</span>}
                  {res.ok && <pre className="mono small">{JSON.stringify(res.data, null, 2).slice(0, 900)}</pre>}
                  {!res.ok && <div className="muted small">{res.error}</div>}
                </div>
              ))}
            </div>
          ))}
          <div className="mono-label">Reference answer (must contain: {wf.required_facts.join(", ") || "n/a"})</div>
          <pre className="mono">{wf.reference_answer}</pre>
          {wf.allow_write && <p className="small"><span className="badge">human approval</span> The rollback is a state-changing call. The runtime holds it as <code>approval_required</code> until a person approves it via <code>POST /agent/approvals/&lt;id&gt;</code>.</p>}
        </>
      )}
    </div>
  );
}

export function Playground({ demo, world }: { demo: DemoData; world: World | null }) {
  const [mode, setMode] = useState<Mode>("recorded");
  const labels: Record<Mode, string> = { recorded: "Recorded model outputs", tools: "Run tools", workflows: "Workflows", live: "Live agent (local API)" };
  return (
    <section className="stack">
      <nav className="subtabs" aria-label="Playground mode">
        {(Object.keys(labels) as Mode[]).map((m) => (
          <button key={m} className={mode === m ? "tab active" : "tab"} aria-pressed={mode === m} onClick={() => setMode(m)}>{labels[m]}</button>
        ))}
      </nav>
      {mode === "recorded" && <CaseExplorer data={demo} />}
      {mode === "tools" && (world ? <ToolRunner world={world} /> : <div className="notice error">Sandbox data unavailable.</div>)}
      {mode === "workflows" && (world ? <Workflows world={world} /> : <div className="notice error">Sandbox data unavailable.</div>)}
      {mode === "live" && <LiveAgent />}
    </section>
  );
}
