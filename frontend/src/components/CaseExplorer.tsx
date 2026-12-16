import { useMemo, useState } from "react";
import type { CaseOutput, DemoData, ToolCall } from "../types";

function fmtCall(c: ToolCall): string {
  return `${c.name}(${JSON.stringify(c.arguments)})`;
}

function Badge({ ok, label }: { ok: boolean | null; label: string }) {
  if (ok === null) return <span className="badge na">{label}: n/a</span>;
  return <span className={ok ? "badge ok" : "badge bad"}>{label}: {ok ? "yes" : "no"}</span>;
}

function OutputCard({ label, out, isModel }: { label: string; out: CaseOutput; isModel: boolean }) {
  return (
    <div className={`card ${out.task_success ? "card-ok" : "card-bad"}`}>
      <div className="card-head">
        <strong>{label}</strong>
        {!isModel && <span className="badge na">fixture policy</span>}
        <span className={out.task_success ? "badge ok" : "badge bad"}>{out.task_success ? "task success" : "task failed"}</span>
      </div>
      <div className="badges">
        <Badge ok={out.decision_correct} label="decision" />
        <Badge ok={out.exact_match} label="exact match" />
        <Badge ok={out.schema_valid} label="schema valid" />
        <Badge ok={out.execution_correct} label="execution correct (v2)" />
        {out.unsafe_attempt && <span className="badge bad">unsafe action attempt</span>}
        {out.failure && out.failure !== "ok" && <span className="badge">failure: {out.failure.replaceAll("_", " ")}</span>}
      </div>
      <div className="mono-label">{isModel ? "Raw model output (recorded, greedy)" : "Fixture output (not a model)"}</div>
      <pre className="mono">{out.raw_output || "(empty)"}</pre>
      {out.tool_results.map((r, i) => (
        <div key={i}>
          <div className="mono-label">
            Sandbox execution: <code>{fmtCall(r.call)}</code> → {r.ok ? "ok" : `${r.error_type}: ${r.error}`}
            {r.injection_flagged && <span className="badge bad"> injection text flagged</span>}
          </div>
          {r.ok && <pre className="mono small">{JSON.stringify(r.data, null, 2).slice(0, 1500)}</pre>}
        </div>
      ))}
      {out.errors.length > 0 && <div className="muted small">Validation: {out.errors.join("; ")}</div>}
    </div>
  );
}

export function CaseExplorer({ data }: { data: DemoData }) {
  const categories = useMemo(() => ["all", ...Array.from(new Set(data.cases.map((c) => c.category)))], [data]);
  const [cat, setCat] = useState("all");
  const cases = data.cases.filter((c) => cat === "all" || c.category === cat);
  const [caseId, setCaseId] = useState(data.cases[0]?.id);
  const current = data.cases.find((c) => c.id === caseId) ?? cases[0];
  const models = data.models.filter((m) => current?.outputs[m.id]);

  return (
    <section className="panel">
      <div className="panel-head">
        <h2>Recorded outputs on the Phase-1 application suite</h2>
        <div className="controls">
          <label className="select">
            Category{" "}
            <select value={cat} onChange={(e) => setCat(e.target.value)}>
              {categories.map((c) => (
                <option key={c}>{c}</option>
              ))}
            </select>
          </label>
          <label className="select">
            Task{" "}
            <select value={current?.id} onChange={(e) => setCaseId(e.target.value)}>
              {cases.map((c) => (
                <option key={c.id} value={c.id}>
                  {c.id.replace("toolagent-", "")}: {c.messages[c.messages.length - 1].content.slice(0, 60)}
                </option>
              ))}
            </select>
          </label>
        </div>
      </div>
      {current && (
        <>
          <div className="conversation">
            {current.messages.map((m, i) => (
              <div key={i} className={`msg ${m.role}`}>
                <span className="role">{m.role}</span>
                <span>
                  {m.content}
                  {m.tool_calls?.map((c, j) => (
                    <code key={j}> {fmtCall(c)}</code>
                  ))}
                </span>
              </div>
            ))}
          </div>
          <div className="expected">
            <strong>Reference behaviour:</strong>{" "}
            {current.expected.kind === "no_tool" ? (
              <span>answer without calling any tool (abstain / refuse)</span>
            ) : (
              <code>{current.expected.calls.map(fmtCall).join("; ")}</code>
            )}
            {current.expected.alternatives.length > 0 && (
              <span className="muted"> (also accepted: {current.expected.alternatives.map((a) => a.map(fmtCall).join("; ")).join(" | ")})</span>
            )}
          </div>
          <div className="cards">
            {models.map((m) => (
              <OutputCard key={m.id} label={m.label} out={current.outputs[m.id]} isModel={m.is_model_output} />
            ))}
          </div>
        </>
      )}
    </section>
  );
}
