import { useEffect, useState } from "react";
import type { DemoData } from "./types";
import { MetricsPanel } from "./components/MetricsPanel";
import { CaseExplorer } from "./components/CaseExplorer";
import { TrainingTable } from "./components/TrainingTable";
import { LiveAgent } from "./components/LiveAgent";

type Tab = "results" | "explore" | "training" | "live";

export default function App() {
  const [data, setData] = useState<DemoData | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("explore");

  useEffect(() => {
    fetch("./data/demo.json")
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then(setData)
      .catch((e: Error) => setError(e.message));
  }, []);

  return (
    <div className="app">
      <header className="header">
        <div>
          <h1>ToolAgent</h1>
          <p className="subtitle">
            Fine-tuned LLMs for reliable tool calling in software automation: CI triage, deployment
            debugging, and engineering-data queries.
          </p>
        </div>
        <nav className="tabs" role="tablist">
          {(["explore", "results", "training", "live"] as Tab[]).map((t) => (
            <button key={t} role="tab" aria-selected={tab === t} className={tab === t ? "tab active" : "tab"} onClick={() => setTab(t)}>
              {({ explore: "Task explorer", results: "Model comparison", training: "Training & efficiency", live: "Live agent" } as const)[t]}
            </button>
          ))}
        </nav>
      </header>

      {error && <div className="notice error">Could not load demo data: {error}</div>}
      {!data && !error && <div className="notice">Loading recorded results…</div>}
      {data && (
        <>
          <div className="notice provenance">
            <strong>Data provenance.</strong> {data.provenance} Generated {data.generated_utc}.
          </div>
          {tab === "results" && <MetricsPanel data={data} />}
          {tab === "explore" && <CaseExplorer data={data} />}
          {tab === "training" && <TrainingTable data={data} />}
          {tab === "live" && <LiveAgent />}
        </>
      )}
      <footer className="footer">
        Static site · no hosted inference · <a href="https://github.com/arihanth26/ToolAgent">source on GitHub</a>
      </footer>
    </div>
  );
}
