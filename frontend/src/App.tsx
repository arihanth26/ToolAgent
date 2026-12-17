import { useEffect, useState } from "react";
import { Comparison } from "./components/Comparison";
import { InferenceDash, TrainingDash } from "./components/Dashboards";
import { Experiments } from "./components/Experiments";
import { Findings, Reproduce } from "./components/Findings";
import { Overview } from "./components/Overview";
import { Playground } from "./components/Playground";
import type { Dashboard, DemoData, World } from "./types";

const SECTIONS = {
  overview: "Overview",
  playground: "Agent playground",
  comparison: "Model comparison",
  training: "Training",
  inference: "Inference",
  experiments: "Experiments",
  findings: "Research findings",
  reproduce: "Reproduce",
} as const;
type Section = keyof typeof SECTIONS;

function current(): Section {
  const h = window.location.hash.replace("#", "") as Section;
  return h in SECTIONS ? h : "overview";
}

async function load<T>(path: string): Promise<T> {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${path}: HTTP ${r.status}`);
  return r.json() as Promise<T>;
}

export default function App() {
  const [section, setSection] = useState<Section>(current());
  const [demo, setDemo] = useState<DemoData | null>(null);
  const [dash, setDash] = useState<Dashboard | null>(null);
  const [world, setWorld] = useState<World | null>(null);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    const onHash = () => setSection(current());
    window.addEventListener("hashchange", onHash);
    Promise.all([load<DemoData>("./data/demo.json"), load<Dashboard>("./data/dashboard.json")])
      .then(([d, b]) => {
        setDemo(d);
        setDash(b);
      })
      .catch((e: Error) => setError(e.message));
    load<World>("./data/world.json").then(setWorld).catch(() => setWorld(null));
    return () => window.removeEventListener("hashchange", onHash);
  }, []);

  const go = (s: string) => {
    window.location.hash = s;
    window.scrollTo({ top: 0 });
  };

  return (
    <div className="app">
      <a className="skip" href="#main">Skip to content</a>
      <header className="header">
        <div>
          <h1>ToolAgent</h1>
          <p className="subtitle">Fine-tuned LLMs for reliable AI agents in software automation: SFT, preference optimization, RL with verifiable rewards, and efficient serving.</p>
        </div>
        <nav className="tabs" aria-label="Sections">
          {(Object.keys(SECTIONS) as Section[]).map((s) => (
            <a key={s} href={`#${s}`} className={section === s ? "tab active" : "tab"} aria-current={section === s ? "page" : undefined}>
              {SECTIONS[s]}
            </a>
          ))}
        </nav>
      </header>
      <main id="main">
        {error && <div className="notice error" role="alert">Could not load the recorded results ({error}). Run <code>python scripts/demo/export_demo_data.py</code> and <code>python scripts/experiments/analyze.py</code>.</div>}
        {!error && (!demo || !dash) && <div className="notice">Loading recorded results…</div>}
        {demo && dash && (
          <>
            {section === "overview" && <Overview demo={demo} dash={dash} go={go} />}
            {section === "playground" && <Playground demo={demo} world={world} />}
            {section === "comparison" && <Comparison demo={demo} dash={dash} />}
            {section === "training" && <TrainingDash dash={dash} />}
            {section === "inference" && <InferenceDash dash={dash} />}
            {section === "experiments" && <Experiments />}
            {section === "findings" && <Findings dash={dash} />}
            {section === "reproduce" && <Reproduce />}
          </>
        )}
      </main>
      <footer className="footer">
        Static site built from recorded GPU evaluation runs. No hosted inference. Pending experiments are labeled as pending ·{" "}
        <a href="https://github.com/arihanth26/ToolAgent">source on GitHub</a>
      </footer>
    </div>
  );
}
