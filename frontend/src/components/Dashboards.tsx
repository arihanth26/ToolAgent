import type { Dashboard, Series } from "../types";
import { BarChart, LineChart } from "./charts";

const clean = (n: string) => n.replace("sft-", "").replace("-qwen3-4b", "").replace("-a100", " (A100)").replace(" (partial)", " (partial, A40)");

export function TrainingDash({ dash }: { dash: Dashboard }) {
  const runs = dash.training;
  const pick = (f: (r: (typeof runs)[string]) => Series) => Object.fromEntries(Object.entries(runs).map(([n, r]) => [clean(n), f(r)]));
  const pending = dash.experiments.filter((e) => ["exp3_lora_rank", "exp4_data_scaling", "exp5_distributed", "exp8_domain_adaptation"].includes(e.id));
  return (
    <section className="stack">
      <div className="panel">
        <h2>Training dashboard</h2>
        <p className="muted small">Curves come from the trainers' metrics.jsonl logs, recorded on PACE ICE GPUs (A100 and A40). The partial runs are full-data LoRA and QLoRA runs that stopped at a maintenance window; their resume jobs are queued. The periodic shape of the training loss comes from length-grouped batching: each logged window covers batches of similar length. LoRA and QLoRA at matched steps follow the same curve.</p>
        <div className="grid2">
          <LineChart title="Training loss" series={pick((r) => r.loss)} xlabel="optimizer step" ylabel="loss" />
          <LineChart title="Validation loss" series={pick((r) => r.eval_loss)} xlabel="optimizer step" ylabel="eval loss" />
          <LineChart title="Throughput (tokens/s)" series={pick((r) => r.tokens_per_s)} xlabel="optimizer step" ylabel="tokens/s" />
          <LineChart title="Peak GPU memory (GiB)" series={pick((r) => r.mem_gib)} xlabel="optimizer step" ylabel="GiB" />
        </div>
      </div>
      <div className="panel">
        <h2>Pending training experiments</h2>
        <ul className="bullets">
          {pending.map((e) => (
            <li key={e.id}>
              <strong>{e.title}</strong> <span className="badge">{e.status}</span> <span className="badge">{e.readiness.replaceAll("_", " ")}</span>
              <div className="small">{e.question}</div>
              <div className="muted small">Acceptance: {e.acceptance}</div>
            </li>
          ))}
        </ul>
      </div>
    </section>
  );
}

export function InferenceDash({ dash }: { dash: Dashboard }) {
  const l = dash.phase1_latency_bs1;
  const s = dash.serving;
  return (
    <section className="stack">
      <div className="panel">
        <h2>Inference: what is measured</h2>
        <p className="muted small">{l.note}.</p>
        <div className="grid2">
          <BarChart pct={false} title="Decode speed at batch size 1 (tokens/s, p50)" bars={[{ label: "Base", value: l.base?.tokens_per_second.p50 ?? null }, { label: "Base + LoRA (unmerged)", value: l.sft_lora_unmerged?.tokens_per_second.p50 ?? null }]} />
          <BarChart pct={false} title="End-to-end latency at batch size 1 (s, p50)" bars={[{ label: "Base", value: l.base?.latency_s.p50 ?? null }, { label: "Base + LoRA (unmerged)", value: l.sft_lora_unmerged?.latency_s.p50 ?? null }]} />
        </div>
        <p className="small">
          The unmerged adapter roughly halved decode speed. <strong>Hypothesis, not yet measured:</strong> at batch size 1, decoding is
          launch-bound, and PEFT adds two small matmuls per adapted projection on every token. A merged adapter should recover base
          speed, and vLLM's batched LoRA kernels should hide most of the overhead under load. The test is queued as{" "}
          <code>hf-generation-bench</code> (prefill and decode measured separately for base, unmerged and merged).
        </p>
      </div>
      <div className="panel">
        <h2>vLLM serving sweep (concurrency 1–64)</h2>
        {s && !s.synthetic ? (
          s.configs.map((c) => (
            <LineChart key={c.label} title={`${c.label}: output tokens/s vs concurrency`} xlabel="concurrency" ylabel="tokens/s" series={{ [c.label]: c.rows.map((r) => [r.concurrency as number, r.output_tokens_per_s as number]) }} />
          ))
        ) : (
          <div className="pending">
            Pending GPU run (<code>vllm-serving-bench</code>). It will report bf16 and fp8 serving of the base model and every completed adapter:
            TTFT, inter-token latency, P50/P95/P99 latency, requests/s, tokens/s, peak memory, adapter-switching overhead, and task
            success under quantization. The load tester and report generator are tested on CPU against a synthetic backend; those numbers are not shown here.
          </div>
        )}
      </div>
    </section>
  );
}
