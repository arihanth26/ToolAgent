import type { DemoData, TrainSummary } from "../types";

const ROWS: { key: keyof TrainSummary; label: string; fmt?: (v: number) => string }[] = [
  { key: "method", label: "Method" },
  { key: "base_model", label: "Base model" },
  { key: "gpu", label: "GPU" },
  { key: "train_examples", label: "Train examples" },
  { key: "global_steps", label: "Optimizer steps" },
  { key: "train_s", label: "Train time", fmt: (v) => `${(v / 60).toFixed(1)} min` },
  { key: "tokens_per_s", label: "Throughput (tokens/s)", fmt: (v) => v.toFixed(0) },
  { key: "peak_allocated_gib", label: "Peak GPU memory allocated", fmt: (v) => `${v.toFixed(2)} GiB` },
  { key: "peak_reserved_gib", label: "Peak GPU memory reserved", fmt: (v) => `${v.toFixed(2)} GiB` },
  { key: "trainable_params", label: "Trainable parameters", fmt: (v) => `${(v / 1e6).toFixed(1)} M` },
  { key: "adapter_size_mb", label: "Adapter size", fmt: (v) => `${v.toFixed(1)} MB` },
  { key: "train_loss_first", label: "Train loss (first logged)", fmt: (v) => v.toFixed(3) },
  { key: "train_loss_last", label: "Train loss (last logged)", fmt: (v) => v.toFixed(3) },
  { key: "eval_loss_final", label: "Validation loss (final)", fmt: (v) => v.toFixed(3) },
];

export function TrainingTable({ data }: { data: DemoData }) {
  if (!data.training.length) {
    return <section className="panel"><p>No completed training runs have been exported yet.</p></section>;
  }
  return (
    <section className="panel">
      <h2>Training & efficiency (measured)</h2>
      <div className="table-wrap">
        <table>
          <thead>
            <tr>
              <th />
              {data.training.map((t) => (
                <th key={t.model_id}>{data.models.find((m) => m.id === t.model_id)?.label ?? t.model_id}</th>
              ))}
            </tr>
          </thead>
          <tbody>
            {ROWS.map((r) => (
              <tr key={r.key}>
                <td>{r.label}</td>
                {data.training.map((t) => {
                  const v = t[r.key];
                  return <td key={t.model_id}>{v == null ? "n/a" : typeof v === "number" && r.fmt ? r.fmt(v) : String(v)}</td>;
                })}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </section>
  );
}
