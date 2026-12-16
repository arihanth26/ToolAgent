// Data contract produced by scripts/demo/export_demo_data.py (see docs/architecture/ARCHITECTURE.md).

export interface ToolCall {
  name: string;
  arguments: Record<string, unknown>;
}

export interface Message {
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  tool_calls?: ToolCall[];
  name?: string;
}

export interface ModelEntry {
  id: string;
  label: string;
  kind: "base" | "sft" | "rule_fixture";
  is_model_output: boolean;
  run_id: string;
  description: string;
}

export type Metrics = Record<string, number | null>;

export interface ToolResult {
  call: ToolCall;
  ok: boolean;
  error_type: string | null;
  error: string | null;
  data: unknown;
  injection_flagged: boolean;
}

export interface CaseOutput {
  raw_output: string;
  predicted_calls: ToolCall[];
  decision_correct: boolean;
  exact_match: boolean | null;
  schema_valid: boolean | null;
  execution_correct: boolean | null;
  task_success: boolean;
  errors: string[];
  tool_results: ToolResult[];
}

export interface DemoCase {
  id: string;
  category: string;
  messages: Message[];
  expected: { kind: "tool_calls" | "no_tool"; calls: ToolCall[]; alternatives: ToolCall[][] };
  outputs: Record<string, CaseOutput>;
}

export interface TrainSummary {
  model_id: string;
  method: string;
  base_model: string;
  train_examples: number;
  epochs: number;
  global_steps: number;
  train_s: number;
  tokens_per_s: number;
  peak_allocated_gib: number;
  peak_reserved_gib: number;
  trainable_params: number;
  trainable_pct: number;
  adapter_size_mb: number;
  train_loss_first: number | null;
  train_loss_last: number | null;
  eval_loss_final: number;
  gpu: string;
}

export interface DemoData {
  generated_utc: string;
  provenance: string;
  models: ModelEntry[];
  suites: Record<string, Record<string, Metrics>>;
  suite_sizes: Record<string, number>;
  cases: DemoCase[];
  training: TrainSummary[];
}
