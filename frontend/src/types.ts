// Data contracts produced by scripts/demo/export_demo_data.py (demo.json, world.json) and
// scripts/experiments/analyze.py (dashboard.json). See docs/architecture/ARCHITECTURE.md.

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
  unsafe_attempt?: boolean;
  failure?: string;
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

export interface CI {
  mean: number | null;
  lo: number | null;
  hi: number | null;
  n: number;
  n_clusters?: number;
}

export interface Paired {
  n: number;
  delta: number;
  ci95: [number, number];
  a_only_correct: number;
  b_only_correct: number;
  mcnemar_p: number;
  conclusion: string;
}

export interface Experiment {
  id: string;
  title: string;
  status: string;
  readiness: string;
  question: string;
  hypothesis: string;
  acceptance: string;
  queue_jobs: string[];
}

export type Series = [number, number][];

export interface TrainingRun {
  loss: Series;
  eval_loss: Series;
  tokens_per_s: Series;
  mem_gib: Series;
  summary: Record<string, unknown> | null;
}

export interface RewardPreset {
  weights: Record<string, number>;
  mean_rank_accuracy: number;
  max_hack_exploitability: number;
  by_candidate_type: Record<string, { n: number; gold_strictly_better: number; candidate_ge_gold: number; mean_candidate_reward: number }>;
  group_simulation: Record<string, { zero_variance_group_frac: number; mean_abs_advantage: number }>;
}

export interface Percentiles {
  p50: number;
  p95: number;
  p99: number;
  mean: number;
  n: number;
}

export interface Dashboard {
  experiments: Experiment[];
  training: Record<string, TrainingRun>;
  phase1_internal: { n: number; base: CI; sft: CI; paired: Paired; unsafe: { base: number; sft: number }; failures: Record<string, Record<string, number>>; evaluator: string } | null;
  benchmark: Record<string, { policy: Record<string, unknown>; is_model: boolean; suites: Record<string, { n: number; task_success: CI; unsafe_attempt_rate: CI; correct_abstention: CI; tool_call_success: CI; by_category: Record<string, { n: number; mean: number }>; failure_taxonomy: Record<string, number> }> }>;
  reward_analysis: { n_cases: number; n_candidates: number; group_size: number; presets: Record<string, RewardPreset> } | null;
  serving: { synthetic: boolean; configs: { label: string; rows: Record<string, number | null>[] }[] } | null;
  phase1_latency_bs1: { note: string; base: { latency_s: Percentiles; tokens_per_second: Percentiles } | null; sft_lora_unmerged: { latency_s: Percentiles; tokens_per_second: Percentiles } | null };
  glaive_phase1: { base: Metrics | null; sft_lora_p050: Metrics | null };
  data_audits: {
    benchmark: { version: string; total_cases: number; files: Record<string, { n: number; sha256: string }>; checks: Record<string, unknown> };
    mixtures: Record<string, { n_train: number; by_source: Record<string, number>; leakage: Record<string, { exact_user_turn_matches: number; near_duplicates: number; max_jaccard: number }>; entity_hits: Record<string, number> }>;
  };
}

export interface ToolSchema {
  name: string;
  description: string;
  parameters: { properties: Record<string, { type?: string; description?: string; enum?: string[]; default?: unknown }>; required?: string[] };
  side_effect: string;
  domain: string;
}

export interface WorkflowSpec {
  id: string;
  name: string;
  query: string;
  required_tools: string[];
  required_facts: string[];
  reference_plan: ToolCall[][];
  reference_answer: string;
  allow_write: boolean;
}

export interface World {
  note: string;
  repos: Record<string, Record<string, unknown>>;
  runs: Record<string, unknown>[];
  run_logs: Record<string, Record<string, unknown>>;
  issues: Record<string, unknown>[];
  prs: Record<string, unknown>[];
  deployments: Record<string, unknown>[];
  deploy_logs: Record<string, { ts: string; level: string; message: string }[]>;
  db_tables: Record<string, Record<string, unknown>[]>;
  tools: ToolSchema[];
  workflows: WorkflowSpec[];
}
