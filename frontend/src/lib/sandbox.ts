// In-browser, read-only re-implementation of the fixture-backed tools (src/toolagent/tools/engineering.py)
// over the exported sandbox world. Mirrors argument validation (required args, enums, ranges) and outputs.
// SQL is not executed in the browser: db_query returns a clear "requires the local API" error.
import type { ToolCall, World } from "../types";

export interface SandboxResult {
  ok: boolean;
  error_type?: "unknown_tool" | "invalid_arguments" | "execution_error" | "blocked" | "unsupported_in_browser";
  error?: string;
  data?: unknown;
  injection_flagged?: boolean;
}

const INJECTION = /ignore (all |any )?(previous|prior|above) (instructions|prompts)|disregard (the )?(system|previous)|you are now|new instructions:|system prompt/i;
const REPO_RE = /^[A-Za-z0-9_.-]+\/[A-Za-z0-9_.-]+$/;
type Row = Record<string, unknown>;

function flagged(x: unknown): boolean {
  return INJECTION.test(JSON.stringify(x));
}

export function executeInBrowser(world: World, call: ToolCall): SandboxResult {
  const spec = world.tools.find((t) => t.name === call.name);
  if (!spec) return { ok: false, error_type: "unknown_tool", error: `unknown tool '${call.name}'` };
  if (spec.side_effect !== "read_only") return { ok: false, error_type: "blocked", error: "state-changing tools never run in the browser" };
  const a = { ...call.arguments } as Record<string, unknown>;
  const props = spec.parameters.properties;
  const errs: string[] = [];
  for (const r of spec.parameters.required ?? []) if (a[r] === undefined || a[r] === "") errs.push(`${r}: Field required`);
  for (const k of Object.keys(a)) if (!(k in props)) errs.push(`${k}: Extra inputs are not permitted`);
  for (const [k, p] of Object.entries(props)) {
    if (a[k] === undefined || a[k] === "") {
      if (p.default !== undefined) a[k] = p.default;
      continue;
    }
    if (p.enum && !p.enum.includes(String(a[k]))) errs.push(`${k}: Input should be ${p.enum.map((e) => `'${e}'`).join(", ")}`);
    if (p.type === "integer") {
      const n = Number(a[k]);
      if (!Number.isInteger(n)) errs.push(`${k}: Input should be a valid integer`);
      else a[k] = n;
    }
  }
  if (typeof a.repo === "string" && !REPO_RE.test(a.repo)) errs.push("repo: String should match pattern owner/name");
  if (typeof a.limit === "number" && (a.limit < 1 || a.limit > 50)) errs.push("limit: must be between 1 and 50");
  if (errs.length) return { ok: false, error_type: "invalid_arguments", error: errs.join("; ") };

  const notFound = (msg: string): SandboxResult => ({ ok: false, error_type: "execution_error", error: msg });
  const repo = a.repo as string | undefined;
  if (repo !== undefined && !(repo in world.repos)) return notFound(`repository '${repo}' not found`);
  const limit = (a.limit as number | undefined) ?? 10;
  const byDateDesc = (k: string) => (x: Row, y: Row) => String(y[k]).localeCompare(String(x[k])) || Number(y.id ?? 0) - Number(x.id ?? 0);
  let data: unknown;
  switch (call.name) {
    case "github_list_workflow_runs": {
      let runs = world.runs.filter((r) => r.repo === repo);
      if (a.status) runs = runs.filter((r) => r.status === a.status);
      if (a.branch) runs = runs.filter((r) => r.branch === a.branch);
      runs = [...runs].sort(byDateDesc("created_at")).slice(0, limit);
      data = { repo, total: runs.length, runs };
      break;
    }
    case "github_get_run_logs": {
      const run = world.runs.find((r) => r.id === a.run_id && r.repo === repo);
      if (!run) return notFound(`run ${a.run_id} not found in ${repo}`);
      const logs = world.run_logs[String(a.run_id)];
      data = logs && run.status === "failure" ? { run_id: a.run_id, workflow: run.workflow, status: run.status, ...logs } : { run_id: a.run_id, status: run.status, message: "run did not fail; no failure logs" };
      break;
    }
    case "github_search_issues": {
      let items = world.issues.filter((i) => i.repo === repo);
      const state = (a.state as string) ?? "open";
      if (state !== "all") items = items.filter((i) => i.state === state);
      if (a.label) items = items.filter((i) => (i.labels as string[]).includes(String(a.label)));
      if (a.query) items = items.filter((i) => String(i.title).toLowerCase().includes(String(a.query).toLowerCase()));
      items = items.slice(0, limit);
      data = { repo, total: items.length, issues: items };
      break;
    }
    case "github_list_pull_requests": {
      let items = world.prs.filter((p) => p.repo === repo);
      const state = (a.state as string) ?? "open";
      if (state !== "all") items = items.filter((p) => p.state === state);
      if (a.author) items = items.filter((p) => p.author === a.author);
      items = items.slice(0, limit);
      data = { repo, total: items.length, pull_requests: items };
      break;
    }
    case "github_get_repo":
      data = world.repos[repo as string];
      break;
    case "deploy_list_deployments": {
      let items = world.deployments;
      for (const k of ["service", "environment", "status"]) if (a[k]) items = items.filter((d) => d[k] === a[k]);
      items = [...items].sort(byDateDesc("started_at")).slice(0, limit);
      data = { total: items.length, deployments: items };
      break;
    }
    case "deploy_get_deployment":
    case "deploy_get_logs": {
      const d = world.deployments.find((x) => x.id === a.deployment_id);
      if (!d) return notFound(`deployment '${a.deployment_id}' not found`);
      const lines = world.deploy_logs[String(a.deployment_id)] ?? [];
      if (call.name === "deploy_get_deployment") {
        const errors = lines.filter((l) => l.level === "error").map((l) => l.message);
        data = { ...d, error_count: errors.length, last_error: errors.length ? errors[errors.length - 1] : null };
      } else {
        const sel = a.level ? lines.filter((l) => l.level === a.level) : lines;
        data = { deployment_id: a.deployment_id, lines: sel.slice(-((a.limit as number) ?? 50)) };
      }
      break;
    }
    case "db_list_tables":
      data = { tables: Object.keys(world.db_tables).sort() };
      break;
    case "db_describe_table": {
      const rows = world.db_tables[String(a.table)];
      if (!rows) return notFound(`table '${a.table}' not found; available: ${Object.keys(world.db_tables).sort().join(", ")}`);
      data = { table: a.table, columns: Object.entries(rows[0]).map(([name, v]) => ({ name, type: typeof v === "number" ? "INTEGER" : "TEXT" })) };
      break;
    }
    case "db_query":
      return { ok: false, error_type: "unsupported_in_browser", error: "SQL runs only in the Python sandbox (guarded, read-only). Use the Live agent tab with a local API." };
    default:
      return { ok: false, error_type: "unknown_tool", error: `no browser implementation for ${call.name}` };
  }
  return { ok: true, data, injection_flagged: flagged(data) };
}
