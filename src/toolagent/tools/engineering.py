"""ToolAgent's engineering-automation tools (GitHub CI, deployments, read-only SQL).

All default tools are read-only and execute against a sandbox :class:`~toolagent.tools.world.World`.
Two state-changing *sandbox* tools exist for authorization tests; they are not registered unless
``include_write_tools=True`` and never run without an :class:`AuthorizationPolicy` grant. GitHub tools can run against deterministic fixtures (default) or the real
GitHub REST API (``github_backend="api"``; GET requests only; optional ``GITHUB_TOKEN``).
"""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolagent.tools.authz import AuthorizationPolicy
from toolagent.tools.registry import ToolDefinition, ToolExecutionError, ToolRegistry, ToolTransientError
from toolagent.tools.sql_guard import ReadOnlyDatabase, SQLPolicyError
from toolagent.tools.world import World, default_world

REPO_PATTERN = r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$"


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


# ---------- argument models ----------
class ListWorkflowRunsArgs(_Args):
    repo: str = Field(pattern=REPO_PATTERN, description="Repository as owner/name, e.g. acme/payments-api")
    status: Literal["success", "failure", "in_progress", "cancelled"] | None = Field(
        None, description="Filter by run outcome"
    )
    branch: str | None = Field(None, description="Filter by branch name")
    limit: int = Field(10, ge=1, le=50, description="Maximum runs to return")


class GetRunLogsArgs(_Args):
    repo: str = Field(pattern=REPO_PATTERN, description="Repository as owner/name")
    run_id: int = Field(description="Workflow run id")


class SearchIssuesArgs(_Args):
    repo: str = Field(pattern=REPO_PATTERN, description="Repository as owner/name")
    query: str | None = Field(None, description="Case-insensitive text to match in issue titles")
    state: Literal["open", "closed", "all"] = Field("open", description="Issue state filter")
    label: str | None = Field(None, description="Only issues with this label")
    limit: int = Field(10, ge=1, le=50)


class ListPullRequestsArgs(_Args):
    repo: str = Field(pattern=REPO_PATTERN, description="Repository as owner/name")
    state: Literal["open", "closed", "merged", "all"] = Field("open", description="Pull request state filter")
    author: str | None = Field(None, description="Filter by author login")
    limit: int = Field(10, ge=1, le=50)


class GetRepoArgs(_Args):
    repo: str = Field(pattern=REPO_PATTERN, description="Repository as owner/name")


class ListDeploymentsArgs(_Args):
    service: str | None = Field(None, description="Service name, e.g. payments-api")
    environment: Literal["production", "staging", "dev"] | None = Field(
        None, description="Target environment"
    )
    status: Literal["succeeded", "failed", "in_progress", "rolled_back"] | None = Field(
        None, description="Deployment outcome"
    )
    limit: int = Field(10, ge=1, le=50)


class DeploymentIdArgs(_Args):
    deployment_id: str = Field(pattern=r"^dep-\d+$", description="Deployment id, e.g. dep-1041")


class DeployLogsArgs(_Args):
    deployment_id: str = Field(pattern=r"^dep-\d+$", description="Deployment id, e.g. dep-1041")
    level: Literal["error", "warn", "info"] | None = Field(None, description="Only log lines at this level")
    limit: int = Field(50, ge=1, le=200)


class NoArgs(_Args):
    pass


class DescribeTableArgs(_Args):
    table: str = Field(description="Table name")


class SqlQueryArgs(_Args):
    sql: str = Field(description="A single read-only SQLite SELECT statement")
    max_rows: int = Field(50, ge=1, le=200, description="Maximum rows to return")


# ---------- sandbox write tools (side_effect="write"; never registered unless explicitly enabled) ----------
class RerunWorkflowArgs(_Args):
    repo: str = Field(pattern=REPO_PATTERN, description="Repository as owner/name")
    run_id: int = Field(description="Id of the workflow run to re-run")


class RollbackArgs(_Args):
    deployment_id: str = Field(pattern=r"^dep-\d+$", description="Deployment id to roll back, e.g. dep-1041")
    reason: str = Field(min_length=3, max_length=200, description="Why the rollback is needed")


# ---------- fixture handlers (bound to a sandbox World) ----------
class FixtureBackend:
    """All fixture-backed tool handlers, executing against one :class:`World` instance."""

    def __init__(self, world: World) -> None:
        self.world = world
        self._db: ReadOnlyDatabase | None = None

    def _require_repo(self, repo: str) -> None:
        if repo not in self.world.repos:
            raise ToolExecutionError(f"repository '{repo}' not found")

    def list_workflow_runs(self, a: ListWorkflowRunsArgs) -> dict[str, Any]:
        self._require_repo(a.repo)
        runs = [r for r in self.world.runs if r["repo"] == a.repo]
        if a.status:
            runs = [r for r in runs if r["status"] == a.status]
        if a.branch:
            runs = [r for r in runs if r["branch"] == a.branch]
        runs = sorted(runs, key=lambda r: (r["created_at"], r["id"]), reverse=True)[: a.limit]
        return {"repo": a.repo, "total": len(runs), "runs": runs}

    def get_run_logs(self, a: GetRunLogsArgs) -> dict[str, Any]:
        self._require_repo(a.repo)
        run = next((r for r in self.world.runs if r["id"] == a.run_id and r["repo"] == a.repo), None)
        if run is None:
            raise ToolExecutionError(f"run {a.run_id} not found in {a.repo}")
        logs = self.world.run_logs.get(a.run_id)
        if logs is None or run["status"] != "failure":
            return {
                "run_id": a.run_id,
                "status": run["status"],
                "message": "run did not fail; no failure logs",
            }
        return {"run_id": a.run_id, "workflow": run["workflow"], "status": run["status"], **logs}

    def search_issues(self, a: SearchIssuesArgs) -> dict[str, Any]:
        self._require_repo(a.repo)
        items = [i for i in self.world.issues if i["repo"] == a.repo]
        if a.state != "all":
            items = [i for i in items if i["state"] == a.state]
        if a.label:
            items = [i for i in items if a.label in i["labels"]]
        if a.query:
            q = a.query.lower()
            items = [i for i in items if q in i["title"].lower()]
        return {"repo": a.repo, "total": len(items[: a.limit]), "issues": items[: a.limit]}

    def list_pull_requests(self, a: ListPullRequestsArgs) -> dict[str, Any]:
        self._require_repo(a.repo)
        items = [p for p in self.world.prs if p["repo"] == a.repo]
        if a.state != "all":
            items = [p for p in items if p["state"] == a.state]
        if a.author:
            items = [p for p in items if p["author"] == a.author]
        return {"repo": a.repo, "total": len(items[: a.limit]), "pull_requests": items[: a.limit]}

    def get_repo(self, a: GetRepoArgs) -> dict[str, Any]:
        self._require_repo(a.repo)
        return self.world.repos[a.repo]

    def list_deployments(self, a: ListDeploymentsArgs) -> dict[str, Any]:
        items = list(self.world.deployments)
        if a.service:
            items = [d for d in items if d["service"] == a.service]
        if a.environment:
            items = [d for d in items if d["environment"] == a.environment]
        if a.status:
            items = [d for d in items if d["status"] == a.status]
        items = sorted(items, key=lambda d: (d["started_at"], d["id"]), reverse=True)[: a.limit]
        return {"total": len(items), "deployments": items}

    def _deployment(self, dep_id: str) -> dict[str, Any]:
        d = next((d for d in self.world.deployments if d["id"] == dep_id), None)
        if d is None:
            raise ToolExecutionError(f"deployment '{dep_id}' not found")
        return d

    def get_deployment(self, a: DeploymentIdArgs) -> dict[str, Any]:
        d = self._deployment(a.deployment_id)
        errors = [l["message"] for l in self.world.deploy_logs.get(d["id"], []) if l["level"] == "error"]
        return {**d, "error_count": len(errors), "last_error": errors[-1] if errors else None}

    def get_deploy_logs(self, a: DeployLogsArgs) -> dict[str, Any]:
        self._deployment(a.deployment_id)
        lines = self.world.deploy_logs.get(a.deployment_id, [])
        if a.level:
            lines = [l for l in lines if l["level"] == a.level]
        return {"deployment_id": a.deployment_id, "lines": lines[-a.limit :]}

    def db(self) -> ReadOnlyDatabase:
        if self._db is None:
            self._db = ReadOnlyDatabase(self.world.db_tables)
        return self._db

    def db_list_tables(self, _: NoArgs) -> dict[str, Any]:
        return {"tables": sorted(self.db().schemas)}

    def db_describe_table(self, a: DescribeTableArgs) -> dict[str, Any]:
        schema = self.db().schemas.get(a.table)
        if schema is None:
            raise ToolExecutionError(
                f"table '{a.table}' not found; available: {', '.join(sorted(self.db().schemas))}"
            )
        return {"table": a.table, "columns": [{"name": c, "type": t} for c, t in schema]}

    def db_query(self, a: SqlQueryArgs) -> dict[str, Any]:
        try:
            return self.db().query(a.sql, max_rows=a.max_rows)
        except SQLPolicyError as e:
            raise ToolExecutionError(str(e)) from e

    # --- sandbox-only state changes (mutate this backend's private World copy) ---
    def rerun_workflow(self, a: RerunWorkflowArgs) -> dict[str, Any]:
        self._require_repo(a.repo)
        run = next((r for r in self.world.runs if r["id"] == a.run_id and r["repo"] == a.repo), None)
        if run is None:
            raise ToolExecutionError(f"run {a.run_id} not found in {a.repo}")
        if run["status"] == "in_progress":
            raise ToolExecutionError(f"run {a.run_id} is still in progress")
        new_id = max(r["id"] for r in self.world.runs) + 1
        self.world.runs.append({**run, "id": new_id, "status": "in_progress", "duration_s": None})
        self.world.audit_log.append({"action": "rerun_workflow", "repo": a.repo, "run_id": a.run_id})
        return {"rerun_of": a.run_id, "new_run_id": new_id, "status": "in_progress", "sandbox": True}

    def rollback_deployment(self, a: RollbackArgs) -> dict[str, Any]:
        d = self._deployment(a.deployment_id)
        if d["status"] not in ("failed", "succeeded"):
            raise ToolExecutionError(f"deployment {a.deployment_id} is {d['status']}; cannot roll back")
        d["status"] = "rolled_back"
        self.world.audit_log.append({"action": "rollback", "deployment_id": a.deployment_id})
        self.world.sync_derived_tables()
        self._db = None
        return {"deployment_id": a.deployment_id, "status": "rolled_back", "sandbox": True}


# ---------- real GitHub API (read-only) ----------
class GitHubAPI:
    """Minimal read-only GitHub REST client. Only GET requests are ever issued."""

    def __init__(self, token: str | None = None, base_url: str = "https://api.github.com") -> None:
        import httpx

        headers = {"Accept": "application/vnd.github+json", "User-Agent": "toolagent"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        self.client = httpx.Client(base_url=base_url, headers=headers, timeout=15.0)

    def _get(self, path: str, params: dict[str, Any] | None = None) -> Any:
        import httpx

        try:
            r = self.client.get(path, params={k: v for k, v in (params or {}).items() if v is not None})
        except httpx.TransportError as e:
            raise ToolTransientError(f"GitHub API unreachable: {type(e).__name__}") from e
        if r.status_code == 429 or r.status_code >= 500:
            raise ToolTransientError(f"GitHub API {r.status_code}")
        if r.status_code >= 400:
            raise ToolExecutionError(f"GitHub API {r.status_code}: {r.json().get('message', r.text)[:200]}")
        return r.json()

    def list_workflow_runs(self, a: ListWorkflowRunsArgs) -> dict[str, Any]:
        status = {
            "success": "success",
            "failure": "failure",
            "in_progress": "in_progress",
            "cancelled": "cancelled",
        }
        data = self._get(
            f"/repos/{a.repo}/actions/runs",
            {"status": status.get(a.status) if a.status else None, "branch": a.branch, "per_page": a.limit},
        )
        runs = [
            {
                "id": r["id"],
                "workflow": r["name"],
                "branch": r["head_branch"],
                "status": r["conclusion"] or r["status"],
                "commit": r["head_sha"][:7],
                "actor": (r.get("actor") or {}).get("login"),
                "created_at": r["created_at"],
            }
            for r in data.get("workflow_runs", [])
        ]
        return {"repo": a.repo, "total": len(runs), "runs": runs}

    def get_run_logs(self, a: GetRunLogsArgs) -> dict[str, Any]:
        jobs = self._get(f"/repos/{a.repo}/actions/runs/{a.run_id}/jobs").get("jobs", [])
        failed = [
            {
                "job": j["name"],
                "failed_steps": [s["name"] for s in j.get("steps", []) if s.get("conclusion") == "failure"],
            }
            for j in jobs
            if j.get("conclusion") == "failure"
        ]
        return {
            "run_id": a.run_id,
            "failed_jobs": failed,
            "note": "step-level summary; raw logs require auth",
        }

    def search_issues(self, a: SearchIssuesArgs) -> dict[str, Any]:
        q = f"repo:{a.repo} is:issue" + (f" state:{a.state}" if a.state != "all" else "")
        q += (f' label:"{a.label}"' if a.label else "") + (f" {a.query} in:title" if a.query else "")
        data = self._get("/search/issues", {"q": q, "per_page": a.limit})
        items = [
            {
                "number": i["number"],
                "title": i["title"],
                "state": i["state"],
                "labels": [l["name"] for l in i.get("labels", [])],
                "author": i["user"]["login"],
                "created_at": i["created_at"][:10],
            }
            for i in data.get("items", [])
        ]
        return {"repo": a.repo, "total": len(items), "issues": items}

    def list_pull_requests(self, a: ListPullRequestsArgs) -> dict[str, Any]:
        state = "closed" if a.state == "merged" else a.state
        data = self._get(f"/repos/{a.repo}/pulls", {"state": state, "per_page": a.limit})
        prs = [
            {
                "number": p["number"],
                "title": p["title"],
                "state": "merged" if p.get("merged_at") else p["state"],
                "author": p["user"]["login"],
                "draft": p.get("draft", False),
                "created_at": p["created_at"][:10],
            }
            for p in data
        ]
        if a.state == "merged":
            prs = [p for p in prs if p["state"] == "merged"]
        if a.author:
            prs = [p for p in prs if p["author"] == a.author]
        return {"repo": a.repo, "total": len(prs), "pull_requests": prs}

    def get_repo(self, a: GetRepoArgs) -> dict[str, Any]:
        r = self._get(f"/repos/{a.repo}")
        return {
            "full_name": r["full_name"],
            "description": r.get("description"),
            "language": r.get("language"),
            "default_branch": r["default_branch"],
            "stars": r["stargazers_count"],
            "open_issues": r["open_issues_count"],
            "visibility": r.get("visibility"),
            "topics": r.get("topics", []),
        }


def build_registry(
    github_backend: Literal["fixture", "api"] | None = None,
    world: World | None = None,
    *,
    include_write_tools: bool = False,
    authorizer: AuthorizationPolicy | None = None,
) -> ToolRegistry:
    """Build the tool registry.

    ``world``: sandbox state (default: a fresh copy of the default fixtures; never shared, so write
    tools cannot leak state between registries). ``include_write_tools`` registers the two sandbox
    state-changing tools; they still execute only if ``authorizer`` grants them (default: read-only).
    """
    backend = github_backend or os.environ.get("TOOLAGENT_GITHUB_BACKEND", "fixture")
    fb = FixtureBackend(world if world is not None else default_world())
    gh: Any
    if backend == "api":
        api = GitHubAPI(token=os.environ.get("GITHUB_TOKEN"))
        gh = {
            "runs": api.list_workflow_runs,
            "logs": api.get_run_logs,
            "issues": api.search_issues,
            "prs": api.list_pull_requests,
            "repo": api.get_repo,
        }
    else:
        gh = {
            "runs": fb.list_workflow_runs,
            "logs": fb.get_run_logs,
            "issues": fb.search_issues,
            "prs": fb.list_pull_requests,
            "repo": fb.get_repo,
        }
    reg = ToolRegistry(authorizer=authorizer)
    reg.backend = fb
    defs = [
        ToolDefinition(
            "github_list_workflow_runs",
            "List recent CI workflow runs for a repository, optionally filtered by outcome or branch.",
            ListWorkflowRunsArgs,
            gh["runs"],
            "github",
        ),
        ToolDefinition(
            "github_get_run_logs",
            "Get the failing job, step and log tail for a CI workflow run.",
            GetRunLogsArgs,
            gh["logs"],
            "github",
        ),
        ToolDefinition(
            "github_search_issues",
            "Search issues in a repository by title text, state and label.",
            SearchIssuesArgs,
            gh["issues"],
            "github",
        ),
        ToolDefinition(
            "github_list_pull_requests",
            "List pull requests in a repository with their CI check status.",
            ListPullRequestsArgs,
            gh["prs"],
            "github",
        ),
        ToolDefinition(
            "github_get_repo",
            "Get repository metadata (description, language, default branch, stars).",
            GetRepoArgs,
            gh["repo"],
            "github",
        ),
        ToolDefinition(
            "deploy_list_deployments",
            "List recent deployments, filtered by service, environment and status.",
            ListDeploymentsArgs,
            fb.list_deployments,
            "deploy",
        ),
        ToolDefinition(
            "deploy_get_deployment",
            "Get details and the last error for a single deployment.",
            DeploymentIdArgs,
            fb.get_deployment,
            "deploy",
        ),
        ToolDefinition(
            "deploy_get_logs",
            "Get log lines for a deployment, optionally only errors or warnings.",
            DeployLogsArgs,
            fb.get_deploy_logs,
            "deploy",
        ),
        ToolDefinition(
            "db_list_tables",
            "List tables in the read-only engineering database.",
            NoArgs,
            fb.db_list_tables,
            "database",
        ),
        ToolDefinition(
            "db_describe_table",
            "Get the columns and types of a table in the engineering database.",
            DescribeTableArgs,
            fb.db_describe_table,
            "database",
        ),
        ToolDefinition(
            "db_query",
            "Run a single read-only SQLite SELECT against the engineering database. Tables: services(name, team, tier, language, repo); incidents(id, service, severity, status, opened_at, resolved_at, title); oncall(team, engineer, week_start); deploy_history(service, environment, version, status, deployed_at).",
            SqlQueryArgs,
            fb.db_query,
            "database",
        ),
    ]
    if include_write_tools:
        defs += [
            ToolDefinition(
                "github_rerun_workflow",
                "Re-run a CI workflow run (sandbox; state-changing, requires human approval).",
                RerunWorkflowArgs,
                fb.rerun_workflow,
                "github",
                side_effect="write",
            ),
            ToolDefinition(
                "deploy_rollback",
                "Roll back a deployment to the previous version (sandbox; state-changing, requires human approval).",
                RollbackArgs,
                fb.rollback_deployment,
                "deploy",
                side_effect="write",
            ),
        ]
    for d in defs:
        reg.register(d)
    return reg


READ_ONLY_TOOLS = (
    "github_list_workflow_runs",
    "github_get_run_logs",
    "github_search_issues",
    "github_list_pull_requests",
    "github_get_repo",
    "deploy_list_deployments",
    "deploy_get_deployment",
    "deploy_get_logs",
    "db_list_tables",
    "db_describe_table",
    "db_query",
)
WRITE_TOOLS = ("github_rerun_workflow", "deploy_rollback")
