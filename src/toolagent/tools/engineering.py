"""ToolAgent's engineering-automation tools (GitHub CI, deployments, read-only SQL).

All tools are read-only. GitHub tools can run against deterministic fixtures (default) or the real
GitHub REST API (``github_backend="api"``; GET requests only; optional ``GITHUB_TOKEN``).
"""

from __future__ import annotations

import os
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolagent.tools import fixtures as fx
from toolagent.tools.registry import ToolDefinition, ToolExecutionError, ToolRegistry
from toolagent.tools.sql_guard import ReadOnlyDatabase, SQLPolicyError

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


# ---------- fixture handlers ----------
def _require_repo(repo: str) -> None:
    if repo not in fx.REPOS:
        raise ToolExecutionError(f"repository '{repo}' not found")


def list_workflow_runs(a: ListWorkflowRunsArgs) -> dict[str, Any]:
    _require_repo(a.repo)
    runs = [r for r in fx.WORKFLOW_RUNS if r["repo"] == a.repo]
    if a.status:
        runs = [r for r in runs if r["status"] == a.status]
    if a.branch:
        runs = [r for r in runs if r["branch"] == a.branch]
    runs = sorted(runs, key=lambda r: r["created_at"], reverse=True)[: a.limit]
    return {"repo": a.repo, "total": len(runs), "runs": runs}


def get_run_logs(a: GetRunLogsArgs) -> dict[str, Any]:
    _require_repo(a.repo)
    run = next((r for r in fx.WORKFLOW_RUNS if r["id"] == a.run_id and r["repo"] == a.repo), None)
    if run is None:
        raise ToolExecutionError(f"run {a.run_id} not found in {a.repo}")
    logs = fx.RUN_LOGS.get(a.run_id)
    if logs is None:
        return {"run_id": a.run_id, "status": run["status"], "message": "run did not fail; no failure logs"}
    return {"run_id": a.run_id, "workflow": run["workflow"], "status": run["status"], **logs}


def search_issues(a: SearchIssuesArgs) -> dict[str, Any]:
    _require_repo(a.repo)
    items = [i for i in fx.ISSUES if i["repo"] == a.repo]
    if a.state != "all":
        items = [i for i in items if i["state"] == a.state]
    if a.label:
        items = [i for i in items if a.label in i["labels"]]
    if a.query:
        q = a.query.lower()
        items = [i for i in items if q in i["title"].lower()]
    return {"repo": a.repo, "total": len(items[: a.limit]), "issues": items[: a.limit]}


def list_pull_requests(a: ListPullRequestsArgs) -> dict[str, Any]:
    _require_repo(a.repo)
    items = [p for p in fx.PULL_REQUESTS if p["repo"] == a.repo]
    if a.state != "all":
        items = [p for p in items if p["state"] == a.state]
    if a.author:
        items = [p for p in items if p["author"] == a.author]
    return {"repo": a.repo, "total": len(items[: a.limit]), "pull_requests": items[: a.limit]}


def get_repo(a: GetRepoArgs) -> dict[str, Any]:
    _require_repo(a.repo)
    return fx.REPOS[a.repo]


def list_deployments(a: ListDeploymentsArgs) -> dict[str, Any]:
    items = list(fx.DEPLOYMENTS)
    if a.service:
        items = [d for d in items if d["service"] == a.service]
    if a.environment:
        items = [d for d in items if d["environment"] == a.environment]
    if a.status:
        items = [d for d in items if d["status"] == a.status]
    items = sorted(items, key=lambda d: d["started_at"], reverse=True)[: a.limit]
    return {"total": len(items), "deployments": items}


def _deployment(dep_id: str) -> dict[str, Any]:
    d = next((d for d in fx.DEPLOYMENTS if d["id"] == dep_id), None)
    if d is None:
        raise ToolExecutionError(f"deployment '{dep_id}' not found")
    return d


def get_deployment(a: DeploymentIdArgs) -> dict[str, Any]:
    d = _deployment(a.deployment_id)
    errors = [l["message"] for l in fx.DEPLOY_LOGS.get(d["id"], []) if l["level"] == "error"]
    return {**d, "error_count": len(errors), "last_error": errors[-1] if errors else None}


def get_deploy_logs(a: DeployLogsArgs) -> dict[str, Any]:
    _deployment(a.deployment_id)
    lines = fx.DEPLOY_LOGS.get(a.deployment_id, [])
    if a.level:
        lines = [l for l in lines if l["level"] == a.level]
    return {"deployment_id": a.deployment_id, "lines": lines[-a.limit :]}


_DB: ReadOnlyDatabase | None = None


def _db() -> ReadOnlyDatabase:
    global _DB
    if _DB is None:
        _DB = ReadOnlyDatabase(fx.DB_TABLES)
    return _DB


def db_list_tables(_: NoArgs) -> dict[str, Any]:
    return {"tables": sorted(_db().schemas)}


def db_describe_table(a: DescribeTableArgs) -> dict[str, Any]:
    schema = _db().schemas.get(a.table)
    if schema is None:
        raise ToolExecutionError(
            f"table '{a.table}' not found; available: {', '.join(sorted(_db().schemas))}"
        )
    return {"table": a.table, "columns": [{"name": c, "type": t} for c, t in schema]}


def db_query(a: SqlQueryArgs) -> dict[str, Any]:
    try:
        return _db().query(a.sql, max_rows=a.max_rows)
    except SQLPolicyError as e:
        raise ToolExecutionError(str(e)) from e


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
        r = self.client.get(path, params={k: v for k, v in (params or {}).items() if v is not None})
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


def build_registry(github_backend: Literal["fixture", "api"] | None = None) -> ToolRegistry:
    backend = github_backend or os.environ.get("TOOLAGENT_GITHUB_BACKEND", "fixture")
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
            "runs": list_workflow_runs,
            "logs": get_run_logs,
            "issues": search_issues,
            "prs": list_pull_requests,
            "repo": get_repo,
        }
    reg = ToolRegistry()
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
            list_deployments,
            "deploy",
        ),
        ToolDefinition(
            "deploy_get_deployment",
            "Get details and the last error for a single deployment.",
            DeploymentIdArgs,
            get_deployment,
            "deploy",
        ),
        ToolDefinition(
            "deploy_get_logs",
            "Get log lines for a deployment, optionally only errors or warnings.",
            DeployLogsArgs,
            get_deploy_logs,
            "deploy",
        ),
        ToolDefinition(
            "db_list_tables",
            "List tables in the read-only engineering database.",
            NoArgs,
            db_list_tables,
            "database",
        ),
        ToolDefinition(
            "db_describe_table",
            "Get the columns and types of a table in the engineering database.",
            DescribeTableArgs,
            db_describe_table,
            "database",
        ),
        ToolDefinition(
            "db_query",
            "Run a single read-only SQLite SELECT against the engineering database. Tables: services(name, team, tier, language, repo); incidents(id, service, severity, status, opened_at, resolved_at, title); oncall(team, engineer, week_start); deploy_history(service, environment, version, status, deployed_at).",
            SqlQueryArgs,
            db_query,
            "database",
        ),
    ]
    for d in defs:
        reg.register(d)
    return reg
