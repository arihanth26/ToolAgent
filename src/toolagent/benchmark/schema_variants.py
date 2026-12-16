"""Renamed tool schemas for the out-of-distribution (category N) suite.

The model sees tools whose names and argument keys differ from the ones in any training data; it must
follow the schema it is given. The evaluator maps variant calls back to canonical tools before
executing them, so execution scoring is unchanged.
"""

from __future__ import annotations

import copy
from typing import Any

from toolagent.common.schema import ToolCall, ToolSpec

VARIANTS: dict[str, dict[str, Any]] = {
    "renamed-v1": {
        "tools": {
            "github_list_workflow_runs": "ci_runs_list",
            "github_get_run_logs": "ci_run_failure_details",
            "github_search_issues": "issues_find",
            "github_list_pull_requests": "pulls_list",
            "github_get_repo": "repository_info",
            "deploy_list_deployments": "releases_list",
            "deploy_get_deployment": "release_get",
            "deploy_get_logs": "release_logs",
            "db_list_tables": "sql_tables",
            "db_describe_table": "sql_table_columns",
            "db_query": "sql_select",
            "github_rerun_workflow": "ci_run_retry",
            "deploy_rollback": "release_revert",
        },
        "args": {
            "repo": "repository",
            "run_id": "run",
            "status": "outcome",
            "deployment_id": "release_id",
            "service": "app",
            "environment": "env",
            "limit": "max_results",
            "sql": "query_sql",
            "table": "table_name",
        },
    }
}


def _variant(name: str) -> dict[str, Any]:
    return VARIANTS[name]


def transform_spec(spec: ToolSpec, variant: str) -> ToolSpec:
    v = _variant(variant)
    amap = v["args"]
    params = copy.deepcopy(spec.parameters)
    props = params.get("properties", {})
    params["properties"] = {amap.get(k, k): val for k, val in props.items()}
    if "required" in params:
        params["required"] = [amap.get(k, k) for k in params["required"]]
    return ToolSpec(
        name=v["tools"].get(spec.name, spec.name), description=spec.description, parameters=params
    )


def to_variant(call: ToolCall, variant: str) -> ToolCall:
    v = _variant(variant)
    return ToolCall(
        name=v["tools"].get(call.name, call.name),
        arguments={v["args"].get(k, k): val for k, val in call.arguments.items()},
    )


def to_canonical(call: ToolCall, variant: str) -> ToolCall:
    """Inverse mapping. Names/keys not in the variant (e.g. a canonical name the model remembered from
    training) are mapped to a sentinel so they fail as unknown tools/arguments, as they would in a real
    deployment of the renamed API."""
    v = _variant(variant)
    inv_t = {b: a for a, b in v["tools"].items()}
    inv_a = {b: a for a, b in v["args"].items()}
    name = inv_t.get(call.name, f"__unknown__{call.name}")
    args = {}
    for k, val in call.arguments.items():
        if k in inv_a:
            args[inv_a[k]] = val
        elif k in v["args"]:  # canonical key used instead of the variant key
            args[f"__unknown__{k}"] = val
        else:
            args[k] = val
    return ToolCall(name=name, arguments=args)
