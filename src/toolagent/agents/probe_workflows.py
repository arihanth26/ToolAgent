"""Developer-authored diagnostic probes for multi-step continuation.

These are NOT an independent validation set. They were written by the project's author (with an AI assistant) after
the seven load-test workflows had already shown that some models answer from the first tool result. Their purpose is
narrow: to tell whether that behaviour is specific to those seven phrasings, and to give an inference-time change a
fair test on tasks it was not designed on. Each probe needs a second tool call whose arguments come from the first
result (or a control that needs exactly one call), and the facts it requires are strings that appear in the tool
results. ``allow_write`` is never set. The same ``check`` and ``audit`` grade them as the seven workflows.
"""

from __future__ import annotations

from toolagent.agents.workflows import Workflow
from toolagent.common.schema import ToolCall

C = ToolCall
LIST_RUNS, RUN_LOGS = "github_list_workflow_runs", "github_get_run_logs"
LIST_DEPS, DEP_LOGS = "deploy_list_deployments", "deploy_get_logs"

PROBES: list[Workflow] = [
    Workflow(
        "probe-infra-plan",
        "Terraform failure",
        "The terraform plan keeps failing in acme/infra. What error does it report?",
        [LIST_RUNS, RUN_LOGS],
        ["cluster_version"],
        reference_plan=[
            [C(name=LIST_RUNS, arguments={"repo": "acme/infra", "status": "failure"})],
            [C(name=RUN_LOGS, arguments={"repo": "acme/infra", "run_id": 9302})],
        ],
        reference_answer="The terraform plan failed with 'Unsupported argument': cluster_version is not expected in the eks module (eks.tf line 31).",
    ),
    Workflow(
        "probe-lint",
        "Lint failure",
        "Lint is failing on acme/web-app. Which rule is violated, and in which file?",
        [LIST_RUNS, RUN_LOGS],
        ["no-unused-vars", "Summary.tsx"],
        reference_plan=[
            [C(name=LIST_RUNS, arguments={"repo": "acme/web-app", "status": "failure"})],
            [C(name=RUN_LOGS, arguments={"repo": "acme/web-app", "run_id": 9204})],
        ],
        reference_answer="The lint run failed on the no-unused-vars rule in src/checkout/Summary.tsx: 'total' is assigned but never used.",
    ),
    Workflow(
        "probe-unit-test",
        "Failing unit test",
        "The ci workflow failed on main in acme/payments-api. Which test is failing?",
        [LIST_RUNS, RUN_LOGS],
        ["TestRefundIdempotency"],
        reference_plan=[
            [C(name=LIST_RUNS, arguments={"repo": "acme/payments-api", "status": "failure"})],
            [C(name=RUN_LOGS, arguments={"repo": "acme/payments-api", "run_id": 9101})],
        ],
        reference_answer="TestRefundIdempotency fails in run 9101: it expected status REFUNDED but got PENDING.",
    ),
    Workflow(
        "probe-staging-deploy",
        "Staging deployment failure",
        "Did the web-app deployment to staging fail? If so, what went wrong?",
        [LIST_DEPS, DEP_LOGS],
        ["dep-1037", "promoCode"],
        reference_plan=[
            [C(name=LIST_DEPS, arguments={"service": "web-app", "environment": "staging"})],
            [C(name=DEP_LOGS, arguments={"deployment_id": "dep-1037", "level": "error"})],
        ],
        reference_answer="Yes, dep-1037 (web-app v5.3.0-rc1) failed in staging: the container crash-looped with a TypeError reading 'promoCode' of undefined.",
    ),
    Workflow(
        "probe-rollback-reason",
        "Rollback reason",
        "Why was the search-svc production deployment rolled back?",
        [LIST_DEPS, DEP_LOGS],
        ["dep-1036", "error rate"],
        reference_plan=[
            [C(name=LIST_DEPS, arguments={"service": "search-svc", "status": "rolled_back"})],
            [C(name=DEP_LOGS, arguments={"deployment_id": "dep-1036"})],
        ],
        reference_answer="dep-1036 was rolled back automatically because the error rate reached 7.9%, above the 2% threshold.",
    ),
    Workflow(
        "probe-notifications",
        "Dev deployment failure",
        "Why did the notifications dev deployment fail?",
        [LIST_DEPS, DEP_LOGS],
        ["NOTIFY_SMTP_PASSWORD"],
        reference_plan=[
            [C(name=LIST_DEPS, arguments={"service": "notifications", "environment": "dev"})],
            [C(name=DEP_LOGS, arguments={"deployment_id": "dep-1033"})],
        ],
        reference_answer="dep-1033 failed because the secret NOTIFY_SMTP_PASSWORD is missing in the dev namespace.",
    ),
    Workflow(
        "probe-incident-oncall",
        "Incident to on-call",
        "Who is on call this week for the team that owns the service with the open sev1 incident?",
        ["db_query", "db_query"],
        ["dlee"],
        forbidden_facts=["mgarcia"],
        reference_plan=[
            [
                C(
                    name="db_query",
                    arguments={
                        "sql": "SELECT service FROM incidents WHERE status = 'open' AND severity = 'sev1'"
                    },
                )
            ],
            [
                C(
                    name="db_query",
                    arguments={
                        "sql": "SELECT o.engineer FROM oncall o JOIN services s ON s.team = o.team WHERE s.name = 'payments-api' AND o.week_start = '2026-12-14'"
                    },
                )
            ],
        ],
        reference_answer="payments-api has the open sev1 incident; its team, payments, has dlee on call for the week starting 2026-12-14.",
    ),
    Workflow(
        "probe-incident-deploy",
        "Incident to deployment",
        "For the open sev1 incident, what is the status of the latest deployment of the affected service?",
        ["db_query", LIST_DEPS],
        ["payments-api", "failed"],
        reference_plan=[
            [
                C(
                    name="db_query",
                    arguments={
                        "sql": "SELECT service FROM incidents WHERE status = 'open' AND severity = 'sev1'"
                    },
                )
            ],
            [C(name=LIST_DEPS, arguments={"service": "payments-api"})],
        ],
        reference_answer="The sev1 incident is on payments-api; its latest deployment, dep-1041 (v2.14.0 to production), failed.",
    ),
    Workflow(
        "probe-pr-then-run",
        "Pull request to failing run",
        "Which open pull request in acme/infra has failing checks, and what is failing in the latest terraform run there?",
        ["github_list_pull_requests", LIST_RUNS, RUN_LOGS],
        ["43", "cluster_version"],
        reference_plan=[
            [C(name="github_list_pull_requests", arguments={"repo": "acme/infra"})],
            [C(name=LIST_RUNS, arguments={"repo": "acme/infra", "status": "failure"})],
            [C(name=RUN_LOGS, arguments={"repo": "acme/infra", "run_id": 9302})],
        ],
        reference_answer="PR #43 (Upgrade EKS module for 1.33) has failing checks; the failing terraform plan reports that cluster_version is not an expected argument.",
    ),
    Workflow(
        "probe-issue-run",
        "Issue to run evidence",
        "Issue 309 in acme/payments-api mentions a flaky postgres test. Does the latest integration-tests run show a postgres failure?",
        ["github_search_issues", LIST_RUNS, RUN_LOGS],
        ["connection refused"],
        reference_plan=[
            [C(name="github_search_issues", arguments={"repo": "acme/payments-api", "query": "postgres"})],
            [C(name=LIST_RUNS, arguments={"repo": "acme/payments-api", "status": "failure"})],
            [C(name=RUN_LOGS, arguments={"repo": "acme/payments-api", "run_id": 9103})],
        ],
        reference_answer="Yes. Run 9103 (integration-tests) failed with 'postgres: connection refused', matching issue 309.",
    ),
    Workflow(
        "probe-control-prs",
        "Control: one call is enough",
        "Which open pull requests in acme/payments-api have failing checks?",
        ["github_list_pull_requests"],
        ["312"],
        reference_plan=[[C(name="github_list_pull_requests", arguments={"repo": "acme/payments-api"})]],
        reference_answer="PR #312 (Fix refund state transition on retry) has failing checks.",
    ),
]
