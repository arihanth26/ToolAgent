# What you can ask about

A fictional company sandbox. Write requests the way you would at work.

## Repositories

- acme/payments-api: Payment processing service (Go)
- acme/web-app: Customer-facing web application (TypeScript/React)
- acme/infra: Terraform and Kubernetes manifests

## Workflow runs

- 9101 acme/payments-api ci: failure
- 9102 acme/payments-api ci: success
- 9103 acme/payments-api integration-tests: failure
- 9104 acme/payments-api release: in_progress
- 9105 acme/payments-api ci: success
- 9201 acme/web-app ci: success
- 9202 acme/web-app ci: failure
- 9203 acme/web-app e2e: cancelled
- 9204 acme/web-app lint: failure
- 9301 acme/infra terraform-plan: success
- 9302 acme/infra terraform-plan: failure

## Deployments

- id=dep-1041, service=payments-api, environment=production, version=v2.14.0, status=failed, started_at=2026-12-15T17:02:00Z, finished_at=2026-12-15T17:09:00Z, triggered_by=release-bot
- id=dep-1040, service=payments-api, environment=staging, version=v2.14.0, status=succeeded, started_at=2026-12-15T15:30:00Z, finished_at=2026-12-15T15:36:00Z, triggered_by=release-bot
- id=dep-1039, service=payments-api, environment=production, version=v2.13.2, status=succeeded, started_at=2026-12-10T12:00:00Z, finished_at=2026-12-10T12:06:00Z, triggered_by=dlee
- id=dep-1038, service=web-app, environment=production, version=v5.2.1, status=succeeded, started_at=2026-12-15T09:00:00Z, finished_at=2026-12-15T09:04:00Z, triggered_by=pnair
- id=dep-1037, service=web-app, environment=staging, version=v5.3.0-rc1, status=failed, started_at=2026-12-15T12:10:00Z, finished_at=2026-12-15T12:14:00Z, triggered_by=tkim
- id=dep-1036, service=search-svc, environment=production, version=v1.8.0, status=rolled_back, started_at=2026-12-14T20:00:00Z, finished_at=2026-12-14T20:21:00Z, triggered_by=akhan
- id=dep-1035, service=search-svc, environment=staging, version=v1.8.0, status=succeeded, started_at=2026-12-14T18:00:00Z, finished_at=2026-12-14T18:05:00Z, triggered_by=akhan
- id=dep-1034, service=notifications, environment=production, version=v3.0.4, status=in_progress, started_at=2026-12-15T18:00:00Z, finished_at=None, triggered_by=release-bot
- id=dep-1033, service=notifications, environment=dev, version=v3.1.0-dev, status=failed, started_at=2026-12-15T10:00:00Z, finished_at=2026-12-15T10:02:00Z, triggered_by=jchen

## Pull requests

- number=312, repo=acme/payments-api, title=Fix refund state transition on retry, state=open, author=mgarcia, draft=False, checks=failing, created_at=2026-12-14
- number=307, repo=acme/payments-api, title=Add payout idempotency keys, state=open, author=akhan, draft=True, checks=passing, created_at=2026-12-05
- number=299, repo=acme/payments-api, title=Bump grpc-go to 1.70, state=merged, author=renovate, draft=False, checks=passing, created_at=2026-11-21
- number=121, repo=acme/web-app, title=Checkout v2: payment form, state=open, author=tkim, draft=False, checks=failing, created_at=2026-12-15
- number=117, repo=acme/web-app, title=Fix dark mode contrast, state=open, author=pnair, draft=False, checks=passing, created_at=2026-12-10
- number=111, repo=acme/web-app, title=React 20 migration, state=merged, author=pnair, draft=False, checks=passing, created_at=2026-11-16
- number=43, repo=acme/infra, title=Upgrade EKS module for 1.33, state=open, author=sroy, draft=False, checks=failing, created_at=2026-12-15
- number=40, repo=acme/infra, title=Add budget alarms, state=closed, author=ops-bot, draft=False, checks=passing, created_at=2026-12-01

## Issues

- number=311, repo=acme/payments-api, title=Refunds stuck in PENDING after retry, state=open, author=mgarcia, created_at=2026-12-12
- number=309, repo=acme/payments-api, title=Flaky integration test: postgres connection refused, state=open, author=dlee, created_at=2026-12-10
- number=305, repo=acme/payments-api, title=Add idempotency keys to payout endpoint, state=open, author=akhan, created_at=2026-12-02
- number=298, repo=acme/payments-api, title=Upgrade grpc-go to 1.70, state=closed, author=renovate, created_at=2026-11-20
- number=301, repo=acme/payments-api, title=Webhook signature validation fails for EU region, state=open, author=jchen, created_at=2026-11-29
- number=120, repo=acme/web-app, title=Checkout v2 crashes when promo code is empty, state=open, author=tkim, created_at=2026-12-14
- number=118, repo=acme/web-app, title=Dark mode contrast issues on settings page, state=open, author=pnair, created_at=2026-12-09
- number=110, repo=acme/web-app, title=Migrate to React 20, state=closed, author=pnair, created_at=2026-11-15
- number=119, repo=acme/web-app, title=E2E suite times out on CI, state=open, author=tkim, created_at=2026-12-11
- number=42, repo=acme/infra, title=EKS 1.33 upgrade plan, state=open, author=sroy, created_at=2026-12-13

## Database tables

- services: name, team, tier, language, repo
- incidents: id, service, severity, status, opened_at, resolved_at, title
- oncall: team, engineer, week_start
- deploy_history: service, environment, version, status, deployed_at

## Tools

- `github_list_workflow_runs(repo, status, branch, limit)`: List recent CI workflow runs for a repository, optionally filtered by outcome or branch.
- `github_get_run_logs(repo, run_id)`: Get the failing job, step and log tail for a CI workflow run.
- `github_search_issues(repo, query, state, label, limit)`: Search issues in a repository by title text, state and label.
- `github_list_pull_requests(repo, state, author, limit)`: List pull requests in a repository with their CI check status.
- `github_get_repo(repo)`: Get repository metadata (description, language, default branch, stars).
- `deploy_list_deployments(service, environment, status, limit)`: List recent deployments, filtered by service, environment and status.
- `deploy_get_deployment(deployment_id)`: Get details and the last error for a single deployment.
- `deploy_get_logs(deployment_id, level, limit)`: Get log lines for a deployment, optionally only errors or warnings.
- `db_list_tables()`: List tables in the read-only engineering database.
- `db_describe_table(table)`: Get the columns and types of a table in the engineering database.
- `db_query(sql, max_rows)`: Run a single read-only SQLite SELECT against the engineering database. Tables: services(name, team, tier, language, repo); incidents(id, service, severity, status, opened_at, resolved_at, title); oncall(team, engineer, week_start); deploy_history(service, environment, version, status, deployed_at).
