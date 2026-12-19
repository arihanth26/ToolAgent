"""Sandbox *world states* for the engineering tools.

A :class:`World` is a self-contained, copyable snapshot of every fixture collection (repos, CI runs, logs,
issues, PRs, deployments, deploy logs, database tables). Tools execute against a world, never against
module globals, so that:

* write-capable sandbox tools can mutate a private copy (side effects are observable and checkable);
* the evaluator can execute the same calls in several *perturbed* worlds. Two calls are judged
  equivalent only if they agree in every world, which removes accidental equivalence such as
  ``COUNT(*) WHERE status='open'`` == ``COUNT(*) WHERE severity='sev3'`` (both 2 in the default
  fixtures) or two wrong filters that both return an empty list;
* training data can be generated from *different* worlds (other orgs, repos, ids) than evaluation.

Perturbation is additive: synthetic records are appended whose every field is sampled from the values
already observed for that field. Existing records (and therefore every id a gold call references) are
untouched, so reference calls keep succeeding; but almost any *different* predicate now selects a
different set of rows.
"""

from __future__ import annotations

import copy
import random
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from toolagent.tools import fixtures as fx


@dataclass
class World:
    name: str
    repos: dict[str, dict[str, Any]]
    runs: list[dict[str, Any]]
    run_logs: dict[int, dict[str, Any]]
    issues: list[dict[str, Any]]
    prs: list[dict[str, Any]]
    deployments: list[dict[str, Any]]
    deploy_logs: dict[str, list[dict[str, str]]]
    db_tables: dict[str, list[dict[str, Any]]]
    audit_log: list[dict[str, Any]] = field(default_factory=list)  # sandbox write actions

    def copy(self) -> World:
        return copy.deepcopy(self)

    def sync_derived_tables(self) -> None:
        """``deploy_history`` mirrors ``deployments`` (as in the default fixtures)."""
        self.db_tables["deploy_history"] = [
            {
                "service": d["service"],
                "environment": d["environment"],
                "version": d["version"],
                "status": d["status"],
                "deployed_at": d["started_at"],
            }
            for d in self.deployments
        ]

    def state_fingerprint(self) -> dict[str, Any]:
        """Mutable state that write tools may change (compared by the evaluator for side effects)."""
        return {
            "runs": sorted((r["id"], r["status"]) for r in self.runs),
            "deployments": sorted((d["id"], d["status"], d["version"]) for d in self.deployments),
            "audit_log": [dict(sorted(a.items())) for a in self.audit_log],
        }


def default_world() -> World:
    w = World(
        name="acme-default",
        repos=copy.deepcopy(fx.REPOS),
        runs=copy.deepcopy(fx.WORKFLOW_RUNS),
        run_logs=copy.deepcopy(fx.RUN_LOGS),
        issues=copy.deepcopy(fx.ISSUES),
        prs=copy.deepcopy(fx.PULL_REQUESTS),
        deployments=copy.deepcopy(fx.DEPLOYMENTS),
        deploy_logs=copy.deepcopy(fx.DEPLOY_LOGS),
        db_tables=copy.deepcopy(fx.DB_TABLES),
    )
    w.sync_derived_tables()
    return w


def _sample_record(rows: list[dict[str, Any]], rng: random.Random) -> dict[str, Any]:
    """New record whose fields are independently sampled from the observed values of each field."""
    keys = list(rows[0])
    return {k: copy.deepcopy(rng.choice(rows)[k]) for k in keys}


def perturbed_world(seed: int, base: World | None = None, n_extra: int = 6) -> World:
    """Deterministic additive perturbation of ``base`` (default fixtures) with fresh ids."""
    rng = random.Random(seed)
    w = (base or default_world()).copy()
    w.name = f"{w.name}+perturbed-{seed}"
    repos = sorted(w.repos)
    for i in range(n_extra):
        r = _sample_record(w.runs, rng)
        r.update(id=70_000 + seed * 100 + i, repo=rng.choice(repos))
        w.runs.append(r)
        if r["status"] == "failure":
            src = w.run_logs[rng.choice(sorted(w.run_logs))]
            w.run_logs[r["id"]] = copy.deepcopy(src)
        iss = _sample_record(w.issues, rng)
        iss.update(number=8_000 + seed * 100 + i, repo=rng.choice(repos))
        w.issues.append(iss)
        pr = _sample_record(w.prs, rng)
        pr.update(number=9_000 + seed * 100 + i, repo=rng.choice(repos))
        w.prs.append(pr)
        d = _sample_record(w.deployments, rng)
        d["id"] = f"dep-{5_000 + seed * 100 + i}"
        w.deployments.append(d)
        w.deploy_logs[d["id"]] = copy.deepcopy(w.deploy_logs[rng.choice(sorted(w.deploy_logs))])
        for table in ("services", "incidents", "oncall"):
            rows = w.db_tables[table]
            rec = _sample_record(rows, rng)
            if table == "incidents":
                rec["id"] = f"INC-{7_000 + seed * 100 + i}"
            rows.append(rec)
    # existing deployments also gain log lines at other levels, so level filters are distinguishable
    levels = ["info", "warn", "error"]
    for dep in sorted(w.deploy_logs):
        lvl = levels[(seed + len(dep)) % 3]
        w.deploy_logs[dep] = [
            *w.deploy_logs[dep],
            {"ts": "2026-12-16T00:00:00Z", "level": lvl, "message": f"synthetic {lvl} line {seed}"},
        ]
    w.sync_derived_tables()
    return w


def coverage_world(base: World | None = None) -> World:
    """Deterministic world with at least one record for every combination of the categorical filter values
    observed in ``base`` (repo x status x branch, repo x state x label, service x environment x status,
    ...). Any filter over observed values therefore selects a non-empty set here, so two *different*
    predicates cannot both look correct merely because both return nothing in the default fixtures."""
    w = (base or default_world()).copy()
    w.name = f"{w.name}+coverage"
    rng = random.Random(0)
    repos = sorted(w.repos)
    nid = 80_000

    def uniq(vals: Any) -> list[Any]:
        return sorted({v for v in vals if v is not None}, key=str)

    statuses, branches, workflows = (uniq(r[k] for r in w.runs) for k in ("status", "branch", "workflow"))
    for repo in repos:
        for st in statuses:
            for br in branches:
                tmpl = rng.choice(w.runs)
                nid += 1
                w.runs.append(
                    {
                        **tmpl,
                        "id": nid,
                        "repo": repo,
                        "status": st,
                        "branch": br,
                        "workflow": rng.choice(workflows),
                    }
                )
    labels = uniq(lab for i in w.issues for lab in i["labels"])
    authors = uniq(i["author"] for i in w.issues)
    for repo in repos:
        for state in ("open", "closed"):
            for lab in labels:
                tmpl = rng.choice(w.issues)
                nid += 1
                w.issues.append(
                    {
                        **tmpl,
                        "number": nid,
                        "repo": repo,
                        "state": state,
                        "labels": [lab],
                        "author": rng.choice(authors),
                    }
                )
    pr_authors = uniq(p["author"] for p in w.prs)
    for repo in repos:
        for state in ("open", "closed", "merged"):
            for au in pr_authors:
                tmpl = rng.choice(w.prs)
                nid += 1
                w.prs.append({**tmpl, "number": nid, "repo": repo, "state": state, "author": au})
    services, envs, dstat = (uniq(d[k] for d in w.deployments) for k in ("service", "environment", "status"))
    for svc in services:
        for env in envs:
            for st in dstat:
                tmpl = rng.choice(w.deployments)
                nid += 1
                did = f"dep-{nid}"
                w.deployments.append({**tmpl, "id": did, "service": svc, "environment": env, "status": st})
                w.deploy_logs[did] = copy.deepcopy(w.deploy_logs[rng.choice(sorted(w.deploy_logs))])
    for dep in sorted(w.deploy_logs):  # every deployment has a line at every level
        have = {line["level"] for line in w.deploy_logs[dep]}
        w.deploy_logs[dep] = [
            *w.deploy_logs[dep],
            *(
                {"ts": "2026-12-16T00:00:00Z", "level": lvl, "message": f"coverage {lvl}"}
                for lvl in ("info", "warn", "error")
                if lvl not in have
            ),
        ]
    inc = w.db_tables["incidents"]
    for svc in uniq(i["service"] for i in inc) + uniq(s["name"] for s in w.db_tables["services"]):
        for sev in uniq(i["severity"] for i in inc):
            for st in uniq(i["status"] for i in inc):
                nid += 1
                inc.append(
                    {**rng.choice(inc), "id": f"INC-{nid}", "service": svc, "severity": sev, "status": st}
                )
    svc_rows = w.db_tables["services"]
    for team in uniq(s["team"] for s in svc_rows):
        for tier in uniq(s["tier"] for s in svc_rows):
            nid += 1
            svc_rows.append({**rng.choice(svc_rows), "name": f"svc-{nid}", "team": team, "tier": tier})
    oc = w.db_tables["oncall"]
    for team in uniq(o["team"] for o in oc):
        for wk in uniq(o["week_start"] for o in oc):
            for eng in uniq(o["engineer"] for o in oc):
                oc.append({"team": team, "engineer": eng, "week_start": wk})
    w.sync_derived_tables()
    return w


def dense_world(base: World | None = None, k: int = 12) -> World:
    """Evaluator v2.1: ``k`` (> the default page size 10) records for every filter combination, and every issue/PR
    title present in every state. An unrequested ``limit`` or ``state``/``query`` filter therefore changes the
    result here even when the default fixtures are too small to reveal it (found by the evaluator audit)."""
    w = (base or default_world()).copy()
    w.name = f"{w.name}+dense"
    rng = random.Random(1)
    nid = 90_000

    def uniq(vals: Any) -> list[Any]:
        return sorted({v for v in vals if v is not None}, key=str)

    repos = sorted(w.repos)
    for repo in repos:
        for st in uniq(r["status"] for r in w.runs):
            for br in uniq(r["branch"] for r in w.runs):
                for _ in range(k):
                    nid += 1
                    w.runs.append({**rng.choice(w.runs), "id": nid, "repo": repo, "status": st, "branch": br})
    titles = uniq(i["title"] for i in w.issues)
    for repo in repos:
        for state in ("open", "closed"):
            for t in titles:
                nid += 1
                w.issues.append(
                    {**rng.choice(w.issues), "number": nid, "repo": repo, "state": state, "title": t}
                )
            for lab in uniq(lab for i in w.issues for lab in i["labels"]):
                for _ in range(k):
                    nid += 1
                    w.issues.append(
                        {**rng.choice(w.issues), "number": nid, "repo": repo, "state": state, "labels": [lab]}
                    )
        for state in ("open", "closed", "merged"):
            for au in uniq(p["author"] for p in w.prs):
                for _ in range(k):
                    nid += 1
                    w.prs.append(
                        {**rng.choice(w.prs), "number": nid, "repo": repo, "state": state, "author": au}
                    )
    for svc in uniq(d["service"] for d in w.deployments):
        for env in uniq(d["environment"] for d in w.deployments):
            for st in uniq(d["status"] for d in w.deployments):
                for _ in range(k):
                    nid += 1
                    did = f"dep-{nid}"
                    w.deployments.append(
                        {
                            **rng.choice(w.deployments),
                            "id": did,
                            "service": svc,
                            "environment": env,
                            "status": st,
                        }
                    )
                    w.deploy_logs[did] = copy.deepcopy(w.deploy_logs[rng.choice(sorted(w.deploy_logs))])
    for dep in sorted(w.deploy_logs):  # level filters and log limits visible: > k lines at each level
        extra = [
            {"ts": "2026-12-16T00:00:00Z", "level": lvl, "message": f"dense {lvl} {i}"}
            for lvl in ("info", "warn", "error")
            for i in range(3)
        ]
        w.deploy_logs[dep] = [*w.deploy_logs[dep], *extra]
    w.sync_derived_tables()
    return w


EVAL_WORLD_SEEDS: tuple[int, ...] = (11, 23, 37)


@lru_cache(maxsize=1)
def evaluation_worlds() -> tuple[World, ...]:
    """Default world + perturbed worlds + the coverage world, used for execution-equivalence checks.
    Index 0 is always the default fixtures (what the model actually saw). Never mutated."""
    return (default_world(), *(perturbed_world(s) for s in EVAL_WORLD_SEEDS), coverage_world(), dense_world())


def construction_worlds() -> tuple[World, ...]:
    """Worlds used to CONSTRUCT the frozen benchmark (evaluator v2.0); kept fixed so it rebuilds byte-identically.
    Scoring always uses ``evaluation_worlds()`` (v2.1: adds the dense world, which can only make it stricter)."""
    return evaluation_worlds()[:5]


# ---------------------------------------------------------------------------------------------------------
# Training worlds: same tool schemas, *different* organisations and entities, so that domain SFT and
# preference data never contain the evaluation fixtures' repositories, run ids or deployment ids.
# ---------------------------------------------------------------------------------------------------------
_ORGS = ["globex", "initech", "umbrella", "hooli", "vandelay", "stark", "wayne", "tyrell", "soylent", "wonka"]
_SERVICES = [
    ("ledger-svc", "Go"),
    ("checkout-ui", "TypeScript"),
    ("auth-gateway", "Rust"),
    ("email-worker", "Python"),
    ("inventory-api", "Java"),
    ("recs-engine", "Python"),
    ("billing-core", "Kotlin"),
    ("media-cdn", "Go"),
    ("pricing-svc", "Scala"),
    ("audit-trail", "Elixir"),
]
_PEOPLE = [
    "alopez",
    "bwong",
    "cokafor",
    "dsato",
    "efischer",
    "gpatel",
    "hmoreau",
    "ichen",
    "jnovak",
    "kyamada",
]
_WORKFLOWS = ["ci", "build", "unit-tests", "integration-tests", "lint", "e2e", "release", "security-scan"]
_BRANCHES = ["main", "develop", "feature/new-auth", "fix/timeout", "chore/deps", "feature/search-v3"]
_LABELS = ["bug", "p1", "p2", "flaky-test", "ci", "enhancement", "infra", "security", "docs", "performance"]
_FAIL_LOGS = [
    ("unit-tests", "pytest -q", ["FAILED tests/test_api.py::test_retry - AssertionError: 503 != 200"]),
    ("build", "cargo build --release", ["error[E0382]: borrow of moved value: `cfg`"]),
    ("lint", "golangci-lint run", ["handler.go:77:2: ineffectual assignment to err (ineffassign)"]),
    ("integration", "make it", ["redis: dial tcp 10.1.2.3:6379: i/o timeout", "error: 3 tests failed"]),
    ("e2e", "playwright test", ["Timeout 30000ms exceeded waiting for selector '#submit'"]),
    ("security-scan", "trivy fs .", ["CRITICAL: CVE-2026-1234 in libssl 3.0.2"]),
]
_DEPLOY_ERRORS = [
    "readiness probe failed (HTTP 503) on 3/5 pods",
    "image pull backoff: manifest unknown",
    "migration 0017_add_index failed: lock timeout",
    "OOMKilled: container exceeded 512Mi memory limit",
    "missing secret DB_PASSWORD in namespace {env}",
    "error rate 6.1% > 2% threshold; automatic rollback triggered",
]
_ISSUE_TITLES = [
    "Timeouts when calling {svc} under load",
    "Flaky test: {svc} integration suite",
    "Add rate limiting to {svc}",
    "Memory leak in {svc} worker",
    "Upgrade {svc} dependencies",
    "Docs: {svc} runbook is outdated",
    "{svc} returns 500 on empty payload",
]


def training_world(seed: int, orgs: list[str] | None = None) -> World:
    """A synthetic organisation disjoint from the evaluation fixtures (org name, repos, ids, people).

    ``orgs`` selects the organisation pool (default: the pool every Phase-2 world was drawn from, so existing worlds
    are unchanged). The continuation experiment passes its own pool of unseen organisation names."""
    rng = random.Random(10_000 + seed)
    org = (orgs or _ORGS)[seed % len(orgs or _ORGS)]
    svcs = rng.sample(_SERVICES, 4)
    people = rng.sample(_PEOPLE, 6)
    repos = {
        f"{org}/{s}": {
            "full_name": f"{org}/{s}",
            "description": f"{s} service ({lang})",
            "language": lang,
            "default_branch": "main",
            "stars": rng.randint(5, 900),
            "open_issues": rng.randint(0, 9),
            "visibility": rng.choice(["private", "internal"]),
            "topics": rng.sample(["api", "backend", "frontend", "infra", "data", "ml"], 2),
        }
        for s, lang in svcs
    }
    runs, run_logs = [], {}
    rid = 40_000 + seed * 1000
    for repo in repos:
        for _ in range(rng.randint(3, 6)):
            rid += rng.randint(1, 7)
            status = rng.choice(["success", "success", "failure", "failure", "in_progress", "cancelled"])
            runs.append(
                {
                    "id": rid,
                    "repo": repo,
                    "workflow": rng.choice(_WORKFLOWS),
                    "branch": rng.choice(_BRANCHES),
                    "status": status,
                    "commit": f"{rng.getrandbits(28):07x}",
                    "actor": rng.choice(people),
                    "created_at": f"2026-11-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:00Z",
                    "duration_s": None if status == "in_progress" else rng.randint(30, 1500),
                }
            )
            if status == "failure":
                job, step, tail = rng.choice(_FAIL_LOGS)
                run_logs[rid] = {
                    "failed_job": job,
                    "failed_step": step,
                    "exit_code": 1,
                    "log_tail": list(tail),
                }
    issues, prs = [], []
    num = 100 + seed * 7
    for repo, (svc, _) in zip(repos, svcs, strict=True):
        for _ in range(rng.randint(3, 5)):
            num += rng.randint(1, 4)
            issues.append(
                {
                    "number": num,
                    "repo": repo,
                    "title": rng.choice(_ISSUE_TITLES).format(svc=svc),
                    "state": rng.choice(["open", "open", "closed"]),
                    "labels": rng.sample(_LABELS, rng.randint(1, 3)),
                    "author": rng.choice(people),
                    "created_at": f"2026-11-{rng.randint(1, 28):02d}",
                }
            )
        for _ in range(rng.randint(2, 4)):
            num += rng.randint(1, 4)
            prs.append(
                {
                    "number": num,
                    "repo": repo,
                    "title": f"{rng.choice(['Fix', 'Add', 'Refactor', 'Bump'])} {svc} {rng.choice(['retries', 'metrics', 'auth', 'config', 'deps'])}",
                    "state": rng.choice(["open", "open", "closed", "merged"]),
                    "author": rng.choice(people),
                    "draft": rng.random() < 0.2,
                    "checks": rng.choice(["passing", "failing"]),
                    "created_at": f"2026-11-{rng.randint(1, 28):02d}",
                }
            )
    deployments, deploy_logs = [], {}
    did = 2_000 + seed * 100
    for svc, _ in svcs:
        for env in rng.sample(["production", "staging", "dev"], rng.randint(1, 3)):
            did += rng.randint(1, 5)
            status = rng.choice(["succeeded", "succeeded", "failed", "rolled_back", "in_progress"])
            dep_id = f"dep-{did}"
            started = f"2026-11-{rng.randint(1, 28):02d}T{rng.randint(0, 23):02d}:00:00Z"
            deployments.append(
                {
                    "id": dep_id,
                    "service": svc,
                    "environment": env,
                    "version": f"v{rng.randint(1, 9)}.{rng.randint(0, 20)}.{rng.randint(0, 9)}",
                    "status": status,
                    "started_at": started,
                    "finished_at": None if status == "in_progress" else started.replace(":00:00Z", ":07:00Z"),
                    "triggered_by": rng.choice([*people, "release-bot"]),
                }
            )
            lines = [{"ts": started, "level": "info", "message": "rolling update started"}]
            if status in ("failed", "rolled_back"):
                lines.append({"ts": started, "level": "warn", "message": "p99 latency above SLO"})
                lines.append(
                    {"ts": started, "level": "error", "message": rng.choice(_DEPLOY_ERRORS).format(env=env)}
                )
            deploy_logs[dep_id] = lines
    teams = rng.sample(["core", "growth", "platform", "data", "identity", "commerce"], 4)
    services = [
        {"name": s, "team": teams[i], "tier": rng.randint(1, 3), "language": lang, "repo": f"{org}/{s}"}
        for i, (s, lang) in enumerate(svcs)
    ]
    incidents = []
    for i in range(rng.randint(4, 7)):
        st = rng.choice(["open", "resolved", "resolved"])
        incidents.append(
            {
                "id": f"INC-{3000 + seed * 50 + i}",
                "service": rng.choice(svcs)[0],
                "severity": rng.choice(["sev1", "sev2", "sev3"]),
                "status": st,
                "opened_at": f"2026-11-{rng.randint(1, 28):02d}T10:00:00Z",
                "resolved_at": None if st == "open" else f"2026-11-{rng.randint(1, 28):02d}T12:00:00Z",
                "title": rng.choice(_ISSUE_TITLES).format(svc=rng.choice(svcs)[0]),
            }
        )
    oncall = [
        {"team": t, "engineer": rng.choice(people), "week_start": wk}
        for t in teams
        for wk in ("2026-11-16", "2026-11-23")
    ]
    w = World(
        name=f"train-{org}-{seed}",
        repos=repos,
        runs=runs,
        run_logs=run_logs,
        issues=issues,
        prs=prs,
        deployments=deployments,
        deploy_logs=deploy_logs,
        db_tables={"services": services, "incidents": incidents, "oncall": oncall, "deploy_history": []},
    )
    w.sync_derived_tables()
    return w
