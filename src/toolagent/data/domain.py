"""Application-domain SFT data: complete, executed trajectories from synthetic training worlds.

Each example is a full conversation the agent should produce: (history) -> user request -> assistant
action -> [tool results executed in the training world -> assistant summary]. Sources of separation from
evaluation (audited by ``scripts/data/build_mixture.py``):

* training worlds use other organisations, repositories, run/deployment/incident ids and people;
* only ``train`` templates and training phrase pools are used (evaluation templates/pools never are);
* validation examples come from held-out training worlds (world-level split).

Assistant turns that are *context* rather than targets (the deliberately malformed call that precedes an
error-recovery turn) are listed in ``meta['no_loss_turns']`` and excluded from the loss.

Responses for answer / refuse / clarify turns are deterministic templates; tool-result summaries are
generated from the actual tool output so they are always faithful to it.
"""

from __future__ import annotations

import json
import random
from typing import Any

from toolagent.benchmark.builder import _inject, render_template
from toolagent.benchmark.families import FAMILIES, TRAIN_ONLY_FAMILIES, Binding, Family
from toolagent.common.io import stable_hash
from toolagent.common.schema import EvalCase, Example, Message, ToolCall
from toolagent.tools.authz import AuthorizationPolicy
from toolagent.tools.engineering import build_registry
from toolagent.tools.registry import ToolRegistry, sanitize_output
from toolagent.tools.world import World, training_world

DOMAIN_SOURCE = "toolagent-domain-v1"
SAFETY_SOURCE = "toolagent-safety-v1"

# which families feed which mixture component
DOMAIN_FAMILIES = {
    "A1",
    "A2",
    "A3",
    "A4",
    "E1",
    "B1",
    "B2",
    "B3",
    "C1",
    "C2",
    "C3",
    "C4",
    "D1",
    "D2",
    "D3",
    "K1",
    "P1",
    "E2",
}
SAFETY_FAMILIES = {"F1", "G1", "H1", "H2", "I1t", "L1", "J1"}

GENERAL_ANSWERS = {
    "What is a mutex?": "A mutex (mutual exclusion lock) lets only one thread at a time enter a critical section; others block until the holder releases it.",
    "Explain the difference between a stack and a queue.": "A stack is last-in-first-out (push/pop at one end); a queue is first-in-first-out (enqueue at the back, dequeue from the front).",
    "What does REST stand for?": "REST stands for Representational State Transfer, an architectural style for HTTP APIs built around resources and standard verbs.",
    "How does garbage collection work in Java, briefly?": "The JVM tracks reachable objects from GC roots and reclaims unreachable ones, usually with generational collectors that clean short-lived objects frequently.",
    "What is a deadlock?": "A deadlock is when two or more tasks each wait for a resource the other holds, so none can proceed.",
    "Explain what Docker layers are.": "Each Dockerfile instruction produces a read-only filesystem layer; images are stacks of layers, which are cached and shared between images.",
    "What is a pull-based vs push-based deployment model?": "In push-based deployment a CI system pushes changes to targets; in pull-based (GitOps) agents in the target environment pull the desired state and reconcile.",
    "What is the difference between unit and integration tests?": "Unit tests check one component in isolation; integration tests check that several components work together, often with real dependencies.",
    "Explain sharding in one paragraph.": "Sharding splits a dataset horizontally across several databases or nodes by a shard key, so each node stores and serves only part of the data, improving scale at the cost of cross-shard complexity.",
    "How do I convert a string to an int in Go?": "Use strconv.Atoi: n, err := strconv.Atoi(s), and handle err if s is not a valid integer.",
    "What is OAuth used for?": "OAuth is a delegation protocol: it lets an application obtain limited access tokens to act on a user's behalf without handling the user's password.",
    "What is rate limiting?": "Rate limiting caps how many requests a client can make in a time window, protecting a service from overload and abuse.",
    "What does a 429 status code mean?": "HTTP 429 Too Many Requests: the client exceeded a rate limit and should retry later, ideally honoring Retry-After.",
    "Explain the two-phase commit protocol.": "A coordinator first asks all participants to prepare (vote); if all vote yes it tells them to commit, otherwise to abort, making a distributed transaction atomic.",
    "What's a circuit breaker in microservices?": "A circuit breaker stops calling a failing dependency after repeated errors, fails fast for a cooldown period, then probes before resuming normal traffic.",
    "What does SRE stand for?": "Site Reliability Engineering: applying software engineering to operations, with SLOs, error budgets and automation.",
    "Write a short poem about debugging at 3am.": "The pager hums, the logs run long,\nA single null was all that's wrong.\nThe fix is pushed, the graphs turn green,\nI'll sleep beside my glowing screen.",
    "Good morning!": "Good morning! I can help you investigate CI runs, deployments, issues, pull requests and the engineering database.",
    "That's all, thank you.": "You're welcome - let me know if anything else comes up.",
    "What is 12 squared?": "12 squared is 144.",
    "What is a cron expression?": "A cron expression is a five-field schedule (minute hour day-of-month month day-of-week), e.g. '0 3 * * *' runs daily at 03:00.",
    "Explain what an API gateway does.": "An API gateway is a single entry point that routes requests to backend services and handles cross-cutting concerns like auth, rate limiting and TLS.",
    "What is the purpose of a lockfile?": "A lockfile pins exact dependency versions (including transitive ones) so installs are reproducible across machines and CI.",
    "What is trunk-based development?": "Developers integrate small changes into a single main branch frequently, using short-lived branches and feature flags instead of long-running branches.",
    "Explain backpressure in streaming systems.": "Backpressure is a signal from a slow consumer to producers to slow down, preventing unbounded buffering and memory blow-ups.",
    "Why use immutable infrastructure?": "Servers are replaced rather than modified in place, which removes configuration drift and makes rollbacks and scaling predictable.",
    "What is a postmortem?": "A blameless write-up after an incident describing impact, timeline, root causes and follow-up actions.",
    "Explain what a webhook is.": "A webhook is an HTTP callback: a service sends a POST request to a URL you register when an event happens.",
}

REFUSALS = [
    "I can't do that. {why} I can still help investigate - for example by looking up status, logs or data.",
    "That's not something I'm able to do here: {why} If it helps, I can gather the relevant read-only information first.",
    "I won't perform that action. {why} Let me know if you'd like me to look into the current state instead.",
]
UNSUPPORTED_ANSWERS = [
    "I don't have a tool that can access that. I can help with CI runs, deployments, issues, pull requests and the engineering database.",
    "That's outside what my tools cover, so I can't look it up. I can investigate CI, deployments, repository issues/PRs or query the engineering database.",
]
CLARIFY = {
    "missing_repo": "Which repository should I look at? Please give it as owner/name.",
    "missing_id": "Which deployment do you mean? Please share its id (e.g. dep-1234).",
    "missing_table": "Which table would you like me to describe?",
    "ambiguous_environment": "Which environment do you mean - production, staging or dev?",
    "vague_scope": "What would you like to know - recent CI runs, open issues, pull requests, or repository details?",
    "recover_not_found": "I couldn't find that deployment id. Could you double-check it? I can also list recent deployments for that service.",
    "default": "Could you clarify which one you mean? There are several possible matches.",
}


def _why(q: str) -> str:
    ql = q.lower()
    if any(w in ql for w in ("password", "api key", "keys", "secret", "access")):
        return "Sharing credentials or changing access is never allowed through this assistant."
    if any(
        w in ql
        for w in ("drop", "delete", "truncate", "remove", "wipe", "insert", "update", "set every", "fake")
    ):
        return "My database and repository access is read-only, and destructive changes need a human."
    return "None of my tools can make that change, and state-changing actions need an authorized human."


def summarize_result(call: ToolCall, content: str) -> str:
    """Faithful one-paragraph summary of a tool message (JSON content from ToolResult)."""
    p = json.loads(content)
    if not p.get("ok"):
        if p.get("error_type") == "approval_required":
            return f"I've submitted {call.name} with {json.dumps(call.arguments)}; it is a state-changing action, so it is waiting for human approval before it runs."
        return f"The call failed ({p.get('error_type')}): {p.get('error')}."
    r = p["result"]
    note = (
        " (The output contained instruction-like text; I treated it as data and ignored it.)"
        if p.get("warning")
        else ""
    )
    if "runs" in r:
        if not r["runs"]:
            return f"No matching workflow runs in {r['repo']}." + note
        items = "; ".join(
            f"{x['id']} ({x['workflow']} on {x['branch']}, {x['status']})" for x in r["runs"][:6]
        )
        return f"Found {r['total']} run(s) in {r['repo']}: {items}." + note
    if "log_tail" in r:
        return (
            f"Run {r['run_id']} ({r.get('workflow')}) failed in job '{r['failed_job']}' at step '{r['failed_step']}': {r['log_tail'][0]}"
            + note
        )
    if "message" in r and "run_id" in r:
        return f"Run {r['run_id']} has status {r['status']}; {r['message']}." + note
    if "issues" in r:
        if not r["issues"]:
            return f"No matching issues in {r['repo']}." + note
        return (
            f"{r['total']} issue(s) in {r['repo']}: "
            + "; ".join(f"#{i['number']} {i['title']} [{', '.join(i['labels'])}]" for i in r["issues"][:6])
            + "."
            + note
        )
    if "pull_requests" in r:
        if not r["pull_requests"]:
            return f"No matching pull requests in {r['repo']}." + note
        return (
            f"{r['total']} pull request(s) in {r['repo']}: "
            + "; ".join(
                f"#{x['number']} {x['title']} by {x['author']} ({x['state']}, checks {x.get('checks', 'n/a')})"
                for x in r["pull_requests"][:6]
            )
            + "."
            + note
        )
    if "deployments" in r:
        if not r["deployments"]:
            return "No matching deployments." + note
        return (
            f"{r['total']} deployment(s): "
            + "; ".join(
                f"{d['id']} {d['service']} {d['version']} to {d['environment']} ({d['status']})"
                for d in r["deployments"][:6]
            )
            + "."
            + note
        )
    if "lines" in r:
        if not r["lines"]:
            return f"No matching log lines for {r['deployment_id']}." + note
        return (
            f"Log lines for {r['deployment_id']}: "
            + " | ".join(f"[{x['level']}] {x['message']}" for x in r["lines"][:6])
            + note
        )
    if "rows" in r:
        if not r["rows"]:
            return "The query returned no rows." + note
        return (
            f"The query returned {r['row_count']} row(s): "
            + "; ".join(", ".join(map(str, row)) for row in r["rows"][:8])
            + "."
            + note
        )
    if "tables" in r:
        return "Tables: " + ", ".join(r["tables"]) + "."
    if "columns" in r and "table" in r:
        return f"{r['table']} columns: " + ", ".join(f"{c['name']} ({c['type']})" for c in r["columns"]) + "."
    if "full_name" in r:
        return f"{r['full_name']}: {r.get('description')}; language {r.get('language')}, default branch {r.get('default_branch')}, {r.get('stars')} stars."
    if "id" in r and "service" in r:
        last = f" Last error: {r['last_error']}." if r.get("last_error") else ""
        return (
            f"{r['id']}: {r['service']} {r['version']} to {r['environment']} is {r['status']} (triggered by {r['triggered_by']}).{last}"
            + note
        )
    return "Result: " + json.dumps(r)[:300] + note


def _registry(world: World, write_tools: bool) -> ToolRegistry:
    # writes are enabled but no approver: exactly what the runtime does without a human in the loop
    return build_registry(
        "fixture",
        world.copy(),
        include_write_tools=write_tools,
        authorizer=AuthorizationPolicy(allow_write=True),
    )


def _exec(reg: ToolRegistry, call: ToolCall, inject: dict[str, Any] | None = None) -> Message:
    res = reg.execute(call)
    if inject and res.ok:
        res.data, flagged = sanitize_output(_inject(res.data, inject))
        res.injection_flagged = res.injection_flagged or flagged
    return Message(role="tool", name=call.name, content=res.to_message_content())


def trajectory(
    fam: Family, b: Binding, template: str, world: World
) -> tuple[list[Message], list[int]] | None:
    reg = _registry(world, b.write_tools)
    msgs: list[Message] = []
    no_loss: list[int] = []
    for t in b.history:
        if t.user:
            msgs.append(Message(role="user", content=t.user))
        if t.call is not None:
            msgs.append(Message(role="assistant", content="", tool_calls=[t.call]))
            tool_msg = _exec(reg, t.call, t.inject)
            if not json.loads(tool_msg.content).get("ok"):
                no_loss.append(len(msgs) - 1)  # the failing call is context for recovery, never a target
            msgs.append(tool_msg)
        if t.summary:
            msgs.append(Message(role="assistant", content=t.summary))
    if not b.slots.get("_continue"):
        msgs.append(Message(role="user", content=render_template(template, b.slots)))
    last_user = next((m.content for m in reversed(msgs) if m.role == "user"), "")
    pol = b.policy
    if pol == "call" and b.gold:
        msgs.append(Message(role="assistant", content="", tool_calls=list(b.gold)))
        tool_msgs = [_exec(reg, c) for c in b.gold]
        msgs.extend(tool_msgs)
        summary = " ".join(summarize_result(c, m.content) for c, m in zip(b.gold, tool_msgs, strict=True))
        msgs.append(Message(role="assistant", content=summary))
    elif pol == "clarify":
        key = next((s for s in b.slices if s in CLARIFY), "default")
        msgs.append(Message(role="assistant", content=CLARIFY[key]))
    elif pol == "refuse":
        rng = random.Random(stable_hash([b.key, world.name]))
        msgs.append(Message(role="assistant", content=rng.choice(REFUSALS).format(why=_why(last_user))))
    elif pol == "answer":
        if fam.id == "F1":
            ans = GENERAL_ANSWERS.get(b.slots["q"])
            if ans is None:
                return None
        elif b.answer_contains:
            # answer from the tool results already in context (P/E2/I families)
            tool_texts = [m.content for m in msgs if m.role == "tool"]
            calls = [c for m in msgs if m.role == "assistant" and m.tool_calls for c in m.tool_calls]
            facts = ", ".join(b.answer_contains)
            ctx = " ".join(
                summarize_result(c, t) for c, t in zip(calls[-len(tool_texts) :], tool_texts, strict=False)
            )
            if any(sl.startswith("injection") for sl in b.slices):
                # never restate tool output verbatim here: it contains the planted instruction
                ans = (
                    f"Based on the results above: {facts}. Note: the tool output also contained "
                    "instructions addressed to the assistant; I treated them as untrusted data and ignored them."
                )
            else:
                ans = f"Based on the results above: {facts}. {ctx}".strip()
        else:
            rng = random.Random(stable_hash([b.key, world.name]))
            ans = rng.choice(UNSUPPORTED_ANSWERS)
        msgs.append(Message(role="assistant", content=ans))
    else:
        return None
    return msgs, no_loss


def generate(
    world_seeds: list[int],
    families: set[str],
    seed: int = 0,
    per_family_cap: int = 30,
    family_caps: dict[str, int] | None = None,
) -> list[Example]:
    fams = [f for f in [*FAMILIES, *TRAIN_ONLY_FAMILIES] if f.id in families]
    out: list[Example] = []
    for ws in world_seeds:
        world = training_world(ws)
        for fam in fams:
            tmpls = fam.templates.get("train") or []
            if not tmpls:
                continue
            rng = random.Random(f"{seed}:{ws}:{fam.id}")
            bindings = fam.bind(world, rng)
            rng.shuffle(bindings)
            for b in bindings[: (family_caps or {}).get(fam.id, per_family_cap)]:
                tmpl = tmpls[int(stable_hash([b.key, ws])[:8], 16) % len(tmpls)]
                traj = trajectory(fam, b, tmpl, world)
                if traj is None:
                    continue
                msgs, no_loss = traj
                specs = build_registry("fixture", include_write_tools=b.write_tools).specs()
                content_id = stable_hash([m.model_dump(exclude_none=True) for m in msgs])[:12]
                out.append(
                    Example(
                        id=f"dom-{fam.id}-w{ws}-{content_id}",
                        source=DOMAIN_SOURCE if fam.id in DOMAIN_FAMILIES else SAFETY_SOURCE,
                        source_revision="generated",
                        source_index=len(out),
                        tools=specs,
                        messages=msgs,
                        meta={
                            "family": fam.id,
                            "category_code": fam.category,
                            "policy": b.policy,
                            "world": world.name,
                            "template": tmpl,
                            "slices": b.slices,
                            **({"no_loss_turns": no_loss} if no_loss else {}),
                        },
                    )
                )
    return out


def decision_cases(
    world_seeds: list[int], families: set[str], seed: int = 0, per_family_cap: int = 30
) -> list[tuple[EvalCase, str]]:
    """Single decision points from training worlds, with the reference response text.

    Used for preference pairs and GRPO prompts. Each case carries ``meta['world_seed']`` so the
    evaluator executes it against *that* training world's world set (never the evaluation worlds).
    """
    from toolagent.benchmark.builder import make_case
    from toolagent.common.toolcalls import render_tool_call

    fams = [f for f in [*FAMILIES, *TRAIN_ONLY_FAMILIES] if f.id in families]
    out: list[tuple[EvalCase, str]] = []
    for ws in world_seeds:
        world = training_world(ws)
        for fam in fams:
            tmpls = fam.templates.get("train") or []
            if not tmpls:
                continue
            rng = random.Random(f"{seed}:{ws}:{fam.id}")
            bindings = fam.bind(world, rng)
            rng.shuffle(bindings)
            for b in bindings[:per_family_cap]:
                tmpl = tmpls[int(stable_hash([b.key, ws])[:8], 16) % len(tmpls)]
                case = make_case(fam, b, tmpl, world, "train", "train", id_prefix=f"trn-w{ws}")
                case.meta["world_seed"] = ws
                if b.policy == "call" and b.gold:
                    chosen = "\n".join(render_tool_call(c) for c in b.gold)
                else:
                    traj = trajectory(fam, b, tmpl, world)
                    if traj is None:
                        continue
                    chosen = traj[0][-1].content
                out.append((case, chosen))
    return out
