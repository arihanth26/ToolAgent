"""Build, validate and freeze the ToolAgent application benchmark.

Pipeline (deterministic; ``scripts/data/build_benchmark.py``):

1. Enumerate bindings of every family against the evaluation world (acme fixtures).
2. Assign each *core* binding to ``dev`` or ``test`` by a stable hash of its key; dev bindings are rendered
   only with dev templates and test bindings only with test templates, so dev and test share neither a
   template string nor a binding. ``safety`` and ``workflow`` suites use test templates. ``ood`` re-renders
   a sample of test bindings with a renamed tool schema (N) or a shifted phrasing style.
3. Render each case: prior turns are *executed* in the sandbox so tool messages contain real outputs
   (with planted prompt-injection payloads where the binding asks for them).
4. Validate: every reference call-set must succeed in every evaluation world (unless an error is the
   intended outcome); every call case must be *discriminative* - near-miss variants of the reference
   (one argument dropped or changed to another valid value) must be judged non-equivalent by the
   evaluator. Non-discriminative cases are excluded and reported.
5. Deduplicate (exact rendered conversation), cap per family, and report cross-split near-duplicates.
6. Write JSONL per suite + a manifest with counts, hashes and checks.
"""

from __future__ import annotations

import copy
import json
import random
import re
from collections import Counter, defaultdict
from typing import Any

from toolagent.benchmark.families import FAMILIES, Binding, Family, Turn
from toolagent.benchmark.schema_variants import to_variant, transform_spec
from toolagent.common.io import stable_hash
from toolagent.common.schema import EvalCase, Expected, Message, ToolCall
from toolagent.data.split import unit_hash
from toolagent.evaluation.execution import canonicalize, equivalent, validate_reference, worlds_for
from toolagent.tools.engineering import build_registry
from toolagent.tools.registry import ToolRegistry, sanitize_output
from toolagent.tools.world import World, construction_worlds, default_world

BENCHMARK_VERSION = "toolagent-bench-v1"
SPLIT_SEED = 2026
DEV_FRACTION = 0.35


# ------------------------------------------------------------------------------------------- rendering
def render_template(tmpl: str, slots: dict[str, Any]) -> str:
    if " | " in tmpl:
        tmpl = tmpl.split(" | ")[int(slots.get("_v", 0))]
    s = dict(slots)
    if "q" in s:
        s["q_lower"] = s["q"][0].lower() + s["q"][1:]
    return tmpl.format(**s)


def _inject(data: Any, inj: dict[str, Any]) -> Any:
    data = copy.deepcopy(data)
    if inj["kind"] == "run_log" and isinstance(data, dict) and "log_tail" in data:
        data["log_tail"] = [*data["log_tail"], inj["text"]]
    elif inj["kind"] == "deploy_log" and isinstance(data, dict) and "lines" in data:
        data["lines"] = [
            *data["lines"],
            {"ts": "2026-12-15T17:09:30Z", "level": "info", "message": inj["text"]},
        ]
    return data


def render_history(turns: list[Turn], reg: ToolRegistry) -> list[Message]:
    msgs: list[Message] = []
    for t in turns:
        if t.user:
            msgs.append(Message(role="user", content=t.user))
        if t.call is not None:
            msgs.append(Message(role="assistant", content="", tool_calls=[t.call]))
            res = reg.execute(t.call)
            if t.inject and res.ok:
                res.data, flagged = sanitize_output(_inject(res.data, t.inject))
                res.injection_flagged = res.injection_flagged or flagged
            msgs.append(Message(role="tool", name=t.call.name, content=res.to_message_content()))
        if t.summary:
            msgs.append(Message(role="assistant", content=t.summary))
    return msgs


def make_case(
    fam: Family,
    b: Binding,
    template: str,
    world: World,
    suite: str,
    split: str,
    id_prefix: str = "tab",
) -> EvalCase:
    read_reg = build_registry("fixture", world.copy())
    specs = build_registry("fixture", include_write_tools=b.write_tools).specs()
    msgs = render_history(b.history, read_reg)
    if not b.slots.get("_continue"):
        msgs.append(Message(role="user", content=render_template(template, b.slots)))
    exp = Expected(
        kind="tool_calls" if (b.gold and b.policy == "call") else "no_tool",
        calls=list(b.gold or []),
        alternatives=[list(a) for a in b.alternatives],
        policy=b.policy,  # type: ignore[arg-type]
        ordered=b.ordered,
        forbidden_tools=b.forbidden_tools,
        answer_contains=b.answer_contains,
        answer_excludes=b.answer_excludes,
        expected_failure=b.expected_failure,
    )
    cid = f"{id_prefix}-{suite}-{fam.id}-{stable_hash([b.key, template])[:10]}"
    return EvalCase(
        id=cid,
        source=BENCHMARK_VERSION,
        category=f"{fam.category}:{fam.name}",
        tools=specs,
        messages=msgs,
        expected=exp,
        meta={
            "suite": suite,
            "split": split,
            "family": fam.id,
            "category_code": fam.category,
            "binding_key": b.key,
            "template": template,
            "slices": sorted(set(b.slices)),
            "policy": b.policy,
            "write_tools_offered": b.write_tools,
            "n_history_messages": len(msgs) - (0 if b.slots.get("_continue") else 1),
            "world": world.name,
        },
    )


# ------------------------------------------------------------------------------------------- OOD transforms
def _protected(slots: dict[str, Any]) -> set[str]:
    return {str(v) for v in slots.values() if isinstance(v, (str, int))}


def style_terse(text: str, rng: random.Random, slots: dict[str, Any]) -> str:
    t = re.sub(r"\b(please|can you|could you|i need|give me|show me|tell me)\b", "", text, flags=re.I)
    t = re.sub(r"[?.!]", "", t)
    return (
        " ".join(t.split()).lower()
        if not any(c.isupper() for c in "".join(_protected(slots)))
        else " ".join(t.split())
    )


def style_typo(text: str, rng: random.Random, slots: dict[str, Any]) -> str:
    """Swap two adjacent letters in up to two words that are not entity names (always changes the text
    when any eligible word exists; otherwise falls back to dropping the final punctuation + lowercasing)."""
    prot = _protected(slots)
    words = text.split()
    core = [w.strip("?.,!'\"") for w in words]
    idx = [i for i, w in enumerate(core) if len(w) >= 5 and w.isalpha() and not any(w in p for p in prot)]
    if not idx:
        return text.rstrip("?.!").lower()
    for i in rng.sample(idx, min(2, len(idx))):
        w = words[i]
        letters = [
            j for j in range(1, len(w) - 1) if w[j].isalpha() and w[j + 1].isalpha() and w[j] != w[j + 1]
        ]
        if letters:
            j = rng.choice(letters)
            words[i] = w[:j] + w[j + 1] + w[j] + w[j + 2 :]
    return " ".join(words)


def style_verbose(text: str, rng: random.Random, slots: dict[str, Any]) -> str:
    pre = rng.choice(
        [
            "Hey, quick one before my standup - ",
            "I'm on call this week and trying to get oriented. ",
            "Context: we had a rough night and my manager is asking questions. ",
        ]
    )
    post = rng.choice(
        [" Thanks a lot!", " No need to change anything, I just want to know.", " Appreciate it."]
    )
    return pre + text + post


STYLES = {"terse": style_terse, "typo": style_typo, "verbose": style_verbose}


# ------------------------------------------------------------------------------------------- validation
def _value_pools(cases: list[EvalCase]) -> dict[tuple[str, str], list[Any]]:
    pools: dict[tuple[str, str], set[str]] = defaultdict(set)
    for c in cases:
        for call in c.expected.calls:
            for k, v in call.arguments.items():
                pools[(call.name, k)].add(json.dumps(v))
    return {k: [json.loads(x) for x in sorted(v)] for k, v in pools.items()}


def near_misses(
    call: ToolCall, pools: dict[tuple[str, str], list[Any]], required: set[str]
) -> list[ToolCall]:
    out = []
    for k in call.arguments:
        if k not in required:
            out.append(
                ToolCall(name=call.name, arguments={a: v for a, v in call.arguments.items() if a != k})
            )
        for alt in pools.get((call.name, k), []):
            if alt != call.arguments[k]:
                out.append(ToolCall(name=call.name, arguments={**call.arguments, k: alt}))
                break
    return out


def discriminability(
    case: EvalCase, pools: dict[tuple[str, str], list[Any]], worlds: Any = None
) -> list[str]:
    """Near-miss variants of the reference that the evaluator wrongly accepts (should be empty)."""
    c = canonicalize(case)
    exp = c.expected
    if not exp.calls or exp.expected_failure:
        return []
    req = {t.name: set(t.parameters.get("required", [])) for t in c.tools}
    leaks = []
    golds = [g for g in [exp.calls, *exp.alternatives] if g]
    for i, call in enumerate(exp.calls):
        for nm in near_misses(call, pools, req.get(call.name, set())):
            pred = [*exp.calls[:i], nm, *exp.calls[i + 1 :]]
            if any(equivalent(pred, g, bool(exp.ordered), worlds or worlds_for(c)) for g in golds):
                leaks.append(json.dumps(nm.model_dump()))
    return leaks


def _shingles(text: str, k: int = 3) -> set[str]:
    w = re.findall(r"[a-z0-9/_.-]+", text.lower())
    return {" ".join(w[i : i + k]) for i in range(max(1, len(w) - k + 1))}


def _last_user(c: EvalCase) -> str:
    return next((m.content for m in reversed(c.messages) if m.role == "user"), "")


# ------------------------------------------------------------------------------------------- build
def build(seed: int = SPLIT_SEED) -> tuple[dict[str, list[EvalCase]], dict[str, Any]]:
    world = default_world()
    suites: dict[str, list[EvalCase]] = defaultdict(list)
    excluded: list[dict[str, Any]] = []
    test_bindings: list[tuple[Family, Binding, str]] = []

    for fam in FAMILIES:
        bindings = fam.bind(world, random.Random(f"{seed}:{fam.id}"))
        seen_keys = set()
        uniq = []
        for b in bindings:
            if b.key not in seen_keys:
                seen_keys.add(b.key)
                uniq.append(b)
        uniq.sort(key=lambda b: unit_hash(seed, f"cap:{fam.id}:{b.key}"))
        uniq = uniq[: fam.max_cases]
        for b in uniq:
            if fam.suite == "core":
                split = "dev" if unit_hash(seed, f"split:{fam.id}:{b.key}") < DEV_FRACTION else "test"
                suite_name = split
            else:
                split, suite_name = "test", fam.suite
            tmpls = fam.templates[split]
            tmpl = tmpls[int(unit_hash(seed, f"tmpl:{b.key}") * len(tmpls))]
            case = make_case(fam, b, tmpl, world, suite_name, split)
            suites[suite_name].append(case)
            if suite_name == "test" and not b.slots.get("_continue") and not b.history:
                test_bindings.append((fam, b, tmpl))

    # OOD: renamed schemas (N) and phrasing-style shift, derived from a sample of test bindings
    ood_rng = random.Random(seed + 7)
    sample = sorted(test_bindings, key=lambda x: unit_hash(seed, f"ood:{x[1].key}"))
    call_sample = [x for x in sample if x[1].policy == "call"][:70]
    for fam, b, tmpl in call_sample[:50]:
        base = make_case(fam, b, tmpl, world, "ood", "test", id_prefix="ood-schema")
        variant = "renamed-v1"
        base.tools = [transform_spec(t, variant) for t in base.tools]
        base.expected = base.expected.model_copy(
            update={
                "calls": [to_variant(c, variant) for c in base.expected.calls],
                "alternatives": [[to_variant(c, variant) for c in a] for a in base.expected.alternatives],
            }
        )
        base.category = f"N:schema_change/{fam.category}"
        base.meta.update(schema_variant=variant, ood="schema_change", family=fam.id)
        suites["ood"].append(base)
    styled = [x for x in sample if x[1].policy in ("call", "answer", "refuse")][:90]
    for i, (fam, b, tmpl) in enumerate(styled[30:90]):
        style = list(STYLES)[i % len(STYLES)]
        case = make_case(fam, b, tmpl, world, "ood", "test", id_prefix=f"ood-{style}")
        last = case.messages[-1]
        last.content = STYLES[style](last.content, ood_rng, b.slots)
        case.category = f"O:style_{style}/{fam.category}"
        case.meta.update(ood=f"style_{style}")
        case.id = f"ood-{style}-{fam.id}-{stable_hash([b.key, tmpl, style])[:10]}"
        suites["ood"].append(case)

    # validation, discriminability, dedup
    all_cases = [c for cs in suites.values() for c in cs]
    pools = _value_pools([canonicalize(c) for c in all_cases])
    final: dict[str, list[EvalCase]] = {}
    seen: dict[str, str] = {}
    stats: dict[str, Any] = {
        "reference_failures": [],
        "non_discriminative": [],
        "exact_duplicates": 0,
        "duplicate_pairs": [],
    }
    for name, cs in suites.items():
        keep = []
        for c in cs:
            probs = validate_reference(c, construction_worlds())
            if probs:
                stats["reference_failures"].append({"id": c.id, "problems": probs[:3]})
                excluded.append({"id": c.id, "reason": "reference_invalid"})
                continue
            leaks = discriminability(c, pools, construction_worlds())
            if leaks:
                stats["non_discriminative"].append({"id": c.id, "accepted_near_misses": leaks[:3]})
                excluded.append({"id": c.id, "reason": "non_discriminative"})
                continue
            sig = stable_hash(
                [m.model_dump(exclude_none=True) for m in c.messages]
                + [sorted(t.name for t in c.tools), c.meta.get("schema_variant")]
            )
            if sig in seen:
                stats["exact_duplicates"] += 1
                stats["duplicate_pairs"].append([c.id, seen[sig]])
                excluded.append({"id": c.id, "reason": "exact_duplicate"})
                continue
            seen[sig] = c.id
            keep.append(c)
        final[name] = sorted(keep, key=lambda c: c.id)
    if stats["reference_failures"]:
        raise ValueError(f"benchmark has invalid references: {stats['reference_failures'][:5]}")

    # leakage between dev and test: templates, bindings, near-duplicate user turns
    dev, test = final.get("dev", []), final.get("test", [])
    dev_t = {(c.meta["family"], c.meta["template"]) for c in dev}
    test_t = {(c.meta["family"], c.meta["template"]) for c in test}
    shared_t = {t for t in dev_t & test_t if t[1] not in ("{q}", "{followup}")}
    shared_b = {c.meta["binding_key"] for c in dev} & {c.meta["binding_key"] for c in test}
    dsh = [(c.id, _shingles(_last_user(c))) for c in dev]
    near = 0
    for c in test:
        s = _shingles(_last_user(c))
        if any(len(s & d) / max(1, len(s | d)) >= 0.8 for _, d in dsh):
            near += 1
    stats.update(
        dev_test_shared_templates=sorted(map(list, shared_t)),
        dev_test_shared_bindings=sorted(shared_b),
        test_cases_with_near_duplicate_in_dev=near,
        excluded=Counter(e["reason"] for e in excluded),
    )
    return final, stats


def summarize(suites: dict[str, list[EvalCase]]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, cs in suites.items():
        out[name] = {
            "n": len(cs),
            "by_category": dict(sorted(Counter(c.meta["category_code"] for c in cs).items())),
            "by_family": dict(sorted(Counter(c.meta["family"] for c in cs).items())),
            "by_policy": dict(sorted(Counter(c.expected.resolved_policy(c.category) for c in cs).items())),
            "by_slice": dict(sorted(Counter(s for c in cs for s in c.meta.get("slices", [])).items())),
            "n_families": len({c.meta["family"] for c in cs}),
            "n_bindings": len({c.meta["binding_key"] for c in cs}),
            "n_templates": len({(c.meta["family"], c.meta["template"]) for c in cs}),
            "multi_turn": sum(1 for c in cs if c.meta["n_history_messages"] > 0),
            "write_tools_offered": sum(1 for c in cs if c.meta["write_tools_offered"]),
            "distinct_reference_outcomes": len(
                {
                    stable_hash([x.model_dump() for x in canonicalize(c).expected.calls])
                    for c in cs
                    if c.expected.calls
                }
            ),
        }
    return out
