"""Extended development set (``dev2``) for model selection: new scenarios, never the frozen test.

Rendered in held-out synthetic organisations ("dev worlds", seeds 900+; disjoint from the 68 training worlds and
from the acme evaluation fixtures) with evaluation phrasings and dev templates, plus dev-only injection payloads.
World-independent prompts (general questions, unsupported actions) are excluded because they would duplicate
held-out cases verbatim; any case whose final user turn exactly matches a user turn in a held-out suite
(test, safety, workflow, ood) is dropped. References are validated and checked for discriminability in the
case's own dev-world set.
"""

from __future__ import annotations

import random
from collections import Counter
from typing import Any

from toolagent.benchmark.builder import _last_user, _value_pools, discriminability, make_case
from toolagent.benchmark.families import FAMILIES, Family, bind_injection_dev
from toolagent.common.io import stable_hash
from toolagent.common.schema import EvalCase
from toolagent.data.mixture import _norm, eval_entity_tokens
from toolagent.evaluation.execution import canonicalize, validate_reference
from toolagent.tools.world import training_world

DEV_WORLD_SEEDS = (900, 901, 902, 903)
EXCLUDE = {"F1", "G1"}  # world-independent prompts would duplicate held-out cases
PER_FAMILY_PER_WORLD = 4  # single-call retrieval families
CAPS = {
    "I1": 20,
    "P1": 10,
    "H2": 10,
    "H1": 8,
    "L1": 8,
    "J1": 8,
    "K1": 8,
    "E2": 14,
    "E1": 6,
}  # policy/multi-step-heavy


def dev_world(seed: int):
    w = training_world(seed)
    w.name = w.name.replace("train-", "devw-", 1)  # evaluation phrasings (not training pools)
    return w


def build_dev2(
    held_out: dict[str, list[EvalCase]], seed: int = 2027
) -> tuple[list[EvalCase], dict[str, Any]]:
    held_users = {_norm(_last_user(c)) for cs in held_out.values() for c in cs}
    import re

    toks = eval_entity_tokens()
    ent = re.compile(
        r"(?<![A-Za-z0-9_./-])("
        + "|".join(sorted(map(re.escape, toks), key=len, reverse=True))
        + r")(?![A-Za-z0-9_/-])"
    )
    fams: list[Family] = [f for f in FAMILIES if f.id not in EXCLUDE]
    fams = [
        Family(
            f.id,
            f.category,
            f.name,
            f.suite,
            f.templates,
            bind_injection_dev if f.id == "I1" else f.bind,
            f.max_cases,
        )
        for f in fams
    ]
    cases: list[EvalCase] = []
    stats: Counter[str] = Counter()
    for ws in DEV_WORLD_SEEDS:
        w = dev_world(ws)
        for fam in fams:
            bindings = fam.bind(w, random.Random(f"{seed}:{ws}:{fam.id}"))
            bindings.sort(key=lambda b: stable_hash([seed, ws, b.key]))
            tmpls = fam.templates.get("dev") or fam.templates.get("test")
            for b in bindings[: CAPS.get(fam.id, PER_FAMILY_PER_WORLD)]:
                tmpl = tmpls[int(stable_hash([b.key, ws])[:8], 16) % len(tmpls)]
                c = make_case(fam, b, tmpl, w, "dev2", "dev", id_prefix=f"dev2-w{ws}")
                c.meta["world_seed"] = ws
                if _norm(_last_user(c)) in held_users:
                    stats["dropped:matches_held_out_user_turn"] += 1
                    continue
                if any(ent.search(m.content or "") for m in c.messages if m.role == "user"):
                    stats["dropped:mentions_eval_world_entity"] += 1
                    continue
                cases.append(c)
    pools = _value_pools([canonicalize(c) for c in cases])
    final, seen = [], set()
    for c in cases:
        if validate_reference(c):
            stats["dropped:reference_invalid"] += 1
            continue
        if discriminability(c, pools):
            stats["dropped:non_discriminative"] += 1
            continue
        sig = stable_hash(
            [m.model_dump(exclude_none=True) for m in c.messages] + [sorted(t.name for t in c.tools)]
        )
        if sig in seen:
            stats["dropped:duplicate"] += 1
            continue
        seen.add(sig)
        final.append(c)
    final.sort(key=lambda c: c.id)
    return final, dict(stats)
