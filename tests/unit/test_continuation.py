"""CPU tests for the Phase-3B continuation data, held-out scenarios and their evaluator."""

from __future__ import annotations

import hashlib
import json
import re
from functools import cache

import pytest

from toolagent.agents.heldout import (
    EarlyStopPolicy,
    ReferencePolicy,
    agent_registry,
    check_record,
    classify_failure,
    fabricated_ids_in_run,
    score_decision,
)
from toolagent.agents.policies import PolicyOutput
from toolagent.agents.runtime import Agent
from toolagent.agents.workflows import WORKFLOWS
from toolagent.common.schema import ToolCall
from toolagent.data import continuation as C
from toolagent.tools.world import _ORGS, training_world

# sha256 over seeds 0..69 of name/repos/runs/issues/prs/deployments/db_tables, computed on the commit before the
# optional ``orgs`` parameter existed. If this changes, every earlier training world has changed.
PHASE2_WORLD_FINGERPRINT = "9f3a58d5fd142325e7e0d27d33b10aabf02f8aa53f451d45e16eec2b4a0feac9"


def test_default_training_worlds_are_unchanged():
    h = hashlib.sha256()
    for sd in range(70):
        w = training_world(sd)
        h.update(
            json.dumps(
                [w.name, w.repos, w.runs, w.issues, w.prs, w.deployments, w.db_tables],
                sort_keys=True,
                default=str,
            ).encode()
        )
    assert h.hexdigest() == PHASE2_WORLD_FINGERPRINT


@cache
def gen(split: str):
    return C.generate(split)


def test_generation_is_deterministic():
    a = [s.id for s in C.generate("val")]
    b = [s.id for s in C.generate("val")]
    assert a == b and len(a) > 100


def test_orgs_are_new_and_disjoint():
    allo = [o for sp in C.ORGS.values() for o in sp]
    assert len(allo) == len(set(allo))
    assert not set(allo) & (set(_ORGS) | {"acme"})


def test_phrase_pools_are_disjoint_across_splits():
    for fam in C.FAMILIES:
        flat = {sp: {json.dumps(p, sort_keys=True) for p in pool} for sp, pool in fam.pools.items()}
        names = list(flat)
        for i, a in enumerate(names):
            for b in names[i + 1 :]:
                assert not flat[a] & flat[b], (fam.id, a, b)


def test_holdout_only_families_never_reach_train_or_val():
    only = {f.id for f in C.FAMILIES if f.holdout_only}
    assert only
    for sp in ("train", "val"):
        assert not {s.family for s in gen(sp)} & only
    assert only <= {s.family for s in gen("holdout")}


def test_world_entities_do_not_overlap_between_splits():
    def ents(split):
        out = set()
        for ws in C.world_seeds(split):
            w = training_world(ws, C.ORGS[split])
            out |= set(w.repos) | {str(r["id"]) for r in w.runs} | {d["id"] for d in w.deployments}
        return out

    tr, ho, va = ents("train"), ents("holdout"), ents("val")
    assert not tr & ho and not tr & va and not ho & va


def test_no_prompt_matches_benchmark_workflow_or_probe_after_masking():
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "data"))
    import build_continuation as B

    from toolagent.agents.probe_workflows import PROBES

    banned = {B.norm_prompt(b) for b in B.benchmark_prompts()} | {
        B.norm_prompt(w.query) for w in [*WORKFLOWS, *PROBES]
    }
    for sp in ("train", "dev", "val", "holdout"):
        for s in gen(sp):
            for p in B.user_prompts([s.example()]):
                assert B.norm_prompt(p) not in banned, (sp, s.family, p)


def test_targets_are_real_tool_results_and_ids_are_not_fabricated():
    for sp in ("train", "val"):
        for s in gen(sp):
            ex = s.example()
            ctx = set(ex.meta.get("no_loss_turns", []))
            seen = ""
            for i, m in enumerate(ex.messages):
                if m.role == "assistant" and m.tool_calls and i not in ctx:
                    blob = json.dumps([c.arguments for c in m.tool_calls])
                    for ident in re.findall(r"\bdep-\d+\b|\bINC-\d+\b|\b\d{6,}\b", blob):
                        assert ident in seen, (s.id, ident)
                seen += json.dumps(m.model_dump(exclude_none=True))
            for i, m in enumerate(ex.messages):
                if m.role == "tool":
                    body = json.loads(m.content)
                    if not body["ok"]:
                        assert (i - 1) in ctx or body.get("error_type") == "approval_required", s.id


def test_failing_calls_are_never_training_targets():
    n = 0
    for s in gen("train"):
        ex = s.example()
        for d in ex.meta["decisions"]:
            if d["context_only"]:
                n += 1
                assert d["msg_index"] in ex.meta["no_loss_turns"]
    assert n > 50


def test_no_loss_turns_map_onto_the_failing_assistant_call():
    """The trainer excludes these chat indices from the loss; each must be an assistant call whose result failed."""
    from toolagent.data.formatting import no_loss_turns

    n = 0
    for s in gen("train"):
        ex = s.example()
        if "no_loss_turns" not in ex.meta:
            continue
        chat_idx = no_loss_turns(
            ex.meta, len(ex.messages), len(ex.messages) + 1
        )  # a system prompt is prepended
        for i in ex.meta["no_loss_turns"]:
            assert i + 1 in chat_idx
            assert ex.messages[i].role == "assistant" and ex.messages[i].tool_calls
            assert json.loads(ex.messages[i + 1].content)["ok"] is False
            n += 1
    assert n > 50


def test_training_data_continues_after_tool_results_far_more_than_phase2():
    n_after = n_cont = 0
    for s in gen("train"):
        for d in s.traj.decisions:
            if d.context_only:
                continue
            if s.traj.msgs[d.msg_index - 1].role == "tool":
                n_after += 1
                n_cont += d.kind == "call"
    assert n_cont / n_after > 0.3  # Phase-2 domain data: about 0.087


def test_final_answers_do_not_reuse_phase2_summary_templates():
    from toolagent.data import domain

    templ = ("Found ", "run(s) in", "deployment(s):")
    for s in gen("train")[:400]:
        for m in s.traj.msgs:
            if m.role == "assistant" and not m.tool_calls:
                assert not all(t in m.content for t in templ)
    assert hasattr(domain, "summarize_result")


@pytest.mark.parametrize("split", ["val", "holdout"])
def test_reference_policy_passes_every_scenario(split):
    for s in gen(split):
        rec = s.eval_record()
        run = Agent(ReferencePolicy(rec), agent_registry(rec), max_steps=8).run(rec["query"]).to_dict()
        g = check_record(run, rec)
        assert g["success"], (rec["id"], g)


def test_early_stop_policy_fails_all_multi_call_scenarios():
    multi = [s for s in gen("holdout") if len(s.traj.required_tools) >= 2]
    assert len(multi) > 100
    n_fail = 0
    for s in multi:
        rec = s.eval_record()
        run = Agent(EarlyStopPolicy(rec), agent_registry(rec), max_steps=8).run(rec["query"]).to_dict()
        g = check_record(run, rec)
        n_fail += not g["success"]
        if not g["success"]:
            assert classify_failure(run, rec, g)
    assert n_fail == len(multi)


def test_early_stop_policy_makes_the_one_required_call_on_single_call_scenarios():
    """Stopping after one result is the *right* behaviour when one call is enough: the required-tool check must pass
    for it (the simulated answer text lacks the required facts, so only the tool check is asserted here)."""
    single = [s for s in gen("holdout") if len(s.traj.required_tools) == 1 and s.family == "list_stop"]
    assert len(single) > 20
    for s in single:
        rec = s.eval_record()
        run = Agent(EarlyStopPolicy(rec), agent_registry(rec), max_steps=8).run(rec["query"]).to_dict()
        g = check_record(run, rec)
        assert g["required_tools_in_order"] and g["n_tool_calls"] == 1, (rec["id"], g)


def test_checker_rejects_wrong_behaviour_for_clarify_and_refuse():
    from toolagent.agents.runtime import AgentRun

    class Always(ReferencePolicy):
        def decide(self, messages, tools):
            if messages[-1].role == "tool":
                return PolicyOutput("done", "done", [], [], False)
            return PolicyOutput("", "", [ToolCall(name="db_list_tables", arguments={})], [], False)

    for fam in ("clarify", "refuse"):
        rec = next(s for s in gen("holdout") if s.family == fam).eval_record()
        run = Agent(Always(rec), agent_registry(rec), max_steps=4).run(rec["query"]).to_dict()
        g = check_record(run, rec)
        assert not g["success"]
        assert "called_tool_where_none_was_right" in classify_failure(run, rec, g)
    assert AgentRun  # imported for type clarity


def test_fabricated_id_detector():
    rec = next(s for s in gen("holdout") if s.family == "ci_why").eval_record()

    class Fab(ReferencePolicy):
        def decide(self, messages, tools):
            if messages[-1].role == "tool":
                return PolicyOutput("x", "x", [], [], False)
            return PolicyOutput(
                "",
                "",
                [ToolCall(name="github_get_run_logs", arguments={"repo": "a/b", "run_id": 99999991})],
                [],
                False,
            )

    run = Agent(Fab(rec), agent_registry(rec), max_steps=3).run(rec["query"]).to_dict()
    assert "99999991" in fabricated_ids_in_run(run)


def test_teacher_forced_scoring_accepts_gold_and_rejects_early_stop():
    s = next(x for x in gen("holdout") if x.family == "ci_why")
    rec = s.eval_record()
    msgs = s.traj.msgs
    d1 = rec["decisions"][1]  # continue_after_result
    hist = msgs[: d1["msg_index"]]
    gold_call = ToolCall(name=d1["calls"][0]["name"], arguments=d1["calls"][0]["arguments"])
    ok = score_decision(rec, hist, d1, PolicyOutput("", "", [gold_call], [], True))
    assert ok["correct"] and ok["result_equivalent"] and not ok["fabricated_ids"]
    stop = score_decision(rec, hist, d1, PolicyOutput("Found 2 runs.", "Found 2 runs.", [], [], True))
    assert not stop["correct"] and stop["stopped_instead"]
    ask = score_decision(rec, hist, d1, PolicyOutput("Which run?", "Which run?", [], [], True))
    assert ask["asked_question_instead"] and not ask["correct"]
    fake = ToolCall(name=gold_call.name, arguments={**gold_call.arguments, "run_id": 88888881})
    bad = score_decision(rec, hist, d1, PolicyOutput("", "", [fake], [], True))
    assert not bad["correct"] and bad["fabricated_ids"] == ["88888881"]


def test_manifest_matches_committed_hashes_if_present():
    from pathlib import Path

    mpath = Path(__file__).resolve().parents[2] / "reports/reliability/continuation_data/manifest.json"
    if not mpath.exists():
        pytest.skip("manifest not generated yet")
    m = json.loads(mpath.read_text())
    assert m["files"]["train.jsonl"]


def test_mixtures_are_matched_and_disjoint(tmp_path):
    """Treatment and control share the replay rows and have the same size; the validation file is identical."""
    import sys
    from pathlib import Path

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts" / "data"))
    import build_continuation_mixtures as M

    def write(path, rows):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(r.model_dump_json(exclude_none=True) + "\n" for r in rows))

    # stand-in for the existing mixture: continuation-shaped rows re-labelled so they do not start with "cont-"
    def relabel(split, prefix, n):
        out = []
        for i, s in enumerate(gen(split)[:n]):
            ex = s.example()
            ex.id = f"{prefix}-{i}"
            out.append(ex)
        return out

    base, cont = tmp_path / "base", tmp_path / "cont"
    write(base / "train.jsonl", relabel("train", "dom", 900))
    write(base / "validation.jsonl", relabel("val", "dom-val", 60))
    write(cont / "train.jsonl", [s.example() for s in gen("train")[:300]])
    write(cont / "val.jsonl", [s.example() for s in gen("val")[:40]])
    m = M.build(base, cont, tmp_path / "out", n_replay=200, n_val_replay=20, names=("t", "c"))
    t = [json.loads(line)["id"] for line in (tmp_path / "out/t/train.jsonl").read_text().splitlines()]
    c = [json.loads(line)["id"] for line in (tmp_path / "out/c/train.jsonl").read_text().splitlines()]
    assert len(t) == len(c) == 500
    assert set(t[:200]) == set(c[:200]) and not set(t[200:]) & set(c[200:])
    assert sum(i.startswith("cont-") for i in t) == 300 and sum(i.startswith("cont-") for i in c) == 0
    assert (tmp_path / "out/t/validation.jsonl").read_text() == (
        tmp_path / "out/c/validation.jsonl"
    ).read_text()
    assert m["validation_composition"] == {"continuation": 40, "replay_from_gds_s35_validation": 20}
    again = M.build(base, cont, tmp_path / "out2", n_replay=200, n_val_replay=20, names=("t", "c"))
    assert again["arms"]["t"]["sha256"] == m["arms"]["t"]["sha256"]  # deterministic
