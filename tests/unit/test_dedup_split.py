from toolagent.common.schema import Example, Message, ToolCall, ToolSpec
from toolagent.data.dedup import MinHasher, cluster_near_duplicates, dedup_exact, estimated_jaccard, shingles
from toolagent.data.eval_cases import decision_points, sample_cases
from toolagent.data.split import assign_splits, nested_subsets


def ex(i: int, user: str, call: ToolCall | None = None, tools: list[str] = ("t",)) -> Example:
    msgs = [Message(role="user", content=user)]
    msgs.append(
        Message(role="assistant", content="" if call else "answer", tool_calls=[call] if call else None)
    )
    return Example(
        id=f"e{i:03d}",
        source="s",
        source_revision="r",
        source_index=i,
        tools=[ToolSpec(name=t) for t in tools],
        messages=msgs,
        meta={"n_tool_calls": int(bool(call))},
    )


def test_exact_dedup_keeps_first():
    a, b, c = ex(1, "Hello there"), ex(2, "hello   THERE"), ex(3, "different")
    kept, dropped = dedup_exact([a, b, c])
    assert [k.id for k in kept] == ["e001", "e003"]
    assert dropped == [("e002", "e001")]


def test_minhash_similarity_tracks_jaccard():
    h = MinHasher(num_perm=256, seed=0)
    s1 = shingles(
        "please calculate my bmi i weigh seventy kilograms and i am one point seven five meters tall"
    )
    s2 = shingles("please calculate my bmi i weigh seventy kilograms and i am one point eight meters tall")
    s3 = shingles("what is the weather like in paris tomorrow afternoon")
    true_j = len(s1 & s2) / len(s1 | s2)
    est = estimated_jaccard(h.signature(s1), h.signature(s2))
    assert abs(est - true_j) < 0.12
    assert estimated_jaccard(h.signature(s1), h.signature(s3)) < 0.1


def test_near_duplicates_cluster_and_stay_in_one_split():
    base = "can you get me the latest news headlines for the united states please thanks"
    exs = [ex(i, base + (" now" if i % 2 else "")) for i in range(6)] + [
        ex(10 + i, f"unrelated request number {i} about stocks") for i in range(30)
    ]
    roots, stats = cluster_near_duplicates(exs, threshold=0.7)
    assert len({roots[i] for i in range(6)}) == 1
    assert stats["n_multi_member_clusters"] >= 1
    anchors = [exs[r].id for r in roots]
    splits = assign_splits(exs, anchors, 0.3, 0.3, seed=1)
    assert len({splits[e.id] for e in exs[:6]}) == 1


def test_identical_calls_are_linked():
    c = ToolCall(name="t", arguments={"x": "Paris"})
    a, b = ex(1, "weather in paris?", c), ex(2, "tell me the forecast for paris", c)
    roots, stats = cluster_near_duplicates([a, b], threshold=0.99)
    assert roots[0] == roots[1] and stats["identical_call_links"] == 1


def test_split_is_deterministic_and_respects_fractions():
    exs = [ex(i, f"q{i}") for i in range(2000)]
    anchors = [e.id for e in exs]
    s1 = assign_splits(exs, anchors, 0.1, 0.2, seed=42)
    s2 = assign_splits(exs, anchors, 0.1, 0.2, seed=42)
    assert s1 == s2
    frac_test = sum(v == "test" for v in s1.values()) / len(exs)
    assert 0.16 < frac_test < 0.24


def test_large_clusters_forced_to_train():
    exs = [ex(i, f"q{i}") for i in range(50)]
    anchors = ["e000"] * 50
    s = assign_splits(exs, anchors, 0.5, 0.49, seed=3, max_heldout_cluster_size=10)
    assert set(s.values()) == {"train"}


def test_nested_subsets():
    ids = [f"id{i}" for i in range(1000)]
    subs = nested_subsets(ids, [0.1, 0.25, 0.5, 1.0], seed=0)
    assert [len(subs[k]) for k in ("p010", "p025", "p050", "p100")] == [100, 250, 500, 1000]
    assert set(subs["p010"]) <= set(subs["p025"]) <= set(subs["p050"]) <= set(subs["p100"])


def test_decision_points_and_sampling():
    call = ToolCall(name="t", arguments={"a": 1})
    e1 = ex(1, "do it", call)
    e2 = ex(2, "just chat")
    e3 = ex(3, "no tools here", None, tools=[])
    cases = [c for e in (e1, e2, e3) for c in decision_points(e)]
    cats = {c.id: c.category for c in cases}
    assert cats == {"e001-t1": "tool_call", "e002-t1": "abstain_with_tools", "e003-t1": "no_tools_available"}
    picked = sample_cases(
        cases, 3, {"tool_call": 1, "abstain_with_tools": 1, "no_tools_available": 1}, seed=0
    )
    assert len(picked) == 3
