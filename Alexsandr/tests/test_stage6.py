from types import SimpleNamespace

import pytest

from src.stage6_analysis import coverage, evaluate, order_diagnostics
from src.stage6_core import Cache, Pool, PromptData, normalize, parse_ranking, permute, rerank
from src.stage6_inference import listwise, point_ranks, pointwise


@pytest.fixture
def sample():
    items = [f"ISIN{i:02}" for i in range(24)]
    return SimpleNamespace(
        cutoff="2021-04-30",
        items=items,
        users=["secret1", "secret2"],
        assets={i: {"assetName": f"Asset {i[-2:]}", "timestamp": "2021-04-29"} for i in items},
        events={
            "secret1": [("2021-04-29", items[0], "Buy"), ("2021-04-29", items[1], "Sell")],
            "secret2": [("2021-04-27", items[2], "Buy")],
        },
        history={"secret1": {items[0]: 1}, "secret2": {items[2]: 1}},
        truth={"secret1": {items[0], items[23]}},
    )


def test_temporal_history_and_input_permutation(sample):
    pool = Pool(sample.items[:20], range(20, 0, -1))
    inputs = PromptData(sample)
    prompt, ids = inputs.list_prompt(pool, "secret1", "H2", "I2")
    assert "secret1" not in prompt
    assert "Asset 23" not in prompt
    assert "missing" in prompt
    assert "2021-04-29" in inputs.history("secret1")
    assert len(inputs.history("secret1")["2021-04-29"]) == 2
    sample.truth.clear()
    sample.events["secret1"].append(("2021-04-30", sample.items[9], "Buy"))
    assert PromptData(sample).list_prompt(pool, "secret1", "H2", "I2") == (prompt, ids)
    reversed_prompt, reversed_ids = inputs.list_prompt(
        pool, "secret1", "H2", "I2", permute(pool, "secret1", "reverse")
    )
    assert reversed_prompt != prompt
    assert reversed_ids == ids
    assert permute(pool, "secret1", 42) == permute(pool, "secret1", 42)
    assert set(permute(pool, "secret1", 42)) == set(pool)
    no_history, _ = inputs.list_prompt(pool, None, "H2", "I2")
    assert "days_since_buy" not in no_history
    assert inputs.document("secret2", pool[0], "I2")["days_since_buy"] is None
    assert inputs.document("secret1", pool[0], "I2")["days_since_buy"] == 1


def test_market_buy_counts_use_the_full_population_and_exclude_cutoff(sample):
    a, b = sample.items[:2]
    sample.events["outside-cohort"] = [
        ("2021-03-30", a, "Buy"),
        ("2021-03-31", a, "Buy"),
        ("2021-04-29", a, "Sell"),
        ("2021-04-30", a, "Buy"),
        ("2021-04-30", b, "Buy"),
    ]
    prompts = PromptData(sample)
    assert prompts.document(None, a, "I2")["recent_market_buys"] == 2
    assert prompts.document(None, b, "I2")["recent_market_buys"] == 0


@pytest.mark.parametrize(
    "raw",
    [
        "",
        '{"ranking": ["A02"',
        '{"ranking": ["A02","A02"]}',
        '{"ranking":["A05","A01"]}',
        '{"ranking":["A02"]}',
        '<think>ignore</think>{"ranking":["A02","A01"]}',
        'Example {"ranking":["A02","A01"]}',
    ],
)
def test_bad_ranking(raw):
    with pytest.raises(ValueError):
        parse_ranking(raw, {"A01": "first", "A02": "second"}, 2)


def test_listwise_repair():
    ids = {"A01": "first", "A02": "second", "A03": "third"}
    raw = '~~~json\n{"ranking":["A02","A01"]}\n~~~'.replace("~~~", chr(96) * 3)
    assert parse_ranking(raw, ids, 2) == (["second", "first", "third"], ["second", "first"], True)
    full, parsed, repair = parse_ranking('{"ranking":["A02","A99","A02"]}', ids, 2, partial=True)
    assert full == ["second", "first", "third"]
    assert parsed == ["second"]
    assert repair


@pytest.mark.parametrize("method", ["minmax", "rank", "rrf"])
def test_fusion(method):
    pool = Pool(["a", "b", "c"], [3, 2, 1])
    raw = {"a": 0.1, "b": 0.5, "c": 0.9}
    assert rerank(pool, raw, 0, method) == pool
    assert rerank(pool, raw, 1, method) == ["c", "b", "a"]
    assert rerank(pool, {"a": 0.5}, 0.3, method) == pool
    assert rerank(pool, dict.fromkeys(pool, 0.5), 1, method) == pool
    assert list(normalize([2, 2], method)) == [0.5, 0.5]


class MockBackend:
    device = "cpu"
    torch = SimpleNamespace(cuda=SimpleNamespace(OutOfMemoryError=MemoryError))

    def __init__(self):
        self.identity = {"repo": "test backend", "revision": "test-a"}
        self.pair_calls = self.generations = 0

    def point(self, instruction, pairs):
        self.pair_calls += 1
        return [{"score": (i + 1) / len(pairs)} for i, _ in enumerate(pairs)]

    def generate(self, prompt, limit):
        self.generations += 1
        return {"text": '{"ranking":["unknown"]}', "truncated": False}


def test_inference_resume_and_integrity(sample, tmp_path):
    backend = MockBackend()
    data = PromptData(sample)
    pools = {uid: Pool(sample.items[:20], range(20, 0, -1)) for uid in sample.users}
    cache = Cache(tmp_path / "test.sqlite")
    first = pointwise(cache, backend, data, pools, "H2", "I2", 7, lambda: None, 1)
    assert backend.pair_calls == 6
    cache.close()
    cache = Cache(tmp_path / "test.sqlite")
    second = pointwise(cache, backend, data, pools, "H2", "I2", 7, lambda: None, 1)
    assert first == second
    assert backend.pair_calls == 6
    assert set(point_ranks(pools, second)["secret1"]) == set(pools["secret1"])
    cache.db.execute("UPDATE outputs SET checksum='damaged'")
    cache.db.commit()
    assert pointwise(cache, backend, data, pools, "H2", "I2", 7, lambda: None, 1) == first
    assert cache.corrupt == 40
    output = listwise(cache, backend, data, pools, "H2", "I2", lambda: None, 1)
    assert all(v["fallback"] and v["retries"] == 1 for v in output.values())
    assert backend.generations == 4
    assert listwise(cache, backend, data, pools, "H2", "I2", lambda: None, 1) == output
    changed = listwise(cache, backend, data, pools, "H2", "I2", lambda: None, 1, mode="reverse")
    assert backend.generations == 8
    assert all(row["top10_overlap"] == 1 for row in order_diagnostics(output, changed))
    backend.identity = {"repo": "test backend", "revision": "test-b"}
    listwise(cache, backend, data, pools, "H2", "I2", lambda: None, 1)
    assert backend.generations == 12
    cache.close()


def test_evaluator_oracle_and_population(sample):
    pools = {uid: Pool(sample.items[:20], range(20, 0, -1)) for uid in sample.users}
    frame, metrics = evaluate(sample, pools, pools)
    assert metrics["users"] == 2
    assert metrics["nonempty_truth_users"] == 1
    assert frame.iloc[1].ndcg_at_10 == 0
    assert 0 < coverage(sample, {"S2": pools})[-1]["oracle_ndcg"] < 0.5
    with pytest.raises(ValueError):
        evaluate(sample, {"secret1": pools["secret1"]}, pools)


def test_labels_do_not_change_fused_predictions(sample):
    original = Pool(sample.items[:20], range(20, 0, -1))
    scores = {item: 1 / i for i, item in enumerate(reversed(original), 1)}
    ranks = rerank(original, scores, 0.5)
    sample.truth = {"secret2": {sample.items[1]}}
    assert rerank(original, scores, 0.5) == ranks
