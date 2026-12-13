"""Verify the shared E29 artifacts without fitting or scoring models."""

import csv
from itertools import groupby

import pytest

from src import official_final as final
from src.stage0_data import file_hash, read_json


@pytest.fixture
def selection():
    return read_json(final.BUNDLE / "run_config.json")


def test_frozen_submission(selection):
    protocol = read_json(final.PACKAGE / "protocol.json")
    paths = final.BUNDLE
    result = read_json(paths / "evaluation.json")
    assert result["method"] == selection["method"] == "E29-generated-tfidf"
    assert result["metrics"]["ndcg_at_10"] == 0.5321461468978652
    assert result["protocol_sha256"] == file_hash(final.PACKAGE / "protocol.json")
    roster = final.PACKAGE / "users.txt"
    assert file_hash(roster) == protocol["users_sha256"]
    assert file_hash(paths / "predictions.csv") == result["predictions_sha256"]
    with (paths / "predictions.csv").open(encoding="utf-8", newline="") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == ["method", "user_id", "rank", "ISIN"]
        users = []
        for user, group in groupby(rows, lambda row: row["user_id"]):
            batch = list(group)
            users.append(user)
            assert {row["method"] for row in batch} == {selection["method"]}
            assert [int(row["rank"]) for row in batch] == list(range(1, 11))
            assert len({row["ISIN"] for row in batch}) == 10
    assert users == roster.read_text(encoding="utf-8").splitlines()
    assert len(users) == 433


def test_frozen_rankers(selection):
    protocol = read_json(final.PACKAGE / "protocol.json")
    models, provenance, windows = final.load_rankers(selection, protocol, bundle=True)
    assert {name: model.tree_count_ for name, model in models.items()} == selection["saved_trees"]
    assert all(
        record["sha256"] == selection["model_sha256"][name] for name, record in provenance.items()
    )
    assert windows == selection["historical_windows"]


def test_rewrites_are_closed_to_new_inputs(selection):
    cache = final.bundle_json(selection, "descriptions.json")
    assert len(cache["rows"]) == 719
    assert sum(row["fallback"] for row in cache["rows"].values()) == 52
    with pytest.raises(ValueError, match="coverage"):
        final.frozen_descriptions(selection, ["unknown"])
    selection["bundle_sha256"]["descriptions.json"] = "0" * 64
    with pytest.raises(ValueError, match="Unexpected bundle file"):
        final.frozen_descriptions(selection, [])
