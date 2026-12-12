"""One-coordinate-at-a-time development search."""

TAUS = (60, 14, 30, 90, 180)
KINDS = ("binary", "count", "log")
FAMILIES = (
    "E07",
    "E08",
    "E09",
    "E10a",
    "E10b",
    "E10c",
    "E11",
    "E12",
    "E13",
)


def sweep(run, config, key, values):
    rows = [run(dict(config, **{key: value})) for value in values]
    return max(rows, key=lambda row: row["metrics"]["ndcg_at_10"])["config"]


def search(run, family, winners):
    config = {"id": family, "kind": "binary"}
    if family == "E07":
        config.update(factors=32, regularization=0.1, alpha=20, iterations=20)
        axes = [
            ("kind", KINDS),
            ("factors", (32, 8, 16, 64)),
            ("alpha", (20, 1, 10, 40)),
            ("regularization", (0.1, 0.01, 1)),
            ("iterations", (20, 10, 30)),
        ]
        # Four anchored checks broaden the search without multiplying all axes.
        for factors, alpha in ((8, 10), (16, 40), (32, 40), (64, 10)):
            run(dict(config, factors=factors, alpha=alpha))
    elif family == "E08":
        config = dict(winners["E07"], id=family, kind="time")
        axes = [("tau", TAUS)]
    elif family == "E09":
        config.update(shrinkage=0, neighbors=None, aggregation="sum", min_support=1)
        axes = [
            ("kind", KINDS),
            ("shrinkage", (0, 5, 20, 50)),
            ("neighbors", (None, 10, 20, 50, 100)),
            ("min_support", (1, 3, 5)),
            ("aggregation", ("sum", "max")),
        ]
    elif family.startswith("E10"):
        config = dict(winners["E09"], id=family, aggregation="sum")
        original = config["kind"]
        config.update(
            kind=original if family == "E10b" else "time",
            profile_kind=original if family == "E10a" else "time",
        )
        axes = [("tau", TAUS)]
    elif family == "E11":
        config.update(
            rule="confidence", m=20, min_support=1, aggregation="sum", profile_kind="binary"
        )
        for rule in ("smoothed", "shrunk_lift"):
            for m in (5, 20, 50):
                run(dict(config, rule=rule, m=m))
        axes = [
            ("rule", ("confidence", "lift", "smoothed", "shrunk_lift")),
            ("m", (5, 20, 50)),
            ("min_support", (1, 3, 5, 10)),
            ("profile_kind", ("binary", "time")),
            ("aggregation", ("sum", "max")),
        ]
    elif family == "E12":
        config.update(gap=None, transition_tau=None, m=0, self_links=True, profile=1)
        axes = [
            ("gap", (None, 7, 30, 90)),
            ("transition_tau", (None, 30, 60, 90)),
            ("m", (0, 20)),
            ("self_links", (True, False)),
            ("profile", (1, 3, 5, "decay")),
        ]
    elif family == "E13":
        config.update(regularization=100)
        axes = [("kind", (*KINDS, "time")), ("regularization", (1, 10, 50, 100, 300, 1000))]
    else:
        raise ValueError(family)
    for key, values in axes:
        config = sweep(run, config, key, values)


def dependencies(selected):
    keys = set(selected)
    if "E08" in keys:
        keys.add("E07")
    if any(key.startswith("E10") for key in keys):
        keys.add("E09")
    return [family for family in FAMILIES if family in keys]
