"""Development-only search for Stage 3 and frozen replay specifications."""

from itertools import product

WEIGHTS = (0, 0.01, 0.025, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50, 0.75, 1)
ADD = (0, 0.025, 0.05, 0.10, 0.20)
PAIR = {
    "E14a": "E07",
    "E14b": "E08",
    "E15a": "E09",
    "E15b": "E10a",
    "E15c": "E10c",
    "E15d": "E10c_new",
    "E16": "E13",
    "E17": "E12",
}
FALLBACKS = ("E12", "E07", "E08", "E10a", "E10c_new", "E11", "E13")


def config(experiment, weights, normalization="minmax", support="fixed", **options):
    return dict(
        experiment=experiment,
        weights=weights,
        normalization=normalization,
        support=support,
        **options,
    )


def pair_configs():
    for (experiment, name), (method, support), weight in product(
        PAIR.items(), (("minmax", "fixed"), ("rank", "fixed"), ("rank", "full")), WEIGHTS
    ):
        yield config(experiment, {"E06a": 1 - weight, name: weight}, method, support)


def best(rows):
    return max(rows, key=lambda row: row["metrics"]["ndcg_at_10"])


def active_weights(row):
    return {name: w for name, w in row["config"]["weights"].items() if w > 0}


def mix(weights, name, weight):
    out = {k: v for k, v in weights.items() if k != name and v > 0}
    total = sum(out.values())
    if not total:
        return {name: 1.0}
    return {**{k: v / total * (1 - weight) for k, v in out.items()}, name: weight}


def search(run, experiment, pairs):
    def enabled(family):
        return experiment in (family, "all")

    if enabled("fallback") or enabled("E17"):
        sources = FALLBACKS if enabled("fallback") else ("E12",)
        for name, weight in product(sources, (None, 0.05, 0.20, 0.50)):
            run(
                config(
                    "E17_fallback" if name == "E12" else "fallback",
                    {name: 1.0},
                    method="personalized",
                    soft=weight,
                )
            )
        if enabled("fallback"):
            for weight in (None, 0.10, 0.30):
                run(
                    config(
                        "fallback",
                        {"E12": 0.5, "E07": 0.25, "E10c_new": 0.25},
                        method="personalized",
                        soft=weight,
                    )
                )

    if not any(enabled(k) for k in ("E18", "E19", "history")):
        return
    by_family = {
        family: best(row for row in pairs if row["config"]["experiment"].startswith(family))
        for family in ("E14", "E15", "E16", "E17")
    }
    names = {
        family: next(k for k in row["config"]["weights"] if k != "E06a")
        for family, row in by_family.items()
    }
    als, i2i, ease, seq = (names[k] for k in by_family)
    best_pair = best(pairs)
    base_weights = active_weights(best_pair)
    method = best_pair["config"]["normalization"]
    multi = []
    combinations = (
        (als, seq),
        (i2i, seq),
        (als, i2i),
        (ease, seq),
        (als, i2i, seq),
        (als, i2i, ease, seq),
    )
    if enabled("E18") or enabled("E19"):
        for number, peers in enumerate(combinations, 1):
            peak = best(row for row in pairs if set(row["config"]["weights"]) <= {"E06a", *peers})
            weights = active_weights(peak)
            exp = f"E18_H{number}"
            fixed = {"E06a": 0.8, **dict.fromkeys(peers, 0.2 / len(peers))}
            trials = [run(config(exp, fixed, norm)) for norm in ("minmax", "rank")]
            for name in peers:
                if name not in weights:
                    stage = [run(config(exp, mix(weights, name, w), method)) for w in ADD]
                    trials.extend(stage)
                    weights = active_weights(best(stage))
            winner = best(trials)
            weights = winner["config"]["weights"]
            norm = winner["config"]["normalization"]
            # One local coordinate pass, bounded to the components in this family.
            for name in peers:
                center = weights.get(name, 0)
                stage = [
                    winner,
                    *(
                        run(config(exp, mix(weights, name, w), norm))
                        for w in sorted({max(0, center - 0.025), min(0.95, center + 0.025)})
                    ),
                ]
                winner = best(stage)
                weights = winner["config"]["weights"]
                trials.extend(stage)
            trials.append(run(config(exp, weights, norm, "renormalized")))
            multi.extend(trials)
        classical = best(row for row in multi if len(active_weights(row)) >= 3)
        assoc = []
        for name, n, seed, weight in (
            (name, n, seed, weight)
            for name in ("E11", "E11_coverage")
            for n, seed in ((7, {"E06a": 1.0}), (8, active_weights(classical)))
            for weight in ADD
        ):
            assoc.append(run(config(f"E18_H{n}", mix(seed, name, weight), method)))
        multi.extend(assoc)

    if enabled("E19"):
        combos = [({"E06a": 0.8, name: 0.2},) for name in (als, i2i, ease, seq)]
        combos.extend(
            [
                ({"E06a": 0.7, als: 0.1, i2i: 0.1, seq: 0.1},),
                (active_weights(classical),),
                (
                    active_weights(
                        best(
                            row
                            for row in assoc
                            if any(k.startswith("E11") for k in active_weights(row))
                        )
                    ),
                ),
            ]
        )
        for (frozen,) in combos:
            names = tuple(frozen)
            if len(names) < 2:
                continue
            choices = [
                dict.fromkeys(names, 1 / len(names)),
                {
                    "E06a": 0.8,
                    **dict.fromkeys((k for k in names if k != "E06a"), 0.2 / (len(names) - 1)),
                },
                frozen,
            ]
            for k, handling, weights in product(
                (1, 5, 10, 20, 60, 100), ("full", "fixed"), choices
            ):
                run(config("E19", weights, "rrf", handling, k=k))
        rrf = best(row for row in run.records if row["config"]["experiment"] == "E19")["config"]
        for weight in (0.85, 0.90, 0.95, 0.975):
            run(dict(rrf, weights=mix(rrf["weights"], "E06a", weight)))

    if enabled("history"):
        nonzero = [row for row in pairs if 0 < row["config"]["weights"]["E06a"] < 1]
        pair = best(nonzero)["config"]
        name = next(k for k in pair["weights"] if k != "E06a")
        for rule, levels in (
            ("length", [0.025, 0.10, 0.20]),
            ("length", [0.20, 0.10, 0.025]),
            ("age", [0.025, 0.10, 0.20]),
            ("age", [0.20, 0.10, 0.025]),
            ("seen", [0.025, 0.20]),
            ("seen", [0.05, 0.30]),
        ):
            run(
                config(
                    "E18_history",
                    {"E06a": 0.0, name: 1.0},
                    pair["normalization"],
                    adaptive=[rule, levels],
                )
            )
        run(config("E18_history_control", base_weights, method))


def winners(rows):
    output = {}

    def blended(c):
        return sum(w > 0 for w in c["weights"].values()) >= 2

    groups = {
        **{
            f"E{i}": lambda c, i=i: (
                c["experiment"].startswith(f"E{i}")
                and (i != 18 or c["experiment"].startswith("E18_H"))
                and "method" not in c
                and blended(c)
            )
            for i in range(14, 20)
        },
        "weighted": lambda c: (
            c["normalization"] != "rrf"
            and "method" not in c
            and "adaptive" not in c
            and c["experiment"] != "E18_history_control"
            and blended(c)
        ),
        "multi": lambda c: (
            c["experiment"].startswith("E18_H") and sum(w > 0 for w in c["weights"].values()) >= 3
        ),
        "rrf": lambda c: c["experiment"] == "E19",
        "fallback": lambda c: c.get("method") == "personalized",
        "history": lambda c: "adaptive" in c,
        "overall": lambda c: c["experiment"] != "E18_history_control",
        "new_truth": lambda c: c["experiment"] != "E18_history_control",
    }
    for key, keep in groups.items():
        subset = [row for row in rows if keep(row["config"])]
        if subset:
            metric = "new_recall_at_10" if key == "new_truth" else "ndcg_at_10"
            output[key] = max(subset, key=lambda row: row["metrics"][metric])
    return output
