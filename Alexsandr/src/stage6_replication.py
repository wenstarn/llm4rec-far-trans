"""Bounded Windows reproduction of Ivan's original LLMRank ranking policy."""

import sys

from .stage0_data import (
    REPO,
    TEACHER_LLM,
    dataset_dir,
    digest,
    file_hash,
    load_module,
    read_json,
    starter,
)
from .stage6_analysis import evaluate
from .stage6_core import Pool
from .stage6_data import subset
from .stage6_inference import model


def replicate(data, cache, spec, args, settings, log, check_time):
    directory = str(TEACHER_LLM)
    sys.path.insert(0, directory)
    try:
        ranker = load_module("stage6_teacher_ranker", TEACHER_LLM / "ranker.py")
    finally:
        sys.path.remove(directory)
    source = REPO / "Ivan/session3"
    reported = read_json(source / "results/failure_analysis.json")
    profiles = starter.latest_before(
        dataset_dir() / "customer_information.csv", "customerID", data.cutoff
    )
    assets, history, events = data.assets, data.history, data.events
    users = starter.select_users(profiles, history, "warm", settings["replication_users"], None)
    if users != data.users[: settings["replication_users"]]:
        raise ValueError("Frozen cohort differs from the original warm selection")
    features = {item: starter.tokens(asset) for item, asset in assets.items()}
    pop = starter.popularity_scores(history, assets)
    contexts, _ = starter.contexts_for(
        users, assets, profiles, history, features, pop, data.cutoff, 50, False
    )
    data = subset(data, users)
    pools, ranks, details = {}, {}, {}
    with model(spec, args, settings, log) as engine:
        for uid in users:
            check_time()
            pool = ranker.candidate_ids(contexts[uid])
            prompt = ranker.build_prompt(contexts[uid], assets, history[uid], events[uid], 15)
            key = digest(
                [
                    "ivan-session3-v1",
                    file_hash(source / "run.py"),
                    file_hash(TEACHER_LLM / "ranker.py"),
                    engine.identity,
                    prompt,
                    512,
                ]
            )
            record = cache.get(key)
            if record is None:
                record = {"prompt": prompt, "fallback": False}
                try:
                    record.update(engine.generate(prompt, 512))
                    output, repaired = ranker.parse_ranking(record["text"], set(pool))
                    if repaired:
                        raise ValueError("Original protocol rejects repaired arrays")
                except ValueError as exc:
                    record.update(fallback=True, error=str(exc))
                    output = pool[:10]
                record["ranking"] = output + [item for item in pool if item not in output]
                cache.save([(key, record)])
            pools[uid] = Pool(pool, range(50, 0, -1))
            ranks[uid] = record["ranking"]
            details[uid] = record
    return {
        "reproduction": "Subset of original warm cohort; native Windows Transformers instead of MPS",
        "reported": reported["llmrank"],
        "reported_overall": reported["overall"],
        "metrics": evaluate(data, ranks, pools)[1],
        "cbf": evaluate(data, pools, pools)[1],
        "fallback_rate": sum(v["fallback"] for v in details.values()) / len(users),
        "candidate_policy": "original Top-50 CBF, repeat purchases allowed",
        "outputs": details,
    }
