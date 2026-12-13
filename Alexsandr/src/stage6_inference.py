"""Resumable pointwise batches and strict, auditable listwise requests."""

import math
from contextlib import contextmanager
from time import perf_counter

from tqdm import tqdm

from .stage0_data import digest
from .stage6_core import TASK, compact, parse_ranking, permute, rerank
from .stage6_worker import ModelWorker


@contextmanager
def model(spec, args, settings, log):
    with ModelWorker() as engine:
        metadata = engine.call("load", spec, args.device, args.offline, settings["context"])
        engine.device = args.device
        engine.identity = metadata["identity"]
        engine.timing = metadata["timing"]
        log.info("Model %s %s", engine.identity, engine.timing)
        yield engine
        if args.device == "cuda":
            log.info(
                "Peak allocated VRAM: %.3f GiB", engine.torch.cuda.max_memory_allocated() / 2**30
            )


def pointwise(cache, engine, prompts, pools, history, info, batch_size, check_time, retries):
    results = {uid: {} for uid in pools}
    pending = []

    def flush(tasks, remaining):
        check_time()
        error = None
        try:
            values = engine.point(TASK, [(query, doc) for _, _, _, query, doc in tasks])
            if not all(math.isfinite(value["score"]) for value in values):
                raise ValueError("Non-finite relevance score")
        except engine.torch.cuda.OutOfMemoryError:
            error = "CUDA OOM"
        except ValueError as exc:
            error = str(exc)
        if error is not None:
            if remaining:
                midpoint = max(1, len(tasks) // 2)
                if engine.device == "cuda":
                    engine.torch.cuda.empty_cache()
                for offset in range(0, len(tasks), midpoint):
                    flush(tasks[offset : offset + midpoint], remaining - 1)
                return
            values = [{"failure": error} for _ in tasks]
        for (uid, item, key, query, doc), value in zip(tasks, values, strict=True):
            value.update(
                retries=retries - remaining, query_hash=digest(query), document_hash=digest(doc)
            )
            results[uid][item] = value
        cache.save((task[2], value) for task, value in zip(tasks, values, strict=True))

    for uid, pool in tqdm(pools.items(), desc=f"E33 {history}/{info}", unit="user"):
        query = compact(prompts.history(uid, history, info))
        for rank, item in enumerate(pool, 1):
            doc = compact(prompts.document(uid, item, info, rank, pool.score(item)))
            key = digest(["qwen-reranker-v1", engine.identity, TASK, query, doc])
            value = cache.get(key)
            if value is not None:
                results[uid][item] = value
            else:
                pending.append((uid, item, key, query, doc))
                if len(pending) >= batch_size:
                    flush(pending, retries)
                    pending.clear()
    if pending:
        flush(pending, retries)
    return results


def point_scores(records):
    return {item: record["score"] for item, record in records.items() if "score" in record}


def point_ranks(pools, results, alpha=1, method="minmax"):
    return {
        uid: rerank(pool, point_scores(results[uid]), alpha, method) for uid, pool in pools.items()
    }


def fuse_listwise(pools, results, alpha, method):
    return {
        uid: rerank(
            pool, {item: -rank for rank, item in enumerate(results[uid]["ranking"])}, alpha, method
        )
        if not results[uid]["fallback"]
        else list(pool)
        for uid, pool in pools.items()
    }


def listwise(
    cache,
    engine,
    prompts,
    pools,
    history,
    info,
    check_time,
    retries,
    *,
    mode="original",
    owners=None,
):
    results = {}
    for uid, pool in tqdm(pools.items(), desc=f"Listwise {history}/{info}/{mode}", unit="user"):
        order = permute(pool, uid, mode)
        owner = uid if owners is None else owners[uid]
        count = len(pool) if len(pool) <= 20 else 10
        prompt, ids = prompts.list_prompt(pool, owner, history, info, order, count)
        limit = 128 if count <= 10 else 192
        key = digest(["listwise-strict-v1", engine.identity, prompt, ids, order, limit, retries])
        cached = cache.get(key)
        if cached is not None:
            results[uid] = cached
            continue
        attempts = []
        record = {"ranking": list(pool), "fallback": True, "parsed": [], "repaired": False}
        for attempt in range(retries + 1):
            check_time()
            request = (
                prompt
                if attempt == 0
                else (
                    prompt
                    + "\nCheck the ID count and uniqueness. Respond with the JSON object only."
                )
            )
            try:
                raw = engine.generate(request, limit)
                attempts.append(dict(raw, prompt=request))
            except (ValueError, engine.torch.cuda.OutOfMemoryError) as exc:
                attempts.append({"error": str(exc), "prompt": request})
                continue
            started = perf_counter()
            try:
                if raw["truncated"]:
                    raise ValueError("Generation reached its token limit")
                ranking, parsed, repaired = parse_ranking(raw["text"], ids, count)
            except ValueError as exc:
                attempts[-1]["error"] = str(exc)
            else:
                record.update(ranking=ranking, parsed=parsed, repaired=repaired, fallback=False)
                break
            finally:
                attempts[-1]["parsing_seconds"] = perf_counter() - started
        record.update(
            attempts=attempts,
            retries=len(attempts) - 1,
            ids=ids,
            input_order=order,
            fallback_reason=attempts[-1].get("error") if record["fallback"] else None,
        )
        results[uid] = record
        cache.save([(key, record)])
    return results
