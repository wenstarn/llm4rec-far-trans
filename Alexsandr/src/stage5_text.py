"""Prepare the Stage 4 text view and preserve the original colleague protocols."""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
from sklearn.feature_extraction import DictVectorizer

from .stage0_data import REPO, TEACHER_LLM, digest, file_hash, load_module, read_json
from .stage2 import atomic_json
from .stage4_store import atomic, checked, commit
from .stage5_features import SemanticFeatures, popularity, ranking, unit_vectors
from .stage5_models import (
    MODELS,
    PROMPT,
    Qwen,
    cache_status,
    cached_batches,
    descriptions,
    vector_ok,
)

IVAN_FIELDS = {
    "assetName": "Asset name",
    "assetCategory": "Category",
    "assetSubCategory": "Subcategory",
    "sector": "Sector",
    "industry": "Industry",
    "marketID": "Market",
}


def source_modules():
    original = sys.path.copy()
    try:
        sys.path.insert(0, str(TEACHER_LLM))
        return (
            load_module("stage5_teacher", TEACHER_LLM / "encoder.py"),
            load_module("stage5_vladislav", REPO / "Vladislav/session2/run_embeddings.py"),
        )
    finally:
        sys.path[:] = original


def ivan_text(asset):
    def known(value):
        return "unknown" if value in ("", "Not_Available", "nan", None) else value

    return "\n".join(f"{label}: {known(asset.get(field))}" for field, label in IVAN_FIELDS.items())


def asset_texts(data, teacher):
    items = data.items
    for item in items:
        stamp = data.assets[item]["timestamp"][:10]
        if not stamp or stamp >= data.cutoff:
            raise ValueError(f"{item}: metadata at or after cutoff {data.cutoff}")
    # Precisely the Stage 4 TF-IDF source view.
    return [teacher.source_text(data.assets[item]) for item in items]


def local_smoke(out, specs, device, offline, example):
    for name, spec in specs.items():
        key = digest(
            [
                spec,
                device,
                example,
                PROMPT,
                file_hash(Path(__file__)),
                file_hash(Path(__file__).with_name("stage5_models.py")),
            ]
        )
        target = out / name
        if checked(target, key, ("inference.json",)):
            continue
        if offline and not cache_status(spec):
            continue
        backend = Qwen(spec, device, name == "generator", offline)
        try:
            if name == "embedding":
                started = perf_counter()
                vectors = backend.encode([example, example + " "])
                first = perf_counter() - started
                started = perf_counter()
                warm = backend.encode([example, example + " "])
                if not all(vector_ok(arr, 2, spec["dimension"]) for arr in (vectors, warm)):
                    raise ValueError("Real embedding smoke failed")
                results = {
                    "first_seconds": first,
                    "warm_seconds": perf_counter() - started,
                    "shape": list(warm.shape),
                    "norms": np.linalg.norm(warm, axis=1).tolist(),
                }
            else:
                prompt = PROMPT + example
                started = perf_counter()
                ((text, complete),) = backend.generate([prompt], spec["max_new_tokens"])
                if not text:
                    raise ValueError("Real description smoke returned an empty output")
                results = {
                    "seconds": perf_counter() - started,
                    "prompt": prompt,
                    "output": text,
                    "complete": complete,
                }
        finally:
            backend.close()
        target.mkdir(parents=True, exist_ok=True)
        atomic_json(
            target / "inference.json", dict(results, **backend.stats, settings=backend.settings)
        )
        commit(target, key, ("inference.json",))


def representations(out, cache, slices, device, budget, *, smoke=False):
    teacher, colleague = source_modules()
    specs = read_json(MODELS)
    originals = {name: asset_texts(data, teacher) for name, data in slices.items()}
    dev = slices["development"]
    original = originals["development"]
    metadata = dev.assets
    ivan = [ivan_text(metadata[i]) for i in dev.items]
    vlad = [colleague.description(colleague.feature_values(metadata[i])) for i in dev.items]
    text_key = digest([originals, ivan, vlad, specs, device, smoke, PROMPT])
    local_smoke(out / "model_smoke", specs, device, smoke, original[0])
    names = ("representations.npz", "stage5_embedding_manifest.json")
    if record := checked(out, text_key, names):
        with np.load(out / names[0], allow_pickle=False) as arrays:
            return dict(arrays), record["descriptions"]

    stats = {}
    if smoke:

        def mock(texts):
            return unit_vectors(
                np.stack(
                    [
                        np.random.default_rng(int(digest(text)[:16], 16)).normal(size=32)
                        for text in texts
                    ]
                )
            )

        spec = {"dimension": 32, "batch_size": 24, "implementation": "synthetic smoke only"}
        initial = [text for docs in originals.values() for text in docs] + ivan + vlad
        vectors, stats["original"] = cached_batches(
            cache, initial, spec, mock, "embeddings", budget
        )
        generated = {
            text: {"description": text, "fallback": False, "attempts": []} for text in initial
        }
        rep_desc = [generated[text] for text in original]
        rec_vectors, stats["generated"] = cached_batches(
            cache,
            list(generated),
            spec,
            mock,
            "embeddings",
            budget,
        )
    else:

        def encode(backend, texts, category, label):
            vectors, stats[label] = cached_batches(
                cache,
                texts,
                dict(backend.settings, text_schema=digest(category)),
                backend.encode,
                "embeddings",
                budget,
            )
            return vectors

        initial = [text for docs in originals.values() for text in docs] + ivan + vlad
        encoder = Qwen(specs["embedding"], device, False, False)
        try:
            vectors = encode(
                encoder, initial, ["stage4 source_text", "ivan", "vladislav"], "original"
            )
        finally:
            encoder.close()
        stats["encoder_original_model"] = encoder.stats
        generator = Qwen(specs["generator"], device, True, False)
        try:
            rows, stats["description_cache"] = descriptions(
                cache, generator, initial[: sum(map(len, originals.values()))], PROMPT, budget
            )
            original_prefix = teacher.paraphrase_prompt("")
            rep_desc, stats["replication_description_cache"] = descriptions(
                cache,
                generator,
                original,
                original_prefix,
                budget,
                replica=True,
            )
        finally:
            generator.close()
        stats["generator_model"] = generator.stats
        generated = dict(zip(initial[: len(rows)], rows, strict=True))
        generated_inputs = [generated[text]["description"] for text in generated]
        encoder = Qwen(specs["embedding"], device, False, False)
        try:
            encoded = encode(
                encoder, generated_inputs, ["stage5 generated", digest(PROMPT)], "generated"
            )
        finally:
            encoder.close()
        stats["encoder_generated_model"] = encoder.stats
        by_text = dict(zip(generated_inputs, encoded, strict=True))
        rec_vectors = [by_text[generated[text]["description"]] for text in generated]
    by_text = dict(zip(initial, vectors, strict=True))
    by_generated = dict(zip(generated, rec_vectors, strict=True))
    arrays = {}
    mappings = {}
    for name, data in slices.items():
        docs = originals[name]
        arrays[name + "_original"] = np.stack([by_text[text] for text in docs])
        arrays[name + "_generated"] = np.stack([by_generated[text] for text in docs])
        arrays[name + "_fallback"] = np.asarray([generated[text]["fallback"] for text in docs])
        mappings[name] = [
            {
                "ISIN": i,
                "timestamp": data.assets[i]["timestamp"],
                "text": text,
                "text_sha256": digest(text),
                "description": generated[text],
                "vector_norm": float(np.linalg.norm(by_text[text])),
            }
            for i, text in zip(data.items, docs, strict=True)
        ]
    arrays["ivan"] = np.stack([by_text[text] for text in ivan])
    arrays["vlad"] = np.stack([by_text[text] for text in vlad])
    atomic(out / names[0], lambda path: np.savez_compressed(path, **arrays))
    validation = list(generated.values())
    atomic_json(
        out / names[1],
        {
            "models": specs,
            "settings": stats,
            "device": device,
            "synthetic": smoke,
            "mapping": mappings,
            "prompt": PROMPT,
            "description_count": len(validation),
            "description_fallbacks": sum(row["fallback"] for row in validation),
            "description_retries": sum(max(0, len(row["attempts"]) - 1) for row in validation),
            "ivan_texts": ivan,
            "vladislav_texts": vlad,
            "same_information_source": "shared/far-trans-llm/encoder.py source_text; Stage 4 TF-IDF",
            "timestamp_limitation": "Recorded asset version selected strictly before cutoff; completeness "
            "of the published historical metadata is unverified.",
        },
    )
    commit(
        out,
        text_key,
        names,
        descriptions={
            "dev_original": original,
            "dev_generated": [generated[t]["description"] for t in original],
            "replication": rep_desc,
        },
    )
    return arrays, read_json(out / "complete.json")["descriptions"]


def tfidf_matrix(teacher, items, docs):
    vectors = teacher.tfidf(dict(zip(items, docs, strict=True)))
    return DictVectorizer(sparse=False).fit_transform([vectors[item] for item in items])


def replication_rankings(data, arrays, texts, candidates, ivan_data):
    teacher, colleague = source_modules()
    items = data.items
    index = {i: j for j, i in enumerate(items)}
    pop = popularity(data)
    original, generated = texts["dev_original"], texts["dev_generated"]
    source_vectors = teacher.tfidf(dict(zip(items, original, strict=True)))
    legacy = teacher.tfidf(
        dict(
            zip(
                items,
                [row["description"] for row in texts["replication"]],
                strict=True,
            )
        )
    )
    contexts = {key: {"eligible_asset_ids": items} for key in data.users}
    instructor = teacher.predict(
        contexts,
        data.history,
        source_vectors,
        teacher.combine_views(source_vectors, legacy),
        dict(zip(items, pop.tolist(), strict=True)),
    )
    ranks = {
        f"Vladislav {name}": np.array([[index[i] for i in instructor[u][name]] for u in data.users])
        for name in ("llmrec_encoder", "original_text_cbf")
    }
    histories = [[index[i] for i in sorted(data.history.get(u, {}))] for u in data.users]
    one_hot = colleague.one_hot_matrix([colleague.feature_values(data.assets[i]) for i in items])
    for name, vectors in (
        ("Vladislav One-hot", one_hot),
        ("Vladislav Qwen", arrays["vlad"]),
        ("Same-information Original TF-IDF", tfidf_matrix(teacher, items, original)),
        ("Same-information Generated TF-IDF", tfidf_matrix(teacher, items, generated)),
        ("Same-information Original Qwen", arrays["development_original"]),
        ("Same-information Generated Qwen", arrays["development_generated"]),
    ):
        scores = colleague.centroid_scores(vectors, histories)
        ranks[name] = ranking(scores, pop)[:, :100]

    vec = arrays["ivan"]
    sim = vec @ vec.T
    ivan_scores = {"Ivan MeanSim": [], "Ivan MaxSim": []}
    full = {"Ivan MeanSim full catalog": [], "Ivan MaxSim full catalog": []}
    for user in ivan_data.users:
        latest = {}
        for day, item, kind in ivan_data.events.get(user, ()):
            if kind == "Buy" and item in index and day < ivan_data.cutoff:
                latest[item] = max(day, latest.get(item, day))
        recent = sorted(sorted(latest), key=latest.get, reverse=True)[:5]
        if not recent or user not in candidates:
            raise ValueError(
                "Ivan replication requires historical buys and the frozen CBF candidate list"
            )
        pool = np.array([index[i] for i in candidates[user]])
        if len(pool) != 50 or len(set(pool)) != 50:
            raise ValueError("Invalid Ivan CBF Top-50")
        loc = [index[i] for i in recent]
        mean = unit_vectors(vec[loc].mean(axis=0, keepdims=True))[0] @ vec.T
        maximum = sim[loc].max(axis=0)
        for label, scores in zip(ivan_scores, (mean, maximum), strict=True):
            # Python round follows the colleague's rounding implementation.
            order = sorted(range(50), key=lambda k: (-round(float(scores[pool[k]]), 6), k))
            ivan_scores[label].append(pool[order])
            full[label + " full catalog"].append(ranking(scores, pop)[:100])
    return ranks, {name: np.asarray(rows) for name, rows in (ivan_scores | full).items()}


def dev_semantics(data, arrays):
    provider = SemanticFeatures(
        data.items,
        data.events,
        data.cutoff,
        arrays["development_original"],
        arrays["development_generated"],
        popularity(data),
        arrays["development_fallback"],
    )
    return provider


def candidate_lists(path):
    with path.open(encoding="utf-8") as file:
        contexts = map(json.loads, file)
        return {r["user_id"]: [item["id"] for item in r["candidate_assets"][:50]] for r in contexts}


def alternate_embeddings(out, cache, manifest, device, budget, spec):
    if device != "cuda":
        raise RuntimeError("The optional 4B experiment requires CUDA")
    key = digest([manifest["mapping"], spec, device])
    files = ("representations.npz", "inference.json")
    if not checked(out, key, files):
        import torch

        free_bytes, _ = torch.cuda.mem_get_info()
        if free_bytes < 10 * 2**30:
            raise RuntimeError("The optional 4B model requires 10 GiB of free VRAM")
        encoder = Qwen(spec, device, False, False)
        mapping = manifest["mapping"]
        arrays, stats = {}, {}
        try:
            for view in ("original", "generated"):
                texts = [
                    row["text"] if view == "original" else row["description"]["description"]
                    for rows in mapping.values()
                    for row in rows
                ]
                vectors, stats[view] = cached_batches(
                    cache,
                    texts,
                    dict(encoder.settings, text_schema=digest(view)),
                    encoder.encode,
                    "embeddings",
                    budget,
                )
                offset = 0
                for name, rows in mapping.items():
                    end = offset + len(rows)
                    arrays[f"{name}_{view}"] = np.stack(vectors[offset:end])
                    offset = end
        finally:
            encoder.close()
        for name, rows in mapping.items():
            arrays[f"{name}_fallback"] = np.array([r["description"]["fallback"] for r in rows])
        atomic(out / files[0], lambda path: np.savez_compressed(path, **arrays))
        atomic_json(out / files[1], dict(encoder.stats, settings=encoder.settings, batches=stats))
        commit(out, key, files)
    with np.load(out / files[0], allow_pickle=False) as arrays:
        return dict(arrays), key
