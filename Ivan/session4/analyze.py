"""Evaluate fresh June I0 rankings against labels reconstructed from the raw CSVs."""
from __future__ import annotations

import argparse
import csv
import gzip
import io
import json
import math
import platform
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

SESSION = Path(__file__).resolve().parent
BASELINES = ('popularity', 'cbf', 'latest_buy', 'latest_buy_or_sell')
SEMANTIC = ('meansim', 'maxsim')
E29 = ('e29_original', 'e29_generated')
COHORTS = {'hw3_500': ('dev_ivan_500', 500, 62),
           'dev_vladislav_2000': ('dev_vladislav_2000', 2000, 234)}
DISCOUNTS = [1 / math.log2(rank + 1) for rank in range(1, 11)]
IDEAL = [sum(DISCOUNTS[:n]) for n in range(11)]


def audit_order(order, n_users, n_items):
    if (order.ndim != 2 or order.shape[0] != n_users or not 50 <= order.shape[1] <= n_items
            or order.dtype.kind not in 'iu' or order.min() < 0 or order.max() >= n_items):
        raise ValueError('Expected an integer matrix of valid catalog indices, at least 50 per user')
    sorted_indices = np.sort(order, axis=1)
    if np.any(sorted_indices[:, 1:] == sorted_indices[:, :-1]):
        raise ValueError('Duplicate items in the stored order')


def audit_reranker(order, candidate_order, cbf_pool):
    if not np.array_equal(candidate_order, cbf_pool):
        raise ValueError('Semantic input order differs from the original CBF Top-50')
    if not np.array_equal(np.sort(order[:, :50], axis=1), np.sort(cbf_pool, axis=1)):
        raise ValueError('Semantic output is not a permutation of the CBF Top-50')


def read_method(path, users, items, require_input=False):
    with np.load(path, allow_pickle=False) as archive:
        raw_users, raw_items = archive['users'].tolist(), archive['items'].tolist()
        if (len(raw_users) != len(users) or set(raw_users) != set(users)
                or len(raw_items) != len(items) or set(raw_items) != set(items)):
            raise ValueError(f'{path.name}: users or items differ from the reconstructed split')
        user_index = {user: pos for pos, user in enumerate(raw_users)}
        item_index = {item: pos for pos, item in enumerate(items)}
        u = [user_index[user] for user in users]
        i = np.array([item_index[item] for item in raw_items], dtype=np.int32)
        order = archive['order']
        audit_order(order, len(users), len(items))
        candidate_order = None
        if require_input:
            candidate_order = archive['candidate_order']
            audit_order(candidate_order, len(users), len(items))
            candidate_order = i[candidate_order[u]]
        seconds = float(archive['seconds'].item())
        if not math.isfinite(seconds) or seconds < 0:
            raise ValueError(f'{path.name}: invalid runtime')
        return i[order[u]], candidate_order, seconds


def per_user(top10, pool, truth, history, starter):
    repeated = truth.intersection(history)
    novel = truth - repeated
    hits = set(top10) & truth
    covered = truth.intersection(pool)
    found = len(covered)
    ideal = IDEAL[min(10, len(truth))]
    result = {'relevant_count': len(truth), 'pool_hits': found, 'hits_at_10': len(hits),
              'ndcg_at_10': starter.ndcg10(top10, truth),
              'recall_at_10': len(hits) / len(truth) if truth else 0.,
              'candidate_recall_at_50': found / len(truth) if truth else 0.,
              'oracle_ndcg_at_10': IDEAL[min(10, found)] / ideal if ideal else 0.}
    for label, targets in [('repeat', repeated), ('novel', novel)]:
        n_hits = len(hits & targets)
        pool_hits = len(covered & targets)
        gain = sum(weight for item, weight in zip(top10, DISCOUNTS, strict=True) if item in targets)
        result.update({f'{label}_targets': len(targets), f'{label}_hits': n_hits,
                       f'{label}_recall_at_10': n_hits / len(targets) if targets else 0.,
                       f'{label}_pool_hits': pool_hits,
                       f'{label}_candidate_recall_at_50': pool_hits / len(targets) if targets else 0.,
                       f'{label}_ndcg_contribution': gain / ideal if ideal else 0.})
    if (not math.isclose(result['repeat_ndcg_contribution'] + result['novel_ndcg_contribution'],
                         result['ndcg_at_10'], abs_tol=1e-12)
            or result['ndcg_at_10'] > result['oracle_ndcg_at_10'] + 1e-12):
        raise ValueError('Inconsistent per-user nDCG contributions or oracle upper bound')
    return result


def summarize(rows, starter):
    summary = starter.aggregate(rows)
    for field in ('recall_at_10', 'candidate_recall_at_50', 'oracle_ndcg_at_10',
                  'repeat_recall_at_10', 'novel_recall_at_10',
                  'repeat_candidate_recall_at_50', 'novel_candidate_recall_at_50',
                  'repeat_ndcg_contribution', 'novel_ndcg_contribution'):
        summary[field] = sum(row[field] for row in rows) / len(rows)
        denominator = {'repeat_recall_at_10': 'repeat_targets',
                       'novel_recall_at_10': 'novel_targets',
                       'repeat_candidate_recall_at_50': 'repeat_targets',
                       'novel_candidate_recall_at_50': 'novel_targets'}.get(field, 'relevant_count')
        selected = [row[field] for row in rows if row[denominator]]
        summary[field + '_nonempty'] = sum(selected) / len(selected) if selected else None
    for field in ('relevant_count', 'hits_at_10', 'pool_hits', 'repeat_targets', 'repeat_hits',
                  'novel_targets', 'novel_hits', 'repeat_pool_hits', 'novel_pool_hits'):
        summary[field + '_total'] = sum(row[field] for row in rows)
    for label, targets, hits, pool_hits in (
            ('', 'relevant_count', 'hits_at_10', 'pool_hits'),
            ('repeat_', 'repeat_targets', 'repeat_hits', 'repeat_pool_hits'),
            ('novel_', 'novel_targets', 'novel_hits', 'novel_pool_hits')):
        total = summary[targets + '_total']
        summary[label + 'recall_at_10_micro'] = summary[hits + '_total'] / total if total else None
        summary[label + 'candidate_recall_at_50_micro'] = (summary[pool_hits + '_total'] / total
                                                            if total else None)
    summary['users_with_repeat_targets'] = sum(bool(row['repeat_targets']) for row in rows)
    summary['users_with_novel_targets'] = sum(bool(row['novel_targets']) for row in rows)
    summary['users_with_pool_hits'] = sum(bool(row['pool_hits']) for row in rows)
    return summary


def reference_scores(repo):
    references = {}
    def add(path, cohort, source, keep, names):
        with (repo / path).open(newline='', encoding='utf-8-sig') as file:
            for row in csv.DictReader(file):
                if keep(row) and row['method'] in names:
                    references[cohort, names[row['method']]] = float(row['ndcg_at_10']), source
    add('Ivan/session3/results/table_results.csv', 'hw3_500', 'Ivan HW3', lambda row: True,
        {name: name.lower() for name in (*BASELINES, 'MeanSim', 'MaxSim')})
    def june(row):
        return row['protocol'] == 'dev_vladislav_2000'
    add('Alexsandr/results/baseline_results.csv', 'dev_vladislav_2000', 'stage0-reconfirmed',
        lambda row: june(row) and row['run_id'] == 'stage0-reconfirmed', {n: n for n in BASELINES})
    add('Alexsandr/results/experiment_results.csv', 'dev_vladislav_2000', 'stage51-reference',
        lambda row: june(row) and row['run_id'] == 'stage51-reference',
        {'E29-original-tfidf': 'e29_original', 'E29-generated-tfidf': 'e29_generated'})
    if len(references) != 12:
        raise ValueError('Missing I0 reference values')
    return references


def archived_hw3_predictions(path):
    rankings = {}
    with path.open(newline='', encoding='utf-8-sig') as file:
        for row in csv.DictReader(file):
            method = row['method'].lower()
            if method in (*BASELINES, *SEMANTIC):
                top = rankings.setdefault(method, {}).setdefault(row['user_id'], [])
                if int(row['rank']) != len(top) + 1:
                    raise ValueError('HW3 archive has an invalid rank sequence')
                top.append(row['ISIN'])
    return rankings


def compare_pools(pools, reference):
    ordered = same_set = symmetric_diff = mismatched_positions = largest_diff = 0
    for current, original in zip(pools, reference, strict=True):
        if len(original) != 50 or len(set(original)) != 50:
            raise ValueError('HW3 archive has an invalid candidate row')
        diff = len(set(current).symmetric_difference(original))
        ordered += current == original
        same_set += diff == 0
        symmetric_diff += diff
        largest_diff = max(largest_diff, diff)
        mismatched_positions += sum(a != b for a, b in zip(current, original, strict=True))
    return {'users': len(pools), 'identical_order_users': ordered, 'identical_set_users': same_set,
            'different_positions_total': mismatched_positions,
            'symmetric_difference_total': symmetric_diff, 'symmetric_difference_max': largest_diff}


def csv_bytes(rows):
    out = io.StringIO(newline='')
    writer = csv.DictWriter(out, fieldnames=rows[0].keys(), lineterminator='\n')
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue().encode('utf-8')


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as file:
        file.write(data)
    Path(file.name).replace(path)


def write_new_result(path, data):
    """Publish a complete file exclusively, including if two evaluations race."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent) as tmp:
        tmp.write(data)
        tmp.flush()
        path.hardlink_to(tmp.name)


def analyze(repo, data_dir, outputs, results, hw3_predictions=None, *, per_user_dir=None):
    per_user_dir = outputs if per_user_dir is None else per_user_dir
    per_user_files = {c: per_user_dir / c / 'per_user_metrics.csv.gz' for c in COHORTS}
    metrics_file, diagnostics_file = results / 'metrics.csv', results / 'diagnostics.json'
    for path in (*per_user_files.values(), metrics_file, diagnostics_file):
        if path.exists() or path.is_symlink():
            raise FileExistsError(f'{path} already exists. Choose fresh --per-user-dir and --results-dir.')

    started = perf_counter()
    sys.path.insert(0, str(repo / 'Alexsandr'))
    from src.stage0 import original_protocol
    from src.stage0_data import digest, file_hash, load_split, source_hashes, starter

    config = json.loads((repo / 'Alexsandr/configs/stage0.json').read_text())
    cutoff, horizon = config['cutoff'], config['horizon_days']
    if (cutoff, horizon) != ('2021-06-01', 30):
        raise ValueError('I0 metrics require the June development window')
    assets, profiles, history, truth, end, excluded, _ = load_split(data_dir, cutoff, horizon)
    hashes = source_hashes(data_dir)
    items = sorted(assets)
    references = reference_scores(repo)
    archived = archived_hw3_predictions(hw3_predictions) if hw3_predictions is not None else None
    summaries, audits, private_rows = [], {}, {}
    for cohort, (config_id, size, expected_active) in COHORTS.items():
        users = starter.select_users(profiles, history, 'warm', size, None)
        protocol = original_protocol(cutoff, end, users, assets, hashes)
        spec = config['protocols'][config_id]
        labels = {uid: sorted(truth.get(uid, ())) for uid in users}
        if (len(items) != 767 or len(users) != size or sum(map(bool, labels.values())) != expected_active
                or any(not history.get(uid) for uid in users)):
            raise ValueError(f'{cohort}: unexpected catalog, activity or cohort size')
        checksums = {'users_sha256': digest(users), 'starter_protocol_hash': digest(protocol)}
        if any(value != spec[key] for key, value in checksums.items() if key in spec):
            raise ValueError(f'{cohort}: reconstructed cohort or protocol differs from its reference')
        reference_hashes = {key: spec[key] for key in checksums if key in spec}
        audit = {'verified_reference_hashes': reference_hashes, 'cutoff': cutoff, 'end_exclusive': end, 'horizon_days': horizon, 'seed': 42,
                 'users': size, 'nonempty_truth_users': expected_active, 'eligible_items': len(items),
                 'ground_truth_sha256': digest(labels), 'eligible_items_sha256': digest(items),
                 **checksums, 'methods': {}}
        audits[cohort] = audit
        cbf_pool = None
        methods = (*BASELINES, *SEMANTIC) if size == 500 else (*BASELINES, *SEMANTIC, *E29)
        for method in methods:
            path = outputs / cohort / (method + '.npz')
            order, input_order, seconds = read_method(path, users, items, method in SEMANTIC)
            pool = order[:, :50]
            if method == 'cbf':
                cbf_pool = pool.copy()
            if method in SEMANTIC:
                audit_reranker(order, input_order, cbf_pool)
                pool = cbf_pool
            item_axis = np.array(items)
            pools, tops = item_axis[pool].tolist(), item_axis[order[:, :10]].tolist()
            pool_hash = digest(list(zip(users, pools, strict=True)))
            method_audit = {'npz_sha256': file_hash(path), 'top50_input_order_sha256': pool_hash,
                            'top10_sha256': digest(list(zip(users, tops, strict=True)))}
            if cohort == 'hw3_500' and archived is not None:
                reference_ranks = archived[method]
                if set(reference_ranks) != set(users):
                    raise ValueError('HW3 prediction reference covers a different cohort')
                for top in reference_ranks.values():
                    starter.validate_ranking(top, items)
                exact = sum(top == reference_ranks[u] for u, top in zip(users, tops, strict=True))
                method_audit['identical_hw3_top10_users'] = exact
                method_audit['archived_top10_sha256'] = digest([(u, reference_ranks[u]) for u in users])
            if method in SEMANTIC:
                method_audit.update(identical_ordered_cbf_inputs=size, cbf_permutations=size)
            if method == 'cbf' and 'candidate_pools_sha256' in spec:
                expected_hash = spec['candidate_pools_sha256']
                if hw3_predictions is not None:
                    emb_file = hw3_predictions.parent.parent / 'embeddings.json'
                    if emb_file.is_file():
                        original = [row['candidate_ids'] for row in json.loads(emb_file.read_text())['records']]
                        if digest(list(zip(users, original, strict=True))) != expected_hash:
                            raise ValueError('HW3 embeddings archive and ordered pool reference disagree')
                        method_audit['archived_pool_comparison'] = compare_pools(pools, original)
                        method_audit['hw3_embeddings_archive_sha256'] = file_hash(emb_file)
                method_audit.update(hw3_pool_reference_sha256=expected_hash,
                                    matches_hw3_pool_reference=pool_hash == expected_hash)
            audit['methods'][method] = method_audit
            rows = [{'user_id': uid, **per_user(top, candidates, set(labels[uid]), history[uid], starter)}
                    for uid, top, candidates in zip(users, tops, pools, strict=True)]
            private_rows.setdefault(cohort, []).extend(dict(method=method, **row) for row in rows)
            metrics = summarize(rows, starter)
            metrics['catalog_coverage_at_10'] = len(np.unique(order[:, :10])) / len(items)
            metrics['catalog_coverage_at_50'] = len(np.unique(pool)) / len(items)
            target, source = references.get((cohort, method), (None, None))
            diff = metrics['ndcg_at_10'] - target if target is not None else None
            summaries.append(dict(cohort=cohort, method=method, **metrics, runtime_seconds=seconds,
                                  reference_ndcg_at_10=target, reference_source=source,
                                  delta_vs_reference=diff,
                                  matches_reference_1e_12=abs(diff) <= 1e-12 if diff is not None else None))
    sources = ['Alexsandr/configs/stage0.json', 'Alexsandr/src/stage0.py',
               'Alexsandr/src/stage0_data.py', 'shared/far-trans/starter.py',
               'Ivan/session3/results/table_results.csv', 'Alexsandr/results/baseline_results.csv',
               'Alexsandr/results/experiment_results.csv']
    revision = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=repo, text=True).strip()
    local_sources = sorted((*SESSION.glob('*.py'), *(SESSION / 'tests').glob('*.py')))
    code = {str(path.relative_to(SESSION)): file_hash(path) for path in local_sources}
    diagnostics = {'git_head': revision, 'session4_source_sha256': code,
                   'analysis_versions': {'python': platform.python_version(), 'numpy': np.__version__},
                   'protocol_and_reference_file_sha256': {s: file_hash(repo / s) for s in sources},
                   'source_sha256': hashes, 'excluded_transaction_rows': excluded,
                   'cohorts': audits, 'metrics': summaries,
                   'definitions': {'primary': 'binary nDCG@10, macro over all warm users, zero for empty truth',
                                   'pool': 'original ordered Top-50 of the generator, CBF for MeanSim and MaxSim',
                                   'oracle': 'IDCG(min(10, |pool intersection truth|)) / IDCG(min(10, |truth|))',
                                   'repeat': 'eligible Buy before cutoff, any historical date',
                                   'contribution': 'discounted gain of hits of the given type / total user IDCG',
                                   'micro': 'sum of hits / sum of targets; each user-ISIN pair has equal weight',
                                   'catalog_coverage': 'distinct items recommended across users / eligible catalog size',
                                   'recall': 'macro over all users, zero for empty denominator; nonempty excludes zero denominators of the metric'},
                   'evaluation_seconds': perf_counter() - started}
    if hw3_predictions is not None:
        diagnostics['hw3_prediction_reference_sha256'] = file_hash(hw3_predictions)
    diagnostics_bytes = (json.dumps(diagnostics, indent=2, allow_nan=False, ensure_ascii=False) + '\n').encode()
    for cohort, rows in private_rows.items():
        write_new_result(per_user_files[cohort], gzip.compress(csv_bytes(rows), mtime=0))
    write_new_result(metrics_file, csv_bytes(summaries))
    write_new_result(diagnostics_file, diagnostics_bytes)
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--repo-root', type=Path, default=SESSION.parents[1])
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, default=SESSION / 'outputs', help='directory containing the two I0 cohorts of input NPZ')
    parser.add_argument('--per-user-dir', type=Path, help='destination for per-user gzip files (default: --output-dir)')
    parser.add_argument('--hw3-predictions', type=Path, help='optional original HW3 predictions.csv for exact Top-10 audit')
    parser.add_argument('--results-dir', type=Path, default=SESSION / 'results/I0')
    args = parser.parse_args()
    for row in analyze(args.repo_root.resolve(), args.data_dir, args.output_dir, args.results_dir,
                       args.hw3_predictions, per_user_dir=args.per_user_dir):
        print(f"{row['cohort']:20} {row['method']:18} {row['ndcg_at_10']:.10f}")


if __name__ == '__main__':
    main()
