"""Score one FKN final-project Top-10 submission using the frozen protocol."""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

from far_trans_starter import starter

PACKAGE = Path(__file__).resolve().parent


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def predictions(path, users, assets, k, method):
    by_user = defaultdict(dict)
    methods = set()
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.DictReader(f)
        if reader.fieldnames != ['method', 'user_id', 'rank', 'ISIN']:
            raise ValueError('Expected CSV header: method,user_id,rank,ISIN')
        for row in reader:
            if None in row or any(v is None or not v for v in row.values()):
                raise ValueError(f'Malformed row at CSV line {reader.line_num}')
            label, user, rank, asset = (row[k] for k in reader.fieldnames)
            if method is not None and label != method:
                continue
            methods.add(label)
            if len(methods) > 1:
                raise ValueError('Expected exactly one method; use --method for a local multi-method file')
            if user not in users or asset not in assets:
                raise ValueError(f'Unknown user or ineligible ISIN at CSV line {reader.line_num}')
            if rank not in {str(i) for i in range(1, k + 1)}:
                raise ValueError(f'Invalid rank at CSV line {reader.line_num}')
            rank = int(rank)
            if rank in by_user[user]:
                raise ValueError(f'Duplicate rank at CSV line {reader.line_num}')
            by_user[user][rank] = asset
    if len(methods) != 1:
        raise ValueError('Expected exactly one method; use --method for a local multi-method file')
    if by_user.keys() != users:
        raise ValueError(f'Missing {len(users - by_user.keys())} required users')
    for user, order in by_user.items():
        if len(order) != k or len(set(order.values())) != k:
            raise ValueError(f'User {user} needs {k} ranks with distinct ISINs')
    return methods.pop(), by_user


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--predictions', type=Path, required=True)
    parser.add_argument('--method', help='Select one method from a local multi-method CSV')
    args = parser.parse_args()
    try:
        path = PACKAGE / 'protocol.json'
        protocol = json.loads(path.read_text(encoding='utf-8'))
        for name, digest in protocol['source_sha256'].items():
            if sha256(args.data_dir / name) != digest:
                raise ValueError(f'Dataset checksum does not match the frozen protocol: {name}')
        user_file = PACKAGE / protocol['users_file']
        if sha256(user_file) != protocol['users_sha256']:
            raise ValueError('User list checksum does not match the frozen protocol')
        assets, profiles, history, truth, end, excluded = starter.load_data(
            args.data_dir, protocol['cutoff'], protocol['horizon_days'])
        users = starter.select_users(profiles, history, protocol['cohort'], None, user_file)
        if (len(users) != protocol['users'] or len(assets) != protocol['eligible_assets']
                or end != protocol['end_exclusive'] or not all(history.get(u) for u in users)
                or protocol['k'] != 10 or protocol['repeat_allowed'] is not True):
            raise ValueError('Loaded evaluation data does not match the frozen protocol')
        k = protocol['k']
        method, rankings = predictions(args.predictions, set(users), assets, k, args.method)
        records = []
        for user in users:
            ranking = [rankings[user][i] for i in range(1, k + 1)]
            relevant = truth.get(user, set())
            records.append({'relevant_count': len(relevant), 'ndcg_at_10': starter.ndcg10(ranking, relevant)})
        summary = starter.aggregate(records)
        if summary['nonempty_truth_users'] != protocol['nonempty_truth']:
            raise ValueError('Number of nonempty evaluation users does not match the protocol')
        print(json.dumps({'method': method, 'protocol_sha256': sha256(path),
                          'predictions_sha256': sha256(args.predictions),
                          'excluded_rows': excluded, 'metrics': summary}, indent=2))
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))


if __name__ == '__main__':
    main()
