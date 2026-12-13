"""Descriptive catalog statistics on the frozen June V0 asset axis."""
from collections import Counter, defaultdict
from statistics import median

from run import hw2, starter


def extended_rows(asset_file, metadata, cutoff):
    ids = metadata["asset_ids"]
    snapshot = starter.latest_before(asset_file, "ISIN", cutoff)
    original = [tuple(metadata["tuples"][i]) for i in metadata["asset_tuple_indices"]]
    result = []
    for isin, saved in zip(ids, original, strict=True):
        asset = snapshot[isin]
        values = hw2.feature_values(asset)
        if values != saved or not asset["timestamp"][:10] or asset["timestamp"][:10] >= cutoff:
            raise ValueError(f"Four-field snapshot differs from V0 for {isin}")
        extra = []
        for field in ("assetName", "marketID"):
            value = asset[field].strip()
            extra.append(hw2.MISSING if value.casefold() in ("", "not_available", "nan") else value)
        result.append(values + tuple(extra))
    return result


def group_profile(sizes):
    """Report group-weighted and asset-weighted summaries with explicit denominators."""
    assets = sum(sizes)
    ambiguous = sum(size for size in sizes if size > 1)
    return dict(assets=assets, distinct_tuples=len(sizes), singleton_groups=sizes.count(1),
                nonunique_assets=ambiguous, nonunique_asset_share=ambiguous / assets,
                mean_group_size=assets / len(sizes), median_group_size=median(sizes),
                mean_group_size_per_asset=sum(size * size for size in sizes) / assets,
                largest_group=max(sizes))


def catalog_tables(rows):
    fields = [*hw2.FIELDS, "assetName", "marketID"]
    coverage = []
    for index, field in enumerate(fields):
        filled = [row[index] for row in rows if row[index] != hw2.MISSING]
        coverage.append(dict(field=field, assets=len(rows), filled=len(filled),
                             coverage=len(filled)/len(rows), distinct_filled_values=len(set(filled))))
    profiles, histograms, largest = [], [], []
    for width, label in [(4, "four"), (5, "four_plus_name"), (6, "four_plus_name_market")]:
        counts = Counter(row[:width] for row in rows)
        profiles.append(dict(fields=label, **group_profile(list(counts.values()))))
        for size, n in sorted(Counter(counts.values()).items()):
            histograms.append(dict(fields=label, group_size=size, groups=n, assets=size*n))
        if width == 4:
            for values, size in sorted(counts.items(), key=lambda item: (-item[1], item[0]))[:10]:
                largest.append(dict(zip(hw2.FIELDS, values, strict=True), assets=size, catalog_share=size/len(rows)))
    strata = defaultdict(list)
    for values, size in Counter(row[:4] for row in rows).items():
        missing = values.count(hw2.MISSING)
        strata["missing_count", str(missing)].append(size)
        strata["completeness", "incomplete" if missing else "complete"].append(size)
    missing_rows = [dict(grouping=grouping, stratum=stratum, **group_profile(sizes))
                    for (grouping, stratum), sizes in sorted(strata.items())]
    return {"field_coverage": coverage, "catalog_summary": profiles, "group_size_distribution": histograms,
            "largest_groups": largest, "missingness": missing_rows}
