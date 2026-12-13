import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import analyze
from ivan import ensure_catalog_cache


class I0ReplayTests(unittest.TestCase):
    def test_analysis_rejects_each_existing_destination_before_reading_inputs(self):
        for name in ('hw3_500/per_user_metrics.csv.gz', 'dev_vladislav_2000/per_user_metrics.csv.gz',
                     'metrics.csv', 'diagnostics.json'):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                private, results = root / 'private', root / 'results'
                existing = (private if name.endswith('.gz') else results) / name
                existing.parent.mkdir(parents=True)
                existing.write_bytes(b'accepted')
                with self.assertRaises(FileExistsError):
                    analyze.analyze(root, root / 'missing-data', root / 'inputs', results, per_user_dir=private)
                self.assertEqual(existing.read_bytes(), b'accepted')
                self.assertEqual([p for p in root.rglob('*') if p.is_file()], [existing])

    def test_default_private_destination_and_exclusive_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            dest = root / 'outputs/hw3_500/per_user_metrics.csv.gz'
            analyze.write_new_result(dest, b'first')
            with self.assertRaises(FileExistsError):
                analyze.analyze(root, root / 'missing-data', root / 'outputs', root / 'results')
            with self.assertRaises(FileExistsError):
                analyze.write_new_result(dest, b'second')
            self.assertEqual(dest.read_bytes(), b'first')
            self.assertEqual(list(dest.parent.iterdir()), [dest])

    def test_full_imported_hits_persist_without_encoding(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[2] / 'session2'))
        import embedding_reranker as rr

        vectors = rr.torch.eye(3, dtype=rr.torch.float32)
        metadata = {'model': 'synthetic', 'settings': {'embedding_dimensions': 3}}
        texts = ['a', 'b', 'a', 'c']
        for existing_count in (0, 1, 3):
            with self.subTest(existing_count=existing_count), tempfile.TemporaryDirectory() as tmp:
                target = Path(tmp)
                cache = rr.EmbeddingCache(target, metadata)
                if existing_count:
                    cache.ensure(['a', 'b', 'c'][:existing_count], lambda _: vectors[:existing_count])
                full_before = cache.path.read_bytes() if existing_count == 3 else None
                for text, vector in zip(('a', 'b', 'c'), vectors):
                    cache.vectors.setdefault(text, vector)
                encode = Mock(side_effect=AssertionError('unexpected model call'))
                stats = ensure_catalog_cache(cache, texts, encode)
                encode.assert_not_called()
                self.assertEqual((stats['cache_hits'], stats['cache_misses']), (3, 0))
                reloaded = rr.EmbeddingCache(target, metadata)
                self.assertTrue(rr.torch.equal(reloaded.get(texts), cache.get(texts)))
                if full_before is not None:
                    self.assertEqual(cache.path.read_bytes(), full_before)
