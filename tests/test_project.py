"""Small defense checks. No optimizer steps or trained weights are needed."""
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch

from lca.config import EXPERIMENTS, FINAL, ROOT, TRAIN_MAX
from lca.data import (build_schema, encode, fit_normalizer, load_samples, normalize,
                      read_bitmaps, read_queries, sample_bitmaps, statistics_batch)
from lca.report import branch16, metrics, qerror, records
from lca.run import build_model
from lca.statistics import base_cardinality, statistical_estimate
from lca.train import compute_loss, decode, targets


class Equations(unittest.TestCase):
    def test_empty_and_unfiltered_tables(self):
        log_base, features = statistical_estimate(
            ["title", "cast_info"], [1000, 0], {"title": 10, "cast_info": 10000})
        selectivity = (1000.5 / 1001) * (0.5 / 1001)
        self.assertAlmostEqual(base_cardinality(log_base), 10000 * selectivity)
        np.testing.assert_allclose(features, [1, .5, math.log(selectivity) / 2, log_base, math.log(10000)])
        self.assertEqual(statistical_estimate(["title"], [0], {"title": 10})[0], 0)

    def test_selectivity_uses_conjunction_and_rejects_nulls(self):
        column = np.resize([1., 2., np.nan, 3.], 1000)
        q = (["title t"], [""], [["t.kind_id", ">", "1"], ["t.kind_id", "<", "3"]])
        self.assertEqual(sample_bitmaps(q, {"t.kind_id": column}).sum(), 250)
        with self.assertRaises(ValueError):
            sample_bitmaps((["title t", "cast_info ci"], [""], []), {})

    def test_train_only_normalization(self):
        context = np.array([[1, 0], [3, 0], [9999, 0]], np.float32)
        norm = fit_normalizer(context[:2])
        np.testing.assert_allclose(norm["std"], [1, 1e-6])
        np.testing.assert_allclose(normalize(context, norm)[:, 0], [-1, 1, 9997])

    def test_residual_target_loss_and_reconstruction(self):
        base = np.log([21.2, 70., 1., 100.])
        np.testing.assert_array_equal(decode(np.zeros(4), base), [21, 70, 1, 100])
        np.testing.assert_array_equal(decode(np.full(4, math.log(2)), base), [42, 140, 2, 200])
        np.testing.assert_allclose(targets([106, 35, 0, 100], base), np.log([5, .5, 1, 1]))
        np.testing.assert_allclose(decode([-100., 100.], base[:2]), [1., math.exp(40)])
        self.assertAlmostEqual(compute_loss(torch.tensor([2.]), torch.zeros(1), "huber").item(), 1.5)

    def test_positive_and_zero_scores(self):
        self.assertEqual(qerror(2, 10), qerror(10, 2))
        self.assertEqual(qerror(2, 10), 5)
        self.assertEqual(qerror(0, 0), 1)
        self.assertEqual(qerror(4, 0), 4)


class RealQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        queries, labels = read_queries(ROOT / "data/train.csv")
        cls.schema = build_schema(queries)
        assert len(queries) == 100000 and labels[:90000].max() == TRAIN_MAX
        cls.path = ROOT / "workloads/scale.csv"
        cls.queries, cls.cards = read_queries(cls.path)
        cls.pair = [cls.queries[53], (["title t"], [""], [[""]])]
        samples = load_samples()
        cls.bits = [sample_bitmaps(q, samples) for q in cls.pair]
        cls.inputs = encode(cls.pair, cls.bits, cls.schema)

    def test_scale_54(self):
        self.assertEqual(self.cards[53], 464212226736)
        self.assertAlmostEqual(self.cards[53] / TRAIN_MAX, 1008.157, places=3)
        np.testing.assert_array_equal(self.bits[0].sum(1), [1000, 1000, 652, 1000, 1000])
        bases, ctx = statistics_batch(self.pair, self.bits)
        self.assertAlmostEqual(base_cardinality(bases[0]), 255474055.84, places=3)
        np.testing.assert_allclose(ctx[0], [0, 0, -.08598843, 19.35863142, 19.78857356])

    def test_encoding_and_masks(self):
        t, p, j, tm, pm, jm = self.inputs
        self.assertEqual((t.size(2), p.size(2), j.size(2)), (1006, 13, 6))
        np.testing.assert_array_equal(t[0, :, 6:], self.bits[0])
        self.assertEqual((tm[1].sum(), pm[1].sum(), jm[1].sum()), (1, 1, 1))
        self.assertEqual((p[1].sum(), j[1].sum()), (0, 1))
        packed = read_bitmaps(self.path.with_suffix(".bitmaps"), self.queries)
        self.assertEqual(packed[53].shape, (5, 1000))
        self.assertFalse(np.array_equal(packed[53], self.bits[0]))

    def test_query_without_label(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "query.csv"
            path.write_text(self.path.read_text().splitlines()[53].rsplit("#", 1)[0])
            rows, labels = read_queries(path)
            self.assertTrue(np.isnan(labels[0]))
            self.assertEqual(rows[0], self.queries[53])

    @torch.no_grad()
    def test_all_forward_passes_and_output_bounds(self):
        for name, cfg in EXPERIMENTS.items():
            with self.subTest(name=name):
                model = build_model(cfg, self.schema).eval()
                count = 1185537 if cfg.attention else (1192689 if cfg.width == 368 else 657665)
                self.assertEqual(sum(p.numel() for p in model.parameters()), 1194977 if cfg.correction else count)
                args = (*self.inputs, torch.zeros(2, 5)) if cfg.correction else self.inputs
                self.assertTrue(torch.isfinite(model(*args)).all())
                model.out[-1].weight.zero_()
                model.out[-1].bias.fill_(2.)
                y = model(*args).flatten()
                expected = torch.full((2,), 2.)
                torch.testing.assert_close(y, expected.sigmoid() if cfg.bounded else expected)
                if not cfg.correction:
                    self.assertEqual(bool((decode(y.numpy()) > TRAIN_MAX).all()), not cfg.bounded)

    def test_archived_development_metrics(self):
        data = list(branch16())
        self.assertEqual(len(data), 5845)
        self.assertEqual(sum(int(row["overlap"]) for row, *_ in data), 191)
        dev = [e for row, _, _, e in data if row["workload"] == "independent_dev"]
        self.assertEqual(len(dev), 250)
        measured = [metrics(col)[:3] for col in zip(*dev)]
        np.testing.assert_allclose(measured, [[2.47, 5.42, 484.90], [7.16, 13.03, 1148.52],
                                              [2.60, 4.38, 135.22]], atol=.005, rtol=0)

    def test_main_crossings(self):
        above = [(r["model"], r["seed"], r["query_id"]) for r in records("main")
                 if float(r["pred_log"]) > math.log(TRAIN_MAX)]
        self.assertEqual(above, [("attn-unbounded", "2", "synthetic_1626")])
