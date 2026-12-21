"""Regression and workflow checks with fixed data and untrained weights only."""
import csv
import io
import json
import math
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from common.config import (DATA, DATASETS, EVALUATION, FINAL, MODELS, TRAIN_FILE, TRAIN_MAX,
                           TRAIN_SIZE, LossType, artifact_dir)
from common.data import (Predicate, Query, QueryEncoder, Schema, bitmaps_for, fit_normalizer,
                         normalize, read_queries, sample_bitmaps, statistics_batch)
from common.statistics import StatisticalEstimator, catalog
from evaluation.evaluate import query_index, run
from evaluation.metrics import metrics, qerror
from evaluation.report import archived_report, branch16, live_report, records
from inference.predict import Predictor, decode
from models.attention_mscn import AttentionMSCN
from models.cardinality_correction_mscn import CardinalityCorrectionMSCN
from models.factory import build_model
from models.mscn import MSCN
from training.losses import compute_loss, targets
from training.train import save_artifacts


class Equations(unittest.TestCase):
    def test_empty_and_unfiltered_tables(self) -> None:
        estimator = StatisticalEstimator({"title": 10, "cast_info": 10000})
        result = estimator.estimate(["title", "cast_info"], [1000, 0])
        selectivity = (1000.5 / 1001) * (0.5 / 1001)
        self.assertAlmostEqual(result.cardinality, 10000 * selectivity)
        np.testing.assert_allclose(result.context(), [1, .5, math.log(selectivity) / 2,
                                                      math.log(10000 * selectivity), math.log(10000)])
        self.assertEqual(estimator.estimate(["title"], [0]).log_cardinality, 0)

    def test_conjunction_and_nulls(self) -> None:
        column = np.resize([1., 2., np.nan, 3.], 1000)
        q = Query(("title t",), ("",), (Predicate("t.kind_id", ">", 1), Predicate("t.kind_id", "<", 3)))
        self.assertEqual(sample_bitmaps(q, {"t.kind_id": column}).sum(), 250)
        with self.assertRaises(ValueError):
            sample_bitmaps(Query(("title t", "cast_info ci"), ("",), ()), {})

    def test_train_only_normalization(self) -> None:
        context = np.array([[1, 0], [3, 0], [9999, 0]], np.float32)
        norm = fit_normalizer(context[:2])
        np.testing.assert_allclose(norm["std"], [1, 1e-6])
        np.testing.assert_allclose(normalize(context, norm)[:, 0], [-1, 1, 9997])

    def test_residual_target_loss_and_reconstruction(self) -> None:
        base = np.log([21.2, 70., 1., 100.])
        np.testing.assert_array_equal(decode(np.zeros(4), base), [21, 70, 1, 100])
        np.testing.assert_array_equal(decode(np.full(4, math.log(2)), base), [42, 140, 2, 200])
        np.testing.assert_allclose(targets(np.array([106, 35, 0, 100]), base), np.log([5, .5, 1, 1]))
        np.testing.assert_allclose(decode(np.array([-100., 100.]), base[:2]), [1., math.exp(40)])
        self.assertAlmostEqual(compute_loss(torch.tensor([2.]), torch.zeros(1), LossType.HUBER).item(), 1.5)

    def test_positive_and_zero_scores(self) -> None:
        self.assertEqual(qerror(2, 10), qerror(10, 2))
        self.assertEqual(qerror(2, 10), 5)
        self.assertEqual(qerror(0, 0), 1)
        self.assertEqual(qerror(4, 0), 4)


class RealQueries(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        torch.set_num_threads(1)
        torch.manual_seed(73)
        cls.schema = Schema(**json.loads((DATA / "schema.json").read_text()))
        cls.path = EVALUATION / (DATASETS["scale"] + ".csv")
        cls.queries, cls.cards = read_queries(cls.path)
        cls.pair = [cls.queries[53], Query(("title t",), ("",), ())]
        cls.bits = bitmaps_for(cls.path, cls.pair, True)
        cls.inputs = QueryEncoder(cls.schema).encode(cls.pair, cls.bits)

    def test_training_split_and_frozen_schema(self) -> None:
        queries, cards = read_queries(TRAIN_FILE)
        self.assertEqual((len(cards), cards[:TRAIN_SIZE].max()), (100000, TRAIN_MAX))
        train = Schema.fit(queries[:TRAIN_SIZE])
        self.assertEqual((train.tables, train.cols, train.ops, train.joins),
                         (self.schema.tables, self.schema.cols, self.schema.ops, self.schema.joins))

    def test_scale_54(self) -> None:
        self.assertEqual(self.cards[53], 464212226736)
        self.assertAlmostEqual(self.cards[53] / TRAIN_MAX, 1008.157, places=3)
        np.testing.assert_array_equal(self.bits[0].sum(1), [1000, 1000, 652, 1000, 1000])
        bases, ctx = statistics_batch(self.pair, self.bits, StatisticalEstimator(catalog()[0]))
        self.assertAlmostEqual(math.exp(bases[0]), 255474055.84, places=3)
        np.testing.assert_allclose(ctx[0], [0, 0, -.08598843, 19.35863142, 19.78857356])

    def test_encoding_masks_and_sample_sources(self) -> None:
        t, p, j, tm, pm, jm = self.inputs
        self.assertEqual((t.size(2), p.size(2), j.size(2)), (1006, 13, 6))
        np.testing.assert_array_equal(t[0, :, 6:], self.bits[0])
        self.assertEqual((tm[1].sum(), pm[1].sum(), jm[1].sum()), (1, 1, 1))
        self.assertEqual((p[1].sum(), j[1].sum()), (0, 1))
        packed = bitmaps_for(self.path, self.queries, False)
        self.assertEqual(packed[53][2].sum(), 648)

    def test_label_free_inference(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "query.csv"
            path.write_text(self.path.read_text().splitlines()[53].rsplit("#", 1)[0])
            rows, labels = read_queries(path)
            self.assertTrue(np.isnan(labels[0]))
            self.assertEqual(rows[0], self.queries[53])
            prediction = Predictor.statistical().predict(rows[0], self.bits[0])
            self.assertAlmostEqual(prediction, 255474055.84, places=3)

    @torch.no_grad()
    def test_classes_parameter_counts_and_output_bounds(self) -> None:
        expected = {"mscn": (MSCN, 657665), "mscn-matched": (MSCN, 1192689),
                    "attn-stable": (AttentionMSCN, 1185537), "mscn-unbounded": (MSCN, 657665),
                    "attn-unbounded": (AttentionMSCN, 1185537), FINAL: (CardinalityCorrectionMSCN, 1194977)}
        self.assertEqual(set(MODELS), set(expected))
        for name, cfg in MODELS.items():
            with self.subTest(name=name):
                model = build_model(cfg, self.schema).eval()
                self.assertEqual((type(model), sum(p.numel() for p in model.parameters())), expected[name])
                args = (*self.inputs, torch.zeros(2, 5)) if cfg.correction else self.inputs
                self.assertTrue(torch.isfinite(model(*args)).all())
                model.out[-1].weight.zero_()
                model.out[-1].bias.fill_(2.)
                y = model(*args).flatten()
                linear = torch.full((2,), 2.)
                torch.testing.assert_close(y, linear.sigmoid() if cfg.bounded else linear)
                if not cfg.correction:
                    self.assertEqual(bool((decode(y.numpy()) > TRAIN_MAX).all()), not cfg.bounded)

    def test_artifact_roundtrip_without_training_data(self) -> None:
        self.assertNotEqual(artifact_dir("attn-stable", 1, True), artifact_dir("attn-stable", 1, False))
        with tempfile.TemporaryDirectory() as temp:
            folder = Path(temp) / "run"
            model = build_model(MODELS[FINAL], self.schema)
            norm = {"mean": [0.] * 5, "std": [1.] * 5}
            save_artifacts(folder, model, FINAL, self.schema, 1, True, norm, 0, [])
            with patch("common.data.Schema.fit", side_effect=AssertionError("Unexpected fit")):
                loaded = Predictor.from_checkpoint(folder / "model.pt")
                original = Predictor(FINAL, 1, True, StatisticalEstimator(catalog()[0]), model,
                                     QueryEncoder(self.schema), norm)
                np.testing.assert_array_equal(loaded.predict_batch(self.pair, self.bits),
                                              original.predict_batch(self.pair, self.bits))
            self.assertEqual(json.loads((folder / "training_history.json").read_text())["experiment"], FINAL)
            with self.assertRaises(FileExistsError):
                save_artifacts(folder, model, FINAL, self.schema, 1, True, norm, 0, [])
            ckpt = torch.load(folder / "model.pt", weights_only=True)
            ckpt["sample_fingerprint"] = "wrong"
            torch.save(ckpt, folder / "wrong.pt")
            with self.assertRaisesRegex(ValueError, "fingerprint"):
                Predictor.from_checkpoint(folder / "wrong.pt")

    def test_live_evaluation_and_report(self) -> None:
        with tempfile.TemporaryDirectory() as temp, redirect_stdout(io.StringIO()) as output:
            folder = run(Predictor.statistical(), "all", Path(temp))
            scores = json.loads((folder / "metrics.json").read_text())["datasets"]
            self.assertEqual(set(scores), set(DATASETS))
            self.assertEqual(scores["scale"]["all"]["n"], 500)
            self.assertEqual(scores["scale"]["overlap_excluded"]["n"], 319)
            self.assertEqual(scores["job-light"]["overlap_excluded"]["n"], 60)
            self.assertEqual(scores["independent_dev_zero"]["metric"], "shifted_qerror")
            with (folder / "scale.csv").open() as stream:
                row = list(csv.DictReader(stream))[53]
            self.assertEqual(row["query_id"], "scale_0054")
            self.assertAlmostEqual(float(row["predicted"]), 255474055.84, places=3)
            live_report(folder)
            self.assertIn("LIVE EVALUATION", output.getvalue())

    def test_reordered_queries_rejected(self) -> None:
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "changed.csv"
            path.write_text("\n".join(reversed(self.path.read_text().splitlines())))
            with self.assertRaisesRegex(ValueError, "order"):
                query_index("scale", path)

    def test_development_metrics(self) -> None:
        data = list(branch16())
        self.assertEqual(len(data), 5845)
        self.assertEqual(sum(int(row["overlap"]) for row, *_ in data), 191)
        dev = [e for row, _, _, e in data if row["workload"] == "independent_dev"]
        self.assertEqual(len(dev), 250)
        measured = [metrics(col) for col in zip(*dev)]
        np.testing.assert_allclose([(m.median, m.geo_mean, m.p95) for m in measured],
                                   [[2.47, 5.42, 484.90], [7.16, 13.03, 1148.52],
                                    [2.60, 4.38, 135.22]], atol=.005, rtol=0)

    def test_main_archive(self) -> None:
        above, counts = [], {}
        for row in records("main"):
            counts[row["model"]] = counts.get(row["model"], 0) + 1
            if float(row["pred_log"]) > math.log(TRAIN_MAX):
                above.append((row["model"], row["seed"], row["query_id"]))
        self.assertEqual(counts, {name: 3 * 5570 for name in MODELS if name != FINAL})
        self.assertEqual(above, [("attn-unbounded", "2", "synthetic_1626")])
        with redirect_stdout(io.StringIO()) as output:
            archived_report()
        self.assertIn("135.22", output.getvalue())
