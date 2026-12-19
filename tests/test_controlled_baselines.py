"""Tests for Branch 02: controlled baseline configs, parameter parity, and output-head bounds."""
from __future__ import annotations

import numpy as np
import torch

from lca.config import load_experiment
from lca.data import load_schema
from lca.db.bitmaps import unnormalize_cardinality
from lca.models import build_model
from lca.research import TRAIN_MAX_CARDINALITY
from lca.research.branch02_baselines import BASELINE_EXPERIMENTS


class TestControlledBaselines:
    def test_parameter_counts_and_capacity_matching(self):
        schema = load_schema()
        params = {}
        for exp in BASELINE_EXPERIMENTS:
            cfg = load_experiment(exp)
            m = build_model(schema.feats, cfg)
            params[exp] = sum(p.numel() for p in m.parameters())

        assert params["mscn-stable"] == 657_665
        assert params["mscn-matched"] == 1_192_689
        assert params["attn-stable"] == 1_185_537
        # Capacity control within 1% of AttentionMSCN parameter count
        rel_diff = abs(params["mscn-matched"] - params["attn-stable"]) / params["attn-stable"]
        assert rel_diff < 0.01

        # Loss / output-head variants preserve exact parameter counts
        assert params["attn-logmse"] == params["attn-stable"]
        assert params["attn-unbounded"] == params["attn-stable"]
        assert params["attn-qerror-unbounded"] == params["attn-stable"]
        assert params["mscn-matched-logmse"] == params["mscn-matched"]
        assert params["mscn-matched-unbounded"] == params["mscn-matched"]

    def test_factorial_loss_and_output_act_separation(self):
        expected = {
            "mscn-stable": ("qerror", "sigmoid"),
            "mscn-matched": ("qerror", "sigmoid"),
            "attn-stable": ("qerror", "sigmoid"),
            "attn-logmse": ("logmse", "sigmoid"),
            "attn-unbounded": ("logmse", "none"),
            "attn-qerror-unbounded": ("qerror", "none"),
            "mscn-matched-logmse": ("logmse", "sigmoid"),
            "mscn-matched-unbounded": ("logmse", "none"),
        }
        for exp, (exp_loss, exp_act) in expected.items():
            cfg = load_experiment(exp)
            assert cfg["loss"] == exp_loss, f"{exp}: expected loss={exp_loss}"
            assert cfg.get("output_act", "sigmoid") == exp_act, f"{exp}: expected output_act={exp_act}"

    def test_sigmoid_vs_unbounded_output_ceiling(self):
        schema = load_schema()
        # Sigmoid output in (0, 1) cannot exceed exp(max_val) ~ 460,456,073
        sig_max = float(unnormalize_cardinality(1.0, schema.min_val, schema.max_val))
        assert abs(sig_max - TRAIN_MAX_CARDINALITY) <= 2.0

        # Unbounded model with positive final bias > 1.0 predicts strictly above TRAIN_MAX_CARDINALITY
        cfg_unb = load_experiment("attn-unbounded")
        m_unb = build_model(schema.feats, cfg_unb).eval()
        with torch.no_grad():
            m_unb.out[-1].weight.zero_()
            m_unb.out[-1].bias.fill_(1.15)
            s = torch.zeros(1, 2, schema.feats[0])
            p = torch.zeros(1, 1, schema.feats[1])
            j = torch.zeros(1, 1, schema.feats[2])
            sm = torch.ones(1, 2, 1)
            pm = torch.ones(1, 1, 1)
            jm = torch.ones(1, 1, 1)
            pred_norm = float(m_unb(s, p, j, sm, pm, jm).item())
        est = float(unnormalize_cardinality(pred_norm, schema.min_val, schema.max_val))
        assert est > TRAIN_MAX_CARDINALITY * 10
