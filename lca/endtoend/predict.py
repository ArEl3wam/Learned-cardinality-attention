"""Export a trained model's cardinality estimates for every sub-plan.

    python -m lca.endtoend.predict results/e2e-attn-stable/seed1.pt job-light
writes endtoend/out/cards_<experiment>_<workload>.json  (aligned with subplans_<workload>.json)

Bitmaps come from workloads/<w>.bitmaps: a bitmap depends only on its own table's
predicates, so a sub-plan just selects the rows of its tables.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from lca.data import _encode, _make_dataset, _read_bitmaps, _read_csv, load_schema
from lca.evaluate import qerrors, stats
from lca.config import ROOT
from lca.models import build_model

OUT = ROOT / "endtoend" / "out"


def main(ckpt_path, workload):
    ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg, min_v, max_v = ck["config"], ck["min_val"], ck["max_val"]
    schema = load_schema()
    assert (schema.min_val, schema.max_val) == (min_v, max_v), "schema/checkpoint label range mismatch"
    model = build_model(tuple(ck["feats"]), cfg)
    model.load_state_dict(ck["model_state"])
    model.eval()

    subs = json.loads((OUT / f"subplans_{workload}.json").read_text())
    prefix = ROOT / "workloads" / workload
    tables, _, _, _ = _read_csv(prefix)
    samples = _read_bitmaps(prefix, tables, cfg["no_bitmaps"])

    s_t, p_t, j_t, s_samp = [], [], [], []
    for s in subs:
        q = s["qid"]
        s_t.append([tables[q][i] for i in s["table_idx"]])
        s_samp.append(samples[q][s["table_idx"]])
        p_t.append(s["preds"])
        j_t.append(s["joins"])
    s_enc, p_enc, j_enc = _encode(s_t, s_samp, p_t, j_t, schema)
    # pad to a fixed shape: the models mask padding, and 4 joins is the workload maximum
    ds = _make_dataset(s_enc, p_enc, j_enc, np.zeros(len(subs)),
                       max(len(x) for x in j_enc), max(len(x) for x in p_enc))
    with torch.no_grad():
        pred = torch.cat([model(*b[:-1]).view(-1) for b in DataLoader(ds, batch_size=512)]).numpy()

    log_card = pred.astype(np.float64) * (max_v - min_v) + min_v
    card = np.maximum(np.round(np.exp(np.clip(log_card, -50, 50))), 1.0)
    name = Path(ckpt_path).parent.name
    out = OUT / f"cards_{name}_{workload}.json"
    out.write_text(json.dumps({"model": name, "cards": card.tolist()}))

    # round-trip check on the full queries against the original saved results
    full = [i for i, s in enumerate(subs) if s["is_full"]]
    q = qerrors(pred[full], [subs[i]["label"] for i in full], min_v, max_v)
    st = stats(q)
    print(f"{name}: full-query q-error median {st['median']:.3f}  p95 {st['p95']:.1f}  -> {out}")
    ref = ROOT / "results" / name / "seed1.json"
    if ref.exists():
        r = json.loads(ref.read_text())["workloads"][workload]["overall"]
        print(f"  reference from training run: median {r['median']:.3f}  p95 {r['p95']:.1f}")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else "job-light")
