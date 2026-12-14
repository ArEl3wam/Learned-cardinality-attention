"""Experiment configs: experiments/experiments.toml, with [defaults] and `extends` inheritance."""
import os
import tomllib

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONFIG_FILE = os.path.join(ROOT, "experiments", "experiments.toml")

# Keys passed to the model constructor (everything else is training or evaluation).
MODEL_KEYS = ("layers", "heads", "dropout", "scope", "norm_first", "pool", "output_act")
# Keys that only describe the experiment for the task plan; ignored by training.
META_KEYS = ("extends", "phase", "owner", "question", "abstract")
TRAIN_KEYS = ("model", "queries", "epochs", "batch", "hid", "lr", "lr_schedule", "clip", "warmup",
              "shuffle", "best_val", "save_ckpt", "loss", "tail_frac", "tail_weight", "no_bitmaps",
              "mc_samples")


def _read():
    with open(CONFIG_FILE, "rb") as f:
        return tomllib.load(f)


def _resolve(name, table, seen=()):
    if name not in table:
        raise SystemExit("Unknown experiment '{}'. Run with --list to see them.".format(name))
    if name in seen:
        raise SystemExit("Circular 'extends' at '{}'".format(name))
    entry = dict(table[name])
    parent = entry.get("extends")
    base = _resolve(parent, table, seen + (name,)) if parent else {}
    base.pop("abstract", None)  # being a base is not inherited
    base.update(entry)
    return base


def _parse_value(text):
    low = text.lower()
    if low in ("true", "false"):
        return low == "true"
    for cast in (int, float):
        try:
            return cast(text)
        except ValueError:
            pass
    return text


def load_experiment(name, overrides=()):
    data = _read()
    cfg = dict(data["defaults"])
    cfg.update(_resolve(name, data["experiments"]))
    for item in overrides:
        if "=" not in item:
            raise SystemExit("--set expects KEY=VALUE, got '{}'".format(item))
        k, v = item.split("=", 1)
        cfg[k.strip()] = _parse_value(v.strip())
    unknown = set(cfg) - set(MODEL_KEYS) - set(META_KEYS) - set(TRAIN_KEYS)
    if unknown:
        raise SystemExit("Unknown config keys: {}".format(", ".join(sorted(unknown))))
    for k in META_KEYS:
        cfg.pop(k, None)
    return cfg


def list_experiments():
    data = _read()
    exps = data["experiments"]
    print("{:22s} {:6s} {:6s} {}".format("experiment", "phase", "owner", "question"))
    for name in exps:
        if exps[name].get("abstract"):
            continue
        e = _resolve(name, exps)
        print("{:22s} {:6s} {:6s} {}".format(name, str(e.get("phase", "")), str(e.get("owner", "")),
                                             e.get("question", "")))
