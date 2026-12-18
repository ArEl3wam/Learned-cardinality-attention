"""Experiment configs loaded from experiments/experiments.toml."""
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
CONFIG_FILE = ROOT / "experiments" / "experiments.toml"

WORKLOADS = ("synthetic", "scale", "job-light")
N_SAMPLES = 1000
META_KEYS = ("extends", "phase", "question", "abstract")


def _read():
    with open(CONFIG_FILE, "rb") as f:
        return tomllib.load(f)


def _resolve(name, table):
    entry = dict(table[name])
    parent = entry.get("extends")
    base = _resolve(parent, table) if parent else {}
    base.pop("abstract", None)
    return {**base, **entry}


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
    cfg = {**data["defaults"], **_resolve(name, data["experiments"])}
    for item in overrides:
        k, v = item.split("=", 1)
        cfg[k.strip()] = _parse_value(v.strip())
    return {k: v for k, v in cfg.items() if k not in META_KEYS}


def list_experiments():
    exps = _read()["experiments"]
    print(f"{'experiment':22s} {'phase':6s} question")
    for name, raw in exps.items():
        if not raw.get("abstract"):
            e = _resolve(name, exps)
            print(f"{name:22s} {str(e.get('phase', '')):6s} {e.get('question', '')}")
