"""Run a whole batch of experiments, filtered by owner and/or phase. Finished runs are skipped,
so you can stop it (Ctrl+C) and start it again at any time.

    uv run python -m lca.sweep --owner A --phase 1 --cuda      # Ahmed's phase-1 runs
    uv run python -m lca.sweep --owner B                        # everything assigned to B
    uv run python -m lca.sweep --only mscn-tail attn-tail --seeds 1 2 3
    uv run python -m lca.sweep --owner B --dry-run              # just show what would run
"""
import argparse
import os

from lca.config import _read, _resolve, load_experiment
from lca.run import ROOT, run_one


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--owner", nargs="+", help="owner letters, e.g. A or B C")
    ap.add_argument("--phase", nargs="+", help="phases, e.g. 1 2 S1")
    ap.add_argument("--only", nargs="+", help="explicit experiment names")
    ap.add_argument("--seeds", type=int, nargs="+", default=[1, 2, 3])
    ap.add_argument("--cuda", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    exps = _read()["experiments"]
    todo = []
    for name in exps:
        e = _resolve(name, exps)
        if exps[name].get("abstract"):
            continue
        if a.only and name not in a.only:
            continue
        if a.owner and str(e.get("owner")) not in a.owner:
            continue
        if a.phase and str(e.get("phase")) not in a.phase:
            continue
        todo.append(name)

    # Seed-major order: every experiment gets seed 1 before any gets seed 2,
    # so a partial run still gives a complete first comparison.
    jobs = [(n, s) for s in a.seeds for n in todo]
    pending = [(n, s) for n, s in jobs
               if not os.path.exists(os.path.join(ROOT, "results", n, "seed{}.json".format(s)))]
    print("{} experiments x {} seeds = {} runs, {} still to do".format(len(todo), len(a.seeds), len(jobs), len(pending)))
    for n, s in pending:
        print("  ", n, "seed", s)
    if a.dry_run:
        return
    for i, (n, s) in enumerate(pending, 1):
        print("\n[{}/{}]".format(i, len(pending)), flush=True)
        run_one(n, load_experiment(n), s, a.cuda, force=False)


if __name__ == "__main__":
    main()
