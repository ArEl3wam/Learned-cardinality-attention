"""True cardinality of every sub-plan, computed by PostgreSQL. This is the oracle column.

Usage: python -m lca.endtoend.truecards job-light 300

The last argument is the timeout in seconds per sub-plan. The run is resumable. Results are merged
into the truecards file of the workload under endtoend/out, and None marks a sub-plan that timed out.
"""
import json
import sys

from lca.config import ROOT
from lca.endtoend.pg import psql

OUT = ROOT / "endtoend" / "out"


def main(workload, timeout_s=600):
    subs = json.loads((OUT / f"subplans_{workload}.json").read_text())
    path = OUT / f"truecards_{workload}.json"
    done = json.loads(path.read_text()) if path.exists() else {}
    for i, s in enumerate(subs):
        if s.get("is_full"):
            done[str(i)] = s["label"]          # already known (verified against PG earlier)
    todo = [i for i in range(len(subs)) if str(i) not in done]
    print(f"{len(done)} known, {len(todo)} to compute")
    for n, i in enumerate(todo):
        sql = subs[i]["sql"].replace("SELECT COUNT(*)", f"SELECT {i}, COUNT(*)", 1)
        out = psql(f"SET statement_timeout={timeout_s * 1000};\n{sql}", stop_on_error=False)
        rows = [l for l in out.splitlines() if l.startswith(f"{i}|")]
        done[str(i)] = int(rows[0].split("|")[1]) if rows else None   # None = timed out
        if n % 20 == 0:
            path.write_text(json.dumps(done))
            print(f"  {n}/{len(todo)}", flush=True)
    path.write_text(json.dumps(done))
    print("timed out:", sum(v is None for v in done.values()))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "job-light", int(sys.argv[2]) if len(sys.argv) > 2 else 600)
