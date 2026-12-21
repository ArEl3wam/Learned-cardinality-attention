"""Check that the row counts PostgreSQL returns for the 70 JOB-light queries equal our label file.

Usage: python -m lca.endtoend.sanity_counts

This is the first check of the end-to-end pipeline. It shows that the loaded IMDb snapshot is the one
the training labels came from. It takes about 8 minutes.
"""
import csv

from lca.config import ROOT
from lca.endtoend.pg import psql

sqls = [l.strip() for l in open(ROOT / "workloads" / "job-light.sql") if l.strip()]
labels = [int(r[3]) for r in csv.reader(open(ROOT / "workloads" / "job-light.csv"), delimiter="#")]
out = psql("\n".join(sqls)).split()
bad = [(i, int(o), y) for i, (o, y) in enumerate(zip(out, labels)) if int(o) != y]
print(f"{len(out)} queries, {len(bad)} mismatches", bad[:10])
