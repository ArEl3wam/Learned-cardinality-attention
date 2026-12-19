"""Thin psql wrapper that talks to the lca-pg Podman container."""
import subprocess

CONTAINER, DB = "lca-pg", "imdbjob"


def psql(sql, timeout=None, stop_on_error=True):
    """Run SQL text through psql and return its plain output."""
    r = subprocess.run(
        ["podman", "exec", "-i", CONTAINER, "psql", "-U", "postgres", "-d", DB, "-At", "-v", f"ON_ERROR_STOP={int(stop_on_error)}"],
        input=sql, capture_output=True, text=True, timeout=timeout)
    if r.returncode and stop_on_error:
        raise RuntimeError(r.stderr.strip())
    return r.stdout
