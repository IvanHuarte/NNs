#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Registry of runs: the run manifests (<prefix>_manifest.json) found under some
folders, joined by Slurm job id with the job log of the agents (trabajos.tsv:
fecha, host, jobid, agente, nombre, gpus, notas). Prints one TSV row per run.

    ./query_runs.py Simulations_claude                 every run under a folder
    ./query_runs.py Simulations_claude --job 12118002  one job
    ./query_runs.py . --name CvT3 --unfinished         runs whose path has CvT3, still open
    ./query_runs.py Simulations_claude --all-jobs      also the jobs of trabajos.tsv
                                                       without a manifest here
"""

import argparse
import csv
import json
import os
import sys

TRABAJOS = os.path.expanduser("~/Escritorio/Ivan/agentes/trabajos.tsv")
SUFFIX = "_manifest.json"
SKIPPED = {"pile", "__pycache__"}  # folders never searched (nor hidden ones)
COLUMNS = (
    "jobid",
    "host",
    "agente",
    "nombre",
    "created",
    "finished",
    "commit",
    "dirty",
    "dtype",
    "matmul",
    "devices",
    "median_s_it",
    "p90_s_it",
    "seed",
    "warm_start",
    "notas",
    "manifest",
)


def find_manifests(folders):
    """Paths of the run manifests under the folders (symbolic links not followed,
    pile/ and hidden folders skipped)."""
    for folder in folders:
        for root, dirs, files in os.walk(folder):
            dirs[:] = [d for d in dirs if d not in SKIPPED and not d.startswith(".")]
            for name in files:
                if name.endswith(SUFFIX):
                    yield os.path.join(root, name)


def read_trabajos(path):
    """{jobid: row} of trabajos.tsv ({} if the file is missing)."""
    if not os.path.exists(path):
        return {}
    with open(path, newline="") as f:
        return {row["jobid"]: row for row in csv.DictReader(f, delimiter="\t")}


def manifest_row(path):
    """Columns of one manifest (empty strings where it has no value)."""
    with open(path) as f:
        m = json.load(f)
    timing = m.get("timing") or {}
    warm = m.get("warm_start") or {}
    devices = m.get("devices") or {}
    commit = (m.get("git") or {}).get("commit") or ""
    return {
        "jobid": (m.get("slurm") or {}).get("job_id") or "",
        "host": m.get("host") or "",
        "created": m.get("created") or "",
        "finished": m.get("finished") or "",
        "commit": commit[:10],
        "dirty": str((m.get("git") or {}).get("dirty", "")),
        "dtype": (m.get("precision") or {}).get("network_dtype") or "",
        "matmul": (m.get("precision") or {}).get("matmul_precision") or "",
        "devices": f"{devices.get('count', '')}x{','.join(devices.get('kinds', []))}",
        "median_s_it": _number(timing.get("median_s_per_it")),
        "p90_s_it": _number(timing.get("p90_s_per_it")),
        "seed": str(m.get("seed", "")),
        "warm_start": ";".join(warm.get("load_from", [])) if warm else "",
        "manifest": path,
    }


def _number(value):
    return "" if value is None else f"{value:.4g}"


def build_rows(
    folders, trabajos_path, job=None, name=None, unfinished=False, all_jobs=False
):
    """Rows of the registry, filtered; jobs of trabajos.tsv are joined by job id."""
    jobs = read_trabajos(trabajos_path)
    rows, seen = [], set()
    for path in sorted(find_manifests(folders)):
        row = manifest_row(path)
        log = jobs.get(row["jobid"], {})
        row.update({k: log.get(k, "") for k in ("agente", "nombre", "notas")})
        row["host"] = log.get("host") or row["host"]
        seen.add(row["jobid"])
        rows.append(row)
    if all_jobs:
        for jobid, log in jobs.items():
            if jobid not in seen:
                rows.append(
                    {
                        **dict.fromkeys(COLUMNS, ""),
                        **{
                            k: log.get(k, "")
                            for k in ("jobid", "host", "agente", "nombre", "notas")
                        },
                    }
                )
    if job:
        rows = [r for r in rows if r["jobid"] == str(job)]
    if name:
        rows = [r for r in rows if name in r["nombre"] or name in r["manifest"]]
    if unfinished:
        rows = [r for r in rows if r["manifest"] and not r["finished"]]
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "folders",
        nargs="*",
        default=["."],
        help="folders searched for *_manifest.json (default: .)",
    )
    parser.add_argument("--trabajos", default=TRABAJOS, help="job log TSV")
    parser.add_argument("--job", help="only this Slurm job id")
    parser.add_argument(
        "--name", help="only runs whose name or path contains this text"
    )
    parser.add_argument(
        "--unfinished",
        action="store_true",
        help="only runs without an end stamp (running or dead)",
    )
    parser.add_argument(
        "--all-jobs",
        action="store_true",
        help="also list the jobs of the log without a manifest",
    )
    args = parser.parse_args(argv)

    rows = build_rows(
        args.folders, args.trabajos, args.job, args.name, args.unfinished, args.all_jobs
    )
    writer = csv.DictWriter(
        sys.stdout, COLUMNS, delimiter="\t", extrasaction="ignore", lineterminator="\n"
    )
    writer.writeheader()
    writer.writerows(rows)
    return 0


if __name__ == "__main__":
    sys.exit(main())
