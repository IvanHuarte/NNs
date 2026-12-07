#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
One e-mail per finished run found in the local copies of the cluster results,
for a crontab line after update_cluster_simulations.sh.

A run is finished when its manifest has "finished". Each mail has
    subject     <cluster>(<jobid>):<simulation> finished!!
    body        report: identity, exit message, keeper bests per mode and stage,
                E50, timing and the warm-start lineage
    attachments the images of the run folder (Callback_*.jpeg, its _lineage plot)
Runs already mailed are kept in a state file and never mailed again; a run
found in several local copies is mailed once, under the cluster of its host.

    ./mail_finished_runs.py --mark-sent          first time: mark what is already finished
    ./mail_finished_runs.py --dry-run            print the mails, send nothing
    ./mail_finished_runs.py                      send the new ones
    ./mail_finished_runs.py --root cesga=<folder> only that copy (repeatable)

SMTP settings in ~/.config/nns_mail/config.json (password in its own file, mode 600):
    {"host": "smtp.example.org", "port": 587, "starttls": true, "user": "me",
     "password_file": "~/.config/nns_mail/password", "from": "me@x", "to": "me@x"}
"""

import argparse
import glob
import json
import math
import os
import re
import smtplib
import sys
from email.message import EmailMessage

from Hydra.lineage import (
    MANIFEST_SUFFIX,
    read_trace,
    selection_of,
    trace,
)

REPO = os.path.dirname(os.path.abspath(__file__))
HOME_NNS = os.path.expanduser("~/Escritorio/Ivan/NNs")
# local copy of each cluster's results (update_cluster_simulations.sh)
ROOTS = {
    "garmonegro": os.path.join(REPO, "Simulations_claude_garmonegro"),
    "cesga": os.path.join(REPO, "Simulations_claude_cesga"),
    "agustina": os.path.join(REPO, "Simulations_claude_agustina"),
}
# prefix of the result paths as recorded on each cluster
RECORDED_PREFIXES = {
    "cesga": (
        "/mnt/netapp1/Store_CSIC//home/csic/atm/ihf/Escritorio/Ivan/NNs/Simulations_claude_cluster/",
        "/home/csic/atm/ihf/Escritorio/Ivan/NNs/Simulations_claude_cluster/",
    ),
    "agustina": (
        "/fs/agustina/ihuarte/Escritorio/Ivan/NNs/Simulations_claude_cluster/",
    ),
    "garmonegro": (HOME_NNS + "/Simulations_claude_cluster/",),
}
CONFIG = os.path.expanduser("~/.config/nns_mail/config.json")
STATE = os.path.expanduser("~/.cache/nns_mail/sent.json")
IMAGE_TYPES = {".jpeg": "jpeg", ".jpg": "jpeg", ".png": "png"}
MAX_ATTACHMENT_MB = 15
E50_WINDOW = 50
# cluster of a run from the host in its manifest (a local copy may hold runs of
# another cluster); runs on an unknown host keep the cluster of their copy
HOST_CLUSTERS = (
    (re.compile(r"^agpu"), "agustina"),
    (re.compile(r"^(a100-|c\d+-\d+)"), "cesga"),
    (re.compile(r"\.threekay$"), "garmonegro"),
)


def path_maps(roots):
    """(recorded prefix, local copy) of every cluster with a local copy."""
    return tuple(
        (prefix, os.path.join(root, ""))
        for cluster, root in roots.items()
        for prefix in RECORDED_PREFIXES.get(cluster, ())
    )


def cluster_of(manifest, copy_cluster):
    """Cluster that ran the job, from its host; copy_cluster if the host is unknown."""
    host = manifest.get("host") or ""
    return next(
        (c for pattern, c in HOST_CLUSTERS if pattern.search(host)), copy_cluster
    )


def run_key(manifest_path):
    """Identity of a run across local copies: its manifest file name (date + UUID)."""
    return os.path.basename(manifest_path)


def finished_runs(roots):
    """(cluster, manifest path, manifest) of every finished run under the roots,
    each run once even when several local copies hold it: the copy of the
    cluster that ran it if there is one, else the first found."""
    copies = {}
    for copy_cluster, root in roots.items():
        pattern = os.path.join(root, "**", "*" + MANIFEST_SUFFIX)
        for path in sorted(glob.glob(pattern, recursive=True)):
            with open(path) as f:
                manifest = json.load(f)
            if manifest.get("finished"):
                copies.setdefault(run_key(path), []).append(
                    (copy_cluster, path, manifest)
                )
    for found in copies.values():
        cluster = cluster_of(found[0][2], found[0][0])
        _, path, manifest = next((c for c in found if c[0] == cluster), found[0])
        yield cluster, path, manifest


def simulation_name(folder):
    return selection_of(folder)


def subject(cluster, manifest, name):
    job = (manifest.get("slurm") or {}).get("job_id") or "?"
    return f"{cluster}({job}):{name} finished!!"


def report(cluster, manifest_path, manifest, maps):
    """Body of the mail: what ran, how it ended, its bests, speed and lineage."""
    folder = os.path.dirname(manifest_path)
    devices = manifest.get("devices") or {}
    precision = manifest.get("precision") or {}
    lines = [
        f"Simulation: {simulation_name(folder)}",
        f"Cluster: {cluster}   job {(manifest.get('slurm') or {}).get('job_id')}   host {manifest.get('host')}",
        f"Devices: {devices.get('count')} x {', '.join(devices.get('kinds') or [])}   "
        f"dtype {precision.get('network_dtype')}",
        f"Created: {manifest.get('created')}   finished: {manifest.get('finished')}",
        f"Commit: {(manifest.get('git') or {}).get('commit')}",
        f"Exit: {manifest.get('exit')}",
        f"Folder: {short_folder(folder)}",
        "",
    ]
    lines += _results_lines(manifest.get("results_json"), folder, maps)
    lines += _trace_lines(folder)
    lines += _timing_lines(manifest.get("timing"))
    lines += ["", "Lineage (warm starts):"]
    lines += compact_lineage(trace(folder, maps), cluster=cluster)
    return "\n".join(lines)


def short_folder(folder):
    """<copy>/<size>/<experiment>/.../<UUID folder>: enough to find the run, without the long middle."""
    parts = os.path.relpath(folder, REPO).split(os.sep)
    return (
        os.path.join(*parts[:3], "...", parts[-1])
        if len(parts) > 4
        else os.path.join(*parts)
    )


def compact_lineage(run, depth=1, cluster=None):
    """One line per run of the lineage tree (name, cluster, job) and one per
    loaded state, without paths; sources of a run with several are indented.
    cluster: of this run when already known (else from its host)."""
    pad = "  " * depth
    job = run.get("job_id") or "?"
    head = f"{pad}{simulation_name(run['folder'])}  [{cluster or cluster_of(run, '?')} {job}]"
    if run.get("cycle"):
        return [head + "  (listed above)"]
    if not run["sources"]:
        return [head + "  cold start"]
    lines = [head]
    child_depth = depth + (1 if len(run["sources"]) > 1 else 0)
    for source in run["sources"]:
        loaded = "+".join(k for k in ("parameters", "sampler") if source.get(k))
        if source.get("missing"):
            name = os.path.basename(source["recorded"].rstrip("/"))
            lines.append(f"{pad} <- {name}  (not in the local copies)")
            continue
        lines.append(f"{pad} <- {_state_short(source)}  ({loaded or 'nothing'})")
        if source.get("run"):
            lines += compact_lineage(source["run"], child_depth)
    return lines


def _state_short(source):
    text = source["kind"]
    if "epoch" in source:
        text += f" epoch {source['epoch']}"
    if "state" in source:
        text += f" ({source['state']})"
    values = [f"E {_num(source['energy'])}"] if "energy" in source else []
    values += [f"V {_num(source['vscore'])}"] if "vscore" in source else []
    if "step" in source:
        text += f", step {source['step']}"
    return text + (": " + ", ".join(values) if values else "")


def _results_lines(recorded, folder, maps):
    path = _local(recorded, folder, maps) if recorded else None
    if path is None:
        return ["Results json: not found", ""]
    with open(path) as f:
        results = json.load(f).get("results") or {}
    lines = [
        f"Final state (keeper primary): E {_num(results.get('E_best'))}   "
        f"V {_num(results.get('vscore'))}   step {results.get('best_step')}   "
        f"[{results.get('energy_units', 'Pauli')}]"
    ]
    if results.get("E_gr_global") is not None:
        lines.append(
            f"ED: E_global {_num(results.get('E_gr_global'))}   E_irrep {_num(results.get('E_gr_irrep'))}"
            f"   rel. error {_num(results.get('error_global'))}"
        )
    bests = (results.get("keeper") or {}).get("bests") or {}
    if bests:
        lines.append("Keeper bests (mode, stage: E, V at step):")
    for mode, states in bests.items():
        for s in states:
            lines.append(
                f"  {mode:12s} stage {s.get('stage')}: E {_num(s.get('energy'))}   "
                f"V {_num(s.get('vscore'))}   step {s.get('step')}"
            )
    return lines + [""]


def _trace_lines(folder):
    history = read_trace(folder)
    if not history or not history["energy"]:
        return []
    tail = [e for e in history["energy"][-E50_WINDOW:] if math.isfinite(e)]
    e50 = _num(sum(tail) / len(tail)) if tail else "?"
    return [
        f"E50 (mean of the finite energies among the last {E50_WINDOW} steps, "
        f"{len(tail)}): {e50}   "
        f"last step {history['step'][-1]}: E {_num(history['energy'][-1])}   "
        f"V {_num(history['vscore'][-1])}"
    ]


def _timing_lines(timing):
    if not timing:
        return []
    return [
        f"Speed: median {_num(timing.get('median_s_per_it'), 1)} s/it   "
        f"p90 {_num(timing.get('p90_s_per_it'), 1)} s/it   "
        f"{timing.get('n_steps')} steps in {_num((timing.get('total_s') or 0) / 3600, 1)} h"
    ]


def _num(x, digits=4):
    return "?" if x is None else f"{x:.{digits}f}"


def _local(recorded, folder, maps):
    """A path recorded on the cluster, on this machine: mapped, or by name next to the run."""
    for old, new in maps:
        if recorded.startswith(old):
            recorded = new + recorded[len(old) :]
            break
    if os.path.exists(recorded):
        return recorded
    nearby = os.path.join(folder, os.path.basename(recorded))
    return nearby if os.path.exists(nearby) else None


def images(folder):
    """Image files of the run folder, by name."""
    return sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if os.path.splitext(f)[1].lower() in IMAGE_TYPES
    )


def ensure_lineage_plot(folder, maps):
    """Draw Callback_<prefix>_lineage.jpeg from the traces of the run and of its
    source when a warm-started run came without it (finished before the plot
    existed). Returns a note for the mail body ("" when nothing to say)."""
    if any(f.endswith("_lineage.jpeg") for f in os.listdir(folder)):
        return ""
    os.environ.setdefault("JAX_PLATFORMS", "cpu")  # plotting only: no GPU
    from Hydra.callback.utils import lineage_callback_from_traces

    try:
        path = lineage_callback_from_traces(folder, maps)
    except (OSError, ValueError) as e:
        return f"\n\nLineage plot not drawn: {e}"
    return "" if path is None else "\n\nLineage plot drawn here from the traces."


def build_mail(cluster, manifest_path, manifest, sender, recipient, maps=()):
    folder = os.path.dirname(manifest_path)
    msg = EmailMessage()
    msg["Subject"] = subject(cluster, manifest, simulation_name(folder))
    msg["From"], msg["To"] = sender, recipient
    lineage_note = ensure_lineage_plot(folder, maps)
    body = report(cluster, manifest_path, manifest, maps) + lineage_note
    attach, skipped = [], []
    for path in images(folder):
        size_mb = os.path.getsize(path) / 2**20
        if size_mb > MAX_ATTACHMENT_MB:
            skipped.append(f"{os.path.basename(path)} ({size_mb:.0f} MB)")
        else:
            attach.append(path)
    if skipped:
        body += f"\n\nNot attached (over {MAX_ATTACHMENT_MB} MB): " + ", ".join(skipped)
    msg.set_content(body)  # the text part goes before the attachments
    for path in attach:
        with open(path, "rb") as f:
            msg.add_attachment(
                f.read(),
                maintype="image",
                subtype=IMAGE_TYPES[os.path.splitext(path)[1].lower()],
                filename=os.path.basename(path),
            )
    return msg


def load_config(path=CONFIG):
    if not os.path.isfile(path):
        raise FileNotFoundError(
            f"mail settings missing: create {path} (see the docstring of this script)"
        )
    with open(path) as f:
        config = json.load(f)
    with open(os.path.expanduser(config["password_file"])) as f:
        config["password"] = f.read().strip()
    return config


def send(msg, config):
    with smtplib.SMTP(config["host"], config.get("port", 587), timeout=60) as smtp:
        if config.get("starttls", True):
            smtp.starttls()
        smtp.login(config["user"], config["password"])
        smtp.send_message(msg)


def load_state(path=STATE):
    if not os.path.isfile(path):
        return {}
    with open(path) as f:
        return {run_key(k): v for k, v in json.load(f).items()}


def save_state(state, path=STATE):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(state, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print the mails, send nothing"
    )
    parser.add_argument(
        "--mark-sent",
        action="store_true",
        help="record every finished run as mailed, without sending",
    )
    parser.add_argument(
        "--state", default=STATE, help="file of the runs already mailed"
    )
    parser.add_argument(
        "--root",
        action="append",
        default=[],
        metavar="CLUSTER=FOLDER",
        help="local copy of a cluster's results (repeatable; default: ROOTS)",
    )
    args = parser.parse_args(argv)
    roots = dict(r.split("=", 1) for r in args.root) if args.root else ROOTS

    state = load_state(args.state)
    new = [
        run
        for run in finished_runs(roots)
        if state.get(run_key(run[1])) != run[2]["finished"]
    ]
    if args.mark_sent:
        state.update({run_key(path): manifest["finished"] for _, path, manifest in new})
        save_state(state, args.state)
        print(f"{len(new)} finished runs marked as mailed")
        return 0
    config = None if args.dry_run else load_config()
    failures = 0
    for cluster, path, manifest in new:
        sender = config["from"] if config else "dry-run"
        recipient = config["to"] if config else "dry-run"
        msg = build_mail(cluster, path, manifest, sender, recipient, path_maps(roots))
        if args.dry_run:
            names = [p.get_filename() for p in msg.iter_attachments()]
            print(
                f"== {msg['Subject']}\n{msg.get_body().get_content()}\nAttachments: {names}\n"
            )
            continue
        try:
            send(msg, config)
        except (smtplib.SMTPException, OSError) as e:
            failures += 1
            print(
                f"not sent, will retry next time: {msg['Subject']} ({e})",
                file=sys.stderr,
            )
            continue
        state[run_key(path)] = manifest["finished"]
        save_state(state, args.state)
        print(f"sent: {msg['Subject']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
