#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
One e-mail per finished run found in the local copies of the cluster results,
for a crontab line after update_cluster_simulations.sh.

A run is finished when its manifest has "finished". Each mail has
    subject     <cluster>(<jobid>):<simulation> finished!!
    body        report: identity, exit message, keeper bests per mode and stage,
                E50, timing and the warm-start lineage
    attachments the images of the run folder (Callback_*.jpeg, its _lineage plot)
Runs already mailed are kept in a state file and never mailed again.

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
import smtplib
import sys
from email.message import EmailMessage

from Hydra.lineage import (
    CONFIG2,
    MANIFEST_SUFFIX,
    format_tree,
    read_trace,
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


def path_maps(roots):
    """(recorded prefix, local copy) of every cluster with a local copy."""
    return tuple(
        (prefix, os.path.join(root, ""))
        for cluster, root in roots.items()
        for prefix in RECORDED_PREFIXES.get(cluster, ())
    )


def finished_runs(roots):
    """(cluster, manifest path, manifest) of every finished run under the roots."""
    for cluster, root in roots.items():
        pattern = os.path.join(root, "**", "*" + MANIFEST_SUFFIX)
        for path in sorted(glob.glob(pattern, recursive=True)):
            with open(path) as f:
                manifest = json.load(f)
            if manifest.get("finished"):
                yield cluster, path, manifest


def simulation_name(folder):
    """The config2 selection of the run (e.g. CvT3OH000k33sim1d_0), or the folder name."""
    path = os.path.join(folder, CONFIG2)
    if os.path.isfile(path):
        with open(path) as f:
            return json.load(f).get("selection") or os.path.basename(folder)
    return os.path.basename(folder)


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
        f"Folder: {folder}",
        "",
    ]
    lines += _results_lines(manifest.get("results_json"), folder, maps)
    lines += _trace_lines(folder)
    lines += _timing_lines(manifest.get("timing"))
    lines += ["", "Lineage (warm starts):"]
    lines += format_tree(trace(folder, maps))
    return "\n".join(lines)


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


def build_mail(cluster, manifest_path, manifest, sender, recipient, maps=()):
    folder = os.path.dirname(manifest_path)
    msg = EmailMessage()
    msg["Subject"] = subject(cluster, manifest, simulation_name(folder))
    msg["From"], msg["To"] = sender, recipient
    body = report(cluster, manifest_path, manifest, maps)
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
        return json.load(f)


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
        run for run in finished_runs(roots) if state.get(run[1]) != run[2]["finished"]
    ]
    if args.mark_sent:
        state.update({path: manifest["finished"] for _, path, manifest in new})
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
        state[path] = manifest["finished"]
        save_state(state, args.state)
        print(f"sent: {msg['Subject']}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
