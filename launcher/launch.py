"""
From a prepared simulation to a queued job:

1. problems(): what can be seen without building the network.
2. validation_command(): validate_configs.py on the files as written, which
   sets every stage up on CPU without sampling (the dry run).
3. check_host() and submit(): the host has the same code; copy, pile.
"""

import asyncio
import datetime
import os
import subprocess
from dataclasses import dataclass, field

from run_pipeline import step_problems

from .architecture import template_problems
from .experiment import CONFIG_NAMES, POSTPROCESS_NAME
from .hosts import (
    CONFIGURATIONS_FOLDER,
    HOSTS,
    host_problems,
    on_host,
    pile_arguments,
    pin_node_line,
    shell_line,
    submitted_job,
)

VALIDATION_MEMORY_KB = 12_000_000  # a network too big must not take the desktop down
LAUNCHES_NAME = "launches.tsv"


class LaunchError(RuntimeError):
    """The job was not queued."""


@dataclass
class Problems:
    errors: list = field(default_factory=list)
    warnings: list = field(default_factory=list)


def find_python(repo):
    """
    Python of the simulations: HYDRA_TUI_PYTHON or the .venv of the repository
    (of the original one if repo is a git worktree).
    """
    chosen = os.environ.get("HYDRA_TUI_PYTHON")
    if chosen:
        return chosen
    return os.path.join(original_repo(repo), ".venv", "bin", "python")


def original_repo(repo):
    """The repository a git worktree comes from; repo itself if it is not one."""
    common = _git(repo, "rev-parse", "--path-format=absolute", "--git-common-dir")
    return os.path.dirname(common) if common else repo


def _git(repo, *arguments):
    done = subprocess.run(
        ["git", "-C", repo, *arguments], capture_output=True, text=True
    )
    return done.stdout.strip() if done.returncode == 0 else ""


# ----------------------------------------------------------------------------
# Checks


def problems(experiment, catalog, repo):
    """Errors and warnings of the simulation, before writing or building it."""
    found = Problems()
    found.errors += experiment.name_problems()
    found.errors += host_problems(experiment.run)
    for name, stage in experiment.evolution.items():
        found.errors += [
            f"{name}: {problem}"
            for problem in template_problems(
                stage.get("template", {}), experiment.nn["storage"], catalog
            )
        ]
    found.errors += [f"postprocesado, {p}" for p in step_problems(experiment.steps)]
    if not str(experiment.sim["write_folder_sim"]).endswith("/"):
        found.errors.append("write_folder_sim debe terminar en '/'")

    settings = experiment.run
    host = HOSTS[settings.host]
    if not host.is_remote and original_repo(repo) != repo:
        found.errors.append(
            "esta copia es un worktree: las simulaciones locales se lanzan desde "
            f"{original_repo(repo)}"
        )
    dtype = experiment.sim.get("network_dtype", "float64")
    gpu_type = settings.gpu_type or (host.gpu_types[0] if host.gpu_types else "")
    if dtype == "float64" and gpu_type in host.slow_float64:
        found.warnings.append(
            f"float64 va a 1/64 de velocidad en {host.label} {gpu_type}".strip()
        )
    if settings.after_job:
        found.warnings.append(
            f"la dependencia de {settings.after_job} es afterany: arranca aunque "
            "ese trabajo falle"
        )
    if _git(repo, "status", "--porcelain", "--untracked-files=no"):
        found.warnings.append("hay cambios sin commit en el repositorio local")
    return found


def loads_from_host(experiment):
    """A warm start from a remote run: its files are not on this machine."""
    return HOSTS[experiment.run.host].is_remote


def validation_command(experiment, paths, python):
    """validate_configs.py on the written files, on CPU and with a memory limit."""
    arguments = [python, "validate_configs.py"]
    for path in paths[: len(CONFIG_NAMES)]:
        arguments += ["-c", path]
    arguments += ["--devices", str(experiment.run.n_gpus)]
    if loads_from_host(experiment):
        arguments.append("--skip-paths")
    limited = f'ulimit -v {VALIDATION_MEMORY_KB} && exec nice -n 10 "$@"'
    return ["bash", "-c", limited, "validate", *arguments]


# ----------------------------------------------------------------------------
# Submission


def job_folder(experiment):
    """Folder of the simulation on the host that runs it."""
    host = HOSTS[experiment.run.host]
    return os.path.join(host.repo, experiment.relative_folder)


def pile_line(experiment):
    """The shell line that queues the simulation on its host."""
    arguments = pile_arguments(
        experiment.run,
        experiment.script,
        experiment.file_names,
        job_folder(experiment),
        experiment.name,
    )
    return shell_line(experiment.run, arguments)


async def run_command(argv, cwd, on_line, env=None):
    """Run argv, giving every line of its output to on_line; (exit code, output)."""
    process = await asyncio.create_subprocess_exec(
        *argv,
        cwd=cwd,
        env=env,
        stdin=asyncio.subprocess.DEVNULL,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
        limit=2**20,
    )
    lines = []
    try:
        async for raw in process.stdout:
            line = raw.decode(errors="replace").rstrip("\n")
            lines.append(line)
            on_line(line)
        return await process.wait(), "\n".join(lines)
    finally:
        if process.returncode is None:  # cancelled
            process.terminate()


async def validate(experiment, paths, repo, python, on_line):
    """True if validate_configs.py accepts the written files."""
    command = validation_command(experiment, paths, python)
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    code, _ = await run_command(command, repo, on_line, env)
    return code == 0


async def check_host(experiment, repo, on_line):
    """A remote host must have the commit of this repository, without changes."""
    if not HOSTS[experiment.run.host].is_remote:
        return
    host = HOSTS[experiment.run.host]
    line = (
        f"cd {host.repo} && git rev-parse HEAD && "
        "git status --porcelain --untracked-files=no"
    )
    ssh = ["ssh", "-o", "BatchMode=yes", "-o", "LogLevel=ERROR", host.key, line]
    code, output = await run_command(ssh, repo, on_line)
    if code:
        raise LaunchError(
            f"no se puede entrar en {host.label}: comprueba `ssh {host.key}` "
            "en otra terminal"
        )
    lines = output.splitlines()
    commit = _git(repo, "rev-parse", "HEAD")
    if commit not in lines:
        raise LaunchError(
            f"{host.label} no está en el commit local {commit[:7]}: actualiza su "
            "repositorio antes de lanzar"
        )
    if lines[lines.index(commit) + 1 :]:
        raise LaunchError(f"{host.label} tiene cambios sin commit en su repositorio")


async def _copy_to_host(experiment, repo, on_line):
    """Copy the simulation; files it replaces go to previous/<date>/ on the host."""
    host = HOSTS[experiment.run.host]
    target = job_folder(experiment)
    # pile -R passes every JSON of config_files/: none of an earlier launch may stay
    old = f"{target}/config_files/{POSTPROCESS_NAME}"
    prepare = f"mkdir -p {target} && rm -f {old}"
    code, _ = await run_command(on_host(experiment.run, prepare), repo, on_line)
    if code == 0:
        source = os.path.join(repo, experiment.relative_folder) + "/"
        backup = f"previous/{datetime.datetime.now():%Y%m%dT%H%M%S}"
        copy = ["rsync", "-a", "--backup", f"--backup-dir={backup}"]
        copy += ["-e", "ssh -o BatchMode=yes", source, f"{host.key}:{target}/"]
        code, _ = await run_command(copy, repo, on_line)
    if code:
        raise LaunchError(f"no se han podido copiar las configuraciones a {host.label}")


def submission_environment():
    """sbatch exports the environment: a job must not inherit JAX_PLATFORMS=cpu."""
    return {k: v for k, v in os.environ.items() if k != "JAX_PLATFORMS"}


async def submit(experiment, repo, on_line):
    """Queue the written simulation; its JobId."""
    settings = experiment.run
    if HOSTS[settings.host].is_remote:
        await _copy_to_host(experiment, repo, on_line)
    line = pile_line(experiment)
    on_line(f"$ {line}")
    env = submission_environment()
    _, output = await run_command(on_host(settings, line), repo, on_line, env)
    job_id = submitted_job(output)
    if job_id is None:
        raise LaunchError("pile no ha enviado el trabajo (mira su salida)")
    record_launch(experiment, job_id, repo)
    if settings.node:
        pin = on_host(settings, pin_node_line(job_id, settings.node))
        code, _ = await run_command(pin, repo, on_line, env)
        if code:
            on_line(
                f"AVISO: {job_id} está en cola, pero sin fijar al nodo {settings.node}"
            )
    return job_id


def record_launch(experiment, job_id, repo):
    """Add the job to Simulation_configurations/launches.tsv."""
    row = (
        datetime.datetime.now().isoformat(timespec="seconds"),
        experiment.run.host,
        job_id,
        experiment.round_name,
        experiment.name,
        str(experiment.run.n_gpus),
    )
    path = os.path.join(repo, CONFIGURATIONS_FOLDER, LAUNCHES_NAME)
    with open(path, "a") as file:
        file.write("\t".join(row) + "\n")
