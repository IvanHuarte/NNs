"""
Machines where a simulation can run and the pile command of each one
(docs/09_cluster_y_campanas.md). Each pile takes different options.
"""

import os
import re
import shlex
from dataclasses import dataclass, field

SUBMITTED = re.compile(r"Submitted batch job (\d+)")
TIME_LIMIT = re.compile(r"(\d+-)?\d{1,2}:\d{2}:\d{2}")
CONFIGURATIONS_FOLDER = "Simulation_configurations"


@dataclass(frozen=True)
class Host:
    key: str
    label: str
    repo: str  # absolute path of the repository on the host
    results_root: str
    partitions: tuple
    max_gpus: int
    gpu_types: tuple = ()  # values of pile -w; empty: this pile has no -w
    slow_float64: tuple = ()  # GPU types ("" = the only one) with float64 at 1/64
    env: dict = field(default_factory=dict)
    path_prefix: str = ""  # folder of pile, if it is not in the PATH
    has_time: bool = False  # pile -t
    has_job_name: bool = False  # pile -J
    is_remote: bool = True
    note: str = ""


@dataclass
class RunSettings:
    """Where and how the simulation runs."""

    host: str = "local"
    partition: str = ""  # "": the default of pile
    gpu_type: str = ""
    n_gpus: int = 1
    node: str = ""  # one node of the cluster; "": any
    time_limit: str = ""  # D-HH:MM:SS; "": the limit of the partition
    after_job: str = ""  # JobId to wait for (afterany)
    default_results: bool = True  # results in <results_root>/<round>/<name>/

    @classmethod
    def from_dict(cls, values):
        known = {k: v for k, v in values.items() if k in cls.__dataclass_fields__}
        return cls(**known)


HOME = os.path.expanduser("~")
MEMORY_FRACTION = {"XLA_PYTHON_CLIENT_MEM_FRACTION": "0.95"}

HOSTS = {
    host.key: host
    for host in (
        Host(
            key="local",
            label="Local (RTX 3080)",
            repo=f"{HOME}/Escritorio/Ivan/NNs",
            results_root=f"{HOME}/Escritorio/Ivan/NNs/Simulations/",
            partitions=("gpu",),
            max_gpus=1,
            slow_float64=("",),
            has_job_name=True,
            is_remote=False,
        ),
        Host(
            key="garmonegro",
            label="garmonegro (L40S)",
            repo="/home/ihuarte/Escritorio/Ivan/NNs",
            results_root="/home/ihuarte/Escritorio/Ivan/NNs/Simulations_claude_cluster/",
            partitions=("gpu",),
            max_gpus=4,
            slow_float64=("",),
            env={"HYDRA_HOST_DEFAULT_DEVICE": "1"},
        ),
        Host(
            key="cesga",
            label="CESGA (A100)",
            repo="/home/csic/atm/ihf/Escritorio/Ivan/NNs",
            results_root="/mnt/netapp1/Store_CSIC//home/csic/atm/ihf/Escritorio/Ivan/"
            "NNs/Simulations_claude_cluster/",
            partitions=("short", "medium", "long", "ondemand"),
            max_gpus=2,
            env=MEMORY_FRACTION,
            path_prefix="$HOME/tools",
            has_time=True,
            note="short 6 h, medium 3 d, long 7 d, ondemand 42 d; "
            "cuanto menos tiempo pidas, más prioridad",
        ),
        Host(
            key="agustina",
            label="Agustina (L40S, H100)",
            repo="/home/ihuarte/Escritorio/Ivan/NNs",
            results_root="/fs/agustina/ihuarte/Escritorio/Ivan/NNs/"
            "Simulations_claude_cluster/",
            partitions=("rasmia_ada", "rasmia_hopper", "gpu", "full"),
            max_gpus=4,
            gpu_types=("l40s", "h100"),
            slow_float64=("l40s",),
            env={
                **MEMORY_FRACTION,
                "SBATCH_ACCOUNT": "smairt",  # without it every job shares pile/1
                # multi-GPU L40S jobs die building CUDA graphs without it
                "XLA_FLAGS": "--xla_gpu_enable_command_buffer=",
            },
            path_prefix="$HOME/tools",
            has_time=True,
            note="7 días como mucho; sin partición, la de la GPU elegida",
        ),
    )
}


def adapt_to_host(settings):
    """Drop the choices that the host of the settings does not have."""
    host = HOSTS[settings.host]
    if settings.partition not in host.partitions:
        settings.partition = ""
    if settings.gpu_type not in host.gpu_types:
        settings.gpu_type = host.gpu_types[0] if host.gpu_types else ""
    if not host.has_time:
        settings.time_limit = ""
    settings.n_gpus = min(settings.n_gpus, host.max_gpus)
    settings.node = ""


def host_problems(settings):
    """What the host does not admit, as text."""
    host = HOSTS[settings.host]
    problems = []
    if (
        not isinstance(settings.n_gpus, int)
        or not 1 <= settings.n_gpus <= host.max_gpus
    ):
        problems.append(f"GPUs: entre 1 y {host.max_gpus} en {host.label}")
    if settings.time_limit and not TIME_LIMIT.fullmatch(settings.time_limit):
        problems.append(f"tiempo {settings.time_limit!r}: usa D-HH:MM:SS")
    if settings.after_job and not settings.after_job.isdigit():
        problems.append(f"dependencia {settings.after_job!r}: usa el número del JobId")
    if settings.node and not re.fullmatch(r"[\w.-]+", settings.node):
        problems.append(f"nodo {settings.node!r}: nombre no válido")
    return problems


def pile_arguments(settings, script, files, job_folder, job_name):
    """The pile command, as a list, with the options this host's pile has."""
    host = HOSTS[settings.host]
    command = ["pile", "-s", script, "-c", ",".join(files), "-g", str(settings.n_gpus)]
    if settings.partition:
        command += ["-p", settings.partition]
    if host.gpu_types and settings.gpu_type:
        command += ["-w", settings.gpu_type]
    if host.has_time and settings.time_limit:
        command += ["-t", settings.time_limit]
    if settings.after_job:
        command += ["-d", settings.after_job]
    if host.has_job_name:
        command += ["-J", job_name]
    return [*command, "-R", job_folder]


def shell_line(settings, arguments):
    """The command as typed in a shell of the host, from its repository."""
    host = HOSTS[settings.host]
    prefix = [f"PATH={host.path_prefix}:$PATH"] if host.path_prefix else []
    prefix += [f"{name}={shlex.quote(value)}" for name, value in host.env.items()]
    return " ".join([f"cd {shlex.quote(host.repo)} &&", *prefix, shlex.join(arguments)])


def on_host(settings, line):
    """argv that runs a shell line on the host (over ssh if it is remote)."""
    host = HOSTS[settings.host]
    if host.is_remote:
        return ["ssh", "-o", "BatchMode=yes", host.key, line]
    return ["bash", "-c", line]


def submitted_job(output):
    """JobId in the output of pile, or None: pile exits with 0 even if sbatch fails."""
    found = SUBMITTED.findall(output)
    return found[-1] if found else None


def pin_node_line(job_id, node):
    """pile cannot choose a node: the queued job is told which one to wait for."""
    return f"scontrol update JobId={job_id} ReqNodeList={shlex.quote(node)}"
