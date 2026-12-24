"""One simulation being prepared: its four JSON, its post-processing and its run."""

import copy
import json
import os
import re
from dataclasses import asdict, dataclass, field

from .hosts import CONFIGURATIONS_FOLDER, HOSTS, RunSettings
from .schedule import n_stages, set_n_stages

CONFIG_NAMES = (
    "config0.json",
    "config1_CM.json",
    "config2_Hydra.json",
    "config3_Hydra_NN.json",
)
POSTPROCESS_NAME = "postprocess.json"
RUN_NAME = "run.json"  # beside config_files/: pile -R takes every JSON inside it
HYDRA_KEYS = ("selection", "load_model")  # the other keys of config2 are evolutions
VALID_NAME = re.compile(r"[A-Za-z0-9][\w.+-]*")
SIMULATION_SCRIPT = "VMC_simulation.py"
PIPELINE_SCRIPT = "run_pipeline.py"


class ExperimentError(ValueError):
    """The folder does not hold a simulation, or the simulation cannot be written."""


@dataclass
class Experiment:
    sim: dict  # config0
    cm: dict  # config1
    hydra: dict  # config2
    nn: dict  # config3
    steps: list = field(default_factory=list)
    run: RunSettings = field(default_factory=RunSettings)
    round_name: str = "ronda"
    name: str = "simulacion"

    @classmethod
    def load(cls, folder):
        """
        Read the simulation of a folder: one written by the launcher, the
        config_files/ of a run, a pile/<JobId> or the root of the repository.
        """
        folder = os.path.abspath(os.path.expanduser(folder))
        inner = os.path.join(folder, "config_files")
        configs_folder = inner if os.path.isdir(inner) else folder
        try:
            configs = [_read(os.path.join(configs_folder, n)) for n in CONFIG_NAMES]
        except (OSError, json.JSONDecodeError) as exc:
            raise ExperimentError(f"{folder}: {exc}") from exc
        experiment = cls(*configs)
        if experiment.selection not in experiment.evolutions:
            raise ExperimentError(
                f"{folder}: config2 selecciona {experiment.selection!r}, que no existe"
            )
        postprocess = os.path.join(configs_folder, POSTPROCESS_NAME)
        if os.path.exists(postprocess):
            experiment.steps = _read(postprocess)["steps"]
        settings = os.path.join(folder, RUN_NAME)
        if os.path.exists(settings):
            saved = _read(settings)
            experiment.run = RunSettings.from_dict(saved["run"])
            experiment.round_name, experiment.name = saved["round"], saved["name"]
        else:
            experiment.name = experiment.selection
        experiment.match_schedule()
        return experiment

    # ------------------------------------------------------------- network

    @property
    def selection(self):
        return self.hydra["selection"]

    @property
    def evolutions(self):
        return [key for key in self.hydra if key not in HYDRA_KEYS]

    @property
    def evolution(self):
        """The stages of the selected evolution: {"stage0": {...}, ...}."""
        return self.hydra[self.selection]

    def select(self, name):
        """Work on another evolution; a simulation named after the old one follows."""
        if self.name == self.selection:
            self.name = name
        self.hydra["selection"] = name
        self.match_schedule()

    def rename_selection(self, name):
        """
        Go on with a copy of the selected evolution under another name. It takes
        the place of an evolution of that name: only the selected one is written.
        """
        if not VALID_NAME.fullmatch(name):
            raise ExperimentError(f"nombre no válido: {name!r}")
        if name == self.selection:
            return
        if name in HYDRA_KEYS:
            raise ExperimentError(f"{name!r} es una clave de config2")
        self.hydra[name] = copy.deepcopy(self.evolution)
        self.select(name)

    def match_schedule(self):
        """One eon of the schedule per stage of the network."""
        if n_stages(self.sim["schedule"]) != len(self.evolution):
            set_n_stages(self.sim["schedule"], len(self.evolution))

    # --------------------------------------------------------------- files

    @property
    def relative_folder(self):
        return os.path.join(CONFIGURATIONS_FOLDER, self.round_name, self.name)

    @property
    def script(self):
        return PIPELINE_SCRIPT if self.steps else SIMULATION_SCRIPT

    @property
    def file_names(self):
        return [*CONFIG_NAMES, *([POSTPROCESS_NAME] if self.steps else [])]

    def update_results_folder(self):
        """write_folder_sim = <results root of the host>/<round>/<name>/, if asked."""
        if not self.run.default_results:
            return
        root = HOSTS[self.run.host].results_root
        self.sim["write_folder_sim"] = f"{root}{self.round_name}/{self.name}/"

    def name_problems(self):
        return [
            f"{label} {value!r}: usa letras, números, '_', '.', '+' o '-'"
            for label, value in (("ronda", self.round_name), ("nombre", self.name))
            if not VALID_NAME.fullmatch(value)
        ]

    def documents(self):
        """{file name: content} of config_files/, with only the selected evolution."""
        hydra = {key: self.hydra[key] for key in (*HYDRA_KEYS, self.selection)}
        contents = dict(zip(CONFIG_NAMES, (self.sim, self.cm, hydra, self.nn)))
        if self.steps:
            contents[POSTPROCESS_NAME] = {"steps": self.steps}
        return contents

    def write(self, repo):
        """Write the simulation under repo; the paths of its config_files."""
        problems = self.name_problems()
        if problems:
            raise ExperimentError("; ".join(problems))
        folder = os.path.join(repo, self.relative_folder)
        configs_folder = os.path.join(folder, "config_files")
        os.makedirs(configs_folder, exist_ok=True)
        documents = self.documents()
        for name, content in documents.items():
            _write(os.path.join(configs_folder, name), content)
        leftover = os.path.join(configs_folder, POSTPROCESS_NAME)
        if not self.steps and os.path.exists(leftover):
            os.remove(leftover)  # pile -R would pass it to VMC_simulation.py
        settings = {
            "round": self.round_name,
            "name": self.name,
            "run": asdict(self.run),
        }
        _write(os.path.join(folder, RUN_NAME), settings)
        return [os.path.join(configs_folder, name) for name in documents]


def _read(path):
    with open(path) as file:
        return json.load(file)


def _write(path, content):
    with open(path, "w") as file:
        json.dump(content, file, indent=4, ensure_ascii=False)
        file.write("\n")
