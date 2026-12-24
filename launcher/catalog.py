"""
What a configuration can name: modules, models, sampling rules, drivers.

Read from the registries of the code, so that a new module shows up in the
launcher without touching it. Importing them takes JAX, which the launcher
does not have: run as a script with the Python of the simulations, this module
prints the catalog as one JSON line, and load_catalog reads it.
"""

import dataclasses
import json
import os
import subprocess
import sys

CATALOG_TIMEOUT_S = 180
# Coupling models built from other names than those of their constructor
# (ModelFactory.preprocess_params).
MODEL_PARAMETERS = {"Oxalate": ["strength", "theta", "phi"]}
NOT_MODEL_PARAMETERS = ("size", "kwargs", "self")


class CatalogError(RuntimeError):
    """The registries of the code could not be read."""


@dataclasses.dataclass(frozen=True)
class Catalog:
    modules: dict  # name -> {"kind": "flux" | "single" | "symm", "fields": [...]}
    models: dict  # name -> parameter names
    rules: list
    drivers: list
    keeper_modes: list
    dtypes: list
    matmul_precisions: list
    head_abbreviations: dict

    def names(self, kind):
        return [name for name, m in self.modules.items() if m["kind"] == kind]

    def fields(self, name):
        return self.modules[name]["fields"] if name in self.modules else []


def load_catalog(python, repo):
    """The catalog of the code in repo, read with its Python."""
    env = {**os.environ, "JAX_PLATFORMS": "cpu"}
    try:
        done = subprocess.run(
            [python, "-m", "launcher.catalog"],
            cwd=repo,
            env=env,
            capture_output=True,
            text=True,
            timeout=CATALOG_TIMEOUT_S,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise CatalogError(f"cannot run {python}: {exc}") from exc
    if done.returncode:
        raise CatalogError(f"{python} -m launcher.catalog failed:\n{done.stderr}")
    return Catalog(**json.loads(done.stdout.splitlines()[-1]))


# ----------------------------------------------------------------------------
# With the Python of the simulations


def _choices():
    """Allowed values of the fields that are checked against a constant."""
    from importlib import import_module

    single = "Hydra.NN.NN.SingleModules."
    cvt3 = import_module(single + "CvT3")
    pcvt = import_module(single + "PCvT")
    pairing = import_module(single + "BackflowPairingHead")
    sequivariant = import_module("Hydra.NN.NN.FluxModules.Sequivariant")
    diagram = import_module("Hydra.NN.arch_diagram")
    cap = import_module("Hydra.NN.NN.Symm.ContrastCap")
    c4v = import_module("Hydra.NN.NN.Symm.C4v")
    return {
        ("Sequivariant", "phase_mode"): sequivariant.PHASE_MODES,
        ("Transversal", "operation"): diagram.TRANSVERSAL_OPS,
        ("SingleModule", "mode"): diagram.SINGLE_MODES,
        ("CvT3", "ffn_act"): cvt3.ACTIVATIONS,
        ("CvT3", "ffn_out"): cvt3.FFN_OUTS,
        ("CvT3", "norm"): cvt3.NORMS,
        ("CvT3", "attn_bias"): cvt3.ATTN_BIASES,
        ("PCvT", "ffn_act"): pcvt.ACTIVATIONS,
        ("BackflowPairingHead", "pairing_signs"): pairing.PAIRING_SIGNS,
        ("ContrastCap", "bound"): cap.CONTRAST_BOUNDS,
        ("C4v", "irrep"): c4v.C4V_IRREPS,
    }


def _field(module, field, choices):
    """A field as JSON; None if a configuration cannot write its default."""
    required = (
        field.default is dataclasses.MISSING
        and field.default_factory is dataclasses.MISSING
    )
    default = None if required else field.default
    try:
        json.dumps(default)
    except TypeError:
        return None
    allowed = choices.get((module, field.name))
    return {
        "name": field.name,
        "type": _type_name(field.type),
        "required": required,
        "default": default,
        "choices": [c for c in allowed if c not in (None, "None")] if allowed else None,
    }


def _type_name(annotation):
    """'int', 'tuple[int, ...]', 'str | None'."""
    from typing import get_args

    if isinstance(annotation, type) and not get_args(annotation):
        return annotation.__name__
    return str(annotation).replace("typing.", "")


def _submodule_names():
    """Fields that hold other modules: the template fills them, not the user."""
    import Hydra.NN as networks

    names = {"parent", "name", *networks.EXTERNAL_ARGS}
    for tags in (networks.flux_submodule_dict, networks.symm_submodule_dict):
        for tag in tags.values():
            names.update([tag] if isinstance(tag, str) else tag)
    return names


def build_catalog():
    """The catalog as a JSON-serializable dict."""
    import inspect

    import Hydra.NN as networks
    from CouplingModel.model import REGISTRED_MODELS
    from Hydra.callback.BestIterKeeper.BestIterKeeper import MODES
    from Hydra.label_utils import HEAD_ABBR
    from Hydra.NN.precision import DTYPES, MATMUL_PRECISIONS
    from Hydra.sampler import RULES
    from Hydra.VMC.drivers import REGISTRY_VMC

    choices, skipped = _choices(), _submodule_names()
    modules = {}
    for kind, registry in (
        ("flux", networks.REGISTRY_FLUX),
        ("single", networks.REGISTRY_SINGLE),
        ("symm", networks.REGISTRY_SYMM),
    ):
        for name, module in registry.items():
            if kind == "symm" and name.startswith("AR"):
                continue  # Hydra puts it in place of the wrapper of the same name
            fields = [
                _field(name, f, choices)
                for f in dataclasses.fields(module)
                if f.name not in skipped
            ]
            modules[name] = {"kind": kind, "fields": [f for f in fields if f]}
    models = {
        name: MODEL_PARAMETERS.get(
            name,
            [
                p
                for p in inspect.signature(model).parameters
                if p not in NOT_MODEL_PARAMETERS
            ],
        )
        for name, model in REGISTRED_MODELS.items()
    }
    return {
        "modules": modules,
        "models": models,
        "rules": list(RULES),
        "drivers": list(REGISTRY_VMC),
        "keeper_modes": list(MODES),
        "dtypes": list(DTYPES),
        "matmul_precisions": list(MATMUL_PRECISIONS),
        "head_abbreviations": HEAD_ABBR,
    }


if __name__ == "__main__":
    print(json.dumps(build_catalog()))
    sys.exit(0)
