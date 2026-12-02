import json
import re
import shutil
import sys
from collections import defaultdict
from functools import cache
from pathlib import Path

import numpy as np

# ---------- Bash-tipical operations ------------


def deep_remove(path):
    path = Path(path)

    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    else:
        raise FileNotFoundError(f"No path: {path}")


# ---------- Lectura de información ----------


@cache
def load_artifact(path):
    """Carga el json una única vez."""
    with open(path) as f:
        return json.load(f)


def get_irrep_value(tree, criterion):
    """
    Devuelve el valor en tupla de la irrep correspondiente.
    """

    irrep_names = criterion.split("_")
    irrep_value = []
    for symmetry in irrep_names:
        if symmetry == "Tx":
            irrep = find_value(tree["NN"], "irrep")
            irrep_value.append(irrep[0])

        elif symmetry == "Ty":
            irrep = find_value(tree["NN"], "irrep")
            irrep_value.append(irrep[1])

        elif symmetry == "Z2":
            try:
                irrep = 0 if find_value(tree["NN"], "trivial_Z2") else 1
            except (
                KeyError
            ):  # no Z2 wrapper: even sector (as Hydra.label_utils.z2_sector)
                irrep = 0
            irrep_value.append(irrep)

        else:
            raise NotImplementedError(f"Symmetry {symmetry} not implemented.")

    return tuple(irrep_value)


def find_value(tree, criterion):
    """
    Busca recursivamente criterion en el pytree.

    criterion puede ser una clave simple, por ejemplo:
        "J1"

    o una ruta relativa:
        "model_params/J1"
        "SIM/model_params/J1"

    Devuelve el valor encontrado.
    En el caso de clasificar por irreps, devuelve la tupla correspondiente a la irrep.
    Para ello, criterion debe ser de la forma "irreps_<irrep_name_0>_<irrep_name_1>_..._<irrep_name_n>".
    """

    if "irreps" in criterion:
        return get_irrep_value(tree, criterion.split("_", 1)[1])

    parts = criterion.split("/")

    def search(node):

        if isinstance(node, dict):
            # Intentamos encontrar la ruta completa desde este nodo
            current = node

            for part in parts:
                if not isinstance(current, dict) or part not in current:
                    break
                current = current[part]
            else:
                return current

            # Si no estaba aquí, seguimos buscando recursivamente
            for value in node.values():
                result = search(value)

                if result is not None:
                    return result

        elif isinstance(node, list):
            for value in node:
                result = search(value)

                if result is not None:
                    return result

        return None

    result = search(tree)

    if result is None:
        raise KeyError(f"No se encontró '{criterion}' en el pytree")

    return result


def get_value(path, criterion):
    """
    Obtiene el valor de criterion directamente del JSON.
    """

    artifact = load_artifact(path)

    return find_value(artifact, criterion)


# ---------- Agrupación ----------


def group_by(paths, criterion):
    """
    Agrupa una lista de archivos según criterion.

    criterion:
        "J1"       -> agrupa por J1
        "J1-J2"    -> agrupa por (J1, J2)
    """

    groups = defaultdict(list)
    values = {}

    criteria = criterion.split("-")

    for path in paths:
        if len(criteria) == 1:
            key = get_value(path, criteria[0])
        else:
            key = tuple(get_value(path, c) for c in criteria)

        values[str(key)] = key
        groups[str(key)].append(path)

    # sorted by value, not by its text: 8 < 10, -0.2 < -0.1
    return {k: groups[k] for k in sorted(groups, key=lambda k: natural_key(values[k]))}


def natural_key(v):
    """
    Sort key for mixed values: numbers by value, lists/tuples element-wise,
    strings with their digit runs read as numbers ('c8' < 'c10'), None last.
    """
    if isinstance(v, (bool, int, float, np.integer, np.floating)):
        v = float(v)
        return (0, np.inf if np.isnan(v) else v)
    if isinstance(v, (list, tuple)):
        return (1, tuple(natural_key(x) for x in v))
    if isinstance(v, str):
        parts = re.split(r"(\d+)", v)
        return (2, tuple((0, int(t), "") if t.isdigit() else (1, 0, t) for t in parts))
    return (3,)


# ---------- Clasificación recursiva ----------


def classify(paths, mode):

    if mode == "":
        return paths

    if "|" in mode:
        criterion, remaining = mode.split("|", 1)
    else:
        criterion, remaining = mode, ""

    groups = group_by(paths, criterion)

    return {key: classify(group, remaining) for key, group in groups.items()}


# -------------- Print dictionary --------------


def print_tree(tree, prefix="", values=True):
    for key, val in tree.items():
        if isinstance(val, dict):
            print(prefix + str(key))
            print_tree(val, prefix + "   ", values=values)
        else:
            if values:
                print(prefix + f"{key!s}: {val!s}")
            else:
                print(prefix + str(key))


# ------------- PLOTTING -------------- #

param2latex = {
    "J": r"J",
    "J1": r"J_1",
    "J2": r"J_2",
    "Jp": r"J_p",
    "size": r"size",
}


def latex_name(m):
    """LaTeX of a parameter name; names outside param2latex are written as they are."""
    return param2latex.get(m, r"\mathrm{%s}" % m.replace("_", r"\_"))


def join_modes(modes, values):

    assert len(modes) == len(values)
    values = [f"{v:g}" if not isinstance(v, str) else v for v in values]
    equals = [rf"{latex_name(m)}\;=\;{v}" for m, v in zip(modes, values)]
    return r"\;\;".join(equals)


def join_static_modes(static_modes):

    static_modes = [
        (m, f"{v:g}") if not isinstance(v, str) else (m, v) for m, v in static_modes
    ]
    equals = [rf"${latex_name(m)}\;=\;{v}$" for m, v in static_modes]
    return "\n".join(equals)


# ------------------- Filtering artifacts choosing the best simulation ---------------------


def get_criterion(artifact, criterion):
    """With ED the duplicates are ranked by fidelity (sector first), otherwise by criterion."""
    results = artifact["results"]
    for key in ("fidelity_irrep", "fidelity_global"):
        if results.get(key) is not None:
            return key
    return criterion


def get_best_artifact_idx(values, real_criterion):
    if "fidelity" in real_criterion:
        return np.argmax(values)
    else:
        return np.argmin(values)


def flat_artifacts(tree, paths=[]):
    paths = []

    for k, v in tree.items():
        if isinstance(v, dict):
            paths.extend(flat_artifacts(v, paths))
        elif isinstance(v, (list, tuple)):
            paths.extend(v)
        elif isinstance(v, str):
            paths.append(v)

    return paths


def clean_unused_artifacts(artifacts_list, artifact_paths):
    _artifacts = []
    for artifact, artifact_path in zip(artifacts_list, artifact_paths):
        _artifacts.append(artifact_path)
        _artifacts.extend(flat_artifacts(artifact["_artifacts"]))

    for _artifact in _artifacts:
        deep_remove(_artifact)


def filter_best_results(artifact_paths, criterion, delete_unused):

    artifacts_list = []

    for path in artifact_paths:
        with open(path, "r") as f:
            artifact = json.load(f)

        artifacts_list.append(artifact)

    real_criterion = get_criterion(artifacts_list[0], criterion)
    values = [art["results"][real_criterion] for art in artifacts_list]
    best_idx = get_best_artifact_idx(values, real_criterion)

    if delete_unused:
        unused_artifacts = [
            artifacts_list[i] for i in range(len(artifacts_list)) if i != best_idx
        ]
        unused_artifacts_paths = [
            artifact_paths[i] for i in range(len(artifact_paths)) if i != best_idx
        ]
        clean_unused_artifacts(unused_artifacts, unused_artifacts_paths)

    return [artifact_paths[best_idx]]


def show_duplicated_artifact_advice(filter_mode):
    print("Duplicated simulations detected! Options are:")
    print()
    print("    0 - Exit and check manually")
    print(f"    1 - Build plots respect to the best value of {filter_mode}")
    print(
        f"    2 - Build plots respect to the best value of {filter_mode} and delete the rest"
    )
    print()
    print("This mode will be applied for now on.")

    flag = int(input("Choose 0/1/2:"))
    print(f"Mode {flag} ")
    return flag


def main_artifacts_filtering(artifact_paths, MACROS):

    filtered_artifact_paths = {}
    show_advice = False if "show_advice" in MACROS else True
    delete_unused = MACROS["delete_unused"] if "delete_unused" in MACROS else False
    filter_mode = MACROS["filter_mode"]

    for k, artifact_path in artifact_paths.items():
        if len(artifact_path) != 1:
            if show_advice:
                flag = show_duplicated_artifact_advice(filter_mode)
                if flag == 0:
                    sys.exit(0)
                delete_unused = True if flag == 2 else False
                show_advice = False
                MACROS["delete_unused"] = delete_unused
                MACROS["show_advice"] = False

            artifact_path = filter_best_results(
                artifact_path, filter_mode, delete_unused
            )
        filtered_artifact_paths[k] = artifact_path

    return filtered_artifact_paths
