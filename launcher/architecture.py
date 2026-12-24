"""
Edition of a Hydra template: the tree of modules of one stage (docs/04_redes.md).

A node is found by its path, the tuple of keys from the root of the template:
("Sequivariant", "CvT3"). In a node, entries whose value is a dict are
submodules and the others are its options. Hydra numbers the submodules by
their position among all the entries, so the options always go last.
"""

import copy

MODULE_PAIR = ("SplitTraining", "ARSplit")  # exactly a modulus and a phase
ONE_MODULE = ("SingleModule",)
FIRST_IRREP = [0, 0]  # sector of a new Sequivariant: the trivial one


class TemplateError(ValueError):
    """The change would leave a template that Hydra cannot build."""


def class_name(key):
    """Module class of a template key: "MLP_2" is a second MLP."""
    return key.split("_")[0]


def root_key(template):
    return next(iter(template), None)


def get_node(template, path):
    for key in path:
        template = template[key]
    return template


def submodules(node):
    return [key for key, value in node.items() if isinstance(value, dict)]


def options(node):
    return {key: v for key, v in node.items() if not isinstance(v, dict)}


def _sort_entries(node, order=None):
    """Submodules first (in the given order), options last, in place."""
    children = {key: node[key] for key in (order or submodules(node))}
    entries = {**children, **options(node)}
    node.clear()
    node.update(entries)


def _free_key(node, name):
    """name, or name_2, name_3... if the node already has one."""
    if name not in node:
        return name
    number = 2
    while f"{name}_{number}" in node:
        number += 1
    return f"{name}_{number}"


def _capacity(name):
    if name in ONE_MODULE:
        return 1
    return 2 if name in MODULE_PAIR else None


def _new_node(name, catalog):
    if name in catalog.names("flux") and any(
        f["name"] == "irrep" for f in catalog.fields(name)
    ):
        return {"irrep": list(FIRST_IRREP)}
    return {}


def add_module(template, path, name, catalog):
    """Add module name inside the node at path; the path of the new node."""
    if not path:
        if template:
            raise TemplateError("la plantilla ya tiene un módulo raíz: sustitúyelo")
        template[name] = _new_node(name, catalog)
        return (name,)
    parent = class_name(path[-1])
    if parent not in catalog.names("flux"):
        raise TemplateError(f"{parent} no admite submódulos: elige un módulo de flujo")
    node = get_node(template, path)
    capacity = _capacity(parent)
    if capacity is not None and len(submodules(node)) >= capacity:
        raise TemplateError(f"{parent} admite {capacity} submódulo(s)")
    key = _free_key(node, name)
    node[key] = _new_node(name, catalog)
    _sort_entries(node)
    return (*path, key)


def remove_module(template, path):
    """Remove the node at path; the path of its parent."""
    del get_node(template, path[:-1])[path[-1]]
    return path[:-1]


def replace_module(template, path, name, catalog):
    """
    Put module name in the place of the node at path; the new path. The
    submodules stay if the new module can hold them; the options do not.
    """
    parent = get_node(template, path[:-1])
    old = parent[path[-1]]
    kept = submodules(old) if name in catalog.names("flux") else []
    if submodules(old) and not kept:
        raise TemplateError(f"{name} no admite los submódulos de {path[-1]}")
    capacity = _capacity(name)
    if capacity is not None and len(kept) > capacity:
        raise TemplateError(f"{name} admite {capacity} submódulo(s)")
    others = {key: v for key, v in parent.items() if key != path[-1]}
    key = _free_key(others, name)
    new = {**{child: old[child] for child in kept}, **_new_node(name, catalog)}
    entries = {
        (key if k == path[-1] else k): (new if k == path[-1] else v)
        for k, v in parent.items()
    }
    parent.clear()
    parent.update(entries)
    return (*path[:-1], key)


def move_module(template, path, step):
    """Move the node at path step places among its siblings (-1: before)."""
    parent = get_node(template, path[:-1])
    order = submodules(parent)
    index = order.index(path[-1])
    target = index + step
    if 0 <= target < len(order):
        order[index], order[target] = order[target], order[index]
        _sort_entries(parent, order)


def modules_of(template):
    """Every (path, class name) of the template, parents before children."""
    found = []

    def visit(node, path):
        for key in submodules(node):
            found.append(((*path, key), class_name(key)))
            visit(node[key], (*path, key))

    visit(template, ())
    return found


def summary(template):
    """One-line text of the template: Sequivariant(CvT3, OutputHead)."""

    def text(key, node):
        children = submodules(node)
        inner = ", ".join(text(child, node[child]) for child in children)
        return f"{key}({inner})" if children else key

    key = root_key(template)
    return text(key, template[key]) if key else "(vacía)"


def template_problems(template, storage, catalog):
    """What is missing for Hydra to build the template, as text."""
    if len(template) != 1:
        return ["la plantilla necesita un módulo raíz"]
    problems = []
    for path, name in modules_of(template):
        if path[-1].startswith("stage"):
            continue  # reuses the network of another stage
        if name not in catalog.modules:
            problems.append(f"{path[-1]}: módulo desconocido")
            continue
        node = get_node(template, path)
        is_flux = name in catalog.names("flux")
        values = options(node) if is_flux else storage.get(name)
        if values is None:
            problems.append(f"{name}: falta su entrada en storage (config3)")
            continue
        for field in catalog.fields(name):
            if field["required"] and values.get(field["name"]) is None:
                if "None" not in field["type"]:
                    problems.append(f"{name}: falta {field['name']}")
        capacity = _capacity(name)
        n_children = len(submodules(node))
        if is_flux and (n_children == 0 or n_children != (capacity or n_children)):
            problems.append(f"{name}: necesita {capacity or 'algún'} submódulo(s)")
    return problems


def experiment_name(template, symm_wrapper, catalog):
    """
    Name by the convention <Module><Head><n_y n_x z2> (CvT3OH000), or None if
    the template is not a Sequivariant with a backbone and a head.
    """
    key = root_key(template)
    if key is None or class_name(key) != "Sequivariant":
        return None
    node = template[key]
    children = submodules(node)
    irrep = node.get("irrep")
    if len(children) != 2 or not isinstance(irrep, list):
        return None
    backbone, head = (class_name(child) for child in children)
    z2 = symm_wrapper.get("Z2", {})
    is_odd = z2.get("on", False) and not z2.get("trivial_Z2", True)
    sector = [*irrep, int(is_odd)]
    digits = ("." if max(sector) >= 10 else "").join(map(str, sector))
    return f"{backbone}{catalog.head_abbreviations.get(head, head)}{digits}"


def new_stage(evolution):
    """A stage after the last one of the evolution, with its template."""
    last = evolution[f"stage{len(evolution) - 1}"]
    return {"template": copy.deepcopy(last["template"]), "save_params": True}
