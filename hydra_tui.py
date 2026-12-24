#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.11"
# dependencies = ["textual>=8,<9"]
# ///
"""
Terminal launcher of simulations (docs/12_lanzador_tui.md).

    ./hydra_tui.py                 # start from the four JSON of the repository
    ./hydra_tui.py <folder>        # start from another simulation or run

uv gives it Textual in an environment of its own, so the .venv of the
simulations is not touched; everything that needs JAX runs with that .venv.
"""

import argparse
import os
import sys

from launcher.app import LauncherApp
from launcher.catalog import CatalogError, load_catalog
from launcher.experiment import ExperimentError
from launcher.launch import find_python

REPO = os.path.dirname(os.path.abspath(__file__))


def main():
    parser = argparse.ArgumentParser(description="Lanzador de simulaciones de Hydra")
    parser.add_argument("folder", nargs="?", help="simulación de la que partir")
    folder = parser.parse_args().folder
    python = find_python(REPO)
    print("Leyendo los módulos y modelos del código...", flush=True)
    try:
        app = LauncherApp(REPO, load_catalog(python, REPO), python, folder)
    except (CatalogError, ExperimentError) as exc:
        return str(exc)
    app.run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
