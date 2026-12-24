"""Fixtures of the launcher: the catalog of the code and a small simulation."""

import os
import sys

import pytest

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)

from launcher.catalog import load_catalog  # noqa: E402
from launcher.experiment import Experiment  # noqa: E402
from launcher.launch import find_python  # noqa: E402


@pytest.fixture(scope="session")
def repo():
    return REPO


@pytest.fixture(scope="session")
def catalog():
    return load_catalog(find_python(REPO), REPO)


@pytest.fixture
def experiment():
    """J1-J2 4x4 with Sequivariant(CvT3, OutputHead)."""
    loaded = Experiment.load(REPO)
    loaded.evolution["stage0"]["template"] = {
        "Sequivariant": {"CvT3": {}, "OutputHead": {}, "irrep": [0, 0]}
    }
    loaded.round_name, loaded.name = "prueba_0", "c4_CvT3OH000"
    return loaded
