import jax.numpy as jnp
import netket as nk
from netket import stats as nkstats
from netket.operator import AbstractOperator
from netket.utils import struct
from netket.utils.types import Optimizer, ScalarOrSchedule
from netket.vqs import FullSumState, MCState

from ...utils import solver_dict


def clip_local_energies(e, k):
    """
    Clip local energies to center +- k * width (center = median, width = mean absolute deviation from it),
    real and imaginary parts separately. Heavy-tailed local energies (configurations where |psi| is too small
    for its neighbours, rarely sampled) otherwise dominate the SR forces of single epochs.
    """
    def clip(v):
        c = jnp.median(v)
        d = jnp.mean(jnp.abs(v - c))
        return jnp.clip(v, c - k * d, c + k * d)

    if jnp.iscomplexobj(e):
        return clip(e.real) + 1j * clip(e.imag)
    return clip(e)


class VMC_SR_netket(nk.driver.VMC_SR):
    """
    netket's VMC_SR, configured from the Hydra setup dict. Extra setup key:
        eloc_clip  None (default) or k: the SR forces use local energies clipped to median +- k * mean absolute
                   deviation (as FermiNet/Psiformer, typically k = 5); the logged energy and its statistics use
                   the unclipped values.
    """

    _eloc_clip: float | None = struct.field(serialize=False, default=None)

    def __init__(
        self,
        hamiltonian: AbstractOperator,
        optimizer: Optimizer,
        variational_state: MCState,
        setup: dict,
        diag_shift: ScalarOrSchedule = 1e-4,
        momentum: ScalarOrSchedule | None = None,
    ):

        cleaned_setup = self.process_setup(setup)
        # SPRING momentum can also come from the config ("momentum": 0.9)
        momentum = cleaned_setup.pop("momentum", momentum)
        eloc_clip = cleaned_setup.pop("eloc_clip", None)

        super().__init__(
            hamiltonian=hamiltonian,
            optimizer=optimizer,
            diag_shift=diag_shift,
            momentum=momentum,
            variational_state=variational_state,
            **cleaned_setup,
        )
        self._eloc_clip = eloc_clip

    def compute_loss_and_update(self):
        if not self._eloc_clip or isinstance(self.state, FullSumState):
            return super().compute_loss_and_update()
        state = self.state
        raw = {}
        local_estimators = state.local_estimators

        def clipped(op, *args, **kwargs):
            e = local_estimators(op, *args, **kwargs)
            raw["e"] = e
            return clip_local_energies(e, self._eloc_clip)

        state.local_estimators = clipped  # the instance attribute shadows the method for this call only
        try:
            _, dp = super().compute_loss_and_update()
        finally:
            del state.local_estimators
        self._loss_stats = nkstats.statistics(raw["e"])
        return self._loss_stats, dp

    def process_setup(self, setup):

        # Set default if argument is None
        setup = dict([(k, v) for k, v in setup.items() if v is not None])

        for k, v in setup.items():
            if k == "linear_solver":
                setup[k] = solver_dict[v]

        return setup
