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


def anneal_temperature(anneal, step):
    """T(step) = T0 (1 - step / steps) for step < steps, else 0 (linear schedule)."""
    if not anneal:
        return 0.0
    T0, steps = float(anneal["T0"]), int(anneal["steps"])
    return T0 * max(0.0, 1.0 - step / steps)


class VMC_SR_netket(nk.driver.VMC_SR):
    """
    netket's VMC_SR, configured from the Hydra setup dict. Extra setup keys (both off by default; only the SR
    forces change, the logged energy and its statistics are always the plain local energies):
        eloc_clip  k: forces from local energies clipped to median +- k * mean absolute deviation (as
                   FermiNet/Psiformer, typically k = 5)
        anneal     {"T0": T0, "steps": n}: variational annealing (Hibat-Allah et al. 2021), forces of the free
                   energy F = <H> + T <log |psi|^2>, i.e. local energies + T * 2 Re log psi(x), with
                   T = T0 (1 - step / n) -> 0. Exact for normalized states (autoregressive), where the gradient
                   of <log |psi|^2> needs no normalization term.
    """

    _eloc_clip: float | None = struct.field(serialize=False, default=None)
    _anneal: dict | None = struct.field(serialize=False, default=None)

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
        anneal = cleaned_setup.pop("anneal", None)

        super().__init__(
            hamiltonian=hamiltonian,
            optimizer=optimizer,
            diag_shift=diag_shift,
            momentum=momentum,
            variational_state=variational_state,
            **cleaned_setup,
        )
        self._eloc_clip = eloc_clip
        self._anneal = anneal

    @property
    def temperature(self):
        """Annealing temperature of the current step (0 without annealing)."""
        return anneal_temperature(self._anneal, self.step_count)

    def compute_loss_and_update(self):
        T = self.temperature
        if (not self._eloc_clip and T <= 0) or isinstance(self.state, FullSumState):
            return super().compute_loss_and_update()
        state = self.state
        raw = {}
        local_estimators = state.local_estimators

        def modified(op, *args, **kwargs):
            e = local_estimators(op, *args, **kwargs)
            raw["e"] = e
            if T > 0:
                lp = state.log_value(state.samples)
                e = e + T * 2.0 * jnp.real(lp).reshape(e.shape)
            if self._eloc_clip:
                e = clip_local_energies(e, self._eloc_clip)
            return e

        state.local_estimators = modified  # the instance attribute shadows the method for this call only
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
