from functools import partial

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
from netket import stats as nkstats
from netket.operator import AbstractOperator
from netket.utils import struct
from netket.utils.types import Optimizer, ScalarOrSchedule
from netket.vqs import FullSumState, MCState

from ...utils import solver_dict
from .srt_float32 import Float32JacobianError, srt_float32_jacobian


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


@partial(jax.jit, static_argnums=0)
def _jvp_logpsi(apply_fun, params, model_state, dp, x):
    """O dp on a batch of samples (forward-mode jvp of log psi); compiled once per shape."""
    return jax.jvp(
        lambda p: apply_fun({"params": p, **model_state}, x), (params,), (dp,)
    )[1]


# samples per jvp of the trust region when the driver has no chunk_size_bwd
TRUST_CHUNK_DEFAULT = 128


def fisher_norm(apply_fun, params, model_state, samples, dp, chunk=TRUST_CHUNK_DEFAULT):
    """q = <|delta log psi - <delta log psi>|^2> over the samples for the step dp (delta log psi = O dp, one
    forward-mode jvp): the change of the state a natural-gradient step makes (Fubini-Study / Fisher norm).
    The jvp runs on chunk samples at a time; the driver passes its chunk_size_bwd, since a symmetrized net
    evaluates every sample once per group element (coset (2,2) + Z2: 8 times)."""
    dp = jax.tree_util.tree_map(
        lambda d, p: (d.real if not jnp.iscomplexobj(p) else d).astype(p.dtype),
        dp,
        params,
    )
    d = jnp.concatenate(
        [
            _jvp_logpsi(apply_fun, params, model_state, dp, samples[i : i + chunk])
            for i in range(0, samples.shape[0], chunk)
        ]
    )
    d = d - jnp.mean(d)
    return float(jnp.mean(jnp.abs(d) ** 2))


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
        trust      {"c": c, "window": w, "warmup": n}: adaptive trust region against single-step "kicks" (a rare
                   sample with a huge local energy driving one huge SR step). The Fisher norm
                   q = <|O dp - <O dp>|^2> of each update is compared with the median of the last w steps; when
                   q > c * median (after n steps) the update is scaled down to that norm. The direction is untouched.
        jacobian_dtype "float32": the NTK update keeps the Jacobian in float32 (half the memory) and does the
                   rest in float64 (srt_float32.py). Needs use_ntk true and on_the_fly false; no momentum or
                   proj_reg. Default (absent or "float64"): netket's update.
    """

    _eloc_clip: float | None = struct.field(serialize=False, default=None)
    _anneal: dict | None = struct.field(serialize=False, default=None)
    _trust: dict | None = struct.field(pytree_node=False, serialize=False, default=None)
    _q_hist: list | None = struct.field(
        pytree_node=False, serialize=False, default=None
    )
    trust_info: dict | None = struct.field(
        pytree_node=False, serialize=False, default=None
    )
    _float32_jacobian: bool = struct.field(
        pytree_node=False, serialize=False, default=False
    )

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
        trust = cleaned_setup.pop("trust", None)
        jacobian_dtype = cleaned_setup.pop("jacobian_dtype", "float64")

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
        self._trust = trust
        self._q_hist = []
        self._float32_jacobian = check_jacobian_dtype(jacobian_dtype, self)

    @property
    def temperature(self):
        """Annealing temperature of the current step (0 without annealing)."""
        return anneal_temperature(self._anneal, self.step_count)

    def compute_loss_and_update(self):
        stats, dp = self._loss_and_update()
        if self._trust and not isinstance(self.state, FullSumState):
            dp = self._trust_region(dp)
        return stats, dp

    def _trust_region(self, dp):
        t = self._trust
        st = self.state
        q = fisher_norm(
            st._apply_fun,
            st.parameters,
            st.model_state,
            st.samples.reshape(-1, st.samples.shape[-1]),
            dp,
            chunk=self.chunk_size_bwd or TRUST_CHUNK_DEFAULT,
        )
        hist = self._q_hist
        scale = 1.0
        if len(hist) >= int(t.get("warmup", 20)):
            cap = float(t.get("c", 4.0)) * float(np.median(hist))
            if q > cap > 0:
                scale = (cap / q) ** 0.5
                dp = jax.tree_util.tree_map(lambda x: x * scale, dp)
        hist.append(q)
        del hist[: -int(t.get("window", 50))]
        self.trust_info = {"q": q, "scale": scale}
        return dp

    def _loss_and_update(self):
        T = self.temperature
        if self._float32_jacobian and not isinstance(self.state, FullSumState):
            return self._loss_and_update_float32_jacobian()
        if (not self._eloc_clip and T <= 0) or isinstance(self.state, FullSumState):
            return super().compute_loss_and_update()
        state = self.state
        raw = {}
        local_estimators = state.local_estimators

        def modified(op, *args, **kwargs):
            e = local_estimators(op, *args, **kwargs)
            raw["e"] = e
            return self._forces(e)

        state.local_estimators = (
            modified  # the instance attribute shadows the method for this call only
        )
        try:
            _, dp = super().compute_loss_and_update()
        finally:
            del state.local_estimators
        self._loss_stats = nkstats.statistics(raw["e"])
        return self._loss_stats, dp

    def _forces(self, e):
        """Local energies entering the SR forces: + T 2 Re log psi (annealing), then clipped (eloc_clip)."""
        T = self.temperature
        if T > 0:
            lp = self.state.log_value(self.state.samples)
            e = e + T * 2.0 * jnp.real(lp).reshape(e.shape)
        if self._eloc_clip:
            e = clip_local_energies(e, self._eloc_clip)
        return e

    def _loss_and_update_float32_jacobian(self):
        state = self.state
        e = state.local_estimators(self._ham)
        self._loss_stats = nkstats.statistics(e)
        diag_shift = (
            self.diag_shift(self.step_count)
            if callable(self.diag_shift)
            else self.diag_shift
        )
        samples = state.samples.reshape(-1, state.samples.shape[-1])
        self._dp, self.info = srt_float32_jacobian(
            state._apply_fun,
            self._forces(e),
            state.parameters,
            state.model_state,
            samples,
            diag_shift=diag_shift,
            solver_fn=self._linear_solver,
            mode=self.mode,
            chunk_size=self.chunk_size_bwd,
        )
        return self._loss_stats, self._dp

    def process_setup(self, setup):

        # Set default if argument is None
        setup = dict([(k, v) for k, v in setup.items() if v is not None])

        for k, v in setup.items():
            if k == "linear_solver":
                setup[k] = solver_dict[v]

        return setup


def check_jacobian_dtype(jacobian_dtype, driver):
    """True for the float32-Jacobian NTK update; raises if the driver settings do not allow it."""
    if jacobian_dtype == "float64":
        return False
    if jacobian_dtype != "float32":
        raise Float32JacobianError(
            f"jacobian_dtype = {jacobian_dtype!r}, expected 'float32' or 'float64'"
        )
    blocking = {
        "use_ntk": not driver.use_ntk,
        "on_the_fly": driver.on_the_fly,
        "momentum": driver.momentum is not None,
        "proj_reg": driver.proj_reg is not None,
    }
    bad = [k for k, v in blocking.items() if v]
    if bad:
        raise Float32JacobianError(
            f"jacobian_dtype 'float32' needs use_ntk true, on_the_fly false, no momentum and no proj_reg; "
            f"fix {bad} in VMC.vmc_sr_netket"
        )
    return True
