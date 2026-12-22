import math
from collections.abc import Callable

import flax.linen as nn
import jax
import jax.numpy as jnp
import jax.typing as jt
from netket.nn.activation import log_cosh

from ...toolbox import CDense

DTYPE = jnp.float64
CDTYPE = jnp.complex128

# Bounded heads: s = SCALE_PER_SITE * N bounds the head's log-modulus (N sites).
SCALE_PER_SITE = 0.4
# Variance of the BoundedOutputHead modulus kernel relative to xavier_uniform (1.0).
# With xavier, a(z) ~ 0.37 d_model at init (~22 for d_model 60) and the tanh starts
# saturated on small lattices (a/s ~ 1.5 on 6x6); 0.1 gives a/s ~ 0.2 there.
MODULUS_INIT_SCALE = 0.1
# CapCoshHead: standard deviations of the normal init of its kernels and biases.
CAPCOSH_KERNEL_STD = 0.05
CAPCOSH_BIAS_STD = 0.1


def sumation(axis):
    def nruter(x):
        return jnp.sum(x, axis=axis)

    return nruter


def product(axis):
    def nruter(x):
        return jnp.prod(x, axis=axis)

    return nruter


def average(axis):
    def nruter(x):
        return jnp.mean(x, axis=axis)

    return nruter


def set_operations(operation, axis):

    if operation == "sum":
        return sumation(axis)
    if operation == "prod":
        return product(axis)
    if operation == "mean":
        return average(axis)


class Sum(nn.Module):
    axis: int = -1
    activation: Callable = None

    @nn.compact
    def __call__(self, x):

        if self.activation is not None:
            x = self.activation[0](x)
        return jnp.sum(x, axis=self.axis)


class Mean(nn.Module):
    axis: int = -1

    @nn.compact
    def __call__(self, x):
        return jnp.mean(x, axis=self.axis)


class FinalFF(nn.Module):
    channels: int
    operation_1: str
    operation_2: str

    def setup(self):
        self.op_1 = set_operations(self.operation_1, axis=(-2, -1))
        self.op_2 = set_operations(self.operation_2, axis=-1)
        self.norm = nn.LayerNorm(param_dtype=DTYPE)

        self.ffw = nn.Dense(
            self.channels,
            use_bias=True,
            param_dtype=DTYPE,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
        )

    def __call__(self, x):
        x = self.op_1(self.norm(x))
        x = self.ffw(x)
        return self.op_2(log_cosh(x)).astype(dtype=CDTYPE)[:, None]


class OutputHead(nn.Module):
    d_model: int  # dimensionality of the embedding space
    param_dtype = jnp.float64
    only_phase: bool = False

    def setup(self):
        self.out_layer_norm = nn.LayerNorm(param_dtype=self.param_dtype)

        self.norm2 = nn.LayerNorm(
            use_scale=True, use_bias=True, param_dtype=self.param_dtype
        )
        self.norm3 = nn.LayerNorm(
            use_scale=True, use_bias=True, param_dtype=self.param_dtype
        )

        self.output_layer0 = nn.Dense(
            self.d_model,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
        )
        self.output_layer1 = nn.Dense(
            self.d_model,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
        )

    def __call__(self, x):

        x = x.reshape(x.shape[0], -1, x.shape[-1])

        z = self.out_layer_norm(x.sum(axis=1))

        out_real = self.norm2(self.output_layer0(z))
        out_imag = self.norm3(self.output_layer1(z))

        out = out_real + 1j * out_imag

        if self.only_phase:
            out = jnp.ones(out.shape, dtype=DTYPE) + 1.0j * out.imag

        # out = jnp.sum(out, axis=-1, keepdims=True)
        out = jnp.sum(log_cosh(out), axis=-1, keepdims=True)

        return out


class DeepOutputHead(nn.Module):
    d_model: tuple[int, ...]
    activations_real: tuple[Callable, ...]
    activations_imag: tuple[Callable, ...]
    param_dtype = DTYPE
    only_phase: bool = False

    @nn.compact
    def __call__(self, x):

        x = x.reshape(x.shape[0], -1, x.shape[-1])
        x = nn.LayerNorm(param_dtype=self.param_dtype)(x.sum(axis=1))

        x_real = x.copy()
        x_imag = x.copy()

        # Real sequential
        for d, act in zip(self.d_model, self.activations_real):
            norm = nn.LayerNorm(
                use_scale=True, use_bias=True, param_dtype=self.param_dtype
            )
            x_real = nn.Dense(
                d,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.xavier_uniform(),
                bias_init=jax.nn.initializers.zeros,
            )(x_real)
            x_real = norm(x_real)
            if callable(self.activations_real):
                x_real = act(x_imag)

        # Imag sequential
        for d, act in zip(self.d_model, self.activations_imag):
            norm = nn.LayerNorm(
                use_scale=True, use_bias=True, param_dtype=self.param_dtype
            )
            x_imag = nn.Dense(
                d,
                param_dtype=self.param_dtype,
                kernel_init=nn.initializers.xavier_uniform(),
                bias_init=jax.nn.initializers.zeros,
            )(x_imag)
            x_imag = norm(x_imag)
            if callable(self.activations_real):
                x_imag = act(x_imag)

        z = x_real + 1.0j * x_imag

        if self.only_phase:
            z = jnp.ones(z.shape, dtype=DTYPE) + 1.0j * z.imag

        z = jnp.sum(log_cosh(z), axis=-1, keepdims=True)

        return z


class ComplexHead(nn.Module):
    d_model: int  # dimensionality of the embedding space
    param_dtype = DTYPE
    only_phase: bool = False

    @nn.compact
    def __call__(self, x):

        x = x.reshape(x.shape[0], -1, x.shape[-1])

        x = nn.LayerNorm(use_scale=True, use_bias=True, param_dtype=self.param_dtype)(
            x.sum(axis=1)
        )

        z = CDense(
            self.d_model,
            param_dtype=self.param_dtype,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
        )(x)

        out = jnp.sum(log_cosh(z), axis=-1, keepdims=True)

        if self.only_phase:
            out = jnp.ones(z.shape, dtype=DTYPE) + 1.0j * z.imag

        return out


class BoundedOutputHead(nn.Module):
    """Head with a bounded log-modulus and a separate real phase branch.

    log psi = s tanh(a(z) / s) + i phi(z), with
    a(z) = sum_j log cosh(u_j . z + c_j) and phi(z) = sum_j log cosh(w_j . z + d_j),
    every parameter real and z the LayerNorm of the token sum (as in OutputHead).
    s = scale_per_site * N (N sites) bounds the head's log-modulus to [0, s): the
    small eigenvalues of the SR matrix can no longer keep sharpening an already
    peaked |psi| when that does not lower the energy. Under Sequivariant the coset
    sum adds up to log(s_y s_x) on top (docs/04_redes.md, section 4.6). The
    modulus kernel starts with modulus_init_scale times the xavier variance, so
    that a(z) starts well below s.

    Input (B, ..., C); output (B, 1) complex.
    """

    d_model: int  # number of log cosh terms j in a(z) and in phi(z)
    lattice_size: tuple[int, int]
    scale_per_site: float = SCALE_PER_SITE
    modulus_init_scale: float = MODULUS_INIT_SCALE

    @nn.compact
    def __call__(self, x):
        z = _pool_tokens(x)
        a = _sum_log_cosh(
            _real_dense(self.d_model, self.modulus_init_scale, name="modulus")(z)
        )
        phi = _sum_log_cosh(_real_dense(self.d_model, 1.0, name="phase")(z))
        s = modulus_scale(self.lattice_size, self.scale_per_site)
        return (s * jnp.tanh(a / s) + 1j * phi).astype(CDTYPE)


class CappedOutputHead(nn.Module):
    """Complex log cosh head whose log-modulus is capped from above.

    L(z) = log c + sum_j log cosh(w_j . z + b_j), with complex w_j, b_j, and
    log psi = cap(Re L) + i Im L, where cap(x) = x for x <= 0 and
    s tanh(x / s) for x > 0, s = scale_per_site * N (N sites), bounds the head's
    log-modulus from above. z is the LayerNorm of the token sum, as in
    OutputHead. log c is real: its imaginary part would only be a global phase,
    but its real part sets where the cap acts. The complex kernel has the init
    of ComplexHead: xavier sees the (C, F, 2) kernel as fan_in = F C and
    fan_out = 2 C, about 6 times below the xavier spread, so COH starts with
    |Re L| < 1, far below the cap.

    Input (B, ..., C); output (B, 1) complex.
    """

    d_model: int  # number of log cosh terms j in L(z)
    lattice_size: tuple[int, int]
    scale_per_site: float = SCALE_PER_SITE

    @nn.compact
    def __call__(self, x):
        z = _pool_tokens(x)
        log_c = self.param("log_c", nn.initializers.zeros, (), DTYPE)
        y = CDense(
            self.d_model,
            param_dtype=DTYPE,
            kernel_init=nn.initializers.xavier_uniform(),
            bias_init=jax.nn.initializers.zeros,
        )(z)
        uncapped = log_c + _sum_log_cosh(y)  # L(z)
        s = modulus_scale(self.lattice_size, self.scale_per_site)
        return (cap_log_modulus(uncapped.real, s) + 1j * uncapped.imag).astype(CDTYPE)


class CapCoshHead(nn.Module):
    """Per-token log cosh head with a capped log-modulus and a free phase.

    log psi = s tanh(a / s) + i phi, with
    a = sum_t sum_j log cosh(u_j . x_t + c_j) and
    phi = sum_t sum_j log cosh(w_j . x_t + d_j),
    every parameter real, x_t the backbone tokens as they come (no pooling, no
    LayerNorm) and s = scale_per_site * N (N sites). The same u, c, w, d act on
    every token and the cap acts on the sum over tokens: a and phi are extensive,
    a sum of per-token terms, and the parameters are those of any lattice size.
    The modulus is capped to [0, s) and the phase is not, so the head can build
    any sign structure while |psi|^2 cannot sharpen onto a few configurations.
    Kernels start normal(kernel_std) and biases normal(bias_std), so that a and
    phi start close to constant.

    Input (B, ..., C); output (B, 1) complex.
    """

    d_model: int  # number of log cosh terms j per token in a and in phi
    lattice_size: tuple[int, int]
    scale_per_site: float = SCALE_PER_SITE
    kernel_std: float = CAPCOSH_KERNEL_STD
    bias_std: float = CAPCOSH_BIAS_STD

    @nn.compact
    def __call__(self, x):
        tokens = x.reshape(x.shape[0], -1, x.shape[-1])
        a = _token_sum_log_cosh(self._dense("modulus")(tokens))
        phi = _token_sum_log_cosh(self._dense("phase")(tokens))
        s = modulus_scale(self.lattice_size, self.scale_per_site)
        return (s * jnp.tanh(a / s) + 1j * phi).astype(CDTYPE)

    def _dense(self, name):
        return nn.Dense(
            self.d_model,
            param_dtype=DTYPE,
            kernel_init=nn.initializers.normal(self.kernel_std),
            bias_init=nn.initializers.normal(self.bias_std),
            name=name,
        )


def modulus_scale(lattice_size, scale_per_site):
    """Bound s = scale_per_site * N of the log-modulus, N = number of sites."""
    if scale_per_site <= 0:
        raise ValueError(
            f"scale_per_site={scale_per_site}: it must be positive, since "
            "s = scale_per_site * N bounds the log-modulus of the head"
        )
    return scale_per_site * math.prod(lattice_size)


def cap_log_modulus(x, s):
    """x for x <= 0 and s tanh(x / s) for x > 0: smooth (slope 1 at 0), below s."""
    return jnp.where(x > 0, s * jnp.tanh(x / s), x)


def _pool_tokens(x):
    """LayerNorm of the sum over tokens: (B, ..., C) -> (B, C)."""
    x = x.reshape(x.shape[0], -1, x.shape[-1])
    return nn.LayerNorm(param_dtype=DTYPE)(x.sum(axis=1))


def _real_dense(features, init_scale, name):
    """Dense with init_scale times the xavier_uniform variance (1.0 is xavier)."""
    return nn.Dense(
        features,
        param_dtype=DTYPE,
        kernel_init=nn.initializers.variance_scaling(init_scale, "fan_avg", "uniform"),
        bias_init=jax.nn.initializers.zeros,
        name=name,
    )


def _sum_log_cosh(y):
    return jnp.sum(log_cosh(y), axis=-1, keepdims=True)


def _token_sum_log_cosh(y):
    """sum over tokens and units of log cosh: (B, T, J) -> (B, 1)."""
    return jnp.sum(log_cosh(y), axis=(1, 2))[:, None]


class SzaboOutput(nn.Module):
    lattice_size: tuple[int, int]

    @nn.compact
    def __call__(self, x: jt.ArrayLike) -> jt.ArrayLike:
        x = x.reshape(x.shape[0], -1, x.shape[-1])  # grid (B, H, W, C) -> tokens
        x_mod = nn.LayerNorm(use_scale=True, use_bias=True, param_dtype=DTYPE)(
            x.sum(axis=1)
        )
        log_modulus = nn.Dense(
            features=x.shape[-1],
            param_dtype=DTYPE,
            kernel_init=nn.initializers.lecun_normal(),
        )(x_mod)
        log_modulus = nn.LayerNorm(param_dtype=DTYPE)(log_modulus)

        phase = nn.Conv(
            features=x.shape[-1],
            kernel_size=(3, 3),
            strides=(1, 1),
            padding="CIRCULAR",
            dtype=DTYPE,
            param_dtype=DTYPE,
            bias_init=jax.nn.initializers.zeros,
        )(x.reshape(x.shape[0], *self.lattice_size, x.shape[-1]))
        phase = phase.reshape(phase.shape[0], -1, phase.shape[-1])
        # phase = nn.LayerNorm(use_scale=True, use_bias=True, param_dtype=DTYPE)(
        #     phase
        # )
        phase = jnp.exp(1j * phase).sum(axis=1)

        nruter = log_modulus + 1j * jnp.angle(phase)
        return jnp.sum(log_cosh(nruter), axis=-1)
