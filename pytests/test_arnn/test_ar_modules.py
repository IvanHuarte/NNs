"""
Autoregressive modules of Hydra.NN.ARNN (ARViT2D, ARCvT3, ARCNN, ARMLP),
their symmetrization wrappers, ARSplit and Hydra's ARSampler.

Run (CPU; keep the memory cap, the exhaustive checks are chunked):
    ulimit -v 10000000; JAX_PLATFORMS=cpu .venv/bin/python -m pytest pytests/test_arnn -q
"""

import os
import sys

import jax
import jax.numpy as jnp
import netket as nk
import numpy as np
import pytest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../")))
from Hydra.NN import (  # noqa: E402
    ARCNN,
    ARMLP,
    ARZ2,
    ARC4v,
    ARCvT3,
    ARNNWrapper,
    ARSplit,
    ARTraslation,
    ARViT2D,
    ViT2D,
)
from Hydra.NN.ARNN.ordering import ORDERS, UnitGrid, grid_order  # noqa: E402
from Hydra.NN.Hydra import Hydra  # noqa: E402
from Hydra.sampler.ar_sampler import ARSampler  # noqa: E402
from Hydra.sampler.sampler import SamplerFactory  # noqa: E402

jax.config.update("jax_enable_x64", True)

L24 = (2, 4)


def perturb(params, seed=1, s=0.3):
    """The logits heads start at zero (uniform AR state): perturb every parameter."""
    leaves, tree = jax.tree_util.tree_flatten(params)
    keys = jax.random.split(jax.random.PRNGKey(seed), len(leaves))
    return jax.tree_util.tree_unflatten(
        tree,
        [x + s * jax.random.normal(k, x.shape, x.dtype) for x, k in zip(leaves, keys)],
    )


def chunked(model, p, X, chunk=256, **kw):
    return np.concatenate(
        [
            np.asarray(model.apply(p, X[i : i + chunk], **kw))
            for i in range(0, len(X), chunk)
        ]
    )


def hilbert(N, constrained):
    return nk.hilbert.Spin(0.5, N, total_sz=0 if constrained else None)


def modules(hi, L):
    """One small instance of every AR module (tokens of 1x2 on the 2x4 lattice)."""
    return {
        "ARViT2D_mix": ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="both",
        ),
        "ARViT2D_mix_first": ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="both",
            start_init=1.0,
            start_mode="first",
        ),
        "ARViT2D_mix_noLN": ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="both",
            first_unit_norm=False,
        ),
        "ARViT2D_shift_snake": ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            embed="shift",
            order="snake",
        ),
        "ARViT2D_site_hilbert": ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 1),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            order="hilbert",
            phase="full",
        ),
        "ARCvT3": ARCvT3(
            hilbert=hi,
            lattice_size=L,
            n_CP_blocks=(1, 1),
            channels=(8, 8),
            attn_heads=(2, 2),
            strides=((1, 2), (1, 1)),
            phase="full_pooled",
        ),
        "ARCvT3_noLN": ARCvT3(
            hilbert=hi,
            lattice_size=L,
            n_CP_blocks=(1, 1),
            channels=(8, 8),
            attn_heads=(2, 2),
            strides=((1, 2), (1, 1)),
            phase="conditional",
            first_unit_norm=False,
        ),
        "ARCvT3_table": ARCvT3(
            hilbert=hi,
            lattice_size=L,
            n_CP_blocks=(1, 1),
            channels=(8, 8),
            attn_heads=(2, 2),
            strides=((1, 2), (1, 1)),
            phase="conditional",
            start_init=1.0,
            first_unit_table=True,
        ),
        "ARViT2D_mix_table": ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="both",
            start_init=1.0,
            start_mode="first",
            first_unit_table=True,
        ),
        "ARCNN_diagonal": ARCNN(
            hilbert=hi, lattice_size=L, channels=(8, 8), order="diagonal"
        ),
        "ARCNN_tokens": ARCNN(
            hilbert=hi, lattice_size=L, channels=(8, 8), unit=(1, 2), causal_pool=False
        ),
        "ARMLP": ARMLP(hilbert=hi, lattice_size=L, hidden_alpha=(1.0,), head_d=4),
        "ARMLP_tokens": ARMLP(
            hilbert=hi,
            lattice_size=L,
            hidden_alpha=(1.0, 1.0),
            head_d=4,
            unit=(1, 2),
            order="snake",
        ),
    }


# ----------------------------------------------------------------- orderings
@pytest.mark.parametrize("shape", [(3, 3), (6, 6), (4, 6), (2, 4)])
@pytest.mark.parametrize("kind", ORDERS)
def test_orders_are_permutations(shape, kind):
    order = grid_order(shape, kind)
    assert sorted(order.tolist()) == list(range(shape[0] * shape[1]))
    if kind in ("snake", "hilbert") and shape[0] % 2 == 0 and shape[1] % 2 == 0:
        r, c = np.divmod(order, shape[1])
        assert (np.abs(np.diff(r)) + np.abs(np.diff(c)) == 1).all(), (
            "consecutive cells must be neighbours"
        )


def test_unit_grid_layout():
    g = UnitGrid((4, 4), (2, 2), "snake")
    assert g.U == 4 and g.m == 4 and g.K == 16
    assert sorted(g.site_order.tolist()) == list(range(16))
    assert (g.sites[g.site_unit, g.site_pos] == np.arange(16)).all()
    assert g.bits.shape == (16, 4) and (g.bits[5] == [0, 1, 0, 1]).all()


# ------------------------------------------- normalization and causality
@pytest.mark.parametrize("constrained", [False, True])
def test_normalization_and_ar_property(constrained):
    N = 8
    hi = hilbert(N, constrained)
    X = jnp.asarray(nk.hilbert.Spin(0.5, N).all_states())
    insector = np.asarray(X.sum(1) == 0)
    for name, m in modules(hi, L24).items():
        p = perturb(m.init(jax.random.PRNGKey(0), X[:2]))
        prob = np.exp(2 * chunked(m, p, X).real)
        assert abs(prob.sum() - 1) < 1e-10, (name, prob.sum())
        if constrained:
            assert prob[~insector].sum() < 1e-12, name
        # conditionals of a unit do not change when the spins of later units change
        g = m.grid()
        x = X[np.random.default_rng(0).choice(len(X), 4)]
        lpu, _ = m.apply(p, x, method="log_unit_probs")
        for k in range(g.U):
            later = np.concatenate([g.sites[v] for v in g.order[k:]])
            lpu2, _ = m.apply(
                p, x.at[:, later].set(-x[:, later]), method="log_unit_probs"
            )
            u = g.order[k]
            assert jnp.abs(lpu2[:, u] - lpu[:, u]).max() < 1e-12, (name, k)


def test_site_conditionals_match_joint():
    hi = hilbert(8, True)
    X = jnp.asarray(hi.all_states())
    for name, m in modules(hi, L24).items():
        p = perturb(m.init(jax.random.PRNGKey(0), X[:2]))
        lp = m.apply(p, X).real
        cl = m.apply(p, X, method="conditionals_log_psi")
        idx = (X < 0).astype(int)[..., None]
        lps = jnp.take_along_axis(cl, idx, -1)[..., 0].sum(-1)
        assert jnp.abs(lps - lp).max() < 1e-10, name


def test_full_pass_equivariance():
    """The unmasked pass is equivariant under translations by the unit (token)."""
    hi = hilbert(16, True)
    x = jnp.asarray(hi.random_state(jax.random.PRNGKey(0), 6))
    xt = jnp.roll(x.reshape(-1, 4, 4), (2, 2), axis=(1, 2)).reshape(-1, 16)
    for m in (
        ARViT2D(
            hilbert=hi,
            lattice_size=(4, 4),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="full",
        ),
        ARViT2D(
            hilbert=hi,
            lattice_size=(4, 4),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="full",
            embed="shift",
        ),
        ARCvT3(
            hilbert=hi,
            lattice_size=(4, 4),
            n_CP_blocks=(1, 1),
            channels=(8, 8),
            attn_heads=(2, 2),
            phase="full",
        ),
    ):
        p = perturb(m.init(jax.random.PRNGKey(0), x[:1]))
        f = lambda y: m.apply(p, y.reshape(-1, 4, 4), False, method="_forward")  # noqa: E731
        d = np.angle(np.exp(1j * (np.asarray(f(xt)) - np.asarray(f(x)))))
        assert np.abs(d).max() < 1e-9


# --------------------------------------------------------------- sampling
def tv_check(model, p, hi, n=20000, rejection=False, tol=0.05):
    X = jnp.asarray(hi.all_states())
    prob = np.exp(2 * chunked(model, p, X).real)
    prob = prob / prob.sum()
    vs = nk.vqs.MCState(
        ARSampler(hi, rejection=rejection, chunk_size=512),
        model,
        variables=p,
        n_samples=n,
        seed=1,
        sampler_seed=2,
    )
    s = np.asarray(vs.samples).reshape(-1, hi.size)
    if hi.constrained:
        assert (s.sum(1) == 0).all()
    emp = np.bincount(hi.states_to_numbers(s), minlength=hi.n_states) / len(s)
    assert 0.5 * np.abs(emp - prob).sum() < tol
    return vs, prob


@pytest.mark.parametrize("symm", [None, "T", "Z2T", "C4v"])
def test_ar_sampler_exact(symm):
    L = (4, 4) if symm == "C4v" else L24
    N = L[0] * L[1]
    hi = hilbert(N, True)
    core = ARViT2D(
        hilbert=hi,
        lattice_size=L,
        token_size=(1, 2),
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
    )
    net = core
    if symm in ("T", "Z2T"):
        net = ARTraslation(TWrap=net, lattice_size=L)
    if symm == "Z2T":
        net = ARZ2(Z2Wrap=net)
    if symm == "C4v":
        net = ARC4v(C4vWrap=net, lattice_size=L)
    model = ARNNWrapper(ARNN=net, hilbert=hi, lattice_size=L)
    p = perturb(model.init(jax.random.PRNGKey(0), jnp.ones((1, N))))
    if N <= 8:
        tv_check(model, p, hi)
    else:  # 12870 states: check the norm of the mixture and that sampling runs in the sector
        X = jnp.asarray(hi.all_states())
        assert abs(np.exp(2 * chunked(model, p, X).real).sum() - 1) < 1e-9
        vs = nk.vqs.MCState(
            ARSampler(hi, chunk_size=256), model, variables=p, n_samples=512, seed=1
        )
        assert (np.asarray(vs.samples).reshape(-1, N).sum(1) == 0).all()


def symmetry_checks(model, p, hi, L, k):
    X = jnp.asarray(hi.all_states())
    lp = chunked(model, p, X)
    Xt = jnp.roll(X.reshape(-1, *L), (0, 1), axis=(1, 2)).reshape(-1, hi.size)
    lpt = chunked(model, p, Xt)
    return lp, lpt, np.exp(1j * 2 * np.pi * k[1] / L[1])


def test_mixture_projection_trivial_irrep_is_exact():
    hi = hilbert(8, True)
    core = ARViT2D(
        hilbert=hi,
        lattice_size=L24,
        token_size=(1, 2),
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
    )
    model = ARNNWrapper(
        ARNN=ARZ2(Z2Wrap=ARTraslation(TWrap=core, lattice_size=L24)),
        hilbert=hi,
        lattice_size=L24,
    )
    p = perturb(model.init(jax.random.PRNGKey(0), jnp.ones((1, 8))))
    lp, lpt, _ = symmetry_checks(model, p, hi, L24, (0, 0))
    assert np.abs(lpt.real - lp.real).max() < 1e-12
    assert np.abs(np.exp(1j * (lpt.imag - lp.imag)) - 1).max() < 1e-9
    X = jnp.asarray(hi.all_states())
    lpf = chunked(model, p, -X)
    assert np.abs(lpf - lp).max() < 1e-9


@pytest.mark.parametrize("k,z2", [((0, 1), None), ((0, 0), -1)])
def test_amplitude_projection_and_rejection(k, z2):
    hi = hilbert(8, True)
    core = ARViT2D(
        hilbert=hi,
        lattice_size=L24,
        token_size=(1, 2),
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
    )
    net = ARTraslation(TWrap=core, lattice_size=L24, irrep=k, phase_mode="amplitude")
    if z2:
        net = ARZ2(Z2Wrap=net, trivial_Z2=False, phase_mode="amplitude")
    model = ARNNWrapper(ARNN=net, hilbert=hi, lattice_size=L24)
    p = perturb(model.init(jax.random.PRNGKey(0), jnp.ones((1, 8))), s=0.1)
    lp, lpt, chi = symmetry_checks(model, p, hi, L24, k)
    prob = np.exp(2 * lp.real)
    nz = prob > 1e-12 * prob.max()
    assert (~nz).sum() > 0, "symmetry-forced zeros expected"
    assert np.abs(lpt.real - lp.real)[nz].max() < 1e-10
    assert np.abs(np.exp(1j * (lpt.imag - lp.imag))[nz] - chi).max() < 1e-9
    la = chunked(model, p, jnp.asarray(hi.all_states()), method="log_acceptance")
    assert la.max() <= 0
    vs, _ = tv_check(model, p, hi, n=8000, rejection=True, tol=0.06)
    Z = prob.sum()  # = acceptance rate of the rejection step
    acc = vs.sampler_state.acceptance
    assert abs(acc - Z) < 5 * np.sqrt(Z * (1 - Z) / (8000 / Z)) + 1e-3


# ------------------------------------------------- Hydra builder, VMC, dtype
def hydra_config(template, symm_on=True):
    return {
        "print_arch": False,
        "load_model": {"parameters": False, "sampler": False},
        "storage": {
            "ARViT2D": {
                "token_size": [2, 2],
                "embedding_d": 8,
                "n_heads": 2,
                "n_blocks": 1,
                "n_ffn_layers": 1,
                "phase": "none",
            },
            "ViT2D": {
                "token_size": [2, 2],
                "embedding_d": 8,
                "n_heads": 2,
                "n_blocks": 1,
                "n_ffn_layers": 1,
                "final_architecture": None,
            },
            "OutputHead": {"d_model": 8, "only_phase": False},
        },
        "symm_wrapper": {
            "Traslation": {
                "on": False,
                "irrep": [0, 0],
                "use_anchor": False,
                "save_memory": False,
            },
            "Z2": {"on": symm_on, "trivial_Z2": True, "symm_modulus": False},
        },
        "selection": "T",
        "T": {"stage0": {"template": template}},
    }


SPLIT = {
    "ARSplit": {
        "ARViT2D": {},
        "Sequivariant": {
            "ViT2D": {},
            "OutputHead": {},
            "irrep": [0, 0],
            "phase_mode": "angle",
            "coset": [2, 2],
        },
    }
}


def test_hydra_builds_ar_tree_and_runs_vmc():
    L, N = (4, 4), 16
    hi = hilbert(N, True)
    net = Hydra(hydra_config(SPLIT), lattice_size=L, hilbert=hi)
    model = net.model
    assert type(model).__name__ == "ARNNWrapper"
    assert (
        type(model.ARNN).__name__ == "ARZ2"
        and type(model.ARNN.Z2Wrap).__name__ == "ARSplit"
    )
    assert isinstance(model.ARNN.Z2Wrap.Phase.SeqV[0], ViT2D)
    sampler = SamplerFactory(
        {
            "selection": "ARSampler",
            "n_chains_per_rank": 16,
            "n_samples_per_chain": 1,
            "chunk_sampler": 128,
            "chunk_vstate": None,
        }
    ).get_sampler(hi)
    assert isinstance(sampler, ARSampler) and sampler.chunk_size == 128
    vs = nk.vqs.MCState(sampler, model, n_samples=256, seed=0, sampler_seed=1)
    H = nk.operator.Heisenberg(
        hi,
        nk.graph.Square(4, max_neighbor_order=2),
        J=[1.0, 0.5],
        sign_rule=[False, False],
    )
    drv = nk.driver.VMC_SR(
        H, nk.optimizer.Sgd(0.02), variational_state=vs, diag_shift=0.01
    )
    log = nk.logging.RuntimeLog()
    drv.run(n_iter=3, out=log, show_progress=False)
    E = np.asarray(log.data["Energy"]["Mean"])
    assert np.isfinite(E).all()


def test_mixed_precision_sampling():
    """float32 networks go through an apply function: ARSampler must work with it."""
    from Hydra.NN import precision

    L, N = (4, 4), 16
    hi = hilbert(N, True)
    precision.set_network_dtype("float32")
    try:
        net = Hydra(hydra_config({"ARViT2D": {}}), lattice_size=L, hilbert=hi)
        vs = nk.vqs.MCState(
            ARSampler(hi),
            n_samples=64,
            seed=0,
            sampler_seed=1,
            **precision.state_kwargs(net.model),
        )
        s = np.asarray(vs.samples).reshape(-1, N)
        assert (s.sum(1) == 0).all()
        leaves = jax.tree_util.tree_leaves(vs.parameters)
        assert all(x.dtype == jnp.float64 for x in leaves)
        assert np.isfinite(np.asarray(vs.log_value(s))).all()
    finally:
        precision.set_network_dtype("float64")


def test_inherit_translation_inside_z2_is_exactly_symmetric():
    """ARZ2(project) over ARTraslation(inherit) over ARSplit with a coset-summed (translation-invariant)
    phase network: normalized, exactly T- and Z2-invariant, sampled exactly, and the translation images
    only evaluate the AR branch (log_abs2)."""
    from Hydra.NN import OutputHead, Sequivariant

    hi = hilbert(8, True)
    core = ARViT2D(
        hilbert=hi,
        lattice_size=L24,
        token_size=(1, 2),
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
        phase="none",
    )
    phase = Sequivariant(
        SeqV=(
            ViT2D(
                token_size=(1, 2), embedding_d=8, n_heads=2, n_blocks=1, n_ffn_layers=1
            ),
            OutputHead(d_model=8),
        ),
        irrep=(0, 0),
        phase_mode="angle",
        coset=(1, 2),
    )
    split = ARSplit(Modulus=core, Phase=phase, lattice_size=L24)
    net = ARZ2(Z2Wrap=ARTraslation(TWrap=split, lattice_size=L24, phase_mode="inherit"))
    model = ARNNWrapper(ARNN=net, hilbert=hi, lattice_size=L24)
    p = perturb(model.init(jax.random.PRNGKey(0), jnp.ones((1, 8))), s=0.2)
    X = jnp.asarray(hi.all_states())
    lp = chunked(model, p, X)
    assert abs(np.exp(2 * lp.real).sum() - 1) < 1e-10
    for t in [(0, 1), (1, 0), (1, 3)]:
        Xt = jnp.roll(X.reshape(-1, *L24), t, axis=(1, 2)).reshape(-1, 8)
        lpt = chunked(model, p, Xt)
        assert np.abs(lpt.real - lp.real).max() < 1e-10
        assert np.abs(np.exp(1j * (lpt.imag - lp.imag)) - 1).max() < 1e-8
    lpf = chunked(model, p, -X)
    assert np.abs(np.exp(1j * (lpf - lp)) - 1).max() < 1e-8
    tv_check(model, p, hi)


def test_ed_sector_of_ar_network_with_translations():
    """The ED reference reads the sector of AR networks with the translation mixture on."""
    from Hydra.exact_diagonalization import stage_sectors

    cfg = hydra_config(SPLIT)
    cfg["symm_wrapper"] = {
        "Z2": cfg["symm_wrapper"]["Z2"],
        "Traslation": {
            "on": True,
            "irrep": [0, 0],
            "use_anchor": False,
            "save_memory": False,
            "phase_mode": "inherit",
        },
    }
    assert stage_sectors(cfg, (4, 4)) == [(("Tx", "Ty", "Z2"), (0, 0, 0))]


# ----------------------------------------------------------------- trainability at init
def _perturb_heads(params, s=0.1):
    """Perturb only the zero-init output heads: every other parameter keeps its initializer (zero biases)."""

    def f(path, x):
        name = jax.tree_util.keystr(path)
        if any(h in name for h in ("logits", "cond_phase", "full_phase")):
            return x + s * jax.random.normal(
                jax.random.PRNGKey(len(name)), x.shape, x.dtype
            )
        return x

    return jax.tree_util.tree_map_with_path(f, params)


@pytest.mark.parametrize(
    "name",
    [
        "ARViT2D_mix",
        "ARViT2D_mix_first",
        "ARViT2D_mix_noLN",
        "ARViT2D_shift_snake",
        "ARCvT3",
        "ARCvT3_noLN",
        "ARCNN_diagonal",
        "ARMLP",
        "ARCvT3_4x4_default",
    ],
)
def test_jacobian_bounded_at_init(name):
    """d log|psi| / d theta stays O(1) at init for every parameter. A unit that sees no input (first unit under a
    strict mask) with zero-init biases fed LayerNorms a zero-variance vector: |J| ~ 1e40 and VMC never moved."""
    if name == "ARCvT3_4x4_default":
        hi, L = hilbert(16, True), (4, 4)
        model = ARCvT3(hilbert=hi, lattice_size=L, phase="none")
    else:
        hi, L = hilbert(8, True), L24
        model = modules(hi, L)[name]
    X = jnp.asarray(hi.random_state(jax.random.PRNGKey(0), 64), jnp.float64)
    p = _perturb_heads(model.init(jax.random.PRNGKey(1), X[:2]))
    J = jax.jacrev(lambda q: model.apply(q, X).real)(p)
    for path, v in jax.tree_util.tree_flatten_with_path(J)[0]:
        rms = float(jnp.sqrt(jnp.mean(v**2)))
        assert np.isfinite(rms) and rms < 1e2, (jax.tree_util.keystr(path), rms)


# ----------------------------------------------------------------- no blind spots
@pytest.mark.parametrize(
    "name",
    [
        "ARViT2D_mix",
        "ARViT2D_mix_first",
        "ARViT2D_mix_noLN",
        "ARViT2D_shift_snake",
        "ARViT2D_site_hilbert",
        "ARCvT3",
        "ARCvT3_noLN",
        "ARCNN_diagonal",
        "ARMLP",
        "ARMLP_tokens",
        "ARCvT3_4x4",
        "ARCvT3_4x4_snake",
        "ARCvT3_4x4_hilbert",
    ],
)
def test_no_blind_spots(name):
    """Every conditional depends on every spin of the earlier units (flip test, unconstrained space, so the Sz
    mask cannot fake a dependence). Stage-0 kernel 3 / stride 2 in ARCvT3 without the global embedding left a
    quarter of the spins invisible to all the later units."""
    if name.startswith("ARCvT3_4x4"):
        hi, L = hilbert(16, False), (4, 4)
        order = {
            "ARCvT3_4x4": "raster",
            "ARCvT3_4x4_snake": "snake",
            "ARCvT3_4x4_hilbert": "hilbert",
        }[name]
        model = ARCvT3(
            hilbert=hi,
            lattice_size=L,
            n_CP_blocks=(1, 1),
            channels=(8, 8),
            attn_heads=(2, 2),
            order=order,
            phase="none",
        )
    else:
        hi, L = hilbert(8, False), L24
        model = modules(hi, L)[name]
    N = hi.size
    x = jnp.asarray(hi.random_state(jax.random.PRNGKey(3), 32), jnp.float64)
    p = perturb(model.init(jax.random.PRNGKey(1), x[:2]), s=0.3)
    g = model.grid()
    lup = jax.jit(lambda xx: model.apply(p, xx, method=model.log_unit_probs)[0])
    base = np.asarray(lup(x))
    rank_s = np.asarray(g.rank)[np.asarray(g.site_unit)]
    for s in range(N):
        d = np.abs(np.asarray(lup(x.at[:, s].multiply(-1))) - base).max(axis=(0, 2))
        blind = [u for u in range(g.U) if g.rank[u] > rank_s[s] and d[u] < 1e-10]
        assert not blind, f"spin {s} invisible to units {blind}"


# ----------------------------------------------------------------- C4v subgroups
@pytest.mark.parametrize("sub", ["C4", "C2", "Cs", "D2d"])
def test_c4v_subgroup_mixture_is_normalized_and_invariant(sub):
    """ARC4v over a subgroup of C4v: normalized and exactly invariant under the subgroup's elements only."""
    from Hydra.NN.ARNN.Symm.ARSymm import C4V_SUBGROUPS, ARC4v, c4v_group

    hi = hilbert(16, True)
    L = (4, 4)
    core = ARViT2D(
        hilbert=hi,
        lattice_size=L,
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
        phase="conditional",
    )
    model = ARNNWrapper(
        ARNN=ARC4v(C4vWrap=core, lattice_size=L, subgroup=sub),
        hilbert=hi,
        lattice_size=L,
    )
    p = perturb(model.init(jax.random.PRNGKey(0), jnp.ones((1, 16))), s=0.2)
    X = jnp.asarray(hi.all_states())
    lp = chunked(model, p, X, chunk=128)
    assert abs(np.exp(2 * lp.real).sum() - 1) < 1e-10
    perms = c4v_group(4)
    for k in C4V_SUBGROUPS[sub]:
        lg = chunked(model, p, X[:, perms[k]], chunk=128)
        assert np.abs(lg.real - lp.real).max() < 1e-10
        assert np.abs(np.exp(1j * (lg.imag - lp.imag)) - 1).max() < 1e-8
    outside = [k for k in range(8) if k not in C4V_SUBGROUPS[sub]]
    lg = chunked(model, p, X[:, perms[outside[0]]], chunk=128)
    assert np.abs(lg.real - lp.real).max() > 1e-6  # not invariant beyond the subgroup


# ------------------------------------------------------- unnormalized ansatz
def test_unnormalized_ansatz():
    """normalize=False: same parameters, log psi = 1/2 sum of the unit logits (the softmax normalizers dropped),
    inside the translation (inherit) and Z2 wrappers too; no conditionals to sample from."""
    N = 8
    hi = hilbert(N, True)
    X = jnp.asarray(hi.all_states())
    for name, m in modules(hi, L24).items():
        p = perturb(m.init(jax.random.PRNGKey(0), X[:2]))
        u = m.clone(normalize=False)
        lpu, _ = m.apply(p, X, method="log_unit_probs")
        logits, _, _ = u.apply(p, X, method="_unit_logits")
        o = np.asarray(m.apply(p, X, m.grid(), method="_outcomes"))[..., None]
        lse = np.asarray(
            jax.nn.logsumexp(jnp.where(lpu > -1e3, logits, -jnp.inf), axis=-1)
        ).sum(-1)
        a, b = chunked(m, p, X), chunked(u, p, X)
        assert np.allclose(
            b.real, 0.5 * np.take_along_axis(np.asarray(logits), o, -1)[..., 0].sum(-1)
        ), name
        assert np.allclose(b.real - a.real, 0.5 * lse), name
        assert np.allclose(b.imag, a.imag), name
        assert abs(np.exp(2 * b.real).sum() - 1) > 1e-3, name
        assert np.allclose(u.apply(p, X, method="log_abs2"), 2 * b.real), name
        with pytest.raises(ValueError, match="unnormalized"):
            u.apply(p, X[:2], method="log_unit_probs")
    from Hydra.NN import OutputHead, Sequivariant

    core = ARViT2D(
        hilbert=hi,
        lattice_size=L24,
        token_size=(1, 2),
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
        phase="none",
        normalize=False,
    )
    phase = Sequivariant(
        SeqV=(
            ViT2D(
                token_size=(1, 2), embedding_d=8, n_heads=2, n_blocks=1, n_ffn_layers=1
            ),
            OutputHead(d_model=8),
        ),
        irrep=(0, 0),
        phase_mode="angle",
        coset=(1, 2),
    )
    split = ARSplit(Modulus=core, Phase=phase, lattice_size=L24)
    net = ARZ2(Z2Wrap=ARTraslation(TWrap=split, lattice_size=L24, phase_mode="inherit"))
    model = ARNNWrapper(ARNN=net, hilbert=hi, lattice_size=L24)
    p = perturb(model.init(jax.random.PRNGKey(0), jnp.ones((1, 8))), s=0.2)
    lp = chunked(model, p, X)
    assert abs(np.exp(2 * lp.real).sum() - 1) > 1e-3
    for t in [(0, 1), (1, 0), (1, 3)]:
        Xt = jnp.roll(X.reshape(-1, *L24), t, axis=(1, 2)).reshape(-1, 8)
        lpt = chunked(model, p, Xt)
        assert np.abs(lpt.real - lp.real).max() < 1e-10
        assert np.abs(np.exp(1j * (lpt.imag - lp.imag)) - 1).max() < 1e-8
    lpf = chunked(model, p, -X)
    assert np.abs(np.exp(1j * (lpf - lp)) - 1).max() < 1e-8


# ----------------------------------------------------------------- start vector scale
@pytest.mark.parametrize("cls", ["ARViT2D", "ARCvT3"])
def test_start_init_sets_the_weight_of_start_in_the_qgt(cls):
    """The first unit sees no spin: a LayerNorm normalizes its start vector, so d log|psi| / d start ~ 1/|start|.
    The default start_init 0.02 makes the start directions much stiffer than start_init 1 (on trained 6x6
    ARViT2D states their QGT diagonal reached 1e3 against ~1e-2 for the rest). start_mode "first" puts start on
    the first unit of the causal pass only, and leaves the unmasked pass (full phase) untouched."""
    hi, L = hilbert(8, True), L24
    X = jnp.asarray(hi.random_state(jax.random.PRNGKey(0), 64), jnp.float64)

    def make(init, **kw):
        if cls == "ARViT2D":
            return ARViT2D(
                hilbert=hi,
                lattice_size=L,
                token_size=(1, 2),
                embedding_d=8,
                n_heads=2,
                n_blocks=1,
                phase="none",
                start_init=init,
                **kw,
            )
        return ARCvT3(
            hilbert=hi,
            lattice_size=L,
            n_CP_blocks=(1, 1),
            channels=(8, 8),
            attn_heads=(2, 2),
            strides=((1, 2), (1, 1)),
            phase="none",
            start_init=init,
        )

    def rms_start(m):
        p = _perturb_heads(
            m.init(jax.random.PRNGKey(1), X[:2])
        )  # zero-init heads: no gradient below them
        J = jax.jacrev(lambda q: m.apply(q, X).real)(p)
        leaves = [
            v
            for path, v in jax.tree_util.tree_flatten_with_path(J)[0]
            if "start" in jax.tree_util.keystr(path)
        ]
        assert len(leaves) == 1
        return float(jnp.sqrt(jnp.mean(leaves[0] ** 2)))

    kw = {"start_mode": "first"} if cls == "ARViT2D" else {}
    small, large = rms_start(make(0.02, **kw)), rms_start(make(1.0, **kw))
    assert small > 5 * large, (small, large)
    if (
        cls == "ARViT2D"
    ):  # the full phase comes from the unmasked pass: no start with start_mode "first"
        m = ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="full",
            start_init=1.0,
            start_mode="first",
        )
        p = perturb(m.init(jax.random.PRNGKey(1), X[:2]))
        p2 = jax.tree_util.tree_map_with_path(
            lambda path, v: 3.0 * v if "start" in jax.tree_util.keystr(path) else v, p
        )
        a, b = m.apply(p, X), m.apply(p2, X)
        assert jnp.abs(a.imag - b.imag).max() < 1e-12
        assert jnp.abs(a.real - b.real).max() > 1e-6
        with pytest.raises(ValueError):
            make(1.0, start_mode="last").init(jax.random.PRNGKey(1), X[:2])


# ----------------------------------------------------------------- first unit without LayerNorm
def _first_unit_model(cls, **kw):
    hi, L = hilbert(8, True), L24
    if cls == "ARViT2D":
        return ARViT2D(
            hilbert=hi,
            lattice_size=L,
            token_size=(1, 2),
            embedding_d=8,
            n_heads=2,
            n_blocks=1,
            phase="none",
            **kw,
        )
    return ARCvT3(
        hilbert=hi,
        lattice_size=L,
        n_CP_blocks=(1, 1),
        channels=(8, 8),
        attn_heads=(2, 2),
        strides=((1, 2), (1, 1)),
        phase="none",
        **kw,
    )


@pytest.mark.parametrize("cls", ["ARViT2D", "ARCvT3"])
def test_first_unit_norm_off_keeps_the_start_gradient_from_blowing_up(cls):
    """With the LayerNorms d log|psi| / d start ~ 1/|start|: a 10x smaller start gives a ~10x larger gradient.
    With first_unit_norm=False (same parameter tree) the gradient no longer grows as start shrinks."""
    hi = hilbert(8, True)
    X = jnp.asarray(hi.random_state(jax.random.PRNGKey(0), 64), jnp.float64)

    def rms_start(model):
        p = _perturb_heads(model.init(jax.random.PRNGKey(1), X[:2]))
        J = jax.jacrev(lambda q: model.apply(q, X).real)(p)
        (leaf,) = [
            v
            for path, v in jax.tree_util.tree_flatten_with_path(J)[0]
            if "start" in jax.tree_util.keystr(path)
        ]
        return float(jnp.sqrt(jnp.mean(leaf**2)))

    def growth(
        **kw,
    ):  # start 10x smaller: the gradient grows ~10x if it scales as 1/|start|
        tiny = rms_start(_first_unit_model(cls, start_init=0.002, **kw))
        return tiny / rms_start(_first_unit_model(cls, start_init=0.02, **kw))

    with_ln, without_ln = growth(), growth(first_unit_norm=False)
    assert with_ln > 5 and without_ln < 1.5, (with_ln, without_ln)
    X2 = X[:2]
    tree = jax.tree_util.tree_structure
    assert tree(_first_unit_model(cls).init(jax.random.PRNGKey(1), X2)) == tree(
        _first_unit_model(cls, first_unit_norm=False).init(jax.random.PRNGKey(1), X2)
    )


# ----------------------------------------------------------------- first unit as a free table
@pytest.mark.parametrize("cls", ["ARViT2D", "ARCvT3"])
def test_first_unit_table_gives_free_first_conditionals_and_a_frozen_start(cls):
    """With first_unit_table the first unit's conditional is softmax(first_unit_logits) over the
    Sz-allowed outcomes, whatever the rest of the network, and no gradient reaches start."""
    hi = hilbert(8, True)
    X = jnp.asarray(hi.random_state(jax.random.PRNGKey(0), 64), jnp.float64)
    model = _first_unit_model(cls, start_init=1.0, first_unit_table=True)
    p = _perturb_heads(model.init(jax.random.PRNGKey(1), X[:2]))
    table = jnp.asarray([0.3, -1.2, 0.7, 0.1])  # K = 4 outcomes of a 1x2 token
    p = jax.tree_util.tree_map_with_path(
        lambda path, v: (
            table if "first_unit_logits" in jax.tree_util.keystr(path) else v
        ),
        p,
    )
    g = model.grid()
    first = int(np.flatnonzero(np.asarray(g.rank) == 0)[0])
    p_first = model.apply(p, X, first, method="unit_conditional")  # (B, K)
    expected = jax.nn.softmax(table)  # 2 of 8 spins: every outcome is allowed in Sz = 0
    assert jnp.abs(p_first - expected[None, :]).max() < 1e-12

    J = jax.jacrev(lambda q: model.apply(q, X).real)(p)
    (start_grad,) = [
        v
        for path, v in jax.tree_util.tree_flatten_with_path(J)[0]
        if "start" in jax.tree_util.keystr(path)
    ]
    assert jnp.abs(start_grad).max() == 0.0


@pytest.mark.parametrize("cls", ["ARViT2D", "ARCvT3"])
def test_freeze_start_stops_the_start_gradient_and_keeps_the_network_first_conditionals(
    cls,
):
    """freeze_start: no gradient reaches start, the other parameters still get one, and the first unit's
    conditional is the network's own (no first_unit_logits parameter, same values as the unfrozen model)."""
    hi = hilbert(8, True)
    X = jnp.asarray(hi.random_state(jax.random.PRNGKey(0), 64), jnp.float64)
    frozen = _first_unit_model(cls, start_init=1.0, freeze_start=True)
    free = _first_unit_model(cls, start_init=1.0)
    p = _perturb_heads(frozen.init(jax.random.PRNGKey(1), X[:2]))
    assert "first_unit_logits" not in jax.tree_util.keystr(p)
    assert jnp.abs(frozen.apply(p, X) - free.apply(p, X)).max() == 0.0

    J = jax.jacrev(lambda q: frozen.apply(q, X).real)(p)
    grads = {
        jax.tree_util.keystr(path): v
        for path, v in jax.tree_util.tree_flatten_with_path(J)[0]
    }
    (start_grad,) = [v for k, v in grads.items() if "start" in k]
    assert jnp.abs(start_grad).max() == 0.0
    assert (
        max(float(jnp.abs(v).max()) for k, v in grads.items() if "start" not in k) > 0.0
    )


def test_first_unit_norm_off_needs_a_supporting_backbone():
    hi = hilbert(8, True)
    model = ARCNN(hilbert=hi, lattice_size=L24, channels=(8, 8), first_unit_norm=False)
    with pytest.raises(ValueError, match="first_unit_norm"):
        model.init(jax.random.PRNGKey(0), jnp.ones((1, 8)))


# ----------------------------------------------------------------- symmetry by augmentation only
def test_augment_is_the_bare_state_sampled_from_the_mixture():
    """phase_mode "augment": psi is the wrapped AR state (no images), but ARSampler still applies a random
    translation to every final sample, so the samples follow the mixture q = 1/|G| sum_g |psi_AR(g s)|^2."""
    hi = hilbert(8, True)
    core = ARViT2D(
        hilbert=hi,
        lattice_size=L24,
        token_size=(1, 2),
        embedding_d=8,
        n_heads=2,
        n_blocks=1,
        phase="conditional",
    )

    def wrapped(mode):
        return ARNNWrapper(
            ARNN=ARTraslation(TWrap=core, lattice_size=L24, phase_mode=mode),
            hilbert=hi,
            lattice_size=L24,
        )

    augment, mixture = wrapped("augment"), wrapped("inherit")
    bare = ARNNWrapper(ARNN=core, hilbert=hi, lattice_size=L24)
    p = perturb(augment.init(jax.random.PRNGKey(0), jnp.ones((1, 8))))
    p_bare = {"params": {"ARNN": p["params"]["ARNN"]["TWrap"]}}
    X = jnp.asarray(hi.all_states())
    lp_aug, lp_bare = chunked(augment, p, X), chunked(bare, p_bare, X)
    assert np.abs(lp_aug - lp_bare).max() < 1e-12
    q = np.exp(2 * chunked(mixture, p, X).real)
    q = q / q.sum()
    prob_bare = np.exp(2 * lp_bare.real)
    assert (
        0.5 * np.abs(q - prob_bare).sum() > 0.1
    )  # the test can tell q from |psi_AR|^2
    vs = nk.vqs.MCState(
        ARSampler(hi, chunk_size=512),
        augment,
        variables=p,
        n_samples=20000,
        seed=1,
        sampler_seed=2,
    )
    s = np.asarray(vs.samples).reshape(-1, hi.size)
    emp = np.bincount(hi.states_to_numbers(s), minlength=hi.n_states) / len(s)
    assert 0.5 * np.abs(emp - q).sum() < 0.05
