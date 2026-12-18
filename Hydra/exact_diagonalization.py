import copy
import itertools
from dataclasses import dataclass

import numpy as np
import scipy as sp

from CouplingModel.model.cm import SYMMETRY_TOLERANCE

equivariant_arch = ["Sequivariant", "SequivariantX"]


@dataclass
class EDResult:
    """Exact-diagonalization reference of one simulation point.

    E_global/x_global: ground state of H (None if the system is too large).
    E_irrep/x_irrep: ground state in the irrep the network is projected to
    (None if there is no irrep or it was not computed).
    """

    E_global: float | None = None
    x_global: np.ndarray | None = None
    E_irrep: float | None = None
    x_irrep: np.ndarray | None = None
    symmetries: list | None = None
    irrep: list | None = None

    @property
    def available(self):
        return self.E_global is not None

    @property
    def E_ref(self):
        """Reference energy for relative errors: irrep if available."""
        return self.E_irrep if self.E_irrep is not None else self.E_global

    @property
    def x_ref(self):
        return self.x_irrep if self.x_irrep is not None else self.x_global

    @property
    def irrep_info(self):
        """{'irrep', 'symmetries'} stored in the results (None without ED/irrep)."""
        if self.available and self.irrep is not None:
            return {"irrep": self.irrep, "symmetries": self.symmetries}
        return None

    def report(self):
        if not self.available:
            return
        print(f"\nEnergy gr_global: {self.E_global:.6f}")
        if self.irrep is not None:
            print(f"Projecting to {self.symmetries} = {self.irrep}")
            if self.E_irrep is not None:
                print(f"Energy gr_irrep: {self.E_irrep:.6f}")
        print("\n")


symm_config = {"Traslation": {"on": False, "subgroup": [0, 1]}, "Z2": {"on": False}}


def recursive_value_from_key(tree, key):

    for k, v in tree.items():
        if k == key:
            return v
        elif isinstance(v, dict):
            result = recursive_value_from_key(v, key)
            if result is not None:
                return result

    return None


def stage_symm_wrappers(config_nn):
    """
    (stage name, stage config, symm_wrapper of the stage) of every stage of the
    selected Hydra evolution, in order, with the stage 'symm_wrapper' overrides
    applied cumulatively (as Hydra.arch_evol does).
    """
    evolution = config_nn[config_nn["selection"]]
    symm_wrapper = copy.deepcopy(config_nn["symm_wrapper"])
    stages = []
    for stage in sorted(evolution, key=lambda k: int(k[5:])):
        for name, opts in evolution[stage].get("symm_wrapper", {}).items():
            symm_wrapper.setdefault(name, {}).update(opts)
        stages.append((stage, evolution[stage], copy.deepcopy(symm_wrapper)))
    return stages


def stage_sectors(config_nn, lattice_size=None):
    """
    (symmetries, irrep) of every stage of the selected Hydra evolution
    (stage_symm_wrappers). With lattice_size, a Sequivariant backbone with
    output stride s > 1 and no coset only fixes the momentum mod L/s: the
    translations become "Tx^sx", "Ty^sy" (the group the network is actually
    symmetric under). The C4v wrapper adds "C4v" and its irrep name; ARC4v
    over a subgroup adds "C4v[<subgroup>]".
    """
    sectors = []
    for _, stage_config, symm_wrapper in stage_symm_wrappers(config_nn):
        sectors.append(_sector(stage_config["template"], symm_wrapper))
        if "C4v" in sectors[-1][0]:
            sectors[-1] = _with_c4v_subgroup(
                sectors[-1], stage_config["template"], config_nn, symm_wrapper
            )
        if lattice_size is not None and "Tx" in sectors[-1][0]:
            stride = _sequivariant_stride(
                stage_config["template"],
                config_nn["storage"],
                symm_wrapper,
                lattice_size,
            )
            if stride != (1, 1):
                symms = tuple(
                    {"Tx": f"Tx^{stride[1]}", "Ty": f"Ty^{stride[0]}"}.get(x, x)
                    for x in sectors[-1][0]
                )
                sectors[-1] = (symms, sectors[-1][1])
    return sectors


def _with_c4v_subgroup(sector, template, config_nn, symm_wrapper):
    """ "C4v" -> "C4v[<subgroup>]" for an autoregressive ARC4v over a subgroup."""
    from Hydra.NN.utils import is_autoregressive

    subgroup = symm_wrapper["C4v"].get("subgroup", "C4v")
    if subgroup == "C4v" or not is_autoregressive(template, config_nn["storage"]):
        return sector
    symmetries = tuple(f"C4v[{subgroup}]" if x == "C4v" else x for x in sector[0])
    return symmetries, sector[1]


def _sequivariant_stride(template, storage, symm_wrapper, lattice_size):
    """(sy, sx) output stride of a Sequivariant backbone without coset, else (1, 1)."""
    import contextlib
    import io

    import flax.linen as nn
    import jax
    import jax.numpy as jnp
    import netket as nk

    from Hydra.NN.NeuralNetwork import NeuralNetwork
    from Hydra.NN.NN.FluxModules.Sequivariant import Sequivariant
    from Hydra.NN.utils import setup_from_template

    with contextlib.redirect_stdout(io.StringIO()):
        setup = setup_from_template(
            copy.deepcopy(template), copy.deepcopy(storage), copy.deepcopy(symm_wrapper)
        )
        # autoregressive networks need a Hilbert space (any one of the right size:
        # the model is only built to find the Sequivariant backbone)
        hilbert = nk.hilbert.Spin(s=1 / 2, N=int(np.prod(lattice_size)))
        model = NeuralNetwork(setup, lattice_size=lattice_size, hilbert=hilbert).model

    def find(m):
        if isinstance(m, Sequivariant):
            return m
        for v in vars(m).values():
            for c in v if isinstance(v, (tuple, list)) else (v,):
                if isinstance(c, nn.Module) and (r := find(c)) is not None:
                    return r
        return None

    seq = find(model)
    if seq is None or (seq.coset is not None and tuple(seq.coset) != (1, 1)):
        return (1, 1)
    backbone = nn.Sequential([m.clone(parent=None) for m in seq.SeqV[:-1]])
    x = jnp.ones((1, *lattice_size, 1))
    out = jax.eval_shape(lambda: backbone.init_with_output(jax.random.PRNGKey(0), x)[0])
    return (lattice_size[0] // out.shape[1], lattice_size[1] // out.shape[2])


def _sector(main_arch, symm_wrapper):
    symmetries = []
    irrep = []

    # Traslation symmetrization
    if symm_wrapper["Traslation"]["on"]:
        irrep.extend(symm_wrapper["Traslation"]["irrep"])
        symmetries.extend(["Tx", "Ty"])

    elif any([arch in main_arch.keys() for arch in equivariant_arch]):
        irrep.extend(recursive_value_from_key(main_arch, "irrep"))
        symmetries.extend(["Tx", "Ty"])

    # Z2 symmetrization
    if symm_wrapper["Z2"]["on"]:
        irr = 0 if symm_wrapper["Z2"]["trivial_Z2"] else 1
        irrep.append(irr)
        symmetries.append("Z2")

    # Point group: the irrep of the C4v wrapper
    if symm_wrapper.get("C4v", {}).get("on"):
        irrep.append(symm_wrapper["C4v"].get("irrep", "A1"))
        symmetries.append("C4v")

    return tuple(symmetries), tuple(irrep)


def check_irreps(config_nn, stage=-1, lattice_size=None):
    """Sector of one stage (default: the last one, whose best state is reported)."""
    return stage_sectors(config_nn, lattice_size)[stage]


# Basis states of the exact sector tools below (irrep_exact_diag with a point
# group, sector_dimension, commuting_operations): they list the whole basis and
# one permutation of it per symmetry element.
MAX_EXACT_STATES = 2**20


def _translation_perm(all_states, hilbert, lattice_size, axis):
    """Index permutation p of a one-site translation: U|s_i> = |s_p[i]>, U|s> = |T s>."""
    grid = np.asarray(all_states).reshape(-1, *lattice_size)
    shifted = np.roll(grid, 1, axis=axis + 1).reshape(len(all_states), -1)
    return np.asarray(hilbert.states_to_numbers(shifted))


def _site_perm(all_states, hilbert, site_permutation):
    """Index permutation of a site permutation g: U_g|s> = |g s>, (g s) = s[g]."""
    return np.asarray(hilbert.states_to_numbers(all_states[:, site_permutation]))


def _flip_perm(all_states, hilbert):
    """Index permutation of the spin flip s -> -s."""
    if getattr(hilbert, "_total_sz", None) not in (None, 0):
        raise ValueError("Z2 projection needs total_sz = 0 or no Sz constraint.")
    return np.asarray(hilbert.states_to_numbers(-all_states))


def _sector_factors(
    hilbert, all_states, symmetries, irrep, lattice_size, point_projector
):
    """
    The projector onto the sector as a product of commuting factors, each a
    list of (index permutation, coefficient): P = prod_f sum_j c_j U_j.
    """
    labels, irrep = tuple(irrep), list(irrep)
    factors = []
    # "Ty^s"/"Tx^s": only translations by s (strided backbone without coset),
    # the projector then spans the momenta q + (L/s) a
    T_stride = {
        x.split("^")[0]: int(x.split("^")[1]) if "^" in x else 1
        for x in symmetries
        if x.startswith("T")
    }
    momentum = []
    if T_stride:
        for axis, name in ((0, "Ty"), (1, "Tx")):
            q = irrep.pop(0)
            momentum.append(q)
            s = T_stride.get(name, 1)
            order = lattice_size[axis] // s
            if order > 1:
                step = _translation_perm(all_states, hilbert, lattice_size, axis)
                generator = step
                for _ in range(s - 1):
                    generator = generator[step]
                power, factor = np.arange(len(all_states)), []
                for n in range(order):
                    factor.append((power, np.exp(2j * np.pi * q * n / order) / order))
                    power = generator[power]
                factors.append(factor)
    if "Z2" in symmetries:
        q = irrep.pop(0)
        identity = np.arange(len(all_states))
        flip = _flip_perm(all_states, hilbert)
        factors.append([(identity, 0.5), (flip, 0.5 * (-1.0) ** q)])
    point_names = [x for x in symmetries if x.startswith("C4v")]
    if point_names:
        from Hydra.little_groups import momentum_problem, wrapper_projector

        if point_projector is not None:
            raise ValueError(f"{symmetries} has a point group and a point_projector")
        subgroup = point_names[0][4:-1] or "C4v"  # "C4v[Cs]" -> "Cs"
        point_projector = wrapper_projector(lattice_size, irrep.pop(0), subgroup)
        if momentum:  # the wrapper keeps the sector only inside the little group
            problem = momentum_problem(
                lattice_size,
                tuple(q % L for q, L in zip(momentum, lattice_size, strict=True)),
                [op.name for op in point_projector.operations],
                stride=(T_stride.get("Ty", 1), T_stride.get("Tx", 1)),
            )
            if problem is not None:
                raise ValueError(f"{symmetries} = {labels}: {problem}")
    if point_projector is not None and point_projector.momentum is not None:
        if set(T_stride.values()) != {1} or tuple(momentum) != point_projector.momentum:
            raise ValueError(
                f"the point-group projector of momentum {point_projector.momentum} "
                f"needs the exact momentum sector, got {symmetries} = "
                f"{tuple(momentum)}"
            )
    if point_projector is not None:
        # P = sum_g conj(w(g)) U_g for amplitude weights (P psi)(s) = sum_g w(g) psi(g s)
        factors.append(
            [
                (_site_perm(all_states, hilbert, op.permutation), np.conj(w))
                for op, w in zip(
                    point_projector.operations, point_projector.weights, strict=True
                )
                if w != 0
            ]
        )
    return factors


def _apply_factors(factors, v):
    for factor in factors:
        acc = np.zeros_like(v)
        for perm, coefficient in factor:
            acc[perm] += coefficient * v  # (U v)[perm[i]] = v[i]
        v = acc
    return v


def irrep_exact_diag(
    hilbert,
    hamiltonian,
    symmetries,
    irrep,
    lattice_size,
    tol=1e-10,
    *,
    point_projector=None,
):
    """
    Lowest eigenpair of H inside the irrep, matrix-free.

    Same convention as the former dense version (Irreps.SymmGroup):
        P = 1/|G| sum_n chi(q, n) U^n,   U|s> = |T s>,
        chi_T(q, n) = exp(+2 pi i q n / L),   chi_Z2(q, n) = (-1)^(q n),
    irrep = (q_y, q_x[, q_Z2][, rho]) with the translations ordered as lattice
    axes (0, 1); with "C4v" (or "C4v[<subgroup>]") in symmetries, rho is the
    wrapper's irrep and P includes its projection, (1/|G|) sum_g chi(g) U_g over
    the wrapper's operations (Hydra.little_groups.wrapper_projector).

    point_projector: a primitive projector of the point group at the same
    exact momentum (Hydra.little_groups.LittleGroup.projector); the sector is
    then (q, z2, rho, row). Its weights are those of the amplitudes,
    (P psi)(s) = sum_g w(g) psi(g s), so U_g enters with conj(w(g)).

    Symmetries act as index permutations on the basis (never as matrices) and
    the eigenpair comes from Lanczos on  A = H P + c (1 - P):  H commutes with P,
    so A is H on Im(P) and c on ker(P); c above the spectrum of H pushes every
    state outside the irrep out of the low end. Memory: a few vectors plus sparse H.
    """
    H = sp.sparse.csr_matrix(
        hamiltonian.to_sparse(), copy=True
    )  # netket arrays are read-only
    all_states = np.asarray(hilbert.all_states())
    dim = H.shape[0]

    irrep_label = tuple(irrep)
    factors = _sector_factors(
        hilbert, all_states, symmetries, irrep, lattice_size, point_projector
    )

    def P(v):
        return _apply_factors(factors, v)

    # Gershgorin bound: c above the whole spectrum of H
    c = float(abs(H).sum(axis=1).max()) + 1.0

    def matvec(v):
        v = np.asarray(v, dtype=complex).ravel()
        pv = P(v)
        return H @ pv + c * (v - pv)

    A = sp.sparse.linalg.LinearOperator((dim, dim), matvec=matvec, dtype=complex)
    v0 = P(np.random.default_rng(0).standard_normal(dim) + 0j)
    evals, evects = sp.sparse.linalg.eigsh(A, k=1, which="SA", tol=tol, v0=v0)

    E_gr_irrep = float(evals[0])
    if E_gr_irrep >= c - 1e-8:
        raise ValueError(f"Irrep {irrep_label} is empty in this Hilbert space.")

    x_ED = P(evects[:, 0])
    x_ED /= np.linalg.norm(x_ED)

    return E_gr_irrep, x_ED


def sector_dimension(
    hilbert, symmetries, irrep, lattice_size, *, point_projector=None
) -> int:
    """
    Dimension of the sector of irrep_exact_diag (same arguments): tr P, as
    sum over the elements of the group of their coefficient times the number
    of basis states they fix.
    """
    _check_exact_size(hilbert)
    all_states = np.asarray(hilbert.all_states())
    factors = _sector_factors(
        hilbert, all_states, symmetries, irrep, lattice_size, point_projector
    )
    trace = 0.0
    identity = np.arange(len(all_states))
    for terms in itertools.product(*factors):
        perm, coefficient = identity, 1.0
        for term_perm, term_coefficient in terms:
            perm, coefficient = term_perm[perm], coefficient * term_coefficient
        trace += coefficient * np.count_nonzero(perm == identity)
    dimension = round(trace.real)
    if abs(trace - dimension) > 1e-6:
        raise ValueError(
            f"tr P = {trace} is not an integer: {symmetries} = {tuple(irrep)} is "
            "not a sector of a representation"
        )
    return dimension


def commuting_operations(hilbert, hamiltonian, site_permutations, *, spin_flip=True):
    """
    Which symmetry operations commute with H, exactly on the whole basis.

    Args:
        site_permutations: {name: gather array (N,)}, (g s) = s[perm].
        spin_flip: Also test the flip s -> -s (key "Z2"); it needs a Hilbert
            space closed under it (total_sz = 0 or no constraint).

    Returns:
        {name: bool}: U H U^dagger == H to SYMMETRY_TOLERANCE (relative).

    Raises:
        ValueError: If the space has more than MAX_EXACT_STATES states.
    """
    _check_exact_size(hilbert)
    H = sp.sparse.csr_matrix(hamiltonian.to_sparse(), copy=True)
    all_states = np.asarray(hilbert.all_states())
    perms = {
        name: _site_perm(all_states, hilbert, site_permutation)
        for name, site_permutation in site_permutations.items()
    }
    if spin_flip:
        perms["Z2"] = _flip_perm(all_states, hilbert)
    scale = abs(H).max()
    dim = H.shape[0]

    def commutes(perm):
        U = sp.sparse.csr_matrix((np.ones(dim), (perm, np.arange(dim))), shape=H.shape)
        difference = U @ H @ U.T - H
        return (
            difference.nnz == 0 or abs(difference).max() <= SYMMETRY_TOLERANCE * scale
        )

    return {name: bool(commutes(perm)) for name, perm in perms.items()}


def fits_exact_tools(hilbert) -> bool:
    """Whether the basis has at most MAX_EXACT_STATES states (NetKet can index it)."""
    return hilbert.is_indexable and hilbert.n_states <= MAX_EXACT_STATES


def _check_exact_size(hilbert):
    if not fits_exact_tools(hilbert):
        raise ValueError(
            "the exact sector tools list the whole basis, at most "
            f"MAX_EXACT_STATES = {MAX_EXACT_STATES} states; this space has more"
        )


def calc_exact_diag(
    hilbert, hamiltonian, config_nn, lattice_size, stage=-1
) -> EDResult:
    """ED reference of one stage sector (default: the last stage)."""

    N = int(np.prod(lattice_size))
    symmetries, irrep = check_irreps(config_nn, stage, lattice_size)

    if N < 21:
        print("Running exact diagonalization...")
        print("Calculating global ground state...")
        E_gr_global, x_ED_global = sp.sparse.linalg.eigsh(
            hamiltonian.to_sparse(), k=1, return_eigenvectors=True, which="SA"
        )
        E_gr_global = float(E_gr_global)

        if irrep:
            print(f"Calculating {irrep} irrep ground state")
            E_gr_irrep, x_ED_irrep = irrep_exact_diag(
                hilbert, hamiltonian, symmetries, irrep, lattice_size
            )
            E_gr_irrep = float(E_gr_irrep)
        else:
            print("No irrep ground state reference available\n")
            E_gr_irrep, x_ED_irrep = None, None

        return EDResult(
            E_global=E_gr_global,
            x_global=x_ED_global,
            E_irrep=E_gr_irrep,
            x_irrep=x_ED_irrep,
            symmetries=symmetries if symmetries else None,
            irrep=irrep if irrep else None,
        )

    return EDResult(
        symmetries=symmetries if symmetries else None, irrep=irrep if irrep else None
    )
