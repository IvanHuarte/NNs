"""
Pairing functions of Gutzwiller-projected BCS mean-field states: the
mean-field bias of BackflowPairingHead.

A singlet BCS Hamiltonian on the L0 x L1 torus (sites i, spins s),

    H = sum_ij T_ij c^dag_is c_js + sum_ij Delta_ij c^dag_i,up c^dag_j,dn + h.c.,

with T and Delta real symmetric, has the ground state

    |BCS> ~ exp(sum_ij g_ij c^dag_i,up c^dag_j,dn) |0>,

so its Gutzwiller projection onto one fermion per site is the pairing state of
BackflowPairingHead with Phi = g: psi(s) = (-1)^{sum_a r_a} det g_{r_a r'_b}.
g comes from the particle-hole transformation d_i = c^dag_i,dn, which turns H
into psi^dag M psi with psi = (c_up, d) and M = [[T, Delta], [Delta, -T]]: the
N orbitals of negative energy, (A; B) on (c_up; d), give g = A B^-1 (symmetric).

Boundary conditions enter as signs: a hopping or pairing term that wraps around
an antiperiodic direction changes sign. Zero modes of M (gapless points on the
k grid) or a singular B (a k fully occupied without pairing) leave no finite
pairing function: dsl_pairing_function picks the boundary conditions that avoid
both for the Z2 Dirac spin liquid.
"""

import math

import numpy as np

# Relative tolerance on the smallest |eigenvalue| of M and the conditioning of B.
ZERO_MODE_TOLERANCE = 1e-8
MAX_CONDITION = 1e12


class MeanFieldError(ValueError):
    """A mean-field state without a finite pairing function on this lattice."""


def pairing_function(
    lattice_size: tuple[int, int],
    hopping: dict[tuple[int, int], float],
    pairing: dict[tuple[int, int], float],
    antiperiodic: tuple[bool, bool],
) -> np.ndarray:
    """
    g (N, N) of the projected ground state of H (module docstring), row-major
    sites, normalized to max |g_ij| = 1.

    Args:
        lattice_size: (L0, L1).
        hopping: {(dy, dx): t}, one entry per bond direction (the term
            t c^dag_i c_{i+d} + h.c. is added for every site i).
        pairing: {(dy, dx): eta}, one entry per bond direction (the singlet term
            eta (c^dag_i,up c^dag_{i+d},dn + c^dag_{i+d},up c^dag_i,dn) + h.c.).
        antiperiodic: per axis, True for antiperiodic boundary conditions.

    Raises:
        MeanFieldError: zero modes of M or a singular B.
    """
    T = _bond_matrix(lattice_size, hopping, antiperiodic)
    D = _bond_matrix(lattice_size, pairing, antiperiodic)
    n_sites = T.shape[0]
    M = np.block([[T, D], [D, -T]])
    energies, orbitals = np.linalg.eigh(M)
    scale = np.abs(energies).max()
    if np.abs(energies).min() < ZERO_MODE_TOLERANCE * scale:
        raise MeanFieldError(
            f"the mean-field Hamiltonian has zero modes on the lattice {lattice_size} "
            f"with antiperiodic={antiperiodic}: its ground state is not unique"
        )
    occupied = orbitals[:, :n_sites]  # the N negative energies (eigh sorts them)
    A, B = occupied[:n_sites], occupied[n_sites:]
    if np.linalg.cond(B) > MAX_CONDITION:
        raise MeanFieldError(
            f"no finite pairing function on the lattice {lattice_size} with "
            f"antiperiodic={antiperiodic}: a momentum is filled without pairing"
        )
    g = np.linalg.solve(B.T, A.T).T  # A B^-1
    g = (g + g.T) / 2  # symmetric up to rounding
    return g / np.abs(g).max()


def dsl_boundary(lattice_size: tuple[int, int]) -> tuple[bool, bool]:
    """
    Antiperiodic axes of the Z2 Dirac spin liquid on an L x L lattice: both for
    L = 0 mod 4, only axis 0 for L = 2 mod 4. Then neither the Dirac points
    (+-pi/2, +-pi/2) nor the momenta (0, 0) and (pi, pi), where the pairing
    vanishes, are on the k grid.
    """
    L0, L1 = lattice_size
    if L0 != L1 or L0 % 2:
        raise MeanFieldError(
            f"the Z2 Dirac spin liquid needs an L x L lattice with L even, got {lattice_size}"
        )
    return (True, True) if L0 % 4 == 0 else (True, False)


def dsl_pairing_function(
    lattice_size: tuple[int, int], *, eta_d: float, eta_xy: float
) -> np.ndarray:
    """
    g of the Z2 Dirac spin liquid (Hu, Becca, Parola, Sorella, PRB 88, 060402
    (2013), the Z2Azz13 ansatz): nearest-neighbour hopping t = 1 and
    d_{x^2-y^2} pairing eta_d (+ along x, - along y), and d_xy pairing eta_xy on
    the (+-2, +-2) bonds (+ for (2, 2), - for (2, -2)), which breaks U(1) to Z2
    with Dirac points at (+-pi/2, +-pi/2); boundary conditions of dsl_boundary.
    Displacements are (dy, dx) = (axis 0, axis 1).
    """
    hopping = {(0, 1): 1.0, (1, 0): 1.0}
    pairing = {(0, 1): eta_d, (1, 0): -eta_d, (2, 2): eta_xy, (2, -2): -eta_xy}
    return pairing_function(lattice_size, hopping, pairing, dsl_boundary(lattice_size))


def _bond_matrix(
    lattice_size: tuple[int, int],
    bonds: dict[tuple[int, int], float],
    antiperiodic: tuple[bool, bool],
) -> np.ndarray:
    """sum over sites i and bonds d of value (|i><i+d| + |i+d><i|), with the sign
    of the antiperiodic wraps."""
    L0, L1 = lattice_size
    n_sites = L0 * L1
    matrix = np.zeros((n_sites, n_sites))
    for (dy, dx), value in bonds.items():
        for i in range(n_sites):
            y, x = divmod(i, L1)
            wraps_y, y_j = divmod(y + dy, L0)
            wraps_x, x_j = divmod(x + dx, L1)
            sign = math.prod(
                (-1) ** wraps if is_anti else 1
                for wraps, is_anti in (
                    (wraps_y, antiperiodic[0]),
                    (wraps_x, antiperiodic[1]),
                )
            )
            j = y_j * L1 + x_j
            matrix[i, j] += sign * value
            matrix[j, i] += sign * value
    return matrix
