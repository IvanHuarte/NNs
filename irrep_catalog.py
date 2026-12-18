#!/home/ihuarte/Escritorio/Ivan/NNs/.venv/bin/python
"""
Catalog of the symmetry sectors of a square lattice, on CPU: for one momentum
q per star, its little group G_q among the point operations of the C4v
wrapper, the irreps of G_q (name, name with the origin on a site, dimension,
characters) and the weights of their primitive projectors, one per row in a
fixed basis. Every (q, rho) exists with both spin-flip parities z2 when the
flip is a symmetry. Conventions and names: Hydra/little_groups.py.

    ./irrep_catalog.py                          # size and model of config1_CM.json
    ./irrep_catalog.py --size 6 6
    ./irrep_catalog.py --size 4 4 --energies    # + lowest energy of every (q, z2, rho)

The Hamiltonian is the first point of the config1 sweep. With at most
MAX_EXACT_STATES basis states the script checks exactly which operations
commute with H (translations, point operations, spin flip) and builds the
catalog with those; above it, it says so and uses all of them. --energies
(same limit) adds, for every (q, z2), the dimension and lowest energy of each
(q, z2, rho) next to those of (q, z2) without point group.
"""

import os

os.environ.setdefault("JAX_PLATFORMS", "cpu")  # before jax is imported

import argparse
import json
import sys

import netket as nk
import numpy as np

from CouplingModel import ModelFactory
from Hydra.exact_diagonalization import (
    MAX_EXACT_STATES,
    commuting_operations,
    fits_exact_tools,
    irrep_exact_diag,
    sector_dimension,
)
from Hydra.little_groups import (
    irrep_catalog,
    point_group_name,
    translation_permutation,
    wrapper_point_operations,
)

REPO = os.path.dirname(os.path.abspath(__file__))


def build_hamiltonian(config1, size, sz_total):
    """Hilbert space, H of the first point of the config1 sweep, model setup."""
    hilbert = nk.hilbert.Spin(s=1 / 2, N=int(np.prod(size)), total_sz=sz_total)
    factory = ModelFactory(size, config1)
    next(iter(factory.get_params()))
    hamiltonian = factory.get_model().cm.build_hamiltonian(
        hilbert, S_operators=config1["S_operators"]
    )
    return hilbert, hamiltonian, factory.get_setup()


def check_symmetries(hilbert, hamiltonian, size, flip_allowed):
    """{operation: commutes with H} on the whole basis, or None above the limit."""
    if not fits_exact_tools(hilbert):
        return None
    permutations = {
        "Ty": translation_permutation(size, (1, 0)),
        "Tx": translation_permutation(size, (0, 1)),
        **{op.name: op.permutation for op in wrapper_point_operations(size)},
    }
    return commuting_operations(
        hilbert, hamiltonian, permutations, spin_flip=flip_allowed
    )


def sector_energies(hilbert, hamiltonian, catalog):
    """
    {(q, z2): (dimension, E)} without point group and
    {(q, z2, rho): (dimension, E or None if empty)} with it (row 0).
    """
    with_flip = catalog.parities != (None,)
    symmetries = ("Tx", "Ty", "Z2") if with_flip else ("Tx", "Ty")
    plain, projected = {}, {}
    for little_group in catalog.little_groups:
        q = little_group.momentum
        for z2 in catalog.parities:
            labels = q + ((z2,) if with_flip else ())
            dimension = sector_dimension(
                hilbert, symmetries, labels, catalog.lattice_size
            )
            energy = None
            if dimension:
                energy = irrep_exact_diag(
                    hilbert, hamiltonian, symmetries, labels, catalog.lattice_size
                )[0]
            plain[(q, z2)] = (dimension, energy)
            for irrep in little_group.irreps:
                projector = little_group.projector(irrep.name, row=0)
                dimension = sector_dimension(
                    hilbert,
                    symmetries,
                    labels,
                    catalog.lattice_size,
                    point_projector=projector,
                )
                energy = None
                if dimension:
                    energy = irrep_exact_diag(
                        hilbert,
                        hamiltonian,
                        symmetries,
                        labels,
                        catalog.lattice_size,
                        point_projector=projector,
                    )[0]
                projected[(q, z2, irrep.name)] = (dimension, energy)
    return plain, projected


def _number(value, digits):
    """Signed number; complex only when the imaginary part is not round-off."""
    real, imag = (0.0 if abs(x) < 1e-12 else x for x in (value.real, value.imag))
    if imag == 0.0:
        return f"{real:+.{digits}f}"
    return f"({real:+.{digits}f}{imag:+.{digits}f}i)"


def format_catalog(catalog, energies=None):
    """The catalog as text lines (energies: output of sector_energies)."""
    size = catalog.lattice_size
    centre = "a plaquette" if size[0] % 2 == 0 else "a site"
    names = [op.name for op in catalog.operations]
    lines = [
        f"Point group {point_group_name(names)} of the C4v wrapper, about the "
        f"centre of the array ({centre}): {' '.join(names)}",
        "Projector of row r of rho: psi(s) -> sum_g w(g) psi(g s), "
        "w(g) = d/|G_q| D_rr(g); site = name with the origin on site (0, 0)",
        f"{len(catalog.little_groups)} stars, {catalog.n_sectors} (q, z2) pairs, "
        f"{catalog.n_projectors} primitive projectors (q, z2, rho, row)",
    ]
    parities = ", ".join("-" if z2 is None else str(z2) for z2 in catalog.parities)
    for little_group in catalog.little_groups:
        q = little_group.momentum
        lines += [
            "",
            f"q = {q}  |star| = {len(little_group.star)}  G_q = {little_group.name} "
            f"[{', '.join(little_group.operation_names)}]  z2 = {parities}",
        ]
        if energies is not None:
            plain, _ = energies
            lines.append(
                "  without point group: "
                + "   ".join(
                    f"z2={z2}: dim {plain[(q, z2)][0]}, E = {_energy(plain[(q, z2)][1])}"
                    for z2 in catalog.parities
                )
            )
        for irrep in little_group.irreps:
            characters = ", ".join(_number(c, 0) for c in irrep.characters)
            lines.append(
                f"  {irrep.name:<4} site {irrep.site_name:<4} d={irrep.dimension}  "
                f"chi = [{characters}]"
            )
            for row in range(irrep.dimension):
                weights = ", ".join(_number(w, 4) for w in irrep.weights(row))
                lines.append(f"       row {row}: w = [{weights}]")
            if energies is not None:
                _, projected = energies
                lines.append(
                    "       "
                    + "   ".join(
                        f"z2={z2}: dim {projected[(q, z2, irrep.name)][0]}, "
                        f"E = {_energy(projected[(q, z2, irrep.name)][1])}"
                        for z2 in catalog.parities
                    )
                )
    if energies is not None:
        _, projected = energies
        found = {k: v[1] for k, v in projected.items() if v[1] is not None}
        lowest = min(found, key=found.get)
        lines += [
            "",
            f"Lowest: q = {lowest[0]}, z2 = {lowest[1]}, {lowest[2]}, "
            f"E = {found[lowest]:.6f}",
        ]
    return lines


def _energy(value):
    return "empty" if value is None else f"{value:.6f}"


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__.split("\n\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "-c",
        "--config1",
        default=os.path.join(REPO, "config1_CM.json"),
        help="coupling-model configuration (first point of its sweep)",
    )
    parser.add_argument(
        "--size",
        type=int,
        nargs=2,
        metavar=("LY", "LX"),
        help="default: config1 sizes[0]",
    )
    parser.add_argument(
        "--sz-total", type=float, default=0, help="Sz sector of the Hilbert space"
    )
    parser.add_argument(
        "--energies",
        action="store_true",
        help=f"exact energies per sector (at most {MAX_EXACT_STATES} basis states)",
    )
    args = parser.parse_args(argv)

    with open(args.config1) as f:
        config1 = json.load(f)
    size = tuple(args.size or config1["sizes"][0])
    hilbert, hamiltonian, setup = build_hamiltonian(config1, size, args.sz_total)
    units = "S" if config1["S_operators"] else "Pauli"
    print(
        f"Lattice {size[0]}x{size[1]}, {setup['name']} {setup['params']}, "
        f"{units} units, sz_total = {args.sz_total:g}"
    )

    flip_allowed = args.sz_total == 0
    commuting = check_symmetries(hilbert, hamiltonian, size, flip_allowed)
    operations = wrapper_point_operations(size)
    if commuting is None:
        print(
            f"Symmetries of H not checked: more than MAX_EXACT_STATES = "
            f"{MAX_EXACT_STATES} basis states; all operations assumed"
        )
        spin_flip = flip_allowed
    else:
        print(
            "Exact check on the basis, [H, U_g] = 0: "
            + " ".join(
                f"{name} {'yes' if ok else 'NO'}" for name, ok in commuting.items()
            )
        )
        operations = tuple(op for op in operations if commuting[op.name])
        spin_flip = commuting.get("Z2", False)
        if not (commuting["Tx"] and commuting["Ty"]):
            print(
                "WARNING: H is not translation invariant: momenta are not sectors of H"
            )
    catalog = irrep_catalog(size, operations=operations, spin_flip=spin_flip)

    energies = None
    if args.energies:
        if not fits_exact_tools(hilbert):
            parser.error(f"--energies needs at most {MAX_EXACT_STATES} basis states")
        energies = sector_energies(hilbert, hamiltonian, catalog)
    print("\n".join(format_catalog(catalog, energies)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
