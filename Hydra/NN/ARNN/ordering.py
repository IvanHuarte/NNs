"""
Autoregressive orderings and causal masks on 2D lattices.

An autoregressive (AR) state factorizes the Born distribution over "units",

    |psi(s)|^2 = prod_k p(u_k | u_1 ... u_{k-1}),

where a unit is a single spin or a token (a ty x tx patch of spins, 2^(ty tx)
outcomes). The units live on a grid (H / ty, W / tx) and are visited in the
order `order` (order[k] = flat row-major index of the k-th unit); `rank` is
the inverse permutation (rank[u] = step at which unit u is sampled).

Causal masks are written with ranks only: a masked layer lets an output at
unit p read an input belonging to unit q iff

    rank[q] <  rank[p]   strict (exclusive): first layer, reading the spins
    rank[q] <= rank[p]   inclusive: later layers, reading features that are
                         already causal

This keeps the AR property for ANY ordering and kernel, also across the
periodic boundary: a neighbour on the other side of the lattice is read only
if it comes earlier. Without masks (mask = None) the same layers are the
translation-equivariant ones of Hydra.NN.NN (circular padding).
"""

import numpy as np

ORDERS = ("raster", "snake", "diagonal", "hilbert")


def _sgn(v):
    return (v > 0) - (v < 0)


def _gilbert(x, y, ax, ay, bx, by):
    """Generalized Hilbert curve on any rectangle (gilbert2d, J. Cerveny, BSD-2)."""
    w, h = abs(ax + ay), abs(bx + by)
    dax, day, dbx, dby = _sgn(ax), _sgn(ay), _sgn(bx), _sgn(by)
    if h == 1:
        for _ in range(w):
            yield x, y
            x, y = x + dax, y + day
        return
    if w == 1:
        for _ in range(h):
            yield x, y
            x, y = x + dbx, y + dby
        return
    ax2, ay2, bx2, by2 = ax // 2, ay // 2, bx // 2, by // 2
    w2, h2 = abs(ax2 + ay2), abs(bx2 + by2)
    if 2 * w > 3 * h:
        if w2 % 2 and w > 2:  # prefer even steps
            ax2, ay2 = ax2 + dax, ay2 + day
        yield from _gilbert(x, y, ax2, ay2, bx, by)
        yield from _gilbert(x + ax2, y + ay2, ax - ax2, ay - ay2, bx, by)
    else:
        if h2 % 2 and h > 2:
            bx2, by2 = bx2 + dbx, by2 + dby
        yield from _gilbert(x, y, bx2, by2, ax2, ay2)
        yield from _gilbert(x + bx2, y + by2, ax, ay, bx - bx2, by - by2)
        yield from _gilbert(
            x + (ax - dax) + (bx2 - dbx),
            y + (ay - day) + (by2 - dby),
            -bx2,
            -by2,
            -(ax - ax2),
            -(ay - ay2),
        )


def grid_order(shape, kind="raster"):
    """
    Visiting order of the cells of an (H, W) grid: order[k] = r * W + c of the
    k-th cell.

        raster    row by row, left to right
        snake     row by row, alternating direction (consecutive cells are
                  always nearest neighbours)
        diagonal  anti-diagonals r + c = 0, 1, ... (cells of one diagonal are
                  next-nearest neighbours: J2 bonds)
        hilbert   generalized Hilbert curve (any H, W; local in both
                  directions)
    """
    H, W = int(shape[0]), int(shape[1])
    if kind == "raster":
        order = np.arange(H * W)
    elif kind == "snake":
        idx = np.arange(H * W).reshape(H, W)
        idx[1::2] = idx[1::2, ::-1]
        order = idx.reshape(-1)
    elif kind == "diagonal":
        cells = sorted((r + c, r, c) for r in range(H) for c in range(W))
        order = np.array([r * W + c for _, r, c in cells])
    elif kind == "hilbert":
        gen = _gilbert(0, 0, W, 0, 0, H) if W >= H else _gilbert(0, 0, 0, H, W, 0)
        order = np.array([y * W + x for x, y in gen])
    else:
        raise ValueError(f"order={kind!r}, expected one of {ORDERS}")
    if sorted(order.tolist()) != list(range(H * W)):  # pragma: no cover (safety)
        raise RuntimeError(f"order {kind!r} on {shape} is not a permutation")
    return order.astype(np.int32)


def rank_of(order):
    """Inverse permutation: rank[u] = position of unit u in `order`."""
    rank = np.empty(len(order), dtype=np.int32)
    rank[np.asarray(order)] = np.arange(len(order), dtype=np.int32)
    return rank


class UnitGrid:
    """
    Units (tokens of `unit` = (ty, tx) spins) of a lattice and their order.

    Attributes (numpy, static):
        grid        (Hu, Wu) unit grid
        m           spins per unit, K = 2^m outcomes
        order/rank  unit visiting order and its inverse (natural unit index
                    u = r * Wu + c)
        sites       (U, m) lattice sites (row-major flat index) of every unit,
                    row-major inside the patch: the order in which the spins
                    of one unit are sampled
        site_order  (N,) sites in sampling order (units in `order`, each one
                    in its patch order)
        site_unit   (N,) unit of every site; site_pos (N,) position inside it
    """

    def __init__(self, lattice_size, unit=(1, 1), order="raster"):
        H, W = (int(v) for v in lattice_size)
        ty, tx = (int(v) for v in unit)
        if H % ty or W % tx:
            raise ValueError(f"unit {unit} does not tile the lattice {lattice_size}")
        self.lattice = (H, W)
        self.unit = (ty, tx)
        self.grid = (H // ty, W // tx)
        self.U = self.grid[0] * self.grid[1]
        self.m = ty * tx
        self.K = 2**self.m
        self.kind = order
        self.order = grid_order(self.grid, order)
        self.rank = rank_of(self.order)

        Wu = self.grid[1]
        sites = np.empty((self.U, self.m), dtype=np.int32)
        for u in range(self.U):
            ur, uc = divmod(u, Wu)
            sites[u] = [
                (ur * ty + a) * W + uc * tx + b for a in range(ty) for b in range(tx)
            ]
        self.sites = sites
        self.site_order = sites[self.order].reshape(-1)
        self.site_unit = np.empty(H * W, dtype=np.int32)
        self.site_pos = np.empty(H * W, dtype=np.int32)
        for u in range(self.U):
            self.site_unit[sites[u]] = u
            self.site_pos[sites[u]] = np.arange(self.m)

        # outcome table: local index (0 = first local state, +1 for spins) of
        # every spin of the unit, big-endian (first spin = most significant)
        o = np.arange(self.K)[:, None]
        self.bits = ((o >> (self.m - 1 - np.arange(self.m))[None, :]) & 1).astype(
            np.int32
        )

    def site_rank(self):
        """(N,) rank of the unit of every site (inputs of a strict first layer)."""
        return self.rank[self.site_unit]


def rank_mask(out_rank, in_rank, strict):
    """mask[p, q] = in_rank[q] < out_rank[p] (strict) or <= (inclusive)."""
    o = np.asarray(out_rank)[:, None]
    i = np.asarray(in_rank)[None, :]
    return (i < o) if strict else (i <= o)


def conv_rank_mask(in_rank, out_rank, kernel, strides=(1, 1), strict=False):
    """
    Causal mask of a circular convolution, per output position and kernel tap.

    in_rank (Hi, Wi), out_rank (Ho, Wo) with Ho = Hi / sh, Wo = Wi / sw: rank of
    the unit every input/output cell belongs to. With the flax 'CIRCULAR'
    convention the output (r, c) reads the input
        ((r sh + a - (kh-1)//2) mod Hi, (c sw + b - (kw-1)//2) mod Wi)
    for the tap (a, b). Returns a bool array (Ho, Wo, kh, kw).
    """
    in_rank = np.asarray(in_rank)
    out_rank = np.asarray(out_rank)
    Hi, Wi = in_rank.shape
    Ho, Wo = out_rank.shape
    kh, kw = kernel
    sh, sw = strides
    if (Hi // sh, Wi // sw) != (Ho, Wo):
        raise ValueError(
            f"grids {in_rank.shape} -> {out_rank.shape} do not match strides {strides}"
        )
    lh, lw = (kh - 1) // 2, (kw - 1) // 2
    r = np.arange(Ho)[:, None, None, None]
    c = np.arange(Wo)[None, :, None, None]
    a = np.arange(kh)[None, None, :, None]
    b = np.arange(kw)[None, None, None, :]
    qr = (r * sh + a - lh) % Hi
    qc = (c * sw + b - lw) % Wi
    q = in_rank[qr, qc]
    p = out_rank[:, :, None, None]
    return (q < p) if strict else (q <= p)
