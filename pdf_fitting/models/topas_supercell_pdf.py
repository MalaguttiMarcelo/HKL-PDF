"""
PDF of TOPAS ``generate_stack_sequences`` supercells (bulk stacking faults).

The structure is exactly the one TOPAS refines against diffraction data
(checked against TOPAS 7, see tests/test_topas_stack.py):

    * number_of_sequences sequences of number_of_stacks_per_sequence layers
    * every sequence sits in ONE cell  a, b, c = Get(generated_c)  with the
      str angles al, be, ga (c may be tilted); c = mean sequence thickness
    * layer k of a sequence at  s_k (fractional a, b)  and height z_k (Angstrom
      along c), atoms at  x a + y b + (z_site Get(generated_c) + z_k) c/|c|
    * periodic along a, b and c, no in-plane shift across the c boundary
    * the PDF is the average over the sequences

No finite crystallite: no envelope, no direction-dependent terms. An
optional isotropic sphere envelope (``topas_sphere_diameter``) damps the
PDF like a spherical particle.

Algorithm (the one of TOPAS for PDFs, Coelho et al. 2015, adapted to
layers):

    1. Layer pairs (k, k+n) of every sequence are reduced to unique keys
       (layer k, layer k+n, in-plane offset mod 1, height difference). For a
       Markov model the number of keys is small: the offset only depends on
       which vectors were used between the two layers.
    2. For every key, atom pairs within r_max (all in-plane images) are
       binned on a fine grid, split between the two nearest points, one
       histogram per pair of Biso classes. Weight  Z_i Z_j occ_i occ_j / r^2.
    3. Each histogram is broadened once with its Gaussian width
           sigma^2 = 1/(4 pi^2) (B_i + B_j)/2 (1 - d1/r - d2/r^2)
                     + (delta_g r)^2 + (delta_broad r)^2
       which is the width of PDFCalculator.
    4. G(r) = scale [ r/(N <Z>^2) sum ... - 4 pi rho0 r ] gamma(r)
       times exp(-(qdamp r)^2/2), then the finite-Qmax termination.

Step 2 is redone only when the geometry changes; Biso, scale, delta1/2,
qdamp only repeat step 3.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

try:
    from numba import get_num_threads, njit, prange

    _HAVE_NUMBA = True
except Exception:  # pragma: no cover
    _HAVE_NUMBA = False

from pdf_fitting.models.topas_stack import TopasStackModel, evaluate_expression

HIST_STEP = 0.002  # Angstrom, fine grid of the pair histograms


# ----------------------------------------------------------------------
# cell
# ----------------------------------------------------------------------
def cell_vectors(a: float, b: float, al: float, be: float, ga: float) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """a, b (Cartesian) and the unit vector along c for the given angles."""
    alr, ber, gar = np.radians([al, be, ga])
    va = np.array([a, 0.0, 0.0])
    vb = np.array([b * math.cos(gar), b * math.sin(gar), 0.0])
    cx = math.cos(ber)
    cy = (math.cos(alr) - math.cos(ber) * math.cos(gar)) / math.sin(gar)
    cz2 = 1.0 - cx * cx - cy * cy
    if cz2 <= 1e-12:
        raise ValueError(f"Impossible cell angles al={al}, be={be}, ga={ga}.")
    return va, vb, np.array([cx, cy, math.sqrt(cz2)])


# ----------------------------------------------------------------------
# sequences
# ----------------------------------------------------------------------
@dataclass
class SequenceSet:
    states: np.ndarray        # (Nstr, Nv) state index of every layer
    edges: np.ndarray         # (Nstr, Nv-1) flat 'to' index between layers
    seed: int


def flat_edges(model: TopasStackModel) -> List[Tuple[int, int, Any]]:
    """[(from state, to state, TopasTo)] in model order."""
    names = model.state_names
    out = []
    for i, t in enumerate(model.transitions):
        for d in t.to:
            out.append((i, names.index(d.target), d))
    return out


def _stationary(P: np.ndarray) -> np.ndarray:
    rows = P / np.maximum(P.sum(axis=1, keepdims=True), 1e-300)
    n = rows.shape[0]
    try:
        w, v = np.linalg.eig(rows.T)
        k = int(np.argmin(np.abs(w - 1.0)))
        pi = np.abs(np.real(v[:, k]))
        if pi.sum() > 0:
            return pi / pi.sum()
    except np.linalg.LinAlgError:
        pass
    return np.full(n, 1.0 / n)


def generate_sequences(model: TopasStackModel, values: Mapping[str, Any]) -> SequenceSet:
    """
    Markov sequences of the model. The random numbers are fixed by the seed
    (common random numbers), so a small change of a probability changes few
    layers and a grid scan is smooth.
    """
    edges = flat_edges(model)
    n_states = len(model.state_names)
    nstr = max(1, int(model.number_of_sequences))
    nv = max(1, int(model.stacks_per_sequence))
    if model.fixed_sequences:
        names = model.state_names
        layer_state = {model.transitions[i].layer: i for i in range(n_states)}
        seqs = [[names.index(s) if s in names else layer_state[s] for s in seq] for seq in model.fixed_sequences]
        nv = min(len(s) for s in seqs)
        states = np.array([s[:nv] for s in seqs], dtype=np.int32)
        nstr = states.shape[0]
    else:
        P = np.zeros((n_states, n_states))
        probs = []
        for e, (i, j, d) in enumerate(edges):
            p = evaluate_expression(d.probability, values)
            probs.append(p)
            P[i, j] += p
        if np.any(P < -1e-12):
            raise ValueError("Negative stacking probability.")
        rng = np.random.default_rng(int(model.seed))
        u0 = rng.random(nstr)
        u = rng.random((nstr, max(nv - 1, 1)))
        pi = _stationary(np.maximum(P, 0.0))
        if model.start in model.state_names:
            first = np.full(nstr, model.state_names.index(model.start), dtype=np.int32)
        else:
            first = np.searchsorted(np.cumsum(pi), u0 * np.cumsum(pi)[-1], side="right").astype(np.int32)
            first = np.minimum(first, n_states - 1)
        cum = np.cumsum(np.maximum(P, 0.0), axis=1)
        tot = cum[:, -1]
        if np.any(tot <= 0):
            bad = [model.state_names[i] for i in np.where(tot <= 0)[0]]
            raise ValueError(f"Transition(s) {', '.join(bad)} have no outgoing probability.")
        states = np.empty((nstr, nv), dtype=np.int32)
        states[:, 0] = first
        for k in range(1, nv):
            prev = states[:, k - 1]
            x = u[:, k - 1] * tot[prev]
            nxt = np.array([np.searchsorted(cum[p], xx, side="right") for p, xx in zip(prev, x)], dtype=np.int32)
            states[:, k] = np.minimum(nxt, n_states - 1)
    # edge (flat 'to' index) used between consecutive layers
    lookup = {}
    for e, (i, j, _d) in enumerate(edges):
        lookup.setdefault((i, j), e)
    edge_idx = np.empty((states.shape[0], max(states.shape[1] - 1, 0)), dtype=np.int32)
    for k in range(states.shape[1] - 1):
        for s in range(states.shape[0]):
            key = (int(states[s, k]), int(states[s, k + 1]))
            if key not in lookup:
                raise ValueError(
                    f"Sequence uses {model.state_names[key[0]]} -> {model.state_names[key[1]]}, "
                    "which is not a defined 'to'."
                )
            edge_idx[s, k] = lookup[key]
    return SequenceSet(states=states, edges=edge_idx, seed=int(model.seed))


def sequence_geometry(
    model: TopasStackModel,
    seqs: SequenceSet,
    values: Mapping[str, Any],
) -> Tuple[np.ndarray, np.ndarray, float]:
    """
    In-plane positions s (Nstr, Nv, 2) [fractional], heights z (Nstr, Nv)
    [Angstrom along c] and Get(generated_c) (mean thickness).
    """
    edges = flat_edges(model)
    heights = np.array([evaluate_expression(t.height, values) for t in model.transitions], dtype=float)
    nE = len(edges)
    add = np.zeros((nE, 3))
    absval = np.full((nE, 3), np.nan)
    for e, (_i, _j, d) in enumerate(edges):
        for c, key in enumerate(("a_add", "b_add", "z_add")):
            v = getattr(d, key)
            if v is not None and str(v).strip() != "":
                add[e, c] = evaluate_expression(v, values)
        for c, key in enumerate(("ta", "tb", "tz")):
            v = getattr(d, key)
            if v is not None and str(v).strip() != "":
                absval[e, c] = evaluate_expression(v, values)
    st = seqs.states
    nstr, nv = st.shape
    s = np.zeros((nstr, nv, 2))
    z = np.zeros((nstr, nv))
    for k in range(1, nv):
        e = seqs.edges[:, k - 1]
        prev = st[:, k - 1]
        for c in range(2):
            av = absval[e, c]
            s[:, k, c] = np.where(np.isnan(av), s[:, k - 1, c] + add[e, c], av)
        tz = absval[e, 2]
        z[:, k] = np.where(np.isnan(tz), z[:, k - 1] + heights[prev] + add[e, 2], tz)
    thickness = z[:, -1] + heights[st[:, -1]]
    if np.any(heights[np.unique(st)] <= 0.0) and not np.all(np.isfinite(thickness)):
        raise ValueError("Layer heights must be positive.")
    generated_c = float(np.mean(thickness))
    if not np.isfinite(generated_c) or generated_c <= 0.0:
        raise ValueError(f"Get(generated_c) = {generated_c}: check the heights.")
    return s, z, generated_c


# ----------------------------------------------------------------------
# numba kernels
# ----------------------------------------------------------------------
if _HAVE_NUMBA:

    @njit(cache=True, parallel=True, fastmath=False)
    def _bin_pairs(
        key_ti, key_tj, key_off, key_w,
        type_start, type_count,
        pos, zw, cls, ncls,
        va, vb, nhat, inv2, astar, bstar,
        rmax, step, nbins, nthreads,
    ):
        """
        Histograms H[thread, cls_i*ncls+cls_j, bin] of all atom pairs of the
        keys (layer i, layer j, Cartesian offset), all in-plane images,
        r <= rmax. Weight key_w * zw_i zw_j / r^2, split between two bins.
        """
        nkeys = key_ti.shape[0]
        H = np.zeros((nthreads, ncls * ncls, nbins + 2))
        r2max = rmax * rmax
        for t in prange(nthreads):
            for q in range(t, nkeys, nthreads):
                ti = key_ti[q]
                tj = key_tj[q]
                w = key_w[q]
                ox = key_off[q, 0]
                oy = key_off[q, 1]
                oz = key_off[q, 2]
                i0 = type_start[ti]
                j0 = type_start[tj]
                for ii in range(type_count[ti]):
                    a = i0 + ii
                    for jj in range(type_count[tj]):
                        b = j0 + jj
                        bx = pos[b, 0] - pos[a, 0] + ox
                        by = pos[b, 1] - pos[a, 1] + oy
                        bz = pos[b, 2] - pos[a, 2] + oz
                        hp = bx * nhat[0] + by * nhat[1] + bz * nhat[2]
                        hp2 = hp * hp
                        if hp2 > r2max:
                            continue
                        ux = bx - hp * nhat[0]
                        uy = by - hp * nhat[1]
                        uz = bz - hp * nhat[2]
                        # fractional in-plane coordinates of u
                        fa = inv2[0, 0] * ux + inv2[0, 1] * uy + inv2[0, 2] * uz
                        fb = inv2[1, 0] * ux + inv2[1, 1] * uy + inv2[1, 2] * uz
                        rho = math.sqrt(r2max - hp2)
                        ra = rho * astar
                        rb = rho * bstar
                        ia0 = int(math.ceil(-fa - ra))
                        ia1 = int(math.floor(-fa + ra))
                        ib0 = int(math.ceil(-fb - rb))
                        ib1 = int(math.floor(-fb + rb))
                        wij = w * zw[a] * zw[b]
                        cp = cls[a] * ncls + cls[b]
                        for ia in range(ia0, ia1 + 1):
                            for ib in range(ib0, ib1 + 1):
                                x = ux + ia * va[0] + ib * vb[0]
                                y = uy + ia * va[1] + ib * vb[1]
                                zz = uz + ia * va[2] + ib * vb[2]
                                d2 = x * x + y * y + zz * zz + hp2
                                if d2 > r2max or d2 < 1e-16:
                                    continue
                                r = math.sqrt(d2)
                                xb = r / step
                                k = int(xb)
                                f = xb - k
                                v = wij / d2
                                H[t, cp, k] += v * (1.0 - f)
                                H[t, cp, k + 1] += v * f
        return H

    @njit(cache=True, parallel=True, fastmath=False)
    def _broaden(H, step, sig2_const, b_half, d1, d2, dg, db, r_out, nsig):
        """
        sum_cp sum_bin H[cp, bin] N(r_out - r_bin; sigma_cp(r_bin)),
        sigma^2 = sig2_const * b_half[cp] * max(1 - d1[cp]/r - d2[cp]/r^2, 0)
                  + (dg r)^2 + (db r)^2
        """
        ncp, nb = H.shape
        nout = r_out.shape[0]
        dr = r_out[1] - r_out[0]
        r0 = r_out[0]
        out = np.zeros((ncp, nout))
        for cp in prange(ncp):
            bh = b_half[cp]
            d1c = d1[cp]
            d2c = d2[cp]
            for k in range(nb):
                h = H[cp, k]
                if h == 0.0:
                    continue
                rk = k * step
                if rk <= 0.0:
                    continue
                corr = 1.0 - d1c / rk - d2c / (rk * rk)
                if corr < 0.0:
                    corr = 0.0
                s2 = sig2_const * bh * corr + (dg * rk) ** 2 + (db * rk) ** 2
                if s2 < 1e-12:
                    s2 = 1e-12
                s = math.sqrt(s2)
                if s < dr:
                    # narrower than the grid (e.g. delta1 clamps the thermal width to 0):
                    # keep the area, split between the two nearest points
                    x = (rk - r0) / dr
                    i0 = int(math.floor(x))
                    fr = x - i0
                    if 0 <= i0 < nout:
                        out[cp, i0] += h * (1.0 - fr) / dr
                    if 0 <= i0 + 1 < nout:
                        out[cp, i0 + 1] += h * fr / dr
                    continue
                norm = h / (math.sqrt(2.0 * math.pi) * s)
                lo = int(math.ceil((rk - nsig * s - r0) / dr))
                hi = int(math.floor((rk + nsig * s - r0) / dr))
                if lo < 0:
                    lo = 0
                if hi > nout - 1:
                    hi = nout - 1
                inv = 0.5 / s2
                for m in range(lo, hi + 1):
                    x = r_out[m] - rk
                    out[cp, m] += norm * math.exp(-x * x * inv)
        res = np.zeros(nout)
        for cp in range(ncp):
            for m in range(nout):
                res[m] += out[cp, m]
        return res


def _bin_pairs_numpy(key_ti, key_tj, key_off, key_w, type_start, type_count, pos, zw, cls, ncls,
                     va, vb, nhat, inv2, astar, bstar, rmax, step, nbins, nthreads):  # pragma: no cover
    raise RuntimeError("numba is required for the TOPAS supercell PDF engine.")


# ----------------------------------------------------------------------
# element numbers
# ----------------------------------------------------------------------
def _element_symbol(symbol: str) -> str:
    clean = "".join(ch for ch in str(symbol) if ch.isalpha())
    return clean[:1].upper() + clean[1:2].lower() if clean else str(symbol)


def _atomic_number(symbol: str) -> float:
    from pymatgen.core import Element

    clean = "".join(ch for ch in str(symbol) if ch.isalpha())
    clean = clean[:1].upper() + clean[1:2].lower()
    try:
        return float(Element(clean).Z)
    except Exception:
        return float(Element(clean[:1]).Z)


# ----------------------------------------------------------------------
# particle characteristic functions (SAXS belly, sphere envelope)
# ----------------------------------------------------------------------
def sphere_gamma(r: np.ndarray, d: float, dstd: float = 0.0) -> np.ndarray:
    """
    gamma(r) of a sphere of diameter d; for dstd > 0 the volume-weighted
    average over a lognormal distribution (same closed form as the
    conventional model, gr_model.shape_function).
    """
    from scipy.special import erfc

    r = np.asarray(r, dtype=float)
    d, dstd = float(d), float(dstd)
    if d <= 0.0:
        return np.ones_like(r)
    if dstd < 1e-8:
        x = r / d
        return np.where(x < 1.0, 1.0 - 1.5 * x + 0.5 * x ** 3, 0.0)
    ss2 = math.log(dstd * dstd / (d * d) + 1.0)
    ss = math.sqrt(ss2)
    mu = math.log(d) - 0.5 * ss2
    lnr = np.log(np.maximum(r, 1e-8))
    A = erfc((-mu - 3 * ss2 + lnr) / (math.sqrt(2) * ss))
    B = erfc((-mu + lnr) / (math.sqrt(2) * ss))
    C = erfc((-mu - 2 * ss2 + lnr) / (math.sqrt(2) * ss))
    return 0.5 * A + 0.25 * r ** 3 * B * math.exp(-3 * mu - 4.5 * ss2) - 0.75 * r * C * math.exp(-mu - 2.5 * ss2)


def _lognormal_nodes(mean: float, std: float, n: int = 9) -> Tuple[np.ndarray, np.ndarray]:
    """Sizes and number weights of a lognormal distribution (one node if std = 0)."""
    if std <= 1e-12 * max(mean, 1.0):
        return np.array([mean]), np.array([1.0])
    s2 = math.log(1.0 + std * std / (mean * mean))
    s = math.sqrt(s2)
    mu = math.log(mean) - 0.5 * s2
    x = np.linspace(max(1e-6, mean * 0.05), mean + 5.0 * std, n)
    w = np.exp(-0.5 * ((np.log(x) - mu) / s) ** 2) / x
    return x, w / w.sum()


def cylinder_gamma(r: np.ndarray, d: float, d_std: float, h: float, h_std: float,
                   n_mu: int = 32) -> np.ndarray:
    """
    Orientation-averaged gamma(r) of a cylinder (diameter d, height h):

        gamma(r) = int_0^1 dmu  A_circ(r sqrt(1 - mu^2)) / A_circ(0) * max(1 - r mu / h, 0)

    with A_circ the overlap area of two discs. Lognormal d / h distributions
    are averaged volume-weighted (weight d^2 h), as for spheres.
    """
    r = np.asarray(r, dtype=float)
    mu, wmu = np.polynomial.legendre.leggauss(n_mu)
    mu = 0.5 * (mu + 1.0)
    wmu = 0.5 * wmu
    sin = np.sqrt(1.0 - mu * mu)
    ds, wd = _lognormal_nodes(float(d), float(d_std))
    hs, wh = _lognormal_nodes(float(h), float(h_std))
    out = np.zeros_like(r)
    wsum = 0.0
    for D, w1 in zip(ds, wd):
        x = np.clip(np.outer(sin, r) / D, 0.0, 1.0)
        disc = (2.0 / math.pi) * (np.arccos(x) - x * np.sqrt(1.0 - x * x))
        for H, w2 in zip(hs, wh):
            axial = np.clip(1.0 - np.outer(mu, r) / H, 0.0, None)
            g = wmu @ (disc * axial)
            v = w1 * w2 * D * D * H
            out += v * g
            wsum += v
    return out / wsum


# ----------------------------------------------------------------------
# engine
# ----------------------------------------------------------------------
class TopasSupercellPdf:
    """
    G(r) of a TopasStackModel. ``evaluate(parameters, r)`` returns G(r);
    parameter names are the TOPAS prm names plus the PDF terms of
    PDFCalculator: scale, delta1, delta2, delta_g, delta_broad, qdamp, qmax,
    topas_sphere_diameter, and biso_<El> / biso for sites whose beq is a
    plain number.
    """

    def __init__(self, model: TopasStackModel, *, r_max: float, qmax: float = 0.0,
                 qmax_zeros: int = 5, qmax_pad: str = "zero", verbose: bool = True):
        problems = model.validate()
        if problems:
            raise ValueError("TOPAS stacking model: " + "; ".join(problems))
        self.model = model
        self.r_max = float(r_max)
        self.qmax = float(qmax)
        self.qmax_zeros = int(qmax_zeros)
        self.qmax_pad = str(qmax_pad)
        self.verbose = verbose
        self._seq_key = None
        self._seqs: Optional[SequenceSet] = None
        self._geom_key = None
        self._hist = None
        self._hist_info: Dict[str, Any] = {}
        self.last_info: Dict[str, Any] = {}
        self.last_belly: Optional[np.ndarray] = None
        self.geometry_updates = 0
        layers = model.layer_names
        self.layer_index = {l: i for i, l in enumerate(layers)}
        self.state_layer = np.array([self.layer_index[t.layer] for t in model.transitions], dtype=np.int32)
        # sites grouped by layer, in layer order
        self.sites = []
        for l in layers:
            self.sites.extend(model.sites_of(l))
        self.type_count = np.array([len(model.sites_of(l)) for l in layers], dtype=np.int64)
        self.type_start = np.concatenate([[0], np.cumsum(self.type_count)[:-1]]).astype(np.int64)
        self.site_Z = np.array([_atomic_number(s.element) for s in self.sites], dtype=float)
        # Pair classes: one per (beq expression, element), so that Biso and the
        # per-element-pair delta1_X-Y / delta2_X-Y can act on each class pair.
        classes = []
        for s in self.sites:
            key = ("".join(str(s.beq).split()), _element_symbol(s.element))
            if key not in classes:
                classes.append(key)
        self.biso_exprs = [c[0] for c in classes]
        self.class_element = [c[1] for c in classes]
        self.site_class = np.array(
            [classes.index(("".join(str(s.beq).split()), _element_symbol(s.element))) for s in self.sites],
            dtype=np.int64)
        if len(classes) > 40:
            raise ValueError(
                f"{len(classes)} (beq, element) classes: the supercell engine groups pairs by class; "
                "use fewer Biso parameters."
            )

    # ------------------------------------------------------------ values
    def values(self, parameters: Optional[Mapping[str, Any]] = None, generated_c: Optional[float] = None,
               run_number: int = 0) -> Dict[str, Any]:
        return self.model.values(parameters, generated_c=generated_c, run_number=run_number)

    def _sequences(self, vals: Mapping[str, Any]) -> SequenceSet:
        edges = flat_edges(self.model)
        key = (tuple(round(evaluate_expression(d.probability, vals), 12) for _i, _j, d in edges),
               int(self.model.seed), int(self.model.number_of_sequences), int(self.model.stacks_per_sequence),
               id(self.model.fixed_sequences))
        if key != self._seq_key or self._seqs is None:
            self._seqs = generate_sequences(self.model, vals)
            self._seq_key = key
        return self._seqs

    def _cell(self, vals: Mapping[str, Any]) -> Tuple[float, float, float, float, float]:
        c = self.model.cell
        return tuple(float(evaluate_expression(c[k], vals)) for k in ("a", "b", "al", "be", "ga"))

    # ------------------------------------------------------------ geometry
    def structure(self, parameters: Optional[Mapping[str, Any]] = None, run_number: int = 0) -> Dict[str, Any]:
        """Sequences, cell and atoms (fractional positions per sequence)."""
        vals = self.values(parameters, run_number=run_number)
        seqs = self._sequences(vals)
        s, z, gc = sequence_geometry(self.model, seqs, vals)
        vals = self.values(parameters, generated_c=gc, run_number=run_number)
        a, b, al, be, ga = self._cell(vals)
        va, vb, chat = cell_vectors(a, b, al, be, ga)
        site_frac = np.array(
            [[evaluate_expression(st.x, vals), evaluate_expression(st.y, vals), evaluate_expression(st.z, vals)]
             for st in self.sites], dtype=float)
        occ = np.array([evaluate_expression(st.occ, vals) for st in self.sites], dtype=float)
        return {
            "values": vals, "sequences": seqs, "s": s, "z": z, "generated_c": gc,
            "cell": (a, b, gc, al, be, ga), "va": va, "vb": vb, "chat": chat,
            "site_frac": site_frac, "occ": occ,
        }

    def _histograms(self, geo: Dict[str, Any], rmax: float):
        seqs: SequenceSet = geo["sequences"]
        s, z, gc = geo["s"], geo["z"], geo["generated_c"]
        va, vb, chat = geo["va"], geo["vb"], geo["chat"]
        sf, occ = geo["site_frac"], geo["occ"]
        key = (round(rmax, 6), seqs.states.tobytes(), np.round(s, 12).tobytes(), np.round(z, 10).tobytes(),
               round(gc, 10), np.round(va, 12).tobytes(), np.round(vb, 12).tobytes(), np.round(chat, 12).tobytes(),
               np.round(sf, 12).tobytes(), np.round(occ, 12).tobytes())
        if key == self._geom_key and self._hist is not None:
            return self._hist, self._hist_info
        t0 = time.perf_counter()
        # atoms of each layer, Cartesian, relative to the layer origin
        pos = sf[:, 0:1] * va + sf[:, 1:2] * vb + (sf[:, 2:3] * gc) * chat
        nhat = np.cross(va, vb)
        nhat /= np.linalg.norm(nhat)
        perp = pos @ nhat
        ext = np.zeros(len(self.type_count))
        for t in range(len(self.type_count)):
            p = perp[self.type_start[t]:self.type_start[t] + self.type_count[t]]
            ext[t] = float(np.max(np.abs(p))) if p.size else 0.0
        chat_n = float(chat @ nhat)
        types = self.state_layer[seqs.states]  # (Nstr, Nv) layer type of every layer
        nstr, nv = types.shape
        rows_ti, rows_tj, rows_off, rows_w = [], [], [], []
        kk = np.arange(nv)
        n = 0
        while True:
            m = kk + n
            idx = m % nv
            wrap = m // nv
            ds = s[:, idx, :] - s[:, kk, :]                     # (Nstr, Nv, 2)
            dz = z[:, idx] - z[:, kk] + wrap[None, :] * gc     # (Nstr, Nv)
            ti = types[:, kk]
            tj = types[:, idx]
            reach = rmax + ext[ti] + ext[tj]
            keep = np.abs(dz * chat_n) <= reach
            if n > 0 and not np.any(keep):
                break
            if np.any(keep):
                dsk = ds[keep]
                dsk = dsk - np.floor(dsk)  # in-plane images are all summed
                dsk = np.where(dsk > 1.0 - 1e-10, 0.0, dsk)
                rows_ti.append(ti[keep])
                rows_tj.append(tj[keep])
                rows_off.append(np.column_stack([dsk, dz[keep]]))
                rows_w.append(np.full(int(keep.sum()), 1.0 if n == 0 else 2.0))
            n += 1
            if n > 100000:
                raise RuntimeError("Layer heights too small for the pair range.")
        ti = np.concatenate(rows_ti)
        tj = np.concatenate(rows_tj)
        off = np.concatenate(rows_off)
        w = np.concatenate(rows_w)
        q = np.column_stack([ti, tj, np.round(off[:, 0] * 1e10), np.round(off[:, 1] * 1e10),
                             np.round(off[:, 2] * 1e8)])
        uq, inv = np.unique(q, axis=0, return_inverse=True)
        inv = inv.reshape(-1)
        kw = np.bincount(inv, weights=w, minlength=uq.shape[0])
        # representative (unrounded) offset of each key
        first = np.full(uq.shape[0], -1, dtype=np.int64)
        order = np.argsort(inv, kind="stable")
        first[inv[order[::-1]]] = order[::-1]
        roff = off[first]
        key_off = (roff[:, 0:1] * va + roff[:, 1:2] * vb + roff[:, 2:3] * chat).astype(float)
        key_ti = uq[:, 0].astype(np.int64)
        key_tj = uq[:, 1].astype(np.int64)
        # 2D in-plane inverse (rows give fa, fb of an in-plane vector)
        M = np.column_stack([va, vb, nhat])
        Minv = np.linalg.inv(M)
        inv2 = np.ascontiguousarray(Minv[:2, :])
        area = float(np.linalg.norm(np.cross(va, vb)))
        astar = float(np.linalg.norm(vb)) / area  # |a*| of the 2D lattice
        bstar = float(np.linalg.norm(va)) / area
        zw = self.site_Z * occ
        ncls = len(self.biso_exprs)
        nbins = int(math.ceil(rmax / HIST_STEP)) + 2
        nthreads = int(get_num_threads()) if _HAVE_NUMBA else 1
        H = _bin_pairs(key_ti, key_tj, np.ascontiguousarray(key_off), kw.astype(float),
                       self.type_start, self.type_count, np.ascontiguousarray(pos), zw.astype(float),
                       self.site_class, ncls, va, vb, nhat, inv2, astar, bstar,
                       float(rmax), HIST_STEP, nbins, nthreads).sum(axis=0)
        # unordered class pairs
        Hu = np.zeros((ncls * (ncls + 1) // 2, H.shape[1]))
        pairs = []
        for i in range(ncls):
            for j in range(i, ncls):
                k = len(pairs)
                pairs.append((i, j))
                Hu[k] = H[i * ncls + j] + (H[j * ncls + i] if i != j else 0.0)
        # composition of the whole ensemble
        layer_atoms = np.array([occ[self.type_start[t]:self.type_start[t] + self.type_count[t]].sum()
                                for t in range(len(self.type_count))])
        layer_z = np.array([(zw[self.type_start[t]:self.type_start[t] + self.type_count[t]]).sum()
                            for t in range(len(self.type_count))])
        n_total = float(layer_atoms[types].sum())
        z_total = float(layer_z[types].sum())
        volume = abs(float(np.dot(np.cross(va, vb), chat))) * gc
        info = {
            "keys": int(uq.shape[0]), "layer_pairs": int(ti.size), "class_pairs": pairs,
            "n_total": n_total, "z_mean": z_total / max(n_total, 1e-12),
            "rho0": n_total / (nstr * volume), "volume": volume, "generated_c": gc,
            "seconds": time.perf_counter() - t0, "sequences": nstr, "layers": nv,
        }
        self._geom_key, self._hist, self._hist_info = key, Hu, info
        self.geometry_updates += 1
        if self.verbose:
            print(f"[TOPAS STACK] {info['layer_pairs']} layer pairs -> {info['keys']} unique offsets, "
                  f"{info['seconds']:.2f} s (generated_c = {gc:.4f} A)", flush=True)
        return Hu, info

    # ------------------------------------------------------------ PDF
    def evaluate(self, parameters: Optional[Mapping[str, Any]], r: np.ndarray, run_number: int = 0,
                 saxs: Optional[Mapping[str, Any]] = None) -> np.ndarray:
        """
        G(r). ``saxs`` = {"enabled", "model" (sphere / cylinder), "apply_qdamp",
        "apply_qmax"}: replaces the -4 pi rho0 r baseline by the SAXS belly
        -saxs_scale 4 pi rho0 r gamma_saxs(r) of the conventional model, with
        gamma_saxs from saxs_diameter(_std) [, saxs_height(_std)].
        """
        from pdf_fitting.models.gr_model import apply_qmax_termination

        parameters = dict(parameters or {})
        r = np.asarray(r, dtype=float)
        geo = self.structure(parameters, run_number=run_number)
        vals = geo["values"]

        def p(name, default=0.0):
            v = parameters.get(name, vals.get(name, default))
            try:
                return float(v)
            except (TypeError, ValueError):
                return float(default)

        scale = p("scale", 1.0)
        d1, d2 = p("delta1"), p("delta2")
        dg, db = p("delta_g"), p("delta_broad")
        qdamp = p("qdamp")
        qmax = p("qmax", self.qmax)
        diameter = p("topas_sphere_diameter", 0.0)
        dr = float(np.median(np.diff(r))) if r.size > 1 else 0.01
        pad = (self.qmax_zeros * math.pi / qmax + 1.0) if qmax > 0 else 1.0
        r_top = float(r.max()) + pad
        r_int = np.arange(0.0, r_top + dr, dr)
        # pair range: grid end + Gaussian tails
        Hu, info = self._histograms(geo, rmax=max(self.r_max, r_top) + 1.5)
        # Biso of each class
        bvals = []
        for e in self.biso_exprs:
            try:
                float(e)
                num = True
            except ValueError:
                num = False
            if num:
                bvals.append(float(e))
            else:
                bvals.append(float(evaluate_expression(e, {**vals, **{k: v for k, v in parameters.items()
                                                                      if isinstance(v, (int, float))}})))
        b_half = np.array([0.5 * (bvals[i] + bvals[j]) for i, j in info["class_pairs"]], dtype=float)
        d1_cp = np.array([self._pair_delta(parameters, "delta1", i, j, d1) for i, j in info["class_pairs"]], dtype=float)
        d2_cp = np.array([self._pair_delta(parameters, "delta2", i, j, d2) for i, j in info["class_pairs"]], dtype=float)
        acc = _broaden(Hu, HIST_STEP, 1.0 / (4.0 * math.pi ** 2), b_half, d1_cp, d2_cp, dg, db, r_int, 6.0)
        n_total, zbar, rho0 = info["n_total"], info["z_mean"], info["rho0"]
        g_peak = r_int * acc / (n_total * zbar * zbar)
        base = 4.0 * math.pi * rho0 * r_int
        gam = sphere_gamma(r_int, diameter, 0.0) if diameter > 0.0 else np.ones_like(r_int)
        damp = np.exp(-0.5 * qdamp ** 2 * r_int ** 2) if qdamp > 0.0 else None
        saxs = dict(saxs or {})
        belly = None
        if saxs.get("enabled"):
            # Same split as the conventional model (gr_model, SAXS enabled):
            #   G = scale g_peak gamma damp - scale saxs_scale 4 pi rho0 r gamma_saxs [damp]
            gam_saxs = self._saxs_gamma(parameters, vals, r_int, saxs.get("model", "sphere"), fallback=gam)
            belly = -scale * p("saxs_scale", 1.0) * base * gam_saxs
            G = scale * g_peak * gam
            if damp is not None:
                G = G * damp
                if saxs.get("apply_qdamp"):
                    belly = belly * damp
            G = G + belly
        else:
            G = scale * (g_peak - base) * gam
            if damp is not None:
                G = G * damp
        if qmax > 0.0:
            G = apply_qmax_termination(G, r_int, qmax, n_zeros=self.qmax_zeros, pad_mode=self.qmax_pad,
                                       use_sine_kernel=True, normalize=False)
            if belly is not None and saxs.get("apply_qmax", True):
                belly = apply_qmax_termination(belly, r_int, qmax, n_zeros=self.qmax_zeros,
                                               pad_mode=self.qmax_pad, use_sine_kernel=True, normalize=False)
        self.last_info = dict(info, generated_c=geo["generated_c"])
        self.last_belly = None if belly is None else np.interp(r, r_int, belly)
        return np.interp(r, r_int, G)

    def _pair_delta(self, parameters, kind: str, ci: int, cj: int, default: float) -> float:
        """delta1_X-Y / delta1_X_Y (either order) for the elements of classes ci, cj; else the global value."""
        a, b = self.class_element[ci], self.class_element[cj]
        for x, y in ((a, b), (b, a)):
            for sep in ("-", "_"):
                v = parameters.get(f"{kind}_{x}{sep}{y}")
                if v is not None:
                    try:
                        return float(v)
                    except (TypeError, ValueError):
                        pass
        return float(default)

    def _saxs_gamma(self, parameters, vals, r, model: str, *, fallback: np.ndarray) -> np.ndarray:
        """Orientation-averaged gamma(r) of the SAXS particle (sphere or cylinder)."""
        def p(name):
            try:
                return float(parameters.get(name, vals.get(name, 0.0)))
            except (TypeError, ValueError):
                return 0.0

        model = str(model or "sphere").strip().lower()
        D, D_std = p("saxs_diameter"), p("saxs_diameter_std")
        if model in ("cylinder", "cyl", "disk", "disc"):
            H, H_std = p("saxs_height"), p("saxs_height_std")
            if D <= 0.0 or H <= 0.0:
                return fallback
            key = ("cyl", round(D, 8), round(D_std, 8), round(H, 8), round(H_std, 8), r.size, float(r[-1]))
            if getattr(self, "_saxs_key", None) != key:
                self._saxs_key = key
                self._saxs_gam = cylinder_gamma(r, D, D_std, H, H_std)
            return self._saxs_gam
        if D <= 0.0:
            # "0 = use the crystallite size": here the optional sphere envelope
            D = p("topas_sphere_diameter")
            D_std = 0.0
            if D <= 0.0:
                return fallback
        return sphere_gamma(r, D, D_std)


# ----------------------------------------------------------------------
# configuration / fit-engine model
# ----------------------------------------------------------------------
def topas_stacking_section(config: Mapping[str, Any]) -> Dict[str, Any]:
    """The ``topas_stacking`` section of a phase config ({} when absent)."""
    raw = (config or {}).get("topas_stacking") or {}
    if isinstance(raw, str):
        import json

        try:
            raw = json.loads(raw)
        except ValueError:
            raw = {}
    return dict(raw) if isinstance(raw, Mapping) else {}


def topas_stacking_enabled(config: Mapping[str, Any]) -> bool:
    sec = topas_stacking_section(config)
    return bool(sec.get("enabled")) and bool(sec.get("model"))


def model_parameters(model: TopasStackModel) -> Dict[str, Dict[str, Any]]:
    """
    Phase parameters a TOPAS model brings: every non-equation prm
    {name: {"value", "refine", "min", "max"}} (Nstr / Nv excluded).
    """
    out = {}
    for p in model.prms:
        if p.is_equation or p.name in ("Nstr", "Nv"):
            continue
        out[p.name] = {"value": float(p.value), "refine": bool(p.refine), "min": p.minimum, "max": p.maximum}
    return out


class TopasStackingPdfModel:
    """
    Fit-engine model of a phase whose structure is a TOPAS stacking-fault
    supercell ensemble (``config["topas_stacking"]``). Parameters are the
    TOPAS prm names plus scale, delta1, delta2, delta_g, delta_broad, qdamp,
    topas_sphere_diameter.
    """

    is_topas_stacking = True

    def __init__(self, *, config: Mapping[str, Any], r_exp: np.ndarray, pair_cutoff: float,
                 stop_event=None, status_callback=None):
        sec = topas_stacking_section(config)
        self.config = dict(config)
        self.section = sec
        self.topas_model = TopasStackModel.from_dict(sec["model"])
        if sec.get("number_of_sequences"):
            self.topas_model.number_of_sequences = int(sec["number_of_sequences"])
        if sec.get("stacks_per_sequence"):
            self.topas_model.stacks_per_sequence = int(sec["stacks_per_sequence"])
        if sec.get("seed") not in (None, ""):
            self.topas_model.seed = int(sec["seed"])
        self.run_number = int(sec.get("run_number", 0) or 0)
        self.r = np.asarray(r_exp, dtype=float)
        self.r_min = float(config.get("r_min", float(self.r.min()) if self.r.size else 0.0))
        self.r_max = float(config.get("r_max", float(self.r.max()) if self.r.size else 10.0))
        ref = dict(config.get("refinement") or {})
        self.qmax = float(config.get("qmax", ref.get("qmax", 0.0)) or 0.0)
        self.engine = TopasSupercellPdf(
            self.topas_model,
            r_max=max(float(pair_cutoff), self.r_max),
            qmax=self.qmax,
            qmax_zeros=int(config.get("qmax_zeros", ref.get("qmax_zeros", 5)) or 5),
            qmax_pad=str(config.get("qmax_pad", ref.get("qmax_pad", "zero")) or "zero"),
        )
        self.constraints: Dict[str, Any] = {}
        self.structure_handler = None
        self._last_result = None
        if status_callback is not None:
            try:
                status_callback(
                    f"TOPAS stacking: {self.topas_model.number_of_sequences} sequences x "
                    f"{self.topas_model.stacks_per_sequence} layers"
                )
            except Exception:
                pass
        self._init_composition()

    def _init_composition(self) -> None:
        species: Dict[str, float] = {}
        geo = self.engine.structure(self._initial_parameters(), run_number=self.run_number)
        types = self.engine.state_layer[geo["sequences"].states]
        counts = np.bincount(types.ravel(), minlength=len(self.engine.type_count))
        for t, n in enumerate(counts):
            for i in range(self.engine.type_start[t], self.engine.type_start[t] + self.engine.type_count[t]):
                el = self.engine.sites[i].element
                species[el] = species.get(el, 0.0) + float(n) * float(geo["occ"][i])
        tot = sum(species.values()) or 1.0
        self._unique_species = sorted(species)
        self._concentrations = np.array([species[s] / tot for s in self._unique_species])

    def _initial_parameters(self) -> Dict[str, Any]:
        return dict(self.config.get("initial") or {})

    @property
    def geometry_update_count(self) -> int:
        return int(self.engine.geometry_updates)

    def evaluate(self, params, r_override=None, **kwargs):
        params = dict(params or {})
        r = self.r if r_override is None else np.asarray(r_override, dtype=float)
        G = self.engine.evaluate(params, r, run_number=self.run_number, saxs=self.saxs_settings(params))
        out = {
            "r": np.asarray(r, dtype=float).copy(),
            "G_r": np.asarray(G, dtype=float),
            "g_r": None,
            "g_ab": {},
            "G_ab": {},
            "G_contrib": {},
            "weights": {},
            "gamma_avg": None,
            "topas_stacking": dict(self.engine.last_info),
        }
        self._last_result = out
        return out

    def saxs_settings(self, params: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
        """SAXS switches of the phase (SAXS page, [refinement] of the phase config)."""
        ref = dict(self.config.get("refinement") or {})
        params = params or {}

        def flag(name, default):
            v = params.get(name, ref.get(name, default))
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on")
            return bool(v)

        return {
            "enabled": flag("saxs_enabled", False),
            "model": str(params.get("saxs_model", ref.get("saxs_model", "sphere")) or "sphere"),
            "apply_qdamp": flag("saxs_apply_qdamp", False),
            "apply_qmax": flag("saxs_apply_qmax", True),
        }

    def compute_isotropic_shape_factor(self, parameters, r_grid):
        """The SAXS belly (G scale) for the plots; zeros when SAXS is off."""
        r_grid = np.asarray(r_grid, dtype=float)
        saxs = self.saxs_settings(parameters)
        if not saxs["enabled"]:
            return np.zeros_like(r_grid)
        self.engine.evaluate(dict(parameters or {}), r_grid, run_number=self.run_number, saxs=saxs)
        belly = self.engine.last_belly
        return np.zeros_like(r_grid) if belly is None else np.asarray(belly, dtype=float)

    # diagnostics of the finite-crystallite models do not apply here

    def build_shape_factor_directions(self, parameters, **kwargs):
        return {"mode": "topas_stacking", "isotropic": True, "directions": {},
                "metadata": {"message": "TOPAS supercell stacking has no crystallite shape."}}

    def build_warren_plot(self, parameters, **kwargs):
        return {}

    def build_local_trends(self, parameters, **kwargs):
        return {}

    def build_pdf_tick_data(self, parameters, **kwargs):
        return {}

    def write_supercell_cif(self, path: str, parameters: Optional[Mapping[str, Any]] = None,
                            sequence: int = 0) -> str:
        """One generated sequence as a P1 CIF (for viewing)."""
        return write_sequence_cif(self.engine, path, parameters or self._initial_parameters(),
                                  sequence=sequence, run_number=self.run_number)


def write_sequence_cif(engine: TopasSupercellPdf, path: str, parameters: Mapping[str, Any],
                       sequence: int = 0, run_number: int = 0) -> str:
    """Write sequence ``sequence`` of the ensemble as a P1 supercell CIF."""
    geo = engine.structure(parameters, run_number=run_number)
    a, b, gc, al, be, ga = geo["cell"]
    va, vb, chat = geo["va"], geo["vb"], geo["chat"]
    M = np.array([va, vb, chat * gc])
    seq = int(sequence) % geo["s"].shape[0]
    lines = ["data_topas_stack_sequence_%d" % seq,
             f"_cell_length_a {a:.6f}", f"_cell_length_b {b:.6f}", f"_cell_length_c {gc:.6f}",
             f"_cell_angle_alpha {al:.6f}", f"_cell_angle_beta {be:.6f}", f"_cell_angle_gamma {ga:.6f}",
             "_symmetry_space_group_name_H-M 'P 1'", "loop_", "_symmetry_equiv_pos_as_xyz", "'x, y, z'",
             "loop_", "_atom_site_label", "_atom_site_type_symbol", "_atom_site_fract_x", "_atom_site_fract_y",
             "_atom_site_fract_z", "_atom_site_occupancy"]
    states = geo["sequences"].states[seq]
    n = 0
    for k, st in enumerate(states):
        L = engine.state_layer[st]
        for i in range(engine.type_start[L], engine.type_start[L] + engine.type_count[L]):
            f = geo["site_frac"][i]
            cart = (f[0] + geo["s"][seq, k, 0]) * va + (f[1] + geo["s"][seq, k, 1]) * vb \
                + (f[2] * gc + geo["z"][seq, k]) * chat
            fr = np.linalg.solve(M.T, cart) % 1.0
            n += 1
            el = engine.sites[i].element
            lines.append(f"{el}{n} {el} {fr[0]:.6f} {fr[1]:.6f} {fr[2]:.6f} {geo['occ'][i]:.4f}")
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("\n".join(lines) + "\n")
    return path
