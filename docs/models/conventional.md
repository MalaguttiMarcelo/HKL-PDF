# Conventional PDF Model

The conventional model represents a periodic crystal using grouped
crystallographic pair shells.

## Shell information

Each shell stores:

- a fractional pair vector $\mathbf{u}$;
- pair species (ordered channel $\alpha\rightarrow\beta$);
- multiplicity;
- effective multiplicity (neighbours per centre atom, occupancy-weighted);
- the reciprocal-lattice direction $(hkl)$ parallel to the pair vector,
  $\mathbf{h}=\mathbf{G}\mathbf{u}$ reduced to integers (`shell_recip_hkl`),
  used for contrast factors and direction grouping;
- ordered and unordered pair identifiers.

See [Model equations](../equations.md#notation) for the difference between
the direct direction $[uvw]$ and $(hkl)$.

Real-space distances are recalculated from fractional vectors when the lattice
changes. Shells therefore do not need to be regenerated during every lattice
trial.

## Partial normalization

For a shell,

$$
g_{\alpha\beta}^{(ij)}(r)=
\frac{m_{ij}}
{4\pi r_{ij}^2\rho_\beta}
N(r;r_{ij},\sigma_{ij}),
$$

where $N$ is a normalized Gaussian.

## Total PDF

$$
g(r)=
\sum_{\alpha,\beta}
w_{\alpha\beta}g_{\alpha\beta}(r),
$$

$$
G(r)=
s\,4\pi\rho_0r[g(r)-1].
$$

A spherical envelope multiplies the whole bracket,
$G=s\,4\pi\rho_0 r\,\gamma(r)[g(r)-1]$. A direction-dependent envelope
(cylinder/disk) multiplies every shell by its own $\gamma_s$ and replaces the
$-1$ by the matching smooth baseline $\bar\gamma(r)$:
$G=s\,4\pi\rho_0 r[g(r)-\bar\gamma(r)]$.

## Supported corrections

- spherical size envelope;
- cylinder/disk common volume;
- Biso broadening;
- pair-specific lambda and delta correlations;
- isotropic microstrain;
- Wilkens microstrain;
- PAH microstrain;
- `qdamp`;
- finite `qmax`;
- optional SAXS belly.

## Recommended use

Use this model as the starting point for periodic structures. Use finite-shape
mode only when explicit particle boundaries are required.