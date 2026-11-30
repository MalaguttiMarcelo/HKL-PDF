# Model Equations

This page collects the equations used by the PDF calculator. The stacking
models are described in [Layer stacking](stacking-faults.md#equations).

## Notation

| Symbol | Meaning |
|---|---|
| $\mathbf{A}$ | lattice matrix; its rows are $\mathbf{a}$, $\mathbf{b}$, $\mathbf{c}$ in Cartesian coordinates |
| $\mathbf{G}=\mathbf{A}\mathbf{A}^\mathsf{T}$ | direct metric tensor; $\mathbf{G}^{*}=\mathbf{G}^{-1}$ is the reciprocal metric |
| $\mathbf{u}$ | fractional pair vector (difference of fractional coordinates, including the cell translation) |
| $\mathbf{r}=\mathbf{u}^\mathsf{T}\mathbf{A}$ | Cartesian pair vector, length $r=\lvert\mathbf{r}\rvert$ |
| $[uvw]$ | direct-lattice direction: smallest integer triple parallel to $\mathbf{u}$ |
| $\mathbf{h}=\mathbf{G}\mathbf{u}$ | reciprocal-lattice vector parallel to $\mathbf{r}$ (no factor $2\pi$) |
| $(hkl)$ | smallest integer triple parallel to $\mathbf{h}$ |

The two directions are different objects. $[uvw]$ describes the pair vector
in the direct basis. $(hkl)$ is the reciprocal-lattice vector that points
along the same Cartesian direction, because
$\mathbf{h}^\mathsf{T}\mathbf{A}^{*}=\mathbf{u}^\mathsf{T}\mathbf{A}$ with
$\mathbf{A}^{*}=\mathbf{G}^{-1}\mathbf{A}$. They have the same indices only in
cubic cells.

In the shell tables:

- `shell_frac` stores $\mathbf{u}$. Distances are recalculated from it whenever
  the lattice changes.
- `shell_recip_hkl` stores $(hkl)$ (called `shell_direction` in caches of
  version 0.2, which are still read). $\mathbf{h}$ is generally not rational
  (non-cubic metrics, general atomic positions), so it is stored as the
  smallest integer triple within 0.1° of the exact direction (indices up to
  512), with the first non-zero index positive. Parallel vectors of every
  order, and every chemical pair, share one $(hkl)$. This index selects the
  contrast factor and groups shells in the Warren and width plots.
- Shape axes (cylinder axis, finite-shape axis and base directions) are
  direct-lattice directions $[uvw]$, converted with
  $\mathbf{e}=[uvw]^\mathsf{T}\mathbf{A}$.

## Number density and composition

For a cell of volume $V$ with occupancy-weighted atom counts $N_\alpha$,

$$
\rho_0=\frac{\sum_\alpha N_\alpha}{V},\qquad
c_\alpha=\frac{N_\alpha}{\sum_\beta N_\beta},\qquad
\rho_\beta=c_\beta\rho_0 .
$$

For stacked models, $V$ is the volume of the stacking cell and the counts are
the expected atoms per layer (see [Layer stacking](stacking-faults.md)).

## Pair channels and shells

A pair channel is an **ordered** species pair $(\alpha,\beta)$: centre atom
$\alpha$, neighbour $\beta$. A shell row $s$ of channel $(\alpha,\beta)$ is a set
of symmetry-equivalent neighbour vectors with the same $\mathbf{u}_s$ (or
the same distance and direction after grouping). Its effective multiplicity
$m_s$ is the number of $\beta$ neighbours at that vector **per $\alpha$
atom**, averaged over the $\alpha$ sites with their occupancies.

The partial pair function of the channel is

$$
g_{\alpha\beta}(r)=\sum_{s\in(\alpha\beta)}
\frac{m_s\,\gamma_s}{4\pi r_s^{2}\rho_\beta}\,
\mathcal{N}\!\left(r;\,r_s,\sigma_s^{2}\right),
$$

where $\mathcal{N}$ is a normalised Gaussian and $\gamma_s$ is the
shape factor of the shell ($\gamma_s=1$ for a bulk crystal and for the
spherical model).

## Scattering weights

The X-ray weights use the atomic number $Z$ in place of the scattering factor
(a $Q$-independent approximation). Faber–Ziman weights over the ordered
channels are

$$
w_{\alpha\beta}=\frac{c_\alpha c_\beta Z_\alpha Z_\beta}{\langle Z\rangle^{2}},
\qquad \langle Z\rangle=\sum_\alpha c_\alpha Z_\alpha,
\qquad \sum_{\alpha\beta}w_{\alpha\beta}=1 .
$$

The unordered weight of a mixed pair is the sum of its two ordered channels,
$2c_\alpha c_\beta Z_\alpha Z_\beta/\langle Z\rangle^2$. The total function is

$$
g(r)=\sum_{\alpha\beta}w_{\alpha\beta}\,g_{\alpha\beta}(r).
$$

## Reduced PDF

Bulk crystal:

$$
G(r)=s\,4\pi\rho_0 r\left[g(r)-1\right].
$$

Spherical size model, with the isotropic common-volume function $\gamma(r)$:

$$
G(r)=s\,4\pi\rho_0 r\,\gamma(r)\left[g(r)-1\right].
$$

Direction-dependent shapes (cylinder/disk and explicit finite shapes). The
shape factor $\gamma_s$ acts on every shell, and the baseline uses the matching
smooth function $\bar\gamma(r)$:

$$
G(r)=s\,4\pi\rho_0 r\left[g(r)-\bar\gamma(r)\right],
\qquad
\bar\gamma(r)=\sum_{\alpha\beta}w_{\alpha\beta}\,\bar\gamma_{\alpha\beta}(r).
$$

$\bar\gamma_{\alpha\beta}(r)$ is the bulk-multiplicity-weighted mean of the
$\gamma_s$ of the channel in each $r$ bin, linearly interpolated over the
grid, with $\bar\gamma_{\alpha\beta}(0)=1$. Beyond the last shell it keeps
the last value (zero for a finite particle).

## Peak variance

$$
\sigma_s^{2}=
\frac{B_{\alpha\beta}}{4\pi^{2}}\,c_s
+(\delta_g r_s)^{2}
+(\delta_{\mathrm{broad}} r_s)^{2}
+\sigma^{2}_{\mathrm{strain},s},
\qquad
B_{\alpha\beta}=\frac{B_\alpha+B_\beta}{2}.
$$

$B_{\alpha\beta}/4\pi^2=U_\alpha+U_\beta$ is the uncorrelated mean-square
relative displacement. The correlation factor is

$$
c_s=\max\!\left(1-\frac{\delta_1}{r_s}-\frac{\delta_2}{r_s^{2}},\,0\right)
$$

or, for the first shells of an unordered pair where a $\lambda$ is defined,

$$
c_s=\max\left(1-\lambda_{\alpha\beta,k},\,0\right).
$$

$\delta_1$ and $\delta_2$ can be global or per element pair
(`delta1_X-Y`, `delta2_X-Y`). With anisotropic displacement parameters the
first term is replaced by the projection of the two $\beta$ tensors on the
pair direction (see [ADPs](adp.md)).

## Instrumental damping

$$
G(r)\;\rightarrow\;G(r)\exp\!\left(-\tfrac12 Q_{\mathrm{damp}}^{2}r^{2}\right).
$$

Without the SAXS belly, the damping acts on the whole structural PDF,
including the baseline. With the SAXS belly it acts on the peak term, and on
the belly only when `saxs_apply_qdamp = true`.

## Finite-$Q_{\max}$ termination

The calculated function is convolved with the finite sine-transform kernel

$$
G_{Q_{\max}}(r)=\int_0^\infty G(r')\,K(r,r')\,dr',
\qquad
K(r,r')=\frac{1}{\pi}\left[
\frac{\sin Q_{\max}(r-r')}{r-r'}-
\frac{\sin Q_{\max}(r+r')}{r+r'}
\right].
$$

The second term is the image of the first at $-r'$ and keeps
$G_{Q_{\max}}(0)=0$. The model is evaluated on an internal grid that starts
at $r=0$. The kernel is truncated at $\lvert r-r'\rvert\le n\pi/Q_{\max}$, with
$n$ = `qmax_zeros` (default 5).

## Shape factors

### Sphere

For diameter $D$,

$$
\gamma(r)=1-\frac{3r}{2D}+\frac{r^{3}}{2D^{3}}\quad(r<D),\qquad \gamma(r)=0\quad(r\ge D).
$$

For a lognormal distribution of $D$ with real-space mean $\bar D$ and
standard deviation $s_D$,

$$
\sigma_{\ln}^{2}=\ln\!\left(1+\frac{s_D^{2}}{\bar D^{2}}\right),\qquad
\mu=\ln\bar D-\frac{\sigma_{\ln}^{2}}{2},
$$

the volume-weighted average
$\langle D^{3}\gamma\rangle/\langle D^{3}\rangle$ is

$$
\bar\gamma(r)=
\frac12\operatorname{erfc}\!\left(\frac{\ln r-\mu-3\sigma_{\ln}^{2}}{\sqrt2\,\sigma_{\ln}}\right)
-\frac{3r}{4}e^{-\mu-\frac52\sigma_{\ln}^{2}}
\operatorname{erfc}\!\left(\frac{\ln r-\mu-2\sigma_{\ln}^{2}}{\sqrt2\,\sigma_{\ln}}\right)
+\frac{r^{3}}{4}e^{-3\mu-\frac92\sigma_{\ln}^{2}}
\operatorname{erfc}\!\left(\frac{\ln r-\mu}{\sqrt2\,\sigma_{\ln}}\right).
$$

### Cylinder and disk

The axis is a direct-lattice direction $[uvw]$ with unit vector
$\hat{\mathbf{e}}$. For a shell vector $\mathbf{r}_s$,

$$
z=\lvert\mathbf{r}_s\cdot\hat{\mathbf{e}}\rvert,\qquad
\rho=\sqrt{r_s^{2}-z^{2}},\qquad x=\rho/D .
$$

Monodisperse diameter $D$ and thickness $T$:

$$
\gamma_s=\frac{2}{\pi}\left[\arccos x-x\sqrt{1-x^{2}}\right]
\max\!\left(1-\frac{z}{T},0\right).
$$

For a lognormal thickness distribution ($\mu$, $\sigma$ from the mean and
standard deviation as above), the axial factor is replaced by its
thickness-weighted average $\langle(T-z)_+\rangle/\langle T\rangle$:

$$
\gamma_{\mathrm{ax}}(z)=\frac{e^{-\mu-\sigma^{2}/2}}{2}\left[
e^{\mu+\sigma^{2}/2}\left(1+\operatorname{erf}\frac{\mu+\sigma^{2}-\ln z}{\sqrt2\,\sigma}\right)
+z\left(\operatorname{erfc}\frac{\mu-\ln z}{\sqrt2\,\sigma}-2\right)\right].
$$

The diameter of the main model is monodisperse. The SAXS belly can also
average over a lognormal diameter distribution (numerical quadrature).

### Explicit finite shapes

Every translated atom is tested against the particle boundary. A catalogue
pair contributes only when both atoms are inside. Per shell,

$$
m^{\mathrm{fin}}_s=\frac{N^{\mathrm{pairs}}_s}{N_{\alpha,\mathrm{inside}}},\qquad
\gamma_s=\frac{m^{\mathrm{fin}}_s}{m^{\mathrm{bulk}}_s}.
$$

The peak amplitudes use $m^{\mathrm{fin}}_s$ directly; $\gamma_s$ builds the
baseline $\bar\gamma(r)$. For a convex particle and a lattice vector,
$\gamma_s$ is the discrete common volume of the particle and its copy shifted
by $\mathbf{r}_s$.

## Microstrain

The static term depends on the pair length $L=r_s$ and on the $(hkl)$ of the
shell, i.e. the reciprocal-lattice vector parallel to the pair vector.

Isotropic: only the $(\delta_g r)^2$ term of the peak variance, the same in
every direction ($\sigma^2_{\mathrm{strain}}=0$).

Wilkens (restrictedly random dislocations):

$$
\sigma^{2}_{\mathrm{W}}(L)=L^{2}\,\frac{\rho b^{2}}{4\pi}\,\bar C_{hkl}\,
f^{*}\!\left(\frac{L}{R_e}\right),
$$

with, for $x=L/R_e\le1$,

$$
f^{*}(x)=-\ln x+\frac74-\ln2+\frac{x^{2}}{6}-\frac{32x^{3}}{225\pi},
$$

and for $x>1$,

$$
f^{*}(x)=\frac{512}{90\pi x}-\frac{\frac{11}{24}+\frac14\ln(2x)}{x^{2}}.
$$

If `burgers_mag` is not given, $b=\sqrt3\,a/2$.

PAH (Popa–Adler–Houska):

$$
\sigma^{2}_{\mathrm{PAH}}(L)=\max\!\left[\bar C_{hkl}\left(a_{\mathrm{PAH}}L+b_{\mathrm{PAH}}L^{2}\right),\,0\right].
$$

### Contrast factor

$\bar C_{hkl}$ is the average contrast factor of the edge and screw
populations,

$$
\bar C_{hkl}=f_E\,C^{\mathrm{edge}}_{hkl}+(1-f_E)\,C^{\mathrm{screw}}_{hkl}.
$$

Cubic Laue classes:

$$
C_{hkl}=A+B\,H_{hkl},\qquad
H_{hkl}=\frac{h^{2}k^{2}+k^{2}l^{2}+l^{2}h^{2}}{\left(h^{2}+k^{2}+l^{2}\right)^{2}},
$$

with $A$ and $B$ given separately for edge (`CEdgeA`, `CEdgeB`) and screw
(`CScrewA`, `CScrewB`).

Any Laue class:

$$
C_{hkl}=\frac{d_{hkl}^{4}}{a^{4}}\sum_i E_i\,x_i(h,k,l),
$$

where the $x_i$ are the fourth-order invariants of the Laue class (2 for
cubic up to 15 for triclinic) evaluated with the integer indices, and
$d_{hkl}$ is the interplanar spacing. The factor $d_{hkl}^4/a^4$ makes
$C_{hkl}$ the same for every order of a direction and the $E_i$
dimensionless.

## SAXS belly

When enabled,

$$
G_{\mathrm{SAXS}}(r)=-s\,s_{\mathrm{SAXS}}\,4\pi\rho_0 r\,\gamma_{\mathrm{SAXS}}(r),
$$

where $\gamma_{\mathrm{SAXS}}$ is the orientation-averaged common volume of a
sphere or cylinder (own dimensions and distributions), or the baseline
$\bar\gamma$ of the main model. The structural PDF is then
$G_{\mathrm{peak}}+G_{\mathrm{SAXS}}$ with
$G_{\mathrm{peak}}=s\,4\pi\rho_0 r\,g(r)$ (times $\gamma(r)$ for the sphere).

## Refinement residual

$$
e_i=\sqrt{w_i}\left[G_{\mathrm{exp}}(r_i)-G_{\mathrm{calc}}(r_i)\right],
$$

$$
R_{\mathrm{wp}}=100\sqrt{
\frac{\sum_i w_i\left[G_{\mathrm{exp}}(r_i)-G_{\mathrm{calc}}(r_i)\right]^{2}}
{\sum_i w_iG_{\mathrm{exp}}(r_i)^{2}}}.
$$

For esds and the correlation matrix, see [Esds](uncertainties.md).
