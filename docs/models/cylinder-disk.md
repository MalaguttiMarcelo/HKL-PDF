# Cylinder and Disk Crystallite-Size Model

The cylinder/disk common-volume model uses a direction-dependent particle
envelope.

It becomes active when both `cyl_diameter` and `cyl_thickness` are positive.

## Input

```ini
[crystallite_shape]
mode = conventional

[initial_values]
cyl_diameter = 200.0
cyl_thickness = 40.0
cyl_thickness_std = 5.0
cyl_axis_h = 0.0
cyl_axis_k = 0.0
cyl_axis_l = 1.0
```

## Geometry

The axis `cyl_axis_h`, `cyl_axis_k`, `cyl_axis_l` is a **direct-lattice
direction** $[uvw]$ (despite the parameter names), converted to Cartesian
coordinates with the current lattice.

For pair length $L$ and angle $\phi$ to the axis,

$$
z=L|\cos\phi|,
\qquad
r_\perp=L|\sin\phi|.
$$

The radial overlap is

$$
\gamma_{\mathrm{radial}}=
\frac{2}{\pi}
\left[
\cos^{-1}(x)-x\sqrt{1-x^2}
\right],
\qquad
x=\frac{r_\perp}{D}.
$$

For thickness $T$,

$$
\gamma_{\mathrm{axial}}=
\max\left(1-\frac{z}{T},0\right).
$$

The total common-volume factor is

$$
\gamma_{\mathrm{cyl}}=
\gamma_{\mathrm{radial}}
\gamma_{\mathrm{axial}}.
$$

Every shell is multiplied by its own $\gamma_{\mathrm{cyl}}$. The negative
baseline uses the matching smooth function $\bar\gamma(r)$, so that
$G=s\,4\pi\rho_0 r[g(r)-\bar\gamma(r)]$.

## Thickness distribution

A positive `cyl_thickness_std` activates a lognormal thickness average. With
$\sigma^2=\ln(1+s_T^2/\bar T^2)$ and $\mu=\ln\bar T-\sigma^2/2$, the axial
factor becomes the thickness-weighted average
$\langle(T-z)_+\rangle/\langle T\rangle$:

$$
\gamma_{\mathrm{axial}}(z)=\frac{e^{-\mu-\sigma^{2}/2}}{2}\left[
e^{\mu+\sigma^{2}/2}\left(1+\operatorname{erf}\frac{\mu+\sigma^{2}-\ln z}{\sqrt2\,\sigma}\right)
+z\left(\operatorname{erfc}\frac{\mu-\ln z}{\sqrt2\,\sigma}-2\right)\right].
$$

Direct lognormal parameters `cyl_mu` and `cyl_sigma` are also recognized.

The diameter of the main model is monodisperse. The SAXS belly can use a
lognormal diameter distribution.

## Interpretation

- large diameter and small thickness: disk or platelet;
- small diameter and large thickness: rod-like cylinder;
- similar dimensions: cylindrical nanoparticle.

## Limitations

The model assumes a circular cross-section and does not represent explicit
faceting.