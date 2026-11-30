# Layer Stacking and Stacking Faults

HKL-PDF can model layered materials as a sequence of layers joined by
stacking vectors. The vectors can follow a fixed sequence or a Markov chain
(stacking faults). The stack can fill a finite crystallite or act as the bulk
material.

There are two engines:

| Engine | Where | Use |
|---|---|---|
| Crystallite & stacking builder | **Shape & stacking › Open crystallite & stacking builder…** (also in the classic Builder) | finite crystallites with direction-dependent size effects, or bulk stacking; deterministic, A/B, Markov and DIFFaX/TOPAS-style transition models |
| TOPAS-compatible bulk mode | **TOPAS stacking (bulk)** page of a phase | the supercell ensemble of a TOPAS `generate_stack_sequences` block, read from and written back to a TOPAS INP; no finite crystallite |

## Layers

### Source structure and layer types

The source structure (CIF) is never cut or modified. By default every layer
is the whole source structure.

When the CIF contains several different layers, **Pick layers…** opens a
window where layers are selected with the mouse. Each selection becomes a
**layer type**: a list of source-site indices with a label. Every sequence
row, stochastic state, or DIFFaX layer refers to a layer type in its
**Layer type** column (empty = whole structure). Layers that cross the
$c$ boundary of the CIF are unwrapped. Each type is centred on its own
mid-plane.

With layer types, the composition used for the scattering weights and the
number density are calculated from the expected number of layers of each
type.

### Orthogonal layer cell

Layered structures are often given in a cell with a tilted $c$ axis, or with
layers that cross $z=0$. In the layer picker, **Bonded layer → orthogonal
cell (stacking)** finds one bonded layer and places it in an orthogonal
cell:

$$
x\parallel\mathbf{a},\quad y\ \text{in the } \mathbf{a}\text{–}\mathbf{b} \text{ plane},\quad
z\parallel\mathbf{a}\times\mathbf{b},
$$

$$
a'=\lvert\mathbf{a}\rvert,\qquad b'=\lvert\mathbf{b}\rvert\sin\gamma,\qquad
c'=\text{layer thickness}+\text{padding},\qquad \alpha'=\beta'=\gamma'=90^\circ .
$$

The atomic geometry is kept exactly (rotation only). The refinable lattice
parameters $a$ and $b$ of the phase are mapped onto $a'$ and $b'$; $c'$ and
the angles are fixed. The cell is stored as a recipe (site indices, $c$
images, padding) and rebuilt by every backend. It can also be exported as a
CIF.

Use a padding larger than the largest internal gap of a corrugated layer.
Otherwise the layer can be torn when it is placed in the cell.

## Stacking models

| Model | Input name | Description |
|---|---|---|
| Deterministic sequence | `periodic_sequence` | a fixed, repeating sequence of layers (A B, A B C, …), each transition with its own vector |
| Correlated A/B stacking | `correlated_ab_disorder` | two states; each new layer keeps or changes the state with probability $P_{\mathrm{alt}}$ |
| Generic Markov stacking | `generic_markov` | any number of states and a full transition matrix |
| DIFFaX / TOPAS transitions | `generic_markov` + `diffax` | layers and transitions with probability and vector **expressions**, as in DIFFaX or a TOPAS `generate_stack_sequences` block |

Aliases such as `markov_ab`, `stochastic_ab`, or `multistate_markov` are
accepted in input files.

## Equations

### Layer frame and stacking vector

With $\mathbf{a}$, $\mathbf{b}$ the in-plane lattice vectors and
$\hat{\mathbf{n}}=\mathbf{a}\times\mathbf{b}/\lvert\mathbf{a}\times\mathbf{b}\rvert$
the layer normal, a stacking vector is

$$
\mathbf{t}=\Delta u\,\mathbf{a}+\Delta v\,\mathbf{b}+h\,\hat{\mathbf{n}},
$$

with $\Delta u$, $\Delta v$ in fractions of $\mathbf{a}$ and $\mathbf{b}$ and $h$
in Å along the normal. DIFFaX definitions can instead use the TOPAS frame
$\mathbf{t}=\Delta x\,\mathbf{a}+\Delta y\,\mathbf{b}+h\,\mathbf{c}/\lvert\mathbf{c}\rvert$
(heights along a tilted $c$ axis).

An atom with fractional position $\mathbf{x}$ in layer $k$ sits at

$$
\mathbf{R}=\mathbf{x}^\mathsf{T}\mathbf{A}+\mathbf{T}_k,
$$

where $\mathbf{T}_k$ is the position of layer $k$ and $\mathbf{A}$ the current
lattice matrix. Lattice refinement therefore changes intralayer and
interlayer distances consistently.

### Deterministic sequence

A period has $n$ rows. In incremental mode, row $j\ge1$ stores the vector
$\mathbf{t}_j$ from row $j-1$, and a closing vector $\mathbf{t}_{\mathrm{close}}$
joins the last row to row 0 of the next period:

$$
\mathbf{T}_{pn+j}=p\,\mathbf{T}_{\mathrm{rep}}+\sum_{i=1}^{j}\mathbf{t}_i,
\qquad
\mathbf{T}_{\mathrm{rep}}=\sum_{i=1}^{n-1}\mathbf{t}_i+\mathbf{t}_{\mathrm{close}} .
$$

In absolute mode, the rows store $\mathbf{T}_j$ directly.

The normal component of a transition is
$h_j=\Delta s_j\,d+\Delta\delta_j$: a stacking-coordinate step $\Delta s_j$
times the interlayer spacing $d$, plus an optional offset $\Delta\delta_j$.
The spacing is either

- **independent:** $d$ = `stacking_distance` (Å); or
- **fraction of $c$:** $d=f\,(\mathbf{c}\cdot\hat{\mathbf{n}})$ with
  $f$ = `stacking_fraction`, so $d$ follows the refined $c$.

Each transition can be refined independently (`stack_du_j`, `stack_dv_j`,
`stack_h_j` and `stack_du_close`, …). The stack can then expand, contract
and shear while the sequence stays the same.

### Stochastic models

The state $\sigma_k$ of layer $k$ is a Markov chain,

$$
P(\sigma_{k+1}=j\mid\sigma_k=i)=P_{ij},\qquad \sum_jP_{ij}=1 .
$$

The **current** state emits its vector, then the next state is drawn:

$$
\mathbf{T}_{k+1}=\mathbf{T}_k+\mathbf{t}_{\sigma_k}.
$$

Each state also defines the layer type of its layer.

- **Correlated A/B:** $\mathbf{P}=\begin{pmatrix}1-P_{\mathrm{alt}}&P_{\mathrm{alt}}\\ P_{\mathrm{alt}}&1-P_{\mathrm{alt}}\end{pmatrix}$.
  $P_{\mathrm{alt}}=1$ gives A B A B …; $P_{\mathrm{alt}}=0$ gives A A A ….
  The vectors are `stack_state_a_du`, `stack_state_a_dv`, `stack_state_a_h`
  and the same for B.
- **Generic Markov:** any $\mathbf{P}$; one vector per state.
- **DIFFaX transitions:** a vector belongs to a transition $i\rightarrow j$,
  not to a state. The model is mapped exactly onto a Markov chain with one
  state per transition: state $(i\rightarrow j)$ has the layer type of $i$,
  emits $\mathbf{t}_{ij}$, and goes to $(j\rightarrow k)$ with probability
  $p_{jk}$. Probabilities are expressions of grid variables (for example
  `P_alt*f_slip`); vectors are expressions of grid variables and refinable
  phase parameters.

### Frozen realisations

Each realisation $n$ of the ensemble uses a fixed set of uniform random
numbers $U_{n,k}\in[0,1)$ (seeded, reproducible). The next state is

$$
\sigma_{k+1}=\min\Big\{j:\ \sum_{l\le j}P_{\sigma_k l}>U_{n,k}\Big\}
$$

(for A/B: alternate when $U_{n,k}<P_{\mathrm{alt}}$). Because the uniforms are
frozen, a change of the probabilities changes the sequences only through the
thresholds, and all grid points use the same random numbers. $R_\mathrm{wp}$
is then piecewise constant in the probabilities, so probabilities are
scanned on a grid, not refined by least squares.

For a frozen path, the position of layer $k$ is a sum of state vectors with
integer coefficients,

$$
\mathbf{T}_k=\sum_s N_{k,s}\,\mathbf{t}_s ,
$$

where $N_{k,s}$ counts the transitions emitted by state $s$ before layer $k$.
Every atom pair is compiled once into a descriptor (species pair, intralayer
fractional difference, in-plane translation, and $N_{l',s}-N_{l,s}$). Its
vector is

$$
\mathbf{r}_{ij}=(\mathbf{x}_j-\mathbf{x}_i+\mathbf{m})^\mathsf{T}\mathbf{A}
+\sum_s\left(N_{l',s}-N_{l,s}\right)\mathbf{t}_s ,
$$

which is linear in the refinable vectors. Refining the vectors and the
lattice only re-evaluates these vectors; the pair list is rebuilt only when
the sequences change. A distance margin keeps the pair list valid during
moderate refinement. Identical paths are compiled once and counted with
their multiplicity. The ensemble PDF is the average over the realisations.

### Finite crystallite

A finite stack contains an integer number of complete layers along
$\hat{\mathbf{n}}$. No atom is cut along the normal. The lateral boundary is
the cross-section of the crystallite shape: the same for every layer for a
cylinder, disk or prism; taken at the layer centre for a sphere or
ellipsoid.

Finite pair counts give the peak amplitudes. The baseline uses
$\gamma_s=m^{\mathrm{fin}}_s/m^{\mathrm{bulk}}_s$ (see
[Model equations](equations.md#explicit-finite-shapes)). The bulk reference is

- deterministic sequences: the infinite periodic stacking supercell;
- stochastic models: long open stacks (`bulk_layers`, about 100) generated
  with the **same** Markov model, using only interior layers as centres. There
  is no periodic closure, so the last and first random layers are never
  correlated.

The number density is the expected number of atoms per layer divided by the
volume of the stacking cell (in-plane mesh times the mean layer
translation).

### Bulk stacking

Without a finite crystallite, each realisation can be closed into a periodic
approximant. The closing transition from the last layer back to the first
must be allowed ($P_{\sigma_N\sigma_1}>0$); otherwise the path is redrawn.
Perfect A/B alternation needs an even number of layers. No crystallite-shape
factor is applied.

## TOPAS-compatible bulk mode

The **TOPAS stacking (bulk)** page reproduces the supercells of a TOPAS
`generate_stack_sequences` block, using the TOPAS keywords and rules
(checked against TOPAS 7 output):

- a transition places the layer of its state, then the next state $u$ is
  drawn from the row of the current state $t$;
- in-plane: $\mathbf{s}_{k+1}=\mathbf{s}_k+(a_{\mathrm{add}},b_{\mathrm{add}})$,
  or $(t_a,t_b)$ when absolute positions are given;
- height along $\mathbf{c}/\lvert\mathbf{c}\rvert$:
  $z_{k+1}=z_k+\mathrm{height}(t)+z_{\mathrm{add}}(t\rightarrow u)$;
- every sequence is placed in one cell with
  $c$ = `Get(generated_c)` = the **mean** sequence thickness of all
  sequences, and the angles of the `str`; periodic along $a$, $b$, $c$, with
  no in-plane shift across the $c$ boundary;
- the PDF is the average over `number_of_sequences` sequences.

The PDF follows the TOPAS approach for PDFs (Coelho et al., 2015):

1. Layer pairs $(k, k+n)$ are reduced to unique keys (the two layers,
   in-plane offset mod 1, height difference).
2. For every key, atom pairs within $r_{\max}$ are binned on a fine grid with
   weight $Z_iZ_j\,\mathrm{occ}_i\,\mathrm{occ}_j/r^{2}$, one histogram per pair of
   displacement classes.
3. Each histogram is broadened with the width of the conventional model,
   $\sigma^2=\frac{1}{4\pi^2}\frac{B_i+B_j}{2}\left(1-\frac{\delta_1}{r}-\frac{\delta_2}{r^2}\right)+(\delta_g r)^2+(\delta_{\mathrm{broad}}r)^2$,
   with $\delta_1$, $\delta_2$ global or per element pair.
4. $G(r)=s\left[\frac{r}{N\langle Z\rangle^2}\sum(\dots)-4\pi\rho_0 r\right]\gamma(r)$,
   then `qdamp` and the finite-$Q_{\max}$ termination.

Step 2 is repeated only when the geometry changes. There is no finite
crystallite and no direction-dependent term. Optional extras are an isotropic
sphere envelope (`topas_sphere_diameter`) and the SAXS belly.

Probabilities are scanned with a `#list` grid (one refinement per
`Run_Number`) or a grid over `prm` values; results appear on the
**Grid search** tab of the phase results.

Buttons on the page: **Import from TOPAS INP…**, **Update TOPAS INP with these
values…**, **Export new TOPAS INP + layer .inc…**.

## Using the builder

- **Layer spacing and repeat translation:** the nominal spacing and the
  repeat translation of the periodic sequence.
- **Sequence rows:** label, layer type, lateral shift $(u, v)$, and spacing
  change of each layer. Rows can be added, moved, and duplicated.
  **Generate A**, **Generate A/B**, and **Generate A/B/C** fill common
  sequences.
- **Vectors** can be incremental (from the previous layer) or absolute
  (from the sequence origin).
- **DIFFaX / TOPAS stacking editor (layers, transitions, P grid)…** defines
  layers, transitions (probability, $\Delta x$, $\Delta y$, $h$ expressions,
  normal or $c$-axis frame), and grid variables. Templates are provided
  (for example two layers with random A/B stacking).
- **Export TOPAS stacking-fault input (.inp + layer .inc)…** writes the
  current model as a TOPAS block: periodic sequences become cyclic
  transitions with probability 1, A/B uses $P_{\mathrm{alt}}$ and
  $1-P_{\mathrm{alt}}$, Markov states become one transition each, and a DIFFaX
  definition becomes one transition per layer. The builder vector is written
  along the TOPAS $c$ direction
  $\mathbf{c}/\lvert\mathbf{c}\rvert=k_a\mathbf{a}+k_b\mathbf{b}+k_n\hat{\mathbf{n}}$
  as `height` $=h/k_n$, `a_add` $=\Delta u-k_a\,$`height`,
  `b_add` $=\Delta v-k_b\,$`height`.

### Ensemble settings

| Setting | Meaning |
|---|---|
| Ensemble samples | number of random realisations averaged |
| Ensemble seed | random seed (fixed for reproducible results) |
| Start state | state of the first layer |
| Bulk layers | layers of the open bulk reference stacks |

**Regenerate random stacking** changes only the seed of the displayed
realisation; it does not change the model.

Few layers and few realisations give noisy statistics. Use at least about
100 realisations before comparing probability grid points.

### Crystallite shape

The stacking can fill a prism, cylinder or disk, sphere, or ellipsoid,
oriented by the stack axis and the in-plane base directions. Dimensions are
given in unit cells. **Pre-defined dimensions** calculates one shape;
**Grid search / scan dimensions** scans a range.

### Searches and refinement

- **Stacking search:** scans lateral shifts $u$ and $v$ on a regular grid
  or with random samples, with fixed or refined spacing.
- **Transition-probability grid:** scans $P_{\mathrm{alt}}$ or the DIFFaX grid
  variables (outer grid search). A heat map shows $R_\mathrm{wp}$ over two
  grid variables.
- **Refine stochastic state vectors:** refines the vectors in the
  least-squares fit. The refinable stacking parameters appear in
  **Shape & stacking › Stacking parameters**.

## Calculation

- The compiled topology is kept for the session and also saved, slimmed,
  in the user cache (`cache/stochastic_topology`, the 4 most recent setups). A
  new session with the same stacking setup loads it instead of recompiling.
- The deterministic and stochastic models can evaluate on an NVIDIA GPU.
  See [GPU acceleration](gpu.md).
- Wilkens and PAH microstrain, finite size, and the cylinder SAXS term are
  supported on both CPU and GPU.
- Anisotropic ADPs and occupancy refinement are not used by the stacking
  models.

## Visualisation and export

The builder shows the generated layers in 3D with layer labels, origins,
stacking vectors, the parent cell, and the crystallite envelope. It can
export:

- the realised layers and stacking vectors as CSV;
- the displayed prism realisation as a periodic CIF supercell;
- XYZ coordinates;
- the TOPAS stacking block (see above);
- a screenshot of the preview.

## Notes

- The first compilation of a large stochastic ensemble can take about
  20 seconds. Later evaluations take a fraction of a second.
- Stacking models are new and have been tested on a limited set of
  materials. Please report problems with a minimal example.
