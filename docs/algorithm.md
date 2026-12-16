# AMAC algorithm

Scope: the mathematics and the algorithm of AMAC: the Riemannian metric and the unit-mesh target, metric edge length, Log-Euclidean operations, quality measures, the Loseille–Lohner gate, the operators' acceptance tests, the ABCD cycle, annealing, convergence, flat-tet repair, complexity and the analytic metric fields. Status: current. Source of truth: `src/amac3d/numerics/metric.py`, `src/amac3d/base/kernels.py`, `src/amac3d/drivers/adapt.py`, `src/amac3d/operators/split.py`, `src/amac3d/operators/collapse.py`, `src/amac3d/operators/swap.py`, `src/amac3d/operators/smooth.py`, `src/amac3d/records/diagnostics.py`, `src/amac3d/mesh/grid.py`, `tools/analytic_metric.py`, checked against the engine at `99cc6bd` (2026-10-08); §6.4 re-checked at `ea4965e` (2026-10-09). Those commit identifiers, and the others quoted with a measurement below, name engine states in the development history from which this release was prepared; that history is not part of this repository.

Each section states the continuous form, the discrete form AMAC computes, the implementing symbol and where the two differ. Procedures are in the [guide](amac_3d_guide.md); module structure in [`architecture.md`](architecture.md); measured outcomes in [project status](results/project_status.md). Citations use the author–year keys of §12.

## 1. Riemannian metric and the unit mesh

A metric field assigns to each point $\mathbf x\in\Omega\subset\mathbb R^3$ a symmetric positive-definite tensor $\mathbf M(\mathbf x)\in\mathbb R^{3\times3}$. AMAC stores it per node as six floats in upper-triangular row-major order, $[M_{11},M_{12},M_{13},M_{22},M_{23},M_{33}]$.

For a constant metric, the length of an edge vector $\mathbf e$ is

$$\ell_{\mathbf M}(\mathbf e)=\sqrt{\mathbf e^{\mathsf T}\mathbf M\,\mathbf e}\qquad\text{(Michal \& Krakos 2012, Eq. 3).}$$

`src/amac3d/base/kernels.py::_gamma_m_gamma_jit` (wrapped by `src/amac3d/numerics/metric.py::gamma_m_gamma`) evaluates it and sets the radicand to 0 when it falls below `NOISE_FLOOR` $=10^{-15}$.

For $\mathbf M=\operatorname{diag}(h_1^{-2},h_2^{-2},h_3^{-2})$, an edge of physical length $h_i$ along axis $i$ has unit metric length, so $h_i$ is the target spacing in that direction; $\mathbf M=h^{-2}\mathbf I$ asks for isotropic spacing $h$. A large eigenvalue packs many elements along its eigenvector.

The adaptation target is a quasi-unit mesh: every edge has $\ell_{\mathbf M}\approx1$, and an edge conforms when

$$\ell_{\mathbf M}\in\left[\tfrac1{\sqrt2},\ \sqrt2\right]\approx[0.707,\ 1.414].$$

`src/amac3d/numerics/metric.py::SPLIT_THRESHOLD` $=\sqrt2$ and `COLLAPSE_THRESHOLD` $=1/\sqrt2$ bound the band; `src/amac3d/base/kernels.py::compute_edge_active_jit` and `src/amac3d/records/diagnostics.py::compute_edge_lengths` classify edges against it. The band is consistent under the operators: splitting an edge of length $L>\sqrt2$ at its metric midpoint leaves two halves of length $L/2>1/\sqrt2$, which the collapse test does not select.

## 2. Edge length in the metric

### 2.1 Continuous form

When $\mathbf M$ varies along the segment $\gamma(t)=\mathbf p+t(\mathbf q-\mathbf p)$,

$$\ell_{\mathbf M}(\mathbf p,\mathbf q)=\int_0^1\sqrt{(\mathbf q-\mathbf p)^{\mathsf T}\,\bar{\mathbf M}(t)\,(\mathbf q-\mathbf p)}\;dt,$$

with $\bar{\mathbf M}(t)$ the Log-Euclidean interpolant of §3.

### 2.2 Discrete form

AMAC never interpolates the tensor along the edge. It measures the edge in each endpoint metric, $\ell_a=\ell_{\mathbf M_p}(\mathbf e)$ and $\ell_b=\ell_{\mathbf M_q}(\mathbf e)$ with $\mathbf e=\mathbf q-\mathbf p$, assumes the pointwise length varies geometrically, $\ell(t)=\ell_a^{1-t}\ell_b^{\,t}$, and integrates exactly:

$$\ell_{\text{eff}}=\int_0^1\ell_a^{1-t}\ell_b^{\,t}\,dt=\frac{\ell_b-\ell_a}{\ln(\ell_b/\ell_a)}=\ell_1\,\frac{\alpha-1}{\alpha\ln\alpha},\qquad \ell_1=\max(\ell_a,\ell_b),\ \ell_2=\min(\ell_a,\ell_b),\ \alpha=\frac{\ell_1}{\ell_2}\ge1$$

This geometric profile is AMAC's own discrete rule. Michal & Krakos (2012, Eqs. 5–6) instead interpolate the directional physical target size $h$ linearly along the edge and integrate its reciprocal, $L'=\frac{L}{h_b-h_a}\ln\frac{h_b}{h_a}$, which in endpoint metric lengths is $\ell_a\ell_b\ln(\ell_a/\ell_b)/(\ell_a-\ell_b)$; their Eq. 4 is the transform $\mathbf x'=\sqrt{\Lambda}\,Q\,\mathbf x$. The two rules agree when $\ell_a=\ell_b$ (their product is $\ell_a\ell_b$) and differ otherwise; every length AMAC reports uses the rule above. Implementation: `src/amac3d/base/kernels.py::_length_in_metric_jit`, wrapped by `src/amac3d/numerics/metric.py::length_in_metric(m1, m2, p1, p2)`. Every edge-length test goes through it: the candidate scans, the gates, the smoothing force and the reports. Split placement also uses single-node lengths (§6.1).

Numerical branches, in order:

| Condition | Result |
|---|---|
| $\mathbf p=\mathbf q$ exactly | $0$ |
| $\ell_2<10^{-15}$ | $0$ if $\ell_1<10^{-6}$, else $\ell_1$ |
| $\lvert\alpha-1\rvert<$ `TAYLOR_THRESHOLD` $=10^{-6}$ | $\ell_1\cdot\tfrac23\,\dfrac{\alpha^2+\alpha+1}{\alpha(\alpha+1)}$ |
| $\lvert\alpha\ln\alpha\rvert<10^{-30}$ | $\tfrac12(\ell_a+\ell_b)$ |
| otherwise | $\ell_1(\alpha-1)/(\alpha\ln\alpha)$ |
| final value of the last two rows $\le10^{-12}$ | $0$ |

The near-isotropic branch replaces a $0/0$ form. With $\alpha=1+\varepsilon$ the exact factor is $1-\varepsilon/2+5\varepsilon^2/12+O(\varepsilon^3)$ and the rational form is $1-\varepsilon/2+7\varepsilon^2/12+O(\varepsilon^3)$, so they agree to first order and differ by less than $10^{-12}$ relative inside the threshold.

### 2.3 Where the discrete form departs

The geometric profile equals the Log-Euclidean integral when $\ell(t)$ is geometric along the Log-Euclidean path: for instance when $\mathbf M_q=\lambda\mathbf M_p$ (then $\bar{\mathbf M}(t)=\lambda^t\mathbf M_p$), or when $\mathbf M_p$ and $\mathbf M_q$ commute and $\mathbf e$ is a common eigenvector. Otherwise the two differ. Checked at `99cc6bd`: with $\mathbf M_p=\operatorname{diag}(100,1,1)$, $\mathbf M_q=\operatorname{diag}(1,100,1)$ and $\mathbf e=(0.3,0.3,0)$, both endpoint lengths are $3.015$, so `length_in_metric` returns $3.015$, while quadrature of the Log-Euclidean integral gives $1.903$. For $\mathbf M_p=\operatorname{diag}(100,1,1)$, $\mathbf M_q=\mathbf I$ and $\mathbf e=(0.5,0,0)$ the two agree ($1.95433$). `src/amac3d/numerics/metric.py::length_in_node_metric` measures an edge in a single node's metric; `split_edge` uses it to place the split point (§6.1).

## 3. Log-Euclidean operations

### 3.1 Matrix logarithm and exponential

For SPD $\mathbf M=\mathbf V\operatorname{diag}(\lambda_i)\mathbf V^{\mathsf T}$,

$$\log\mathbf M=\mathbf V\operatorname{diag}\big(\ln\max(\lambda_i,\ \varepsilon_{\text{eig}})\big)\mathbf V^{\mathsf T},\qquad \exp\mathbf L=\mathbf V\operatorname{diag}(e^{\lambda_i})\mathbf V^{\mathsf T}$$

(Alauzet 2010, Eqs. 12–13), with $\varepsilon_{\text{eig}}=$ `EIG_FLOOR` $=10^{-300}$. `src/amac3d/numerics/metric.py::log_metric` and `exp_metric` use `numpy.linalg.eigh` on the real symmetric matrix. `log_metric_batch` does the same for an $(N,6)$ array with one stacked `eigh`; `Grid._assign_node_metric_log` uses it to fill `grid.metricLog`, the per-node cache of $\log\mathbf M$. Departure: the clamp makes $\log$ finite for singular or indefinite input instead of rejecting it; a non-positive eigenvalue becomes $\ln10^{-300}\approx-690.8$.

### 3.2 Interpolation

The Log-Euclidean interpolant of two tensors is

$$\bar{\mathbf M}(t)=\exp\big((1-t)\log\mathbf M_1+t\log\mathbf M_2\big)$$

(Alauzet 2010, §3). It is SPD for every $t$ because the exponential of a symmetric matrix is SPD. Linear blending of the components inflates the interpolated tensor ("metric swelling", Alauzet 2010; `src/amac3d/numerics/metric.py` module docstring), so AMAC always interpolates in the log domain.

Two discrete uses:

| Use | Symbol | Weights | Departure |
|---|---|---|---|
| point on an edge | `src/amac3d/numerics/metric.py::edge_metric_interpolate(grid, p1, p2, point)` | $t=\lVert\text{point}-\mathbf p_1\rVert/\lVert\mathbf p_2-\mathbf p_1\rVert$, endpoint logs from `grid.metricLog`; returns $\mathbf M_1$ when $\lVert\mathbf p_2-\mathbf p_1\rVert^2<10^{-15}$ | $t$ is the Euclidean, not the metric, arc-length fraction |
| point in a background tet | `src/amac3d/mesh/grid.py::Grid.metric(x, y, z)` | locate the containing tet (`search.locate`), barycentric weights $\lambda_j$ from `bary_coords_tet`, then $\exp\big(\sum_j\lambda_j\log\mathbf M_j\big)$ | `bary_coords_tet` uses absolute sub-volumes and zeroes weights below $10^{-12}$; a degenerate tet gives $\tfrac14$ each. A point it cannot locate raises `ValueError` |

A working grid built with `metric_function=bg.metric` samples the background field through `Grid.metric`. `Grid.resample_node_metric(node)` re-evaluates the background function at a node's new position after every smoothing move and every split and updates both `metricMesh` and `metricLog`; on `ValueError` it keeps the previous tensor.

The element mean metric used by the Marcum–Alauzet weight (§4.3) is $\mathbf M_K=\exp\big(\tfrac14\sum_{v\in K}\log\mathbf M_v\big)$.

## 4. Quality measures

### 4.1 Knupp tetrahedron quality

$$Q(K)=C\,\frac{V_0^{2/3}}{\sum_{i=1}^{6}\ell_{\mathbf M,i}^2},\qquad V_0=\sqrt{\min_{j}\det\mathbf M_j}\;\lvert V\rvert,\qquad C=\frac{36}{\sqrt[3]{3}}\approx24.961$$

(Knupp 2001; the transformed-volume form of Michal & Krakos 2012, Eqs. 8–11, whose printed normalisation of Eq. 8 is $48/\sqrt[3]{3}$ with $(V'/2)^{2/3}$; AMAC uses its own constant $C$, chosen so that a regular tetrahedron scores 1, as shown below). $V$ is the Euclidean signed volume (`signed_volume`, $\frac16(\mathbf a-\mathbf d)\cdot[(\mathbf b-\mathbf d)\times(\mathbf c-\mathbf d)]$), $\ell_{\mathbf M,i}$ are the six continuous edge lengths of §2.2, and $j$ runs over the four vertices. Implementation: `src/amac3d/base/kernels.py::_tet_quality_jit`, wrapped by `src/amac3d/numerics/metric.py::tet_quality(a, b, c, d, metrics, dets)`; the constant is `QUALITY_CONSTANT`.

The constant normalises a regular tetrahedron to 1. For edge $a$ and $\mathbf M=\mathbf I$, $V=a^3/(6\sqrt2)$ and $\sum\ell^2=6a^2$, so $Q=C\,(6\sqrt2)^{-2/3}/6=C/(12\cdot3^{2/3})=1$ because $C=36\cdot3^{-1/3}=12\cdot3^{2/3}$.

Returns 0 when $\lvert V\rvert=0$, when $\min_j\det\mathbf M_j\le0$, or when $\sum\ell^2<10^{-15}$.

Departures from the continuous measure:

- The metric volume uses the smallest vertex determinant, not an element-averaged metric.
- The kernel uses $\lvert V\rvert$, so an inverted tet scores the same as its mirror image (checked: a regular tet with two vertices swapped has signed volume $-2.67$ and $Q=1.0$). Inversion is rejected by explicit signed-volume tests in each operator (§6), never by $Q$.

A mean $Q$ above 0.3 is typical of a well-adapted mesh; the study records $Q$ but does not use it as a criterion ([project status](results/project_status.md#study-measures)).

`src/amac3d/records/diagnostics.py::min_element_quality` returns the smallest strictly positive $Q$ over live tets (0.0 when none is positive), excluding exact zeros so that a few degenerate tets do not pull the annealed floor of §7.2 to its minimum.

### 4.2 Triangle quality

$$Q_f=\frac{4}{\sqrt3}\cdot\frac{3A_0}{\sum_{i=1}^{3}\ell_{\mathbf M,i}^2},\qquad A_0=\big(\max(\min_j\det\mathbf M_j,\ 10^{-14})\big)^{1/3}A,$$

with $A$ the Euclidean area (`src/amac3d/numerics/metric.py::face_quality`, `FACE_QUALITY_CONSTANT` $=4/\sqrt3$). An equilateral triangle with $\mathbf M=\mathbf I$ scores 1. Departure: the area factor $(\det\mathbf M)^{1/3}$ is exact only for an isotropic metric. Collapse uses $Q_f$ on boundary faces only, with floor $10^{-8}$ (§6.2).

### 4.3 Marcum–Alauzet edge weight

For tet $K=(\mathbf a,\mathbf b,\mathbf c,\mathbf d)$ with edges $\mathbf e_1=\mathbf b-\mathbf a$, $\mathbf e_2=\mathbf c-\mathbf a$, $\mathbf e_3=\mathbf d-\mathbf a$, $\mathbf e_4=\mathbf c-\mathbf b$, $\mathbf e_5=\mathbf d-\mathbf b$, $\mathbf e_6=\mathbf d-\mathbf c$, and $\langle\mathbf u,\mathbf v\rangle=\mathbf u^{\mathsf T}\mathbf M_K\mathbf v$,

$$W(\mathbf s,\mathbf j,\mathbf k)=\frac{\langle\mathbf s,\mathbf j\rangle\langle\mathbf s,\mathbf k\rangle-\langle\mathbf s,\mathbf s\rangle\langle\mathbf j,\mathbf k\rangle}{\sqrt{\det\mathbf M_K}\;\lvert6V\rvert},\qquad Q_{\text{MA}}(K)=\max W$$

over the six triples $(\mathbf e_1,\mathbf e_2,\mathbf e_3)$, $(\mathbf e_2,\mathbf e_1,\mathbf e_3)$, $(\mathbf e_3,\mathbf e_1,\mathbf e_2)$, $(\mathbf e_4,-\mathbf e_1,\mathbf e_5)$, $(\mathbf e_5,-\mathbf e_1,\mathbf e_4)$, $(\mathbf e_6,-\mathbf e_2,-\mathbf e_4)$ (Marcum & Alauzet 2020, §2.3.2, as cited in `src/amac3d/numerics/metric.py`). Implementation: `src/amac3d/numerics/metric.py::marcum_alauzet_edge_weight(a, b, c, d, metrics, det_mk, mk=None)`; callers that already hold $\mathbf M_K$ pass `mk`.

By the Binet–Cauchy identity the numerator is $-\langle\mathbf s\times\mathbf j,\ \mathbf s\times\mathbf k\rangle_{\mathbf M_K}=-\lVert\mathbf s\times\mathbf j\rVert\lVert\mathbf s\times\mathbf k\rVert\cos\theta_s$, with $\theta_s$ the metric dihedral angle at edge $\mathbf s$, so $W$ rises as a dihedral angle opens towards $180^\circ$. Higher is worse. A regular tet with unit edges and $\mathbf M=\mathbf I$ gives $-\sqrt2/4$; $W$ scales linearly with edge length (edge $2\sqrt2$ gives $-1.0$, checked at `99cc6bd`). $\lvert6V\rvert<10^{-30}$ returns $+\infty$, which the reports exclude. AMAC reports `marcum_alauzet_max` and `marcum_alauzet_mean` per iteration (`src/amac3d/records/diagnostics.py::compute_element_qualities`); no gate uses them.

## 5. The Loseille–Lohner gate

A local operation replaces a cavity. With $q_{\text{old}}$ the worst $Q$ of the affected tets before and $q_{\text{new}}$ the worst after,

$$\text{accept}\iff q_{\text{new}}\ge\frac{q_{\text{old}}}{q_r}\ \wedge\ q_{\text{new}}\ge q_a$$

(`src/amac3d/numerics/metric.py::check_loseille_lohner_gate(q_old, q_new, q_r, q_a)`; Loseille & Löhner 2010). $q_r\ge1$ is the relative tolerance ($q_r=1$ demands no decrease; $q_r=\infty$ disables the relative test) and $q_a$ is the absolute floor.

Per-operator use (values that `src/amac3d/drivers/adapt.py::adapt` passes):

| Operator | $q_{\text{old}}$ / $q_{\text{new}}$ | $q_r$ | $q_a$ |
|---|---|---|---|
| split (C1) | worst $Q$ of the edge shell / worst $Q$ of the $2\lvert\text{shell}\rvert$ sub-tets | $\infty$ | $\min\big(10^{-3},\ \max(0.1\,q_{\text{old}},\ 10^{-8})\big)$ |
| collapse (A2, C1b) | worst $Q$ of the tets of $\operatorname{ball}(p_c)$ outside the shell, before / after substituting $p_o$ | $2.0$ | annealed $q_a$ (§7.2) |
| flat-tet repair (QC-R) | as collapse | $\infty$ | $10^{-8}$ |
| edge swap | $Q$ of the poor tet / worst $Q$ of the new configuration; used only when the dihedral criterion fails (§6.3) | per phase (§7.1) | annealed $q_a$ |
| face swap 2→3 | not used: dihedral criterion only | — | — |
| smooth | not used: the no-worse rule (accept when the ball's worst $Q$ is $\ge q_a$ and exceeds the old worst by more than $-10^{-8}$); `smooth_pass`, `smooth_tet_node` and `smooth_boundary_node` have no `q_r` parameter | — | annealed $q_a$ |

`adapt` keeps the `q_r_smooth_*` values (1.03 after the first smoothing, 1.00 after the last) for the swaps that follow smoothing in B and D (B2, D2).

Splits get a permissive gate because a split must lower local quality to add resolution, and the following collapse, smooth and swap passes repair the sub-tets. The split's relative floor follows Refine (`split_quality_relative = 0.1`, cited in `src/amac3d/operators/split.py::split_quality`): in a shell already below the absolute floor, sub-tets down to $0.1\times$ the existing worst are accepted, otherwise the regions that most need refinement could never be refined. Shells with worst $Q\ge10^{-2}$ keep the $10^{-3}$ floor. Collapse gets a relaxed $q_r=2$ and the strict annealed floor.

## 6. Operator acceptance

The order of checks and their thresholds. Module structure and data flow are in [`architecture.md`](architecture.md).

### 6.1 Split (`src/amac3d/operators/split.py::split_pass`, `_apply_splits`)

1. Candidates: edges with $\ell_{\mathbf M}>\sqrt2$ from `split_candidate_scan_jit` over the active (non-conforming) edge list. Each is re-measured and skipped if no longer above $\sqrt2$.
2. The shell must be complete (`_is_complete_shell`). Ring vertices that appear in only one shell tet mark an open fan, which means the edge lies on the boundary.
3. Split point (`split_edge`): with $l_1=\ell_{\mathbf M_{p_1}}(\mathbf e)$, $l_2=\ell_{\mathbf M_{p_2}}(\mathbf e)$ and $t=l_1/(l_1+l_2)$, the weight of $p_2$ is $w=1-t$ when $0.25<t<0.75$; otherwise $w=1-l_1/\ell_{12}$ if $l_1<l_2$, else $w=l_2/\ell_{12}$, with $\ell_{12}$ the continuous length; $w$ is clipped to $[0.05,0.95]$ and $\mathbf x=(1-w)\mathbf p_1+w\,\mathbf p_2$. Its metric comes from `edge_metric_interpolate`, then from the background field. A boundary edge's point is projected onto its surface or curve (`get_projected_midpoint`).
4. `split_quality`: each sub-tet needs signed volume $\ge10^{-12}$; the gate of §5; no self-intersection (`check_local_intersection`).
5. Sub-edge band (`_split_subedge_ratios_ok`, Refine's `ref_split_edge_ratio`): every edge from the new node to $p_1$, $p_2$ and the ring vertices must have $\ell_{\mathbf M}\in[\ell_{\text{lo}},\ell_{\text{hi}}]$, the band of §7.2. This rejects splits whose sub-edges would be collapsed at once and re-split next iteration.
6. After subdivision, boundary splits run `_new_split_tets_valid` and restore the unprojected point if the projected one fails.

### 6.2 Collapse (`src/amac3d/operators/collapse.py::collapse_pass`, `_apply_collapses`)

Candidates: edges with $\ell_{\mathbf M}<\tau$ from `collapse_candidate_scan_jit` over the full edge list, with $\tau=1/\sqrt2$ in phase A2 and $\tau=0.6$ in phase C1b (§7.1). Candidate nodes are visited in ascending order of their shortest incident short edge; a node whose `nodeAge` exceeds `MAX_COLLAPSE_NODE_AGE` $=20$ is skipped. For each node, its short edges are tried shortest first, and the gates run cheapest first:

1. length re-verify ($\ell_{\mathbf M}\le\tau$);
2. boundary hierarchy (`_normalise_collapse_direction`): the lower-level node dies, $\text{level}(p_c)\le\text{level}(p_o)$; a corner never dies; a surface node may only merge into a node on the same surface (or a ridge/corner whose `cornerPointSurfMap` holds that surface), a ridge node only into the same curve or a corner on it;
3. duplicate cell (`check_duplicate_cell`, Refine `ref_collapse.c`): replacing $p_c$ by $p_o$ in any surviving tet of $\operatorname{ball}(p_c)$ must not produce a sorted 4-tuple that already exists in $\operatorname{ball}(p_o)$, nor a face $\{p_o,x,y\}$ that a live tet of $\operatorname{ball}(p_o)$ outside the shell already owns, unless $\{x,y\}$ lies on a shell tet;
4. edge-length band (`collapse_len_quality`): every new edge from $p_o$ to $p_c$'s former neighbours must lie in $[\ell_{\text{lo}},\ell_{\text{hi}}]$, unless the collapse does not worsen the local extremes: $\ell_{\min}^{\text{new}}\ge\ell_{\min}^{\text{old}}$ and $\ell_{\max}^{\text{new}}\le\ell_{\max}^{\text{old}}$ (the "no-worse" clause, Refine `ref_collapse.c`). Default band without annealing: $[10^{-3},\ \texttt{ALPHA\_LEN}\cdot\texttt{L\_UP}]=[10^{-3},\ 2.8284\sqrt2]\approx[10^{-3},4.0]$;
5. tet quality (`collapse_tet_quality`): every surviving tet needs signed volume $\ge10^{-12}$; boundary faces need $Q_f\ge10^{-8}$; the gate of §5; `check_boundary_crease` rejects a collapse that turns any incident boundary face normal by more than $30^\circ$ ($\hat{\mathbf n}_{\text{old}}\cdot\hat{\mathbf n}_{\text{new}}<0.866$); then the self-intersection check, with $p_o$ re-projected onto its surface or curve for boundary edges. When every node of the surviving tets is interior, positive signed volume suffices and the intersection check is skipped.

A successful collapse resets `nodeAge[p_o]` and clears the removal flags of $p_o$ and its one-ring, so no neighbour collapses again in the same sweep ("1-ring poisoning"). A node none of whose short edges collapsed gets `nodeAge += 1`.

### 6.3 Swap (`src/amac3d/operators/swap.py::local_reconnection`)

`adapt` calls it with `criterion="min-dihedral"` and `max_passes=1`, then cleans dead elements.

1. Thresholds from the mesh's physical (Euclidean) angles, after Freitag (named in `src/amac3d/operators/swap.py`; no full reference in the repository): small dihedral $\min(30^\circ,\ \theta_{\min}+10^\circ)$, large dihedral $\max(150^\circ,\ \theta_{\max}-20^\circ)$, large solid angle $\max(240^\circ,\ \Omega_{\max}-60^\circ)$ (`compute_adaptive_thresholds`).
2. Poor tets: volume $<10^{-12}$, or any threshold violated; processed in decreasing order of $\theta_{\text{small}}-\theta_{\min}(K)$.
3. Edge swaps on each of the tet's six edges, skipping edges whose endpoints are both on the boundary (level $\ge1$). Each candidate configuration must conserve the cavity volume, $\big\lvert\sum\lvert V_{\text{new}}\rvert-\sum\lvert V_{\text{old}}\rvert\big\rvert\le10^{-9}\max(1,\sum\lvert V_{\text{old}}\rvert)$ (`_swap_conserves_volume`), which rejects folded reconnections that per-tet signed volumes miss, and every new tet needs signed volume $>10^{-15}$. The best configuration by the criterion is applied when its worst criterion value beats the poor tet's (Freitag criterion), or else when the metric-quality gate of §5 passes. `perform_edge_swap` also enforces the manifold guard.
4. Face swaps 2→3 on each face when no edge swap succeeded: the two tets must span five vertices, the new edge must not exist, the three new tets must have signed volume $>10^{-15}$, conserve the volume and not duplicate an existing tet, and must beat the poor tet under the criterion.

Criteria: `"min-dihedral"` (default), `"max-dihedral"`, `"max-solid"`, `"volume"`; a tet with signed volume $\le0$ scores $-10^6$.

### 6.4 Smooth (`src/amac3d/operators/smooth.py::smooth_pass`)

Nodes move ridge first (level 2), then surface (level 1), then interior (level 0); corners never move. For a node $c$ with neighbours $n$ and $\ell=\ell_{\mathbf M}(c,n)$, the pliant force (Refine `ref_smooth.c`) is

$$\mathbf F=\sum_n f(\ell)\,\frac{\mathbf p_c-\mathbf p_n}{\ell},\qquad f(\ell)=(1-\ell^4)e^{-\ell^4}+(1-\ell)^2\,[\ell<1],$$

which pushes $c$ away from neighbours closer than unit length and pulls it towards farther ones. The trial position is $\mathbf p_c+\beta\,\alpha\,\mathbf F$ with $\alpha=$ `SMOOTH_ALPHA` $=0.2$ and $\beta\in\{1,\tfrac12,\tfrac14,\tfrac18\}$ (`BACKOFF_TRIES` $=4$), clamped to the domain planes; boundary nodes are re-projected onto their surface or curve. A trial is accepted when the ball's worst $Q$ is $\ge q_a$, exceeds the old worst minus $10^{-8}$, every ball tet keeps signed volume $\ge10^{-12}$, and `check_local_intersection` finds no intersection. An accepted move re-samples the node's metric. After each pass, movable nodes that moved get `nodeAge = 0` and the others `nodeAge += 1`.

The interior sweep has two forms, chosen by mesh size. Below `parallel.SMALL_MESH_NODES` $=2000$ interior nodes, `_smooth_pass_serial` visits interior nodes in index order as above. At or above it, `_smooth_pass_coloured` gives the movable interior nodes a greedy distance-2 colouring; for each colour, `smooth_colour_trials_jit` computes every node's trial (force, backoff, clamp, ball quality, intersection check) in parallel on the current positions, and the accepted trials commit serially in node order through `_commit_if_safe`, which re-checks quality and resamples the metric. No two nodes of a colour lie within two edges, so the trials are independent and the result does not depend on the thread count; it differs from the serial order's result, and is gated against it on quality: conforming fraction within 2 percentage points, mean Q at least the serial mean Q − 0.05, zero flat tets ([gate methodology](reference/gate_methodology.md#gate-bands-by-change)).

## 7. The adaptation loop

### 7.1 ABCD cycle

`src/amac3d/drivers/adapt.py::adapt(grid, iterations, ...)` runs up to `iterations` outer passes, modelled on NASA Refine's `ref_adapt_pass`. Each pass:

| Step | Operation | $q_r$ | Notes |
|---|---|---|---|
| anneal | `_anneal_parameters` (§7.2); `grid.update_active_edges()` | | |
| A1 | swap | 1.05 | if `enable_swap` |
| A2 | collapse to quiescence, $\tau=1/\sqrt2$ | 2.0 | then `cleanDeadElements` |
| A4 | swap | 1.05 | |
| B1 | smooth | none | no `q_r` parameter |
| B2 | swap | 1.03 | |
| re-anneal | `_anneal_parameters`; `update_active_edges()` | | coarsening and smoothing changed the worst $Q$ and the extremes |
| C1 | split | $\infty$ | $q_a$ per §5; clears the active-edge cache |
| C1b | collapse to quiescence, $\tau=0.6$ | 2.0 | then `cleanDeadElements` |
| C2 | swap | 1.01 | |
| D1 | smooth | none | |
| D2 | swap | 1.00 | |
| QC / QC-R | flatness check and flat-tet repair (§7.5) | | |
| output | bridge file, statistics, `IterationRecord` | | |
| stop? | convergence test (§7.3) | | |

Every swap step runs only when `enable_swap` is true, and each swap that changes the mesh is followed by `cleanDeadElements`.

C1b's threshold `POST_SPLIT_COLLAPSE_THRESHOLD` $=0.6$ is below $1/\sqrt2$. The gap is hysteresis: edges in $[0.6,1/\sqrt2)$ that a split just created survive, and smoothing equilibrates them; collapsing them would restart the split→collapse→re-split churn that stalls the conforming fraction (rationale in `src/amac3d/drivers/adapt.py`).

Collapse to quiescence (`_collapse_to_quiescence`): repeat `collapse_pass` until a sweep collapses nothing or fewer than `COLLAPSE_QUIESCENCE_FRACTION` $=2\%$ of the first sweep's count, capped at `collapse_sweeps` (default `MAX_COLLAPSE_SWEEPS` $=30$, a safety cap for a pathological loop). One sweep performs at most one collapse per poisoned one-ring, so extra sweeps recover the deferred collapses. Dead elements are not cleaned between sweeps: `collapse_edge` keeps `ballOfNode` current and the edge and shell queries skip dead tets; `adapt` cleans once after the loop.

### 7.2 Annealed gates and the ratcheting edge band

At the start of each pass and again before phase C, `_anneal_parameters` sets

$$q_a=\max\big(10^{-3},\ \min(0.1,\ Q_{\text{worst}})\big),$$

with $Q_{\text{worst}}$ from `min_element_quality` (§4.1) and the cap `Q_A_CAP` $=0.1$ from Refine (`target_quality`, cited at `ref_adapt.c` in `src/amac3d/drivers/adapt.py`). Without the cap a good mesh would raise its own floor and block legitimate operations.

With $\ell_{\min},\ell_{\max}$ the current extreme metric edge lengths (`compute_edge_lengths`), the post-operation band is

$$\ell_{\text{lo}}=\min\big(\ell_{\min},\tfrac1{\sqrt2}\big),\qquad \ell_{\text{hi}}=\max\big(\ell_{\max},\sqrt2\big),$$

then two Refine easing rules lower $\ell_{\text{lo}}$ so a high lower bound cannot block splits:

$$\ell_{\text{lo}}\leftarrow\begin{cases}\ell_{\text{lo}}\cdot4/\ell_{\text{hi}} & \ell_{\text{hi}}>4\ \wedge\ \ell_{\text{lo}}>0.4\\ \ell_{\text{lo}}\cdot1.4/\ell_{\text{hi}} & 1.6<\ell_{\text{hi}}<3.5\ \wedge\ \ell_{\text{lo}}>0.4\\ \ell_{\text{lo}} & \text{otherwise.}\end{cases}$$

The band is never stricter than the current extremes, so an operation may not worsen them, but the mesh is not held to the ideal band while far from it. As the extremes move towards $[1/\sqrt2,\sqrt2]$ the band tightens with them; this is the "ratchet". Split sub-edges (§6.1, step 5) and collapse edges (§6.2, gate 4) use it.

### 7.3 Convergence termination

`iterations` is a cap. Let $m_i,M_i$ be the minimum and maximum metric edge length after pass $i$, $A_i$ the maximum `nodeAge`, and $N$ the cap. Define

$$s_i=\big(\lvert m_i-m_{i-1}\rvert<0.01\,m_{i-1}\big)\wedge\big(\lvert M_i-M_{i-1}\rvert<0.01\,M_{i-1}\big),\qquad u_i=(A_i<50)\vee(m_i>0.1\wedge M_i<3),$$

$c_i=s_i\wedge u_i$ (false for the first pass and whenever $m_i$ or $M_i$ is 0). The loop stops after pass $i$ when

$$c_i\wedge c_{i-1}\wedge i\ge\min(5,N).$$

Constants: `RATIO_STABLE_TOL` $=0.01$, `MIN_ITERATIONS` $=5$, `MAX_NODE_AGE` $=50$. Two consecutive stable comparisons need three consecutive passes with matching extremes. The age guard keeps the loop running while some node has been stuck for 50 smoothing passes, unless the band is already healthy. The test follows NASA Refine's `ref_adapt_parameter` and `ref_subcommand.c` (cited in `src/amac3d/drivers/adapt.py`). `diagnostics.AdaptationTracker.print_final_report` separately prints advisory warnings (conforming fraction range $<0.005$ over the last three passes, falling mean quality, rising flat-tet count, rising Marcum–Alauzet maximum); they never stop the loop.

### 7.4 Post-split cycle

After C1 splits, C1b collapses edges below 0.6 and C2 swaps. An earlier post-split swap–smooth–swap sequence with an iteration-based taper is no longer part of the cycle.

### 7.5 Flat-tet detection and repair

A live tet is flat when

$$\frac{6\lvert V\rvert}{\max_e\lVert\mathbf e\rVert^2}\le10^{-15}\quad\text{or}\quad\max_e\lVert\mathbf e\rVert^2<10^{-15}$$

(`src/amac3d/records/diagnostics.py::tet_is_flat`). Departure: the ratio has units of length, so the test is not scale-invariant.

Flat tets persist without help: their edges usually conform (no collapse candidate), their degenerate face can be a boundary face (swap does not touch it), and their nodes are often ridge- or corner-constrained (smoothing cannot move them). `src/amac3d/operators/collapse.py::repair_flat_tets` therefore tries, for each flat tet, its six edges in increasing Euclidean length with the metric-length candidate test bypassed and every safety guard kept: the direction rule, `check_duplicate_cell` (the ordinary path's manifold test; `check_link_condition` remains only as the reference that `tests/operators/test_duplicate_cell_condition.py` compares against), `collapse_tet_quality` with $q_r=\infty$ and $q_a=10^{-8}$, and `collapse_len_quality` with the default band $[10^{-3},4.0]$. `adapt` then cleans dead elements, recounts, and reports tets it could not repair.

## 8. Continuous-mesh complexity

The complexity of a metric field is $\mathcal C=\int_\Omega\sqrt{\det\mathbf M(\mathbf x)}\,d\mathbf x$ (Loseille & Alauzet 2011), the node budget the field implies. AMAC evaluates it with vertex quadrature on each tet:

$$\mathcal C\approx\sum_K\lvert K\rvert\cdot\frac14\sum_{v\in K}\sqrt{\det\mathbf M_v},$$

skipping dead tets, vertices with the $-1$ metric sentinel and non-positive determinants (`src/amac3d/records/diagnostics.py::compute_complexity`). Each `IterationRecord` stores `complexity` and `nodes_per_complexity` $=N_{\text{nodes}}/\mathcal C$. The function's docstring states that a metric-conforming mesh has $N/\mathcal C=O(1)$ and that Refine throttles splitting when $N/\mathcal C>3$; AMAC only reports the ratio. Example (checked at `99cc6bd`): the unadapted `cases/cross/input/mesh/cube1241.vol` with the cross metric `cross_1241_s0.1.sol` has $\mathcal C=2243.1$ for 1241 nodes.

## 9. Analytic metric fields

`tools/analytic_metric.py` registers three fields in `METRIC_REGISTRY`; the generator samples one at each node of a `.vol` and writes a `.sol` (procedure: [guide §5](amac_3d_guide.md#5-metric-fields)). Its docstrings attribute the cross and cylinder forms to Loseille & Alauzet.

### 9.1 Cross (`cross`)

$$\alpha_d=a\,\lvert x_d-c_d\rvert,\qquad h_d=\min\big(2^{\alpha_d}h_{\min},\ h_{\max}\big),\qquad \mathbf M=s\cdot\operatorname{diag}\big(h_x^{-2},h_y^{-2},h_z^{-2}\big),\quad d\in\{x,y,z\}.$$

| Parameter | Symbol | Default |
|---|---|---|
| `h_min` | $h_{\min}$ | 0.003125 |
| `h_max` | $h_{\max}$ | 0.0625 |
| `alpha_scale` | $a$ | 40.0 |
| `center_x`, `center_y`, `center_z` | $c_d$ | 0.5, 0.5, 0.5 |
| `scale` | $s$ | 0.1 |

Three planar features $x=c_x$, $y=c_y$, $z=c_z$ each refine the spacing normal to themselves, and the spacing doubles every $1/a$ of distance up to $h_{\max}$. Because $\mathbf M=s\,h^{-2}$, the unit-length spacing along axis $d$ is $h_d/\sqrt s$: at $s=0.1$ the realised spacing is about $3.16\,h_d$, and $s$ acts as a global coarsening factor. The defaults reproduce `cases/cross/input/metric/cross_1241_s0.1.sol` exactly, and the parameter overrides of the sensitivity study reproduced every one of its metric files exactly (maximum relative error 0, checked at `99cc6bd`); `tests/integration/test_cases.py` regenerates every recipe of the case files byte for byte.

### 9.2 Cylinder (`cylinder`)

With $r=\sqrt{x^2+y^2}$, $\theta=\operatorname{atan2}(y,x)$ (the polar angle of $(x,y)$), $c=\cos\theta$, $\sigma=\sin\theta$ and $\alpha=a\,\lvert r_c-r\rvert$:

$$h_1=\min\big(h_{1,b}\,g_1^{\alpha},\ h_{\max}\big),\qquad h_2=\min\big(h_{2,b}\,g_2^{\alpha},\ h_{\max}\big),$$

$$M_{11}=s\big(h_1^{-2}c^2+h_2^{-2}\sigma^2\big),\quad M_{12}=s\big(h_1^{-2}-h_2^{-2}\big)c\sigma,\quad M_{22}=s\big(h_1^{-2}\sigma^2+h_2^{-2}c^2\big),\quad M_{33}=s\,h_z^{-2},\quad M_{13}=M_{23}=0.$$

| Parameter | Symbol | Default |
|---|---|---|
| `h1_base` | $h_{1,b}$ | 0.002 |
| `h1_growth` | $g_1$ | 5.0 |
| `h2_base` | $h_{2,b}$ | 0.05 |
| `h2_growth` | $g_2$ | 2.0 |
| `h_max` | $h_{\max}$ | 0.1 |
| `h_z` | $h_z$ | 0.003125 |
| `alpha_scale` | $a$ | 10.0 |
| `r_center` | $r_c$ | 0.75 |
| `scale` | $s$ | 0.03 |

The feature is the quarter cylinder $r=r_c$, extruded in $z$ with constant $h_z$. The eigenvector carrying the fine spacing $h_1$ is $(c,\sigma,0)=(x,y,0)/r$, the radial direction, everywhere; `tests/integration/test_metric_generator.py` checks it. The generator used $\theta=\operatorname{atan2}(x,y)$ until 2026-11-30, which put $h_1$ along $(y,x)/r$, radial only on the plane $x=y$ ([project status](results/project_status.md#closed-issues)).

Sources: the formula is the quarter cylinder of Marcum & Alauzet (2020, §4.2) with the parameters $h_{1,b}$, $g_1$, $h_{2,b}$, $g_2$, $h_{\max}$, $a$ and $r_c$; AMAC takes $\theta$ as the polar angle $\operatorname{atan2}(y,x)$, which makes $h_1$ radial as Marcum & Alauzet's Fig. 17 shows. Neither source gives a value for $h_z$ or the scale factor; `h_z` $=0.003125$ and `scale` are AMAC's choices (0.1 is the other candidate for `h_z`; the choice is open). Marcum & Alauzet state the domain $[-0.5,0.5]^3$ for all their analytic functions, but the feature radius $r_c=0.75$ lies outside that cube (corner radius 0.707), so their cylinder domain is not determined by the text; AMAC uses the unit cube.

The defaults do not reproduce the July 2026 cylinder metric file `cases/cylinder/input/metric/testMetricCylinder_1241_0.03.sol` used by run `july2026` of `cases/cylinder` ([project status](results/project_status.md#open-issues)). At `39c6f83` (2026-12-08, `validate` on `cube1241.vol`) the maximum relative error is 17.75 in $M_{11}$ and $M_{22}$ and 1.0 in $M_{12}$, with 5036 of 7446 components exact. Measured on 2026-11-26 against the generator of that date ($\theta=\operatorname{atan2}(x,y)$) on `cube1241.vol`: $M_{12}$ agrees to 4.5e-13 absolute (1.5e-15 relative), $M_{13}=M_{23}=0$ and $M_{33}$ agree exactly, and $M_{11}$, $M_{22}$ differ at every node (maximum relative error 0.97; no node matches all six components). The file's values exceed the formula's: on the 578 nodes where the formula gives $h_1=h_2=h_{\max}$, the implied smaller spacing $\sqrt{0.03/\lambda_{\max}}$ is 0.017–0.024 (5th–95th percentile) instead of 0.1. At the cube corners the file holds an eigenvalue $100=0.1^{-2}$ where the formula gives $3=0.03\cdot0.1^{-2}$. Equal $M_{12}$ with larger $M_{11}$ and $M_{22}$ fits an added term on the $xy$ diagonal, for example a size floor; the formula that produced the file is not recorded. The file is therefore the record of the 2026-07-11 driver run only, and the cylinder scaling runs C1–C3 use generator output (`cases/cylinder/input/metric/cyl_1241_s*.sol`).

### 9.3 Uniform (`uniform`)

$\mathbf M=s\,h^{-2}\,\mathbf I$, defaults `h` $=0.1$, `scale` $=1.0$; a test field and a template for new registrations.

No directional variant of the cross metric (per-axis $\alpha$) is registered.

### 9.4 Complexity of the analytic fields

In every field `scale` multiplies the tensor after the clipping by $h_{\max}$, so $\mathbf M$ is linear in $s$ and the complexity ([§8](#8-continuous-mesh-complexity)) is $C(s)=s^{3/2}\,C(1)$. The stored files confirm the linearity: `cross_1241_s0.2.sol` is exactly twice `cross_1241_s0.1.sol`, and `cyl_1241_s0.0478.sol` exactly twice `cyl_1241_s0.0239.sol` (`tests/integration/test_metric_generator.py`).

$C(1)$ over the unit cube, by midpoint quadrature at 400 to 6400 points per axis (2026-11-26; converged to 4 digits; the cross integrand factorises into a cube of a 1D integral, the cylinder into a 2D integral times $1/h_z$):

| Field | $C(1)$ | Note |
|---|---:|---|
| `cross` (defaults) | 40,961.6 | $C(0.1)=1{,}295.3$, $C(0.2)=3{,}663.7$, $C(0.5)=14{,}482.1$ |
| `cylinder`, $h_z=0.003125$ (default) | 350,541 | $C(0.03)=1{,}821.5$ |
| `cylinder`, $h_z=0.1$ | 10,954 | the $z$ resolution sets a factor 32 |

`python -m tools.analytic_metric complexity` computes the same integral for any registered field by 3D midpoint quadrature with Richardson extrapolation ([API](reference/api_reference.md#toolsanalytic_metricpy)); `python -m tools.analytic_metric complexity --metric cross -p scale=1.0` gives 40,955.5 for the cross at $n=200$. A cylinder scale $s_{\text{cyl}}=0.2390\,s_{\text{cross}}$ matches the cross complexity at every scale ($s_{\text{cyl}}=2.409\,s_{\text{cross}}$ with $h_z=0.1$).

## 10. Boundary node classification in the algorithm

Each node has a level: 0 interior (3 degrees of freedom), 1 surface (2, projected with `project_to_surface`), 2 ridge (1, `project_to_curve`), 3 corner (0, never moves); 4 and 5 are reserved. The levels drive three rules used above: the collapse direction (§6.2, gate 2), the smoothing order (§6.4) and the projection of split points (§6.1). The classification itself and the projection dispatch are described in [`architecture.md`](architecture.md).

## 11. Constants

| Constant | Value | Symbol |
|---|---|---|
| split threshold | $\sqrt2$ | `src/amac3d/numerics/metric.py::SPLIT_THRESHOLD` |
| collapse threshold | $1/\sqrt2$ | `src/amac3d/numerics/metric.py::COLLAPSE_THRESHOLD` |
| post-split collapse threshold | 0.6 | `src/amac3d/drivers/adapt.py::POST_SPLIT_COLLAPSE_THRESHOLD` |
| Knupp constant | $36/\sqrt[3]3\approx24.961$ | `src/amac3d/numerics/metric.py::QUALITY_CONSTANT`, `src/amac3d/base/kernels.py::QUALITY_CONSTANT` |
| face constant | $4/\sqrt3$ | `src/amac3d/numerics/metric.py::FACE_QUALITY_CONSTANT` |
| eigenvalue floor | $10^{-300}$ | `src/amac3d/numerics/metric.py::EIG_FLOOR` |
| noise floor | $10^{-15}$ | `NOISE_FLOOR` |
| Taylor switch | $10^{-6}$ | `TAYLOR_THRESHOLD` |
| $q_a$ cap | 0.1 | `src/amac3d/drivers/adapt.py::Q_A_CAP` |
| stability tolerance | 0.01 | `RATIO_STABLE_TOL` |
| minimum passes before stopping | 5 | `MIN_ITERATIONS` |
| node-age guard (termination) | 50 | `MAX_NODE_AGE` |
| node-age cap (collapse candidates) | 20 | `src/amac3d/operators/collapse.py::MAX_COLLAPSE_NODE_AGE` |
| collapse sweep cap | 30 | `MAX_COLLAPSE_SWEEPS` |
| quiescence fraction | 0.02 | `COLLAPSE_QUIESCENCE_FRACTION` |
| default collapse band upper bound | $2.8284\cdot\sqrt2\approx4.0$ | `ALPHA_LEN`, `L_UP` |
| boundary crease limit | $\cos30^\circ=0.866$ | `check_boundary_crease(crease_threshold=0.866)` |
| smoothing step | 0.2, 4 halvings | `SMOOTH_ALPHA`, `BACKOFF_TRIES` |

## 12. References

This table is the project bibliography.

| Key | Contribution | Used in |
|---|---|---|
| Michal & Krakos (2012) | constant-metric edge length (Eq. 3), the transformed-space quality form, edge primitives; their edge-length integral (Eqs. 5–6) differs from AMAC's geometric rule (§2.2) | §1, §2, §4.1; `metric.py`, `split.py`, `collapse.py`, `swap.py` |
| Alauzet (2010) | Log-Euclidean interpolation | §3; `log_metric`, `exp_metric`, `edge_metric_interpolate` |
| Knupp (2001) | algebraic quality, normalisation constants | §4.1, §4.2; `tet_quality`, `face_quality` |
| Loseille & Löhner (2010) | cavity operators, 3-D local remeshing; the acceptance gate | §5; `cavity.py`, `split.py`, `collapse.py` |
| Borouchaki & George (2017) | PN-Triangle Bézier boundary projection | `projection.py` (see architecture) |
| Marcum (1995) | point insertion and local reconnection | §6.1, §6.3; `split.py`, `swap.py` |
| Loseille & Alauzet (2011) | continuous mesh model, complexity | §8; `compute_complexity` |
| NASA Refine (Park et al.) | convergence control, annealed gates, ratcheting band, pliant smoothing, duplicate-cell and no-worse collapse tests | §6, §7; `adapt.py`, `smooth.py`, `collapse.py` |
| Marcum & Alauzet (2020) | element shape and alignment control; edge weight (§2.3.2) | §4; `metric.py` (`marcum_alauzet_edge_weight`) |
| Balan, Park & Anderson, *Adjoint-based anisotropic mesh adaptation for a stabilized finite-element flow solver* | refine's operators (Michal & Krakos split and collapse), node relocation, EGADS geometry access (§II) | §6, §7; the operator acceptance rules, the cycle order and boundary projection |

Cited in code docstrings only: Park (2018) (an alternate continuous-length formula, `src/amac3d/numerics/metric.py`); Freitag (adaptive swap thresholds, `src/amac3d/operators/swap.py`).
