# Setting up a new problem

The practical walkthrough: how to go from "I want to solve X" to a problem
file that runs, checks out, and (optionally) becomes a test. The field-by-field
schema reference is `docs/problem_files.md` — this document is about the
decisions and the pitfalls, in the order you meet them.

## Quick start

The smallest valid problem — a uniform 1D slab, one group, driven by its own
source with cold vacuum faces:

```json
{
 "dimension": 1,
 "mesh": {"n_cells": [1000], "lengths": [1.0]},
 "sn_order": 4,
 "materials": {
  "n_groups": 1,
  "materials": [
   {"id": 0, "name": "slab", "Sigma_t": [2.0], "Sigma_s": [[1.0]], "Source": [1.0]}
  ]
 }
}
```

```
make build_tests
cd tests && ./transportk -problem my_problem.json -ksp_monitor -ksp_converged_reason
```

Everything omitted has a sane default: all faces vacuum with no inflow, no
painted regions, no output. Start from the nearest file in `tests/problems/`
rather than from scratch — the table at the bottom maps features to exemplars.

## The decisions, in order

### 1. Dimension and mesh
`dimension` picks the backend; `mesh.n_cells`/`mesh.lengths` take one entry
per dimension. UBOLT is unitless — the lengths are in whatever unit your cross
sections are per (a materials file may state `length_unit`; UBOLT does not
convert, it just trusts you to be consistent).

#### Structured or unstructured?
`mesh.type` is `"structured"` by default: the DMDA finite-difference backends,
a box of equal cells per axis. `"unstructured"` is the upwind DG backend on a
DMPlex, DG0 by default or linear DG with `"order": 1`, or continuous Galerkin
with `"discretisation": "cg_supg"` (below) (2D and 3D only; schema in `docs/problem_files.md`, "Unstructured
meshes"). Reach for it when the geometry is not a box of boxes:
- **the geometry needs a mesh file** — curved or slanted material interfaces,
  a domain that is not a rectangle, a mesh from Gmsh with its physical groups
  as "Cell Sets" (materials, `regions.cell_sets`) and "Face Sets" (boundary
  conditions, keyed by integer);
- **you want triangles/tets** on a box (`"simplex": true`), e.g. to see how the
  solver behaves on cells whose faces are not axis-aligned.

What it costs: at DG0 it is **first order, like the FD** — one flux per cell,
upwind faces — so it resolves nothing a structured box of the same cell size
would not; on a uniform quad/hex box the two are the same stencil, which is how
it is verified. `"order": 1` makes it **second order** (a linear flux in each
cell) for `dimension + 1` times the unknowns and at most a few more iterations
(PCAIR is built on the element-block-scaled operator, the unstructured default,
without which DG1's multigrid hierarchy stops coarsening) — the choice when accuracy per cell matters more than cost per cell. DG1 takes the
default ghost-flux vacuum treatment only. It carries more per-row bookkeeping (a face list per cell instead
of a fixed stencil). `-precon_dsa` works at DG0 exactly as on the structured
backends (a diffusive box takes the structured count; triangles and tets about the
same), and at DG1 through an interior penalty diffusion operator in the DG1 space
itself (a diffusive quad box 34 -> 6, hexes 32 -> 7; DG0 with DSA takes 5 on both,
through its discretisation-consistent D; the DG1 penalty constant is
`-dsa_mip_penalty`, 4, and rarely worth touching). And reflective faces must be
axis-aligned: a mesh file can only reflect on the straight x/y/z parts of its
boundary.

On 2D quads DG1 has a second basis, `"basis": "q1"`: 4 unknowns a cell instead of 3, and
the one that stays accurate when quads are many mean free paths thick and highly
scattering, where P1 locks. And round boundaries or interfaces can be exact circles
rather than polygons, with `"circles"` and `"refine"` on a coarse quad file. `-precon_dsa`
works on both, and thick scattering needs it (an 8x8 box of 10 mean free paths a cell:
43 -> 15 iterations at `-ksp_gmres_restart 200`); far thicker cells also want the
diffusion solve done better than by default (`docs/dsa.md`, "The inner solve in thick
cells"). Both are in `docs/problem_files.md`, "The Q1 basis" and "Exact circles".

The third choice on an unstructured mesh is `"discretisation": "cg_supg"`:
continuous Galerkin at the vertices with consistent SUPG (Wang's SAAF-tau) -
**second order** with ONE unknown per vertex and ordinate, so on the same mesh
it is the cheapest second-order option (about the vertex count, where DG1 is
`dimension + 1` per cell). It is the one to try when the diffusion limit
matters without paying for DG1: tau becomes `1 / Sigma_t` in thick cells,
which is SAAF's diffusion limit, and `-precon_dsa` works on it (a diffusion
operator on the same vertices: a thick, highly scattering problem takes 5-6
iterations, as its DG0 twin does). The costs: weak boundary conditions only,
`-matfree_removal` and `-precon_ref_shift` refused (the
operator depends on the group through tau), and a flux that is continuous
across material interfaces, so a sharp interface layer is smeared over one
element until the mesh resolves it (a thin/thick interface at a coarse mesh
dips the flux at the interface by about a third at a coarse mesh, verify_cgk
check 6). The thin-cell parameter `mesh.supg_zeta` (default 0.5) is rarely worth
moving: 2 measured slightly worse on the thin/thick slab and no different on the
void slab.

Converting is one line: a structured 2D/3D problem becomes its unstructured
twin by adding `"type": "unstructured"` to `mesh` — the face names are the
same "Face Sets" ids on both backends, the paint boxes are tested at the cell
centroid, and only the output extension changes (`.vtu`).

### 2. Angles
`sn_order` is the SN order N, always positive and even. How many ordinates that
is, is the quadrature's business and differs by dimension: N in 1D, N(N+2)/2 in
2D, N(N+2) in 3D, so S4 is 4, 12 and 24 ordinates. A 3D set has twice the
ordinates of the same-order 2D set — 2D folds the xi > 0 half over, 3D has
nothing to fold — which is why the order, not the count, is what a problem file
names: S4 means the same angular resolution in all three.

Which orders exist also differs by dimension. **1D takes any even order**: it is
the N point Gauss-Legendre rule on [-1, 1] and the quadrature generates it by
Newton at `create` time, so nothing is tabulated and there is no upper bound.
**2D and 3D take the even orders 2 to 18**, the level-symmetric (LQn) sets,
whose constants come from a generated table (`src/sn_lqn_table.py` emits
`src/sn_lqn_table.hpp`; regenerate it, never edit it). S18 is where that family
stops, and the generator finds that out rather than being told: it walks the
orders upwards and stops at the first one whose weights are not all positive,
which is S20. A negative weight is the family running out, not something to work
around — a higher order needs a different family (a product or Gauss-Chebyshev
set), which UBOLT does not have. An order outside the range fails in the
quadrature's `create` and the message says which range it missed.

Beyond S4 the level-symmetric weights are **not equal within a set** — they are
constant on the permutation classes of a direction's level indices, three
distinct values at S8 and up to ten at S18. Nothing in the solver assumes
otherwise, and `tests/problems/box_s8_reflect_coarse.json` is the recipe that
keeps it that way.

### 3. Materials
Three ways to fill `"materials"`:
- **Inline** (`{"n_groups": ..., "materials": [...]}`): right for small,
  self-contained problems — one file tells the whole story.
- **By path** (`"materials": "materials/my.json"`, relative to the problem
  file's directory): right when several problems share a material set — the
  values live once.
- **A materials file from another code by path**: loads as-is; the fission
  fields and bookkeeping are ignored (see the reference for the exact list).
  Add a `Source` array per material if you need an external source — a
  k-eigenvalue code's format typically has none, so such a file is sourceless
  and the problem has to be driven by a face's `inflow` instead.

Rules the loader enforces: ids dense `0..n-1` (they ARE the device-table
indices), every array sized by `n_groups`. Conventions it cannot check for
you:
- `Sigma_t` INCLUDES the scattering — the removal the operator assembles is
  `Sigma_t`, and the within-group scatter `Sigma_s[g][g]` comes back on the
  lhs matrix-free. A material with `Sigma_s[g][g] > Sigma_t[g]` is
  net-multiplying and probably a typo.
- Groups are ordered high energy (0) to low, and `Sigma_s` is `[from][to]`:
  row `g` is everything scattering OUT of `g`. Anything below the diagonal is
  upscatter: the driver then repeats the sweep over the thermal groups (from
  the first group anything upscatters into) as an outer iteration until their
  scalar flux settles (`-outer_rtol`, `-outer_max_it`, `-outer_inner_gamma`; `-outer_store moments`
  keeps only each group's scalar flux and current between sweeps instead of its angular
  flux, not on CG-SUPG). Without it one sweep is exact.
- A group whose `Sigma_t` equals its `Sigma_s[g][g]` has scattering ratio
  exactly 1 (no absorption). Fine with a vacuum face to leak through; singular
  if every face is reflective (see step 5).
- `Source` is isotropic and angle-integrated: each ordinate receives
  `Source / sum_weights`. To reproduce a per-angle rhs value of `q` on every
  ordinate, set `Source = q * sum_weights` — 2q in 1D, 4*pi*q in 2D and 3D
  alike (both cover the full sphere; the 1D single-group test files carry
  `Source 2.0` for exactly this reason).
- A VOID is `Sigma_t = 0` with a zero `Sigma_s` row (and usually no
  `Source`). The transport streams straight through it, and `-precon_dsa`
  keeps void cells in its diffusion correction with a free-flight diffusion
  coefficient (`L / 3`, `L` the voids' mean chord), so the correction couples
  the regions a void separates; `-dsa_void_bridge 0` masks them out instead (a
  face into the void is then a Marshak face for its neighbour). Either way a
  void region keeps the rest of a diffusive problem accelerated. `-precon_ref_shift`
  takes voids as well, including a material that is void in some groups only.

### 4. Regions
No `regions` = the background material everywhere. Otherwise paint shapes
(`interval` in 1D, `box` in 2D and 3D - four or six numbers as the dimension
says) over `regions.background` in list order,
later entries winning, membership by cell CENTRE — so a region boundary that
falls exactly on a cell face owns the cells whose centres it covers, and a
region thinner than a cell can own nothing. Reference materials by `id` or by
`name`; names read better in files with more than two materials. Boxes may
overlap freely — the last one listed owns the overlap
(`box_30_overlap.json`/`cube_10_overlap.json` pin that).

"Zero source except HERE" is said without a negative-space shape: make the
sourceless material the background and paint the small source region over it
(see `box_60_cold.json`). Don't spend a material on a background you then
paint over everywhere — the background is whatever `regions.background` names,
material 0 by default.

### 5. Boundary conditions and inflow
Unset faces are vacuum and COLD: nothing comes in, so a problem with no
`boundary_conditions` block is driven by its source regions alone — that is
the cold-problem pattern, and it needs no knob. `reflect` mirrors the outgoing
flux back in. Mind the face names in 3D: `bottom`/`top` are the **z** faces
there (PETSc's box convention), not y as in 2D — the y faces are
`front`/`back`.

To drive a problem through a face instead, give that face the object form:

```json
"boundary_conditions": {"left": {"type": "vacuum", "inflow": 1.0}}
```

`inflow` is per face, and it is an **isotropic angle-integrated strength**,
the same convention a material's `Source` uses — the backend divides by the
quadrature's measure, so `1.0` means the same physics in 1D, 2D and 3D. A bare
`"vacuum"` string is shorthand for inflow 0.

Add a `window` to drive only part of a face. `box_crooked_pipe.json` is the
worked example: the benchmark's pipe mouth is the strip of the left boundary
with `2 <= y <= 3`, and driving the whole face instead would push radiation
into the wall material (nearly pure scattering) and change what the benchmark
measures.

```json
"left": {"type": "vacuum", "inflow": 1.0, "window": [2.0, 3.0]}
```

The window is one `[lo, hi]` pair per tangential axis of the face, ascending
global-axis order, membership by boundary-cell centre and inclusive at both
ends — the same rule `regions.paint` follows, so a window and a paint box
agree about which cells they cover. A 1D face is a point and takes no window.

How the inflow enters is the top-level `vacuum_treatment`, and the default
(`"ghost_flux"`, the usual upwind face flux) is the right choice for a new
problem. `"dirichlet_cell"` pins the boundary cell to the inflow instead — the
default before Sep 2026, so it is what an older problem's published numbers
were computed with. See `problem_files.md`, "Vacuum treatment".

The one trap: **all faces reflective + scattering ratio 1 anywhere is
singular** (the constants are in the operator's kernel). Keep a vacuum face,
or give every group absorption. The multigroup corollary: the LAST group
always has ratio 1 in a pure-downscatter recipe with `Sigma_s[g][g] =
Sigma_t[g]`, so keep a vacuum face in that case regardless of the other
groups.

### 6. Output
`output.flux_vtk` writes the scalar flux (`.vts`/`.vtr`, or `.vtu` on an
unstructured mesh) when the solve
converges; `-flux_vtk` on the command line overrides it, which is the better
habit — keep files that are test recipes output-free (a test run leaves
nothing behind) and opt in from the command line when you want to look:

```
./transportk -problem problems/box_50_absorber.json -flux_vtk flux.vts
```

Multigroup writes `flux_g0.vts`, `flux_g1.vts`, ...

`scalar_flux` is the solution itself: one value per cell on the structured and DG0
backends, the P1 or Q1 function inside each cell at DG1 (neighbouring cells do not
share points, so you see the jumps), values at the vertices on CG. Run ParaView's
"Clean to Grid" on a DG1 file before a stream tracer or anything else that needs one
value per point.

Each file also carries the two group-dependent inputs that produced that
flux, as fields on the same mesh: `sigma_t` and `source`, both per cell,
straight out of what the regions painted. So the file says what was solved —
which is what you actually want when checking a new problem, since the fastest
way to see that a region landed where you meant it is to look at `sigma_t` and
`source` rather than to infer it from the flux. `source` is the isotropic
strength as the file writes it, NOT the `source / sum_weights` share
`UboltFillSource` puts on each ordinate.

## Values that must survive the round trip

The file is read back as C doubles. Powers of two and their short sums (0.25,
0.5, 2.5, ...) are exact as written; anything else, write with 17 significant
digits (`%.17g`) so it parses back to the identical double. This only matters
when bitwise reproducibility matters — pinned residual histories, baseline
captures — but that is exactly when it matters completely.

## Checking a new problem

- **Typos**: the problem file is strict — any unknown key errors with the
  file and key named. So a misspelled optional key cannot silently default.
- **Infinite medium**: if the problem is (or can be reduced to) uniform
  all-reflect with absorption, run it with `-check_inf_medium -ksp_rtol 1e-12`
  — the solution is checked against the exact per-group constant to 1e-9,
  which validates the whole chain from file to solve with no discretisation
  error in the way.
- **Painting identity**: to check a region setup, duplicate the background
  material under new ids, paint the regions with the copies, and diff the
  `-ksp_monitor` history against the unpainted file — it must be bitwise
  identical (`box_50_identity.json` is this as a permanent test).
- **Eyeball**: `-flux_vtk` and look. An absorber should dent the flux; a
  source region should glow. The `sigma_t` and `source` fields in the same
  file are the direct check that the regions landed where the file says.

## Turning it into a test

See "Adding a test problem" in `docs/dev/testing.md`: commit the file under
`tests/problems/` with a `"_comment"` saying what it pins, add the recipe
line with `-ksp_max_it` pinned to the observed count, and keep output flags
out of the recipe. Pin the count your local opt arch measures, exactly;
if a CI arch then needs one more, CI goes red and the pin takes the max over
the arches (the CI-arch rule in `docs/dev/testing.md`).

## Exemplars in tests/problems/

| you want | start from |
|---|---|
| 1D single group, uniform | `slab_st2.json` (+ `materials/slab_st2.json` for the path form) |
| 1D multigroup with downscatter | `slab_mg4_t05.json` |
| Painted 1D region | `slab_mg4_t05_dense.json` |
| 2D uniform box | `box_50_st2.json` |
| 2D with reflective faces | `box_50_reflect_lb.json` |
| Infinite-medium check setup | `slab_inf_medium.json`, `box_50_inf_medium.json` |
| Heterogeneous 2D (absorber block, by-name reference) | `box_50_absorber.json` |
| Cold problem driven by a source region | `box_60_cold.json` (2D), `cube_10_cold.json` (3D) |
| Overlapping paint boxes (later paint wins) | `box_30_overlap.json` (2D), `cube_10_overlap.json` (3D) |
| S4 angular resolution | `box_30_s4_st2.json` (2D), `cube_10_s4_st2.json` (3D) |
| A higher order, with unequal quadrature weights | `box_s8_reflect_coarse.json` (2D) |
| 3D uniform cube | `cube_10_st2.json` |
| 3D with reflective faces (three-face corner) | `cube_10_reflect_3faces.json` |
| Heterogeneous 3D (absorber block) | `cube_10_absorber.json` |
| 3D multigroup | `cube_10_mg4_t05.json` |
| Unstructured twin of a structured box (one added line) | `plex_box_50_st2.json` (2D), `plex_cube_10_st2.json` (3D) |
| Unstructured triangles / tets on a box | `plex_tri_30_st2.json` (2D), `plex_tet_6_st2.json` (3D) |
| Unstructured mesh file, Cell Sets materials, integer-keyed BCs | `plex_square_msh.json` (+ `../meshes/square_2x2_tri.msh`) |
| A void region in a diffusive problem (DSA void bridging / masking) | `box_void_channel.json` (2D), `slab_void_gap.json` (1D), `cube_void_duct.json` (3D), `plex_box_void_channel.json` / `_dg1.json` (plex) |
| Exact circles, as a wall or a material interface | `plex_annulus_q1.json`, `plex_disc_p1.json` |
| Thick scattering on the Q1 basis (run with `-precon_dsa`) | `plex_box_thick_q1.json`, `plex_annulus_thick_q1.json` (exact circles) |
| A thin or void disc in a thick scatterer, its edge an exact circle | `plex_disc_thick_dg0.json`, `plex_disc_void_q1.json` |
| CG-SUPG twin of an unstructured problem (one more line in `mesh`) | `cg_box_50_st2.json` (and every `cg_*.json` beside its `plex_*` twin) |
| A quasi-1D slab on the unstructured backend (a 1-cell strip, reflective y faces) | `cg_slab_saaf_ls_void.json`, `cg_slab_thin_thick.json` |
| Multigroup voids, one void in every group and one in the top group only (`-precon_ref_shift`) | `slab_decades4_void.json` (1D, the every-group void only), `box_decades4_void.json` (2D), `plex_decades4_void.json` (plex) |
