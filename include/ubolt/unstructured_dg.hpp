#ifndef UBOLT_UNSTRUCTURED_DG_HPP
#define UBOLT_UNSTRUCTURED_DG_HPP

#include "ubolt/types.hpp"
#include "ubolt/plex_discretisation.hpp"
#include "ubolt/phase_space.hpp"
#include "ubolt/sn_quadrature.hpp"
#include "ubolt/bc_spec.hpp"
#include <vector>

// The linear space DG order 1 uses on a cell: P is 1, x, y (, z), on any cell
// shape; Q is the bilinear 1, u, v, uv in the cell's own coordinates, on 2D
// quads. P's three functions cannot match a quad's four corner values, so it
// loses the limit of optically thick quads, which Q keeps
enum class DGBasis { P, Q };

// Upwind discontinuous Galerkin on a DMPlex, 2D or 3D, any cell shape, at
// order 0 (DG0, one spatial dof per cell, the default) or 1 (DG1, linear,
// dimension + 1 dofs per cell). The long form - the Dirichlet-cell corner
// rules and the (V A)^T = P (V A) P derivation - is docs/architecture.md
//
// DG0: the cell-integrated balance divided by the cell volume, upwind flux on
// every face: with s_f = Omega_a . nA_f (outward area-weighted normal),
//   sum_{s_f > 0} (s_f / V_c) psi(c) + sum_{s_f < 0} (s_f / V_c) psi(c'(f)) + ...
// On a uniform quad/hex box that is the structured upwind FD stencil to
// rounding (verify_plexk checks it matrix for matrix). Rows are
// cell * n_angles + angle. Slots: n_faces(c) + 1 per row, one per face in CONE
// order then the diagonal LAST, through Discretisation::set_pattern; a face
// slot is live only on an interior INFLOW face (s_f < 0), -1 otherwise
//
// Boundary conditions. Under GHOST_FLUX (the default) there are no BC rows: a
// vacuum inflow face's slot is nulled and |s_f| / V_c times its per-angle
// inflow, windowed by the face CENTROID, goes to BoundaryInfo::ghost_inflow_d;
// a reflective inflow face's slot points at the angle mirrored over that
// face's own axis in the same cell. Under DIRICHLET_CELL (DG0 only) an inflow
// row is Dirichlet if any inflow boundary face is vacuum (the winner is the
// lowest dominant normal axis, then the lowest face point), else identity
// minus the partner mirrored over every inflow axis. A reflective face must be
// AXIS-ALIGNED (PETSC_ERR_SUP otherwise), and a BCSpec label no boundary face
// carries is an error
//
// DG1: a MODAL basis per cell, phi_0 = 1 and phi_1..dim linear, orthonormal in
// (1/V) int_c phi_i phi_j (so the mass matrix is the identity and removal,
// scatter and source stay per node). Rows (cell, basis, angle), angle fastest,
// ps.n_basis = dimension + 1. Row (c, i, a) is the weak form tested with phi_i
// over V_c:
//   -(Omega . grad phi_i) psi_(c,0) + sum_f (Omega . n_f) (1/V) int_f psi^up phi_i
//   + sigma_t psi_(c,i) - (scatter of node (c, i)) = q delta_i0
// psi^up: this cell's trace on an outflow face, the neighbour's on an interior
// inflow face, the mirrored angle's trace in this cell on a reflective inflow
// face, the prescribed inflow on a vacuum one - ghost-flux only
// (DIRICHLET_CELL is PETSC_ERR_SUP) and no BC rows. Slots: n_basis per face in
// cone order, then this cell's own n_basis LAST (the diagonal is own slot i).
// Face integrals are exact: moments come from a fan of simplices (planar
// faces). The scalar flux a caller reads per cell is the basis-0 node, the
// cell AVERAGE
//
// Quadrature geometry (uses_quadrature()): a mesh with circles
// (PlexMeshSpec::circles, exactly curved cells, either order) or the Q basis.
// Same rows, slots, ghost-flux-only rule and orthonormal modal basis as DG1,
// but every integral is a Gauss rule through the cell's exact map, and the
// upwind choice is made at each face point, not once per face: Omega . n can
// change sign along an arc, and then BOTH cells' face slots are live and the
// two cells feed each other. The same points serve both sides, so the scheme
// conserves exactly and a constant is exact to the rule's accuracy. The
// streaming term is StreamingTermDGQuadrature; a reflective face must still be
// straight and axis-aligned
//
// Under ghost-flux the volume-weighted operator satisfies (V A)^T = P (V A) P
// (P swaps Omega and -Omega; volume_host() is V), at both orders
//
// Construction is two-stage, because the MESH decides the global cell count:
// create_mesh, then PhaseSpace::create off n_global_cells(), then create
class PETSC_VISIBILITY_PUBLIC UnstructuredDG : public PlexDiscretisation {
public:
   // Stage 1: build and distribute the mesh - face adjacency with a one-cell
   // overlap (the face neighbours, all the upwind flux reads)
   PetscErrorCode create_mesh(MPI_Comm comm, const PlexMeshSpec &mesh);
   PetscInt n_global_cells() const { return n_global_cells_; }

   // Integrate by quadrature even where the affine closed forms apply (2D quads
   // only): the same P1 operator to rounding, which is how verify_curvedk
   // checks one against the other. Before create()
   void force_quadrature() { force_quadrature_ = PETSC_TRUE; }

   // Stage 2: the layout, geometry, BC classification and COO pattern, at DG
   // order 0 or 1. Fills ps.local_cells and ps.n_basis. ps.n_cells must equal
   // n_global_cells(), and the quadrature's dimension the mesh's
   PetscErrorCode create(PhaseSpace &ps, const AngularQuadrature &quad, const BCSpec &bcs = BCSpec(), \
      PetscInt order = 0, DGBasis basis = DGBasis::P);

   PetscInt order() const { return order_; }
   PetscInt n_basis() const { return n_basis_; }
   DGBasis basis() const { return basis_; }
   // Whether the geometry below is the quadrature kind - see the top comment
   PetscBool uses_quadrature() const { return quadrature_; }

   // Device geometry the streaming term reads. All FLAT rank-1 views:
   //  omega_d:            3 * n_angles, (a * 3 + d); xi = 0 in 2D
   //  cell_face_offset_d: local_cells + 1, CSR over the faces of each local cell
   //                      (in cone order, the order of the row's face slots)
   //  face_nA_d:          3 * n_cell_faces, outward area-weighted normal per
   //                      (cell, face), z = 0 in 2D
   //  inv_volume_d:       local_cells
   const PetscScalarKokkosView &omega_d() const { return omega_d_; }
   const PetscIntKokkosView &cell_face_offset_d() const { return cell_face_offset_d_; }
   const PetscScalarKokkosView &face_nA_d() const { return face_nA_d_; }
   const PetscScalarKokkosView &inv_volume_d() const { return inv_volume_d_; }
   // DG1 only (empty at order 0), flat like the rest, nb = n_basis():
   //  face_own_d:  n_cell_faces * nb * nb, ((k * nb + i) * nb + j) for face
   //               slot k: (1 / (V_c A_f)) int_f phi_i^c phi_j^c
   //  face_up_d:   the same shape: (1 / (V_c A_f)) int_f phi_i^c phi_j^up, the
   //               upwind basis being the neighbour's across an interior face,
   //               this cell's own across a reflective one (the mirrored angle
   //               is in the column, not here), zero on a vacuum face
   //  basis_grad_d: local_cells * nb * 3, ((c * nb + i) * 3 + d), grad phi_i
   //               (zero for i = 0; z = 0 in 2D)
   const PetscScalarKokkosView &face_own_d() const { return face_own_d_; }
   const PetscScalarKokkosView &face_up_d() const { return face_up_d_; }
   const PetscScalarKokkosView &basis_grad_d() const { return basis_grad_d_; }
   // Quadrature geometry only (empty otherwise; face_own_d and face_up_d are
   // then empty instead), flat, nq = n_face_quad(), point q of face slot k:
   //  face_quad_n_d:   ((k * nq + q) * 3 + d), weight * outward normal / V_c
   //  face_quad_own_d: ((k * nq + q) * nb + i), phi_i of this cell there
   //  face_quad_up_d:  the same, of the cell upwind across the face: the
   //                   neighbour, this cell on a reflective face, 0 on a vacuum one
   //  volume_grad_d:   (((c * nb + i) * nb + j) * 3 + d), (1/V) int grad phi_i phi_j
   PetscInt n_face_quad() const { return n_face_quad_; }
   const PetscScalarKokkosView &face_quad_n_d() const { return face_quad_n_d_; }
   const PetscScalarKokkosView &face_quad_own_d() const { return face_quad_own_d_; }
   const PetscScalarKokkosView &face_quad_up_d() const { return face_quad_up_d_; }
   const PetscScalarKokkosView &volume_grad_d() const { return volume_grad_d_; }
   const std::vector<PetscScalar> &face_quad_n_host() const { return face_quad_n_h_; }
   const std::vector<PetscScalar> &face_quad_own_host() const { return face_quad_own_h_; }
   const std::vector<PetscScalar> &face_quad_up_host() const { return face_quad_up_h_; }
   // The points themselves, ((k * nq + q) * 2 + d)
   const std::vector<PetscReal> &face_quad_x_host() const { return face_quad_x_h_; }
   // Local cell k's volume rule: points (2 per), weights (summing to the cell's
   // area) and basis values (n_basis per). Evaluated on demand, host only
   PetscErrorCode cell_quadrature(PetscInt k, std::vector<PetscReal> &x, std::vector<PetscReal> &w, \
      std::vector<PetscReal> &value) const;
   // Every local cell as a VTK cell with points of its own, for output: its VTK
   // type, where its points start (local_cells + 1 entries), the points (3 per)
   // and the basis there (n_basis per), so a field sum_i u(c, i) phi_i is shown
   // as it is, jumps between cells included. An affine cell has its vertices; a
   // quadrature-geometry one 9 points of its exact map (VTK's biquadratic quad:
   // an arc edge is a parabola through three points ON the circle). Host only
   PetscErrorCode output_cells(std::vector<PetscInt> &type, std::vector<PetscInt> &offset, std::vector<PetscReal> &x, \
      std::vector<PetscReal> &value) const;
   // What a diffusion operator needs beyond the above (DSAPrecon's interior
   // penalty form), evaluated on demand, host only:
   //  stiffness:   ((c * nb + i) * nb + j), (1/V) int grad phi_i . grad phi_j
   //  face_dn_own: ((k * nq + q) * nb + i), grad phi_i . n of this cell at the
   //               face point, n the unit normal there, out of this cell
   //  face_dn_up:  the same n, the NEIGHBOUR's gradients (an overlap ghost's
   //               too), zero on a boundary face
   //  face_height: 2 per slot, (own, neighbour): each centroid's distance to
   //               the face's tangent line, averaged over the face. On a
   //               straight face face_distance_host(); over a cell's own faces
   //               height * length always sums to twice the volume
   PetscErrorCode gradient_quadrature(std::vector<PetscReal> &stiffness, std::vector<PetscReal> &face_dn_own, \
      std::vector<PetscReal> &face_dn_up, std::vector<PetscReal> &face_height) const;

   // Cell centroids, 3 * local_cells flat (z = 0 in 2D), and the cell volumes
   // (areas in 2D). At DG1 both come from the fan the basis is built on (the
   // FVM numbers, to rounding, on any cell with planar faces)
   const std::vector<PetscReal> &centroid_host() const { return centroid_h_; }
   const std::vector<PetscReal> &volume_host() const { return volume_h_; }

   // The host-side face data, per (cell, face) slot of the same CSR as
   // cell_face_offset_d (what DSAPrecon's diffusion operator is built from):
   //  face_nA_host:            3 per slot, as face_nA_d
   //  face_neighbour_row_host: the neighbour's GLOBAL row base, (global cell) *
   //                           rows_per_cell, or -1 on a boundary face
   //  face_label_host:         a boundary face's "Face Sets" value, -1 if
   //                           unlabelled or interior
   //  face_distance_host:      2 per slot, (own, neighbour): each centroid's
   //                           distance to the face's plane along its normal,
   //                           the neighbour's 0 on a boundary face. Taken from
   //                           the FVM centroids at both orders
   const std::vector<PetscInt> &cell_face_offset_host() const { return cell_face_offset_h_; }
   const std::vector<PetscScalar> &face_nA_host() const { return face_nA_h_; }
   const std::vector<PetscInt> &face_neighbour_row_host() const { return face_neighbour_row_h_; }
   const std::vector<PetscInt> &face_label_host() const { return face_label_h_; }
   const std::vector<PetscReal> &face_distance_host() const { return face_distance_h_; }
   // DG1 only (empty at order 0), host copies of the device face matrices and
   // gradients above in the same flat layouts, plus
   //  face_neighbour_grad_host: n_cell_faces * nb * 3, ((k * nb + j) * 3 + d),
   //                            grad phi_j of the NEIGHBOUR across interior face
   //                            slot k (an overlap ghost's too), zero on a
   //                            boundary face
   // (what DSAPrecon's DG1 interior penalty operator is built from)
   const std::vector<PetscScalar> &face_own_host() const { return face_own_h_; }
   const std::vector<PetscScalar> &face_up_host() const { return face_up_h_; }
   const std::vector<PetscScalar> &basis_grad_host() const { return basis_grad_h_; }
   const std::vector<PetscScalar> &face_neighbour_grad_host() const { return face_nb_grad_h_; }

   // Local cell k is the k-th OWNED cell in DMPlex point order - the order the
   // layout check asserts the global numbering follows. This is its point
   const std::vector<PetscInt> &cell_point_host() const { return paint_point_; }

   // DG1: the gradient of the scalar flux in each owned cell (its cell mean on
   // the Q basis, whose gradient varies), axis by axis -
   // grad[d](c) = sum_i phi(c, i) grad phi_i[d], phi the angular integral of
   // psi per node. With the cell average (basis 0) and the centroid it is the
   // whole linear solution: phi(x) = average + grad . (x - x_c). Output-time
   // only: allocates a scratch and dimension() views sized local_cells. Errors
   // at order 0
   PetscErrorCode scalar_flux_gradient(Vec psi, const AngularQuadrature &quad, \
      std::vector<PetscScalarKokkosView> &grad) const;
   // The same from a scalar flux already integrated, (local_nodes, 1) - what
   // GroupTransfer::scalar_flux caches, so the moments store writes the slope
   // without an angular flux. scalar_flux_gradient is this after the integral
   PetscErrorCode scalar_flux_gradient_from_phi(const PetscScalar2DKokkosView &phi_d, \
      std::vector<PetscScalarKokkosView> &grad) const;

private:
   // The most basis functions a quadrature-geometry cell has (Q1 in 2D)
   static constexpr PetscInt MAX_NB = 4;

   // src/unstructured_dg_quadk.kokkos.cxx, mesh cell m = point - c_start_
   PetscErrorCode locate_patch_cells(PetscInt refine);
   PetscErrorCode straight_patches();
   PetscErrorCode build_quadrature_geometry(const BCSpec &bcs, PetscBool *failed, char *message, size_t len);
   PetscErrorCode edge_ends(PetscInt m, const PetscInt ends[2], PetscReal uv[2][2]) const;
   void map_cell(PetscInt m, const PetscReal uv[2], PetscReal x[2], PetscReal xu[2], PetscReal xv[2]) const;
   void raw_basis(PetscInt m, const PetscReal uv[2], const PetscReal x[2], const PetscReal xu[2], const PetscReal xv[2], \
      PetscReal value[], PetscReal grad[][2]) const;
   void eval_basis(PetscInt m, const PetscReal uv[2], PetscReal x[2], PetscReal xu[2], PetscReal xv[2], \
      PetscReal value[], PetscReal grad[][2]) const;

   // DG1: the modal basis on every cell of the local mesh (overlap ghosts
   // included - a face matrix reads its neighbour's basis), the fan volumes and
   // centroids of the owned cells, and the per-(cell, face) face matrices. A
   // non-planar face is recorded in failed/message (see RecordFailure)
   PetscErrorCode build_dg1_geometry(std::vector<PetscScalar> &face_own, std::vector<PetscScalar> &face_up, \
      std::vector<PetscScalar> &basis_grad, std::vector<PetscReal> &face_basis_value, const BCSpec &bcs, \
      PetscBool *failed, char *message, size_t len);

   PetscInt order_ = 0;
   DGBasis basis_ = DGBasis::P;
   PetscBool quadrature_ = PETSC_FALSE;
   PetscBool force_quadrature_ = PETSC_FALSE;
   PetscInt n_basis_ = 1;
   PetscInt n_global_cells_ = 0;

   // Host geometry and the per-(cell, face) boundary data (see the accessors)
   std::vector<PetscReal> centroid_h_;
   std::vector<PetscReal> volume_h_;
   std::vector<PetscInt> cell_face_offset_h_;
   std::vector<PetscScalar> face_nA_h_;
   std::vector<PetscInt> face_neighbour_row_h_;
   std::vector<PetscInt> face_label_h_;
   std::vector<PetscReal> face_distance_h_;
   // DG1 only
   std::vector<PetscScalar> face_own_h_;
   std::vector<PetscScalar> face_up_h_;
   std::vector<PetscScalar> basis_grad_h_;
   std::vector<PetscScalar> face_nb_grad_h_;

   // Quadrature geometry only. Each mesh cell (ghosts included) is the square
   // cell_lo_ + [0, cell_h_]^2 of patch cell_patch_; cell_vertex_ is its vertex
   // points anticlockwise from (u, v) = (0, 0)
   std::vector<PatchMap2D> patches_;
   std::vector<PetscInt> cell_patch_;
   std::vector<PetscReal> cell_lo_;
   PetscReal cell_h_ = 1.0;
   std::vector<PetscInt> cell_vertex_;
   // The basis: raw function j's coefficient in phi_i, and the centroids
   std::vector<PetscReal> cell_coef_;
   std::vector<PetscReal> cell_centre_;
   // Points per direction, and the rule on [0, 1]
   PetscInt n_face_quad_ = 0;
   std::vector<PetscReal> quad_x_;
   std::vector<PetscReal> quad_w_;
   std::vector<PetscScalar> face_quad_n_h_;
   std::vector<PetscScalar> face_quad_own_h_;
   std::vector<PetscScalar> face_quad_up_h_;
   std::vector<PetscReal> face_quad_x_h_;
   std::vector<PetscScalar> volume_grad_h_;
   PetscScalarKokkosView face_quad_n_d_;
   PetscScalarKokkosView face_quad_own_d_;
   PetscScalarKokkosView face_quad_up_d_;
   PetscScalarKokkosView volume_grad_d_;

   PetscScalarKokkosView omega_d_;
   PetscIntKokkosView cell_face_offset_d_;
   PetscScalarKokkosView face_nA_d_;
   PetscScalarKokkosView inv_volume_d_;
   PetscScalarKokkosView face_own_d_;
   PetscScalarKokkosView face_up_d_;
   PetscScalarKokkosView basis_grad_d_;
};

#endif
