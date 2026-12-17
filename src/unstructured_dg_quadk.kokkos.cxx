#include "ubolt/unstructured_dg.hpp"
#include "plex_commonk.hpp"
#include <petscdmplex.h>
#include <petscdt.h>

// The half of UnstructuredDG that integrates by quadrature through a cell map:
// exactly curved cells (PlexMeshSpec::circles) and the Q1 basis. 2D quads only.
// The affine half, whose face integrals are closed form, is
// unstructured_dgk.kokkos.cxx

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Find each fine cell in its patch and move the mesh's vertices onto the exact
// geometry
//
// Uniform refinement of a straight-sided quad bisects its bilinear map's
// parameters, so a vertex pulled back through that map is on the grid of
// spacing 2^-refine; rounding to it removes the round-off of the inversion, and
// the cell is then an exact square of its patch's parameter space
PetscErrorCode UnstructuredDG::locate_patch_cells(PetscInt refine)
{
   DMLabel label = NULL;
   PetscSection csec = NULL;
   Vec coords_vec = NULL, moved = NULL;
   const PetscScalar *coords = nullptr;
   PetscScalar *moved_a = nullptr;
   const PetscInt n_mesh_cells = c_end_ - c_start_;
   const PetscReal n_grid = PetscPowRealInt(2.0, refine);

   PetscFunctionBeginUser;

   PetscCall(DMGetLabel(dm_, "ubolt_patch", &label));
   PetscCheck(label, comm_, PETSC_ERR_PLIB, "the patch label did not survive refinement and distribution");
   PetscCall(DMGetCoordinateSection(dm_, &csec));
   PetscCall(DMGetCoordinatesLocal(dm_, &coords_vec));
   PetscCall(VecDuplicate(coords_vec, &moved));
   PetscCall(VecCopy(coords_vec, moved));
   PetscCall(VecGetArrayRead(coords_vec, &coords));
   PetscCall(VecGetArray(moved, &moved_a));

   cell_patch_.resize(n_mesh_cells);
   cell_lo_.resize(2 * n_mesh_cells);
   cell_vertex_.resize(4 * n_mesh_cells);
   cell_h_ = 1.0 / n_grid;
   for (PetscInt m = 0; m < n_mesh_cells; m++) {
      PetscInt patch = -1, grid[4][2], lo[2];
      PetscReal x[4][2];
      PetscInt vertex[4];
      PetscCall(DMLabelGetValue(label, c_start_ + m, &patch));
      PetscCheck(patch >= 0 && patch < (PetscInt)patches_.size(), PETSC_COMM_SELF, PETSC_ERR_PLIB, "cell %" \
         PetscInt_FMT " has no patch", c_start_ + m);
      PetscCall(QuadVertices(dm_, csec, coords, c_start_ + m, vertex, x));
      for (PetscInt k = 0; k < 4; k++) {
         PetscReal st[2];
         PetscCall(patches_[patch].bilinear_inverse(x[k], st));
         for (PetscInt d = 0; d < 2; d++) {
            grid[k][d] = (PetscInt)PetscFloorReal(st[d] * n_grid + 0.5);
            PetscCheck(PetscAbsReal(st[d] * n_grid - (PetscReal)grid[k][d]) < 1e-3, PETSC_COMM_SELF, PETSC_ERR_PLIB, \
               "a refined vertex is not on its patch's parameter grid");
            lo[d] = (k == 0) ? grid[k][d] : PetscMin(lo[d], grid[k][d]);
         }
      }
      cell_patch_[m] = patch;
      for (PetscInt d = 0; d < 2; d++) cell_lo_[2 * m + d] = (PetscReal)lo[d] / n_grid;
      // Vertices in the cell's own (u, v) order, whatever order its cone has
      for (PetscInt k = 0; k < 4; k++) cell_vertex_[4 * m + k] = -1;
      for (PetscInt k = 0; k < 4; k++) {
         static const PetscInt corner_of[2][2] = {{0, 3}, {1, 2}};
         const PetscInt u = grid[k][0] - lo[0], v = grid[k][1] - lo[1];
         PetscCheck(u >= 0 && u <= 1 && v >= 0 && v <= 1 && cell_vertex_[4 * m + corner_of[u][v]] < 0, \
            PETSC_COMM_SELF, PETSC_ERR_PLIB, "a refined cell is not a square of its patch's parameter grid");
         cell_vertex_[4 * m + corner_of[u][v]] = vertex[k];
         PetscReal xp[2], ds[2], dt[2];
         PetscInt off = 0;
         patches_[patch].evaluate((PetscReal)grid[k][0] / n_grid, (PetscReal)grid[k][1] / n_grid, xp, ds, dt);
         PetscCall(PetscSectionGetOffset(csec, vertex[k], &off));
         for (PetscInt d = 0; d < 2; d++) moved_a[off + d] = xp[d];
      }
   }

   PetscCall(VecRestoreArray(moved, &moved_a));
   PetscCall(VecRestoreArrayRead(coords_vec, &coords));
   // Drops the old global coordinates too, so everything downstream (the
   // centroids painting reads, the .vtu) sees the moved vertices
   PetscCall(DMSetCoordinatesLocal(dm_, moved));
   PetscCall(VecDestroy(&moved));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Without circles every cell is its own straight-sided patch
PetscErrorCode UnstructuredDG::straight_patches()
{
   PetscSection csec = NULL;
   Vec coords_vec = NULL;
   const PetscScalar *coords = nullptr;
   const PetscInt n_mesh_cells = c_end_ - c_start_;

   PetscFunctionBeginUser;

   PetscCall(DMGetCoordinateSection(dm_, &csec));
   PetscCall(DMGetCoordinatesLocal(dm_, &coords_vec));
   PetscCall(VecGetArrayRead(coords_vec, &coords));
   patches_.resize(n_mesh_cells);
   cell_patch_.resize(n_mesh_cells);
   cell_lo_.assign(2 * n_mesh_cells, 0.0);
   cell_vertex_.resize(4 * n_mesh_cells);
   cell_h_ = 1.0;
   for (PetscInt m = 0; m < n_mesh_cells; m++) {
      const MeshCircle *const none[4] = {nullptr, nullptr, nullptr, nullptr};
      PetscReal x[4][2];
      PetscCall(QuadVertices(dm_, csec, coords, c_start_ + m, &cell_vertex_[4 * m], x));
      PetscCall(patches_[m].create(x, none));
      cell_patch_[m] = m;
   }
   PetscCall(VecRestoreArrayRead(coords_vec, &coords));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The exact cell map, from the cell's own (u, v) in [0, 1]^2
void UnstructuredDG::map_cell(PetscInt m, const PetscReal uv[2], PetscReal x[2], PetscReal xu[2], PetscReal xv[2]) const
{
   patches_[cell_patch_[m]].evaluate(cell_lo_[2 * m] + cell_h_ * uv[0], cell_lo_[2 * m + 1] + cell_h_ * uv[1], x, xu, xv);
   for (PetscInt d = 0; d < 2; d++) {
      xu[d] *= cell_h_;
      xv[d] *= cell_h_;
   }
}

// The functions the basis is orthonormalised from, and their gradients in x:
// 1, then x - x_c, y - y_c (P1) or U, V, UV on U = 2u - 1, V = 2v - 1 (Q1)
void UnstructuredDG::raw_basis(PetscInt m, const PetscReal uv[2], const PetscReal x[2], const PetscReal xu[2], \
   const PetscReal xv[2], PetscReal value[], PetscReal grad[][2]) const
{
   value[0] = 1.0;
   grad[0][0] = grad[0][1] = 0.0;
   if (n_basis_ == 1) return;
   if (basis_ == DGBasis::P) {
      for (PetscInt d = 0; d < 2; d++) {
         value[1 + d] = x[d] - cell_centre_[2 * m + d];
         grad[1 + d][0] = (d == 0) ? 1.0 : 0.0;
         grad[1 + d][1] = (d == 1) ? 1.0 : 0.0;
      }
      return;
   }
   const PetscReal U = 2.0 * uv[0] - 1.0, V = 2.0 * uv[1] - 1.0, det = xu[0] * xv[1] - xu[1] * xv[0];
   const PetscReal du[3] = {2.0, 0.0, 2.0 * V}, dv[3] = {0.0, 2.0, 2.0 * U};
   value[1] = U;
   value[2] = V;
   value[3] = U * V;
   for (PetscInt i = 0; i < 3; i++) {
      grad[1 + i][0] = (du[i] * xv[1] - dv[i] * xu[1]) / det;
      grad[1 + i][1] = (dv[i] * xu[0] - du[i] * xv[0]) / det;
   }
}

// The orthonormal basis: the lower triangular combination in cell_coef_
void UnstructuredDG::eval_basis(PetscInt m, const PetscReal uv[2], PetscReal x[2], PetscReal xu[2], PetscReal xv[2], \
   PetscReal value[], PetscReal grad[][2]) const
{
   PetscReal raw[MAX_NB], raw_grad[MAX_NB][2];
   const PetscInt nb = n_basis_;

   map_cell(m, uv, x, xu, xv);
   raw_basis(m, uv, x, xu, xv, raw, raw_grad);
   for (PetscInt i = 0; i < nb; i++) {
      const PetscReal *L = &cell_coef_[(m * nb + i) * nb];
      value[i] = grad[i][0] = grad[i][1] = 0.0;
      for (PetscInt j = 0; j <= i; j++) {
         value[i] += L[j] * raw[j];
         for (PetscInt d = 0; d < 2; d++) grad[i][d] += L[j] * raw_grad[j][d];
      }
   }
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Everything the quadrature streaming term reads, host then device. Overwrites
// volume_h_ and centroid_h_ with the curved cells' own. Rank-local trouble goes
// through failed / message (see RecordFailure)
PetscErrorCode UnstructuredDG::build_quadrature_geometry(const BCSpec &bcs, PetscBool *failed, char *message, size_t len)
{
   const PetscInt nb = n_basis_, nq = n_face_quad_;
   const PetscInt local_cells = (PetscInt)paint_point_.size();
   const PetscInt n_mesh_cells = c_end_ - c_start_;
   const PetscInt n_cell_faces = cell_face_offset_h_[local_cells];

   PetscFunctionBeginUser;

   quad_x_.resize(nq);
   quad_w_.resize(nq);
   PetscCall(PetscDTGaussQuadrature(nq, 0.0, 1.0, quad_x_.data(), quad_w_.data()));

   // Per cell of the LOCAL mesh, since a face matrix reads its neighbour's
   // basis: volume, centroid, and the Cholesky inverse that orthonormalises the
   // raw functions in (1 / V) int_c. Lower triangular with function 0 the
   // constant, so basis 0 is 1 and its coefficient the cell average
   std::vector<PetscReal> volume(n_mesh_cells, 0.0);
   cell_centre_.assign(2 * n_mesh_cells, 0.0);
   cell_coef_.assign(n_mesh_cells * nb * nb, 0.0);
   for (PetscInt m = 0; m < n_mesh_cells && !*failed; m++) {
      PetscReal mass[MAX_NB][MAX_NB] = {{0.0}}, L[MAX_NB][MAX_NB] = {{0.0}}, x[2], xu[2], xv[2];
      for (PetscInt pass = 0; pass < 2; pass++) {
         // Volume and centroid first: the P1 functions are about the centroid
         for (PetscInt q = 0; q < nq * nq; q++) {
            const PetscReal uv[2] = {quad_x_[q / nq], quad_x_[q % nq]};
            map_cell(m, uv, x, xu, xv);
            const PetscReal det = xu[0] * xv[1] - xu[1] * xv[0], w = quad_w_[q / nq] * quad_w_[q % nq] * det;
            if (!(det > 0.0)) {
               PetscCall(RecordFailure(failed, message, len, "cell %" PetscInt_FMT " is folded over near (%g, %g) - " \
                  "the coarse mesh is too coarse or too skewed next to the circle", c_start_ + m, (double)x[0], (double)x[1]));
               break;
            }
            if (pass == 0) {
               volume[m] += w;
               for (PetscInt d = 0; d < 2; d++) cell_centre_[2 * m + d] += w * x[d];
               continue;
            }
            PetscReal raw[MAX_NB], grad[MAX_NB][2];
            raw_basis(m, uv, x, xu, xv, raw, grad);
            for (PetscInt i = 0; i < nb; i++) {
               for (PetscInt j = 0; j <= i; j++) mass[i][j] += w * raw[i] * raw[j] / volume[m];
            }
         }
         if (*failed) break;
         if (pass == 0) {
            for (PetscInt d = 0; d < 2; d++) cell_centre_[2 * m + d] /= volume[m];
         }
      }
      if (*failed) break;

      for (PetscInt i = 0; i < nb; i++) {
         for (PetscInt j = 0; j <= i; j++) {
            PetscReal sum = mass[i][j];
            for (PetscInt k = 0; k < j; k++) sum -= L[i][k] * L[j][k];
            if (i == j) {
               if (!(sum > 0.0)) PetscCall(RecordFailure(failed, message, len, "cell %" PetscInt_FMT " has a " \
                  "degenerate basis", c_start_ + m));
               L[i][i] = PetscSqrtReal(sum);
            } else L[i][j] = sum / L[j][j];
         }
      }
      for (PetscInt col = 0; col < nb; col++) {
         for (PetscInt i = col; i < nb; i++) {
            PetscReal sum = (i == col) ? 1.0 : 0.0;
            for (PetscInt k = col; k < i; k++) sum -= L[i][k] * cell_coef_[(m * nb + k) * nb + col];
            cell_coef_[(m * nb + i) * nb + col] = sum / L[i][i];
         }
      }
   }

   face_quad_n_h_.assign(n_cell_faces * nq * 3, 0.0);
   face_quad_own_h_.assign(n_cell_faces * nq * nb, 0.0);
   face_quad_up_h_.assign(n_cell_faces * nq * nb, 0.0);
   face_quad_x_h_.assign(n_cell_faces * nq * 2, 0.0);
   volume_grad_h_.assign(local_cells * nb * nb * 3, 0.0);
   basis_grad_h_.assign(local_cells * nb * 3, 0.0);

   for (PetscInt k = 0; k < local_cells && !*failed; k++) {

      const PetscInt c = paint_point_[k], m = c - c_start_;
      const PetscReal vol = volume[m];
      volume_h_[k] = vol;
      for (PetscInt d = 0; d < 2; d++) centroid_h_[3 * k + d] = cell_centre_[2 * m + d];

      // (1 / V) int grad phi_i phi_j
      for (PetscInt q = 0; q < nq * nq; q++) {
         const PetscReal uv[2] = {quad_x_[q / nq], quad_x_[q % nq]};
         PetscReal x[2], xu[2], xv[2], value[MAX_NB], grad[MAX_NB][2];
         eval_basis(m, uv, x, xu, xv, value, grad);
         const PetscReal w = quad_w_[q / nq] * quad_w_[q % nq] * (xu[0] * xv[1] - xu[1] * xv[0]) / vol;
         for (PetscInt i = 0; i < nb; i++) {
            for (PetscInt j = 0; j < nb; j++) {
               for (PetscInt d = 0; d < 2; d++) volume_grad_h_[((k * nb + i) * nb + j) * 3 + d] += w * grad[i][d] * value[j];
            }
         }
      }
      // Against basis 0 that is the cell mean of grad phi_i, what the output
      // slope is made of (and all there is of it at P1)
      for (PetscInt i = 0; i < nb; i++) {
         for (PetscInt d = 0; d < 3; d++) basis_grad_h_[(k * nb + i) * 3 + d] = volume_grad_h_[(k * nb + i) * nb * 3 + d];
      }

      const PetscInt *cone = nullptr;
      PetscCall(DMPlexGetCone(dm_, c, &cone));
      for (PetscInt kf = cell_face_offset_h_[k]; kf < cell_face_offset_h_[k + 1]; kf++) {

         const PetscInt f = cone[kf - cell_face_offset_h_[k]];
         const PetscInt *ends = nullptr, *support = nullptr;
         PetscInt n_support = 0;
         PetscReal own_end[2][2], up_end[2][2];
         PetscCall(DMPlexGetCone(dm_, f, &ends));
         PetscCall(DMPlexGetSupportSize(dm_, f, &n_support));
         PetscCall(DMPlexGetSupport(dm_, f, &support));
         const PetscInt up = (n_support == 2) ? ((support[0] == c) ? support[1] : support[0]) - c_start_ : -1;
         const PetscBool reflect = (PetscBool)(up < 0 && bcs.type(face_label_h_[kf]) == BCType::REFLECT);
         // Both cells walk the edge from its first vertex to its second, so
         // quadrature point q is the same physical point in each
         PetscCall(edge_ends(m, ends, own_end));
         if (up >= 0) PetscCall(edge_ends(up, ends, up_end));

         for (PetscInt q = 0; q < nq; q++) {
            const PetscInt kq = kf * nq + q;
            PetscReal uv[2], du[2], x[2], xu[2], xv[2], value[MAX_NB], grad[MAX_NB][2];
            for (PetscInt d = 0; d < 2; d++) {
               du[d] = own_end[1][d] - own_end[0][d];
               uv[d] = own_end[0][d] + quad_x_[q] * du[d];
            }
            eval_basis(m, uv, x, xu, xv, value, grad);
            const PetscReal tangent[2] = {xu[0] * du[0] + xv[0] * du[1], xu[1] * du[0] + xv[1] * du[1]};
            // Out of the cell is the side the OTHER parameter leaves by
            const PetscInt side = (du[0] == 0.0) ? 0 : 1;
            const PetscReal *across = (side == 0) ? xu : xv;
            PetscReal sign = (own_end[0][side] > 0.5) ? 1.0 : -1.0;
            if (tangent[1] * across[0] - tangent[0] * across[1] < 0.0) sign = -sign;
            const PetscReal n[2] = {sign * tangent[1], -sign * tangent[0]};
            const PetscReal size = PetscSqrtReal(n[0] * n[0] + n[1] * n[1]);
            for (PetscInt d = 0; d < 2; d++) {
               face_quad_n_h_[3 * kq + d] = quad_w_[q] * n[d] / vol;
               face_quad_x_h_[2 * kq + d] = x[d];
            }
            for (PetscInt i = 0; i < nb; i++) face_quad_own_h_[kq * nb + i] = value[i];

            // The mirror of an ordinate in a curved wall is not an ordinate:
            // the chord being axis-aligned is not enough
            if (reflect && PetscMin(PetscAbsReal(n[0]), PetscAbsReal(n[1])) > 1e-8 * size) PetscCall(RecordFailure(failed, \
               message, len, "face %" PetscInt_FMT " is reflective but curved or not axis-aligned", f));
            if (reflect) {
               for (PetscInt i = 0; i < nb; i++) face_quad_up_h_[kq * nb + i] = value[i];
            }
            if (up < 0) continue;

            PetscReal uv_up[2], x_up[2];
            for (PetscInt d = 0; d < 2; d++) uv_up[d] = up_end[0][d] + quad_x_[q] * (up_end[1][d] - up_end[0][d]);
            eval_basis(up, uv_up, x_up, xu, xv, value, grad);
            for (PetscInt i = 0; i < nb; i++) face_quad_up_h_[kq * nb + i] = value[i];
            if (PetscAbsReal(x_up[0] - x[0]) + PetscAbsReal(x_up[1] - x[1]) > 1e-9 * size) PetscCall(RecordFailure(failed, \
               message, len, "the two cells of face %" PetscInt_FMT " disagree about its shape", f));
         }
      }
   }
   PetscCall(CollectiveFailure(comm_, *failed, message));

   // Device copies, flat like the affine geometry's
   auto exec = PetscGetKokkosExecutionSpace();
   auto upload = [&](const char *name, std::vector<PetscScalar> &host, PetscScalarKokkosView &view) {
      view = PetscScalarKokkosView(name, host.size());
      Kokkos::deep_copy(exec, view, PetscScalarKokkosViewHostUnmanaged(host.data(), host.size()));
   };
   upload("face_quad_n_d", face_quad_n_h_, face_quad_n_d_);
   upload("face_quad_own_d", face_quad_own_h_, face_quad_own_d_);
   upload("face_quad_up_d", face_quad_up_h_, face_quad_up_d_);
   upload("volume_grad_d", volume_grad_h_, volume_grad_d_);
   upload("basis_grad_d", basis_grad_h_, basis_grad_d_);
   // The host copies are members, but nothing says the caller will not move on
   exec.fence();

   PetscFunctionReturn(PETSC_SUCCESS);
}

// (u, v) of an edge's two end vertices in mesh cell m
PetscErrorCode UnstructuredDG::edge_ends(PetscInt m, const PetscInt ends[2], PetscReal uv[2][2]) const
{
   static const PetscReal corner[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};

   PetscFunctionBeginUser;

   for (PetscInt e = 0; e < 2; e++) {
      PetscInt found = -1;
      for (PetscInt k = 0; k < 4; k++) {
         if (cell_vertex_[4 * m + k] == ends[e]) found = k;
      }
      PetscCheck(found >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "a face's vertex is not one of its cell's");
      for (PetscInt d = 0; d < 2; d++) uv[e][d] = corner[found][d];
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PetscErrorCode UnstructuredDG::cell_quadrature(PetscInt k, std::vector<PetscReal> &x, std::vector<PetscReal> &w, \
   std::vector<PetscReal> &value) const
{
   PetscFunctionBeginUser;

   PetscCheck(quadrature_, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "only circles or the Q1 basis have a cell " \
      "quadrature");
   const PetscInt nb = n_basis_, nq = n_face_quad_, m = paint_point_[k] - c_start_;
   x.resize(2 * nq * nq);
   w.resize(nq * nq);
   value.resize(nq * nq * nb);
   for (PetscInt q = 0; q < nq * nq; q++) {
      const PetscReal uv[2] = {quad_x_[q / nq], quad_x_[q % nq]};
      PetscReal xu[2], xv[2], grad[MAX_NB][2];
      eval_basis(m, uv, &x[2 * q], xu, xv, &value[q * nb], grad);
      w[q] = quad_w_[q / nq] * quad_w_[q % nq] * (xu[0] * xv[1] - xu[1] * xv[0]);
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The points and normals are build_quadrature_geometry's; only the gradients
// are new, so the walk along each edge has to match its walk
PetscErrorCode UnstructuredDG::gradient_quadrature(std::vector<PetscReal> &stiffness, \
   std::vector<PetscReal> &face_dn_own, std::vector<PetscReal> &face_dn_up, std::vector<PetscReal> &face_height) const
{
   const PetscInt nb = n_basis_, nq = n_face_quad_;
   const PetscInt local_cells = (PetscInt)paint_point_.size();

   PetscFunctionBeginUser;

   PetscCheck(quadrature_, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONGSTATE, "only circles or the Q1 basis have a gradient " \
      "quadrature");
   const PetscInt n_cell_faces = cell_face_offset_h_[local_cells];
   stiffness.assign(local_cells * nb * nb, 0.0);
   face_dn_own.assign(n_cell_faces * nq * nb, 0.0);
   face_dn_up.assign(n_cell_faces * nq * nb, 0.0);
   face_height.assign(2 * n_cell_faces, 0.0);

   for (PetscInt k = 0; k < local_cells; k++) {

      const PetscInt c = paint_point_[k], m = c - c_start_;
      PetscReal x[2], xu[2], xv[2], value[MAX_NB], grad[MAX_NB][2];

      for (PetscInt q = 0; q < nq * nq; q++) {
         const PetscReal uv[2] = {quad_x_[q / nq], quad_x_[q % nq]};
         eval_basis(m, uv, x, xu, xv, value, grad);
         const PetscReal w = quad_w_[q / nq] * quad_w_[q % nq] * (xu[0] * xv[1] - xu[1] * xv[0]) / volume_h_[k];
         for (PetscInt i = 0; i < nb; i++) {
            for (PetscInt j = 0; j < nb; j++) {
               stiffness[(k * nb + i) * nb + j] += w * (grad[i][0] * grad[j][0] + grad[i][1] * grad[j][1]);
            }
         }
      }

      const PetscInt *cone = nullptr;
      PetscCall(DMPlexGetCone(dm_, c, &cone));
      for (PetscInt kf = cell_face_offset_h_[k]; kf < cell_face_offset_h_[k + 1]; kf++) {

         const PetscInt f = cone[kf - cell_face_offset_h_[k]];
         const PetscInt *ends = nullptr, *support = nullptr;
         PetscInt n_support = 0;
         PetscReal length = 0.0;
         PetscCall(DMPlexGetCone(dm_, f, &ends));
         PetscCall(DMPlexGetSupportSize(dm_, f, &n_support));
         PetscCall(DMPlexGetSupport(dm_, f, &support));
         const PetscInt up = (n_support == 2) ? ((support[0] == c) ? support[1] : support[0]) - c_start_ : -1;

         // This cell, then the neighbour if there is one
         for (PetscInt side = 0; side < (up >= 0 ? 2 : 1); side++) {
            const PetscInt s = (side == 0) ? m : up;
            std::vector<PetscReal> &dn = (side == 0) ? face_dn_own : face_dn_up;
            PetscReal end[2][2];
            PetscCall(edge_ends(s, ends, end));
            for (PetscInt q = 0; q < nq; q++) {
               const PetscInt kq = kf * nq + q;
               PetscReal uv[2], n[2];
               for (PetscInt d = 0; d < 2; d++) {
                  uv[d] = end[0][d] + quad_x_[q] * (end[1][d] - end[0][d]);
                  n[d] = PetscRealPart(face_quad_n_h_[3 * kq + d]);
               }
               const PetscReal size = PetscSqrtReal(n[0] * n[0] + n[1] * n[1]);
               eval_basis(s, uv, x, xu, xv, value, grad);
               for (PetscInt i = 0; i < nb; i++) dn[kq * nb + i] = (grad[i][0] * n[0] + grad[i][1] * n[1]) / size;
               if (side == 0) length += size;
               for (PetscInt d = 0; d < 2; d++) {
                  face_height[2 * kf + side] += (side == 0 ? 1.0 : -1.0) * n[d] * (x[d] - cell_centre_[2 * s + d]);
               }
            }
            face_height[2 * kf + side] /= length;
         }
      }
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}
