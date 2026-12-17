// Verification for UnstructuredDG's quadrature geometry: exactly curved cells
// (PlexMeshSpec::circles) and the Q1 basis, with StreamingTermDGQuadrature
//
// Every check fails the process, and every one runs serially and in parallel:
//
//  1. Exact geometry: on the annulus and the disc-in-a-square mesh, at every
//     refinement, the cell areas sum to the true areas (the disc's own through
//     its "Cell Sets" label), every boundary face point is on its circle, and
//     every cell's outward normals close
//  2. The affine backend's P1 operator again: on a box, the quadrature
//     geometry gives StreamingTermDG1's matrix and inflow rhs to rounding,
//     reflective faces included
//  3. (V A)^T = P (V A) P on curved cells, both bases and DG0, with faces
//     whose two cells feed each other in the matrix (and some are there)
//  4. Exactness through a solve: a constant (every basis) and a linear field
//     (P1, whose functions are linear in x on a curved cell too), with the
//     inflow and source a general function's. The constant also through the
//     library's own rhs
//  5. Order: a smooth solution on the annulus converges at second order in L2
//     with either linear basis, and first order at DG0
//  6. Optically thick quads: a pure scatterer with cells hundreds of mean free
//     paths across, against the diffusion solution, on a box and the annulus.
//     Q1 has the limit (its error is the mesh's), P1 does not (its solution
//     collapses towards zero as sigma grows), and the check pins both
//  7. The DSA's diffusion operator (DSAPrecon) on this geometry: on a box the
//     affine backend's matrix to rounding, P1 and DG0; on curved cells
//     symmetric, with a constant (every basis) and a linear field (P1, and Q1
//     on the box) leaving only absorption on the interior cells' rows; and Q1
//     on the annulus, whose functions hold no linear field, gives the
//     continuous bilinear form of two smooth functions at second order
//  8. The .vtu holds the discrete solution itself, read back from the file: a
//     linear field at every point (P1 on the affine backend in 2D and 3D, on
//     circles, and Q1 on a box), Q1 on the annulus at second order, DG0 as cell
//     data; each cell once, its points in VTK's order, the circle's on it. The
//     structured backends' .vts and .vtr: every cell's value in its own place
//  9. Error paths: circles no edge lies on, the Q basis on triangles, a
//     reflective arc, the affine streaming term on quadrature geometry, a cell
//     with three nearly half-circle edges, and files that cannot be written
//
// Run from tests/ (the meshes are read from meshes/):
// make build_tests && ./verify_curvedk

#include "ubolt/ubolt.hpp"
#include "petsc_kokkos.hpp"
#include <petscksp.h>
#include <petscdmda.h>
#include <petscdmplex.h>
#include "pflare.h"
#include <unistd.h>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

enum class MeshKind { ANNULUS, DISC, BOX };

static PlexMeshSpec MakeMesh(MeshKind kind, PetscInt refine)
{
   PlexMeshSpec mesh;
   mesh.dimension = 2;
   mesh.refine = refine;
   if (kind == MeshKind::ANNULUS) {
      mesh.file = "meshes/annulus_quad.msh";
      mesh.circles.resize(2);
      mesh.circles[0].radius = 1.0;
      mesh.circles[1].radius = 2.0;
   } else if (kind == MeshKind::DISC) {
      mesh.file = "meshes/disc_in_square_quad.msh";
      mesh.circles.resize(1);
      mesh.circles[0].centre[0] = mesh.circles[0].centre[1] = 1.0;
      mesh.circles[0].radius = 0.5;
   } else {
      mesh.n_cells[0] = 5;
      mesh.n_cells[1] = 4;
      mesh.lengths[0] = 1.0;
      mesh.lengths[1] = 1.3;
   }
   return mesh;
}

static const char *BasisName(PetscInt order, DGBasis basis)
{
   return order == 0 ? "DG0" : (basis == DGBasis::Q ? "Q1" : "P1");
}

static PetscErrorCode Report(PetscBool pass, PetscBool *ok, const char *text, PetscReal value, PetscReal tol)
{
   PetscFunctionBeginUser;
   if (!pass) *ok = PETSC_FALSE;
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "  %s: %.3e (tol %.1e)%s\n", text, (double)value, (double)tol, \
      pass ? "" : " FAILED"));
   PetscFunctionReturn(PETSC_SUCCESS);
}

// The backend, its streaming term and a removal + scatter of one material
struct Problem {
   SNQuadrature2D quad;
   PhaseSpace ps;
   UnstructuredDG disc;
   StreamingTermDGQuadrature streaming;
   StreamingTermDG1 streaming_affine;
   GroupXSections xs;
   RemovalTerm removal;
   ScatteringTerm scattering;
   TransportOperator op;
   MaterialSpec mats;
   PetscIntKokkosView mat_id_d;

   PetscErrorCode create(const PlexMeshSpec &mesh, const BCSpec &bcs, PetscInt sn_order, PetscInt order, DGBasis basis, \
      PetscScalar sigma_t, PetscScalar sigma_s, PetscScalar source, PetscBool force = PETSC_FALSE)
   {
      PetscFunctionBeginUser;
      PetscCall(quad.create(sn_order));
      PetscCall(disc.create_mesh(PETSC_COMM_WORLD, mesh));
      PetscCall(ps.create(PETSC_COMM_WORLD, disc.n_global_cells(), quad.n_angles()));
      if (force) disc.force_quadrature();
      PetscCall(disc.create(ps, quad, bcs, order, basis));
      PetscCall(mats.create(1, 1));
      PetscCall(mats.set_sigma_t(0, 0, sigma_t));
      PetscCall(mats.set_sigma_s(0, 0, 0, sigma_s));
      PetscCall(mats.set_source(0, 0, source));
      mat_id_d = PetscIntKokkosView("mat_id_d", ps.local_cells);
      PetscCall(xs.create(ps));
      PetscCall(xs.set_from_materials(mats, mat_id_d));
      PetscCall(removal.create(ps, disc, xs.sigma_t(0)));
      PetscCall(scattering.create(ps, disc, quad, xs.sigma_s(0, 0)));
      PetscCall(op.create(disc));
      if (disc.uses_quadrature()) {
         PetscCall(streaming.create(ps, disc));
         PetscCall(op.add_term(&streaming));
      } else {
         PetscCall(streaming_affine.create(ps, disc));
         PetscCall(op.add_term(&streaming_affine));
      }
      PetscCall(op.add_term(&removal));
      PetscCall(op.add_term(&scattering));
      PetscCall(op.assemble());
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   PetscErrorCode library_rhs(Vec b)
   {
      PetscFunctionBeginUser;
      PetscCall(VecSet(b, 0.0));
      PetscCall(UboltFillInflow(disc.boundary_info(), b));
      PetscCall(UboltFillSource(ps, disc.boundary_info(), quad, mats, mat_id_d, 0, b));
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   PetscErrorCode solve(Vec b, Vec x, PetscReal rtol, PetscBool *ok, PetscInt *its = nullptr)
   {
      TransportSolver solver;
      PetscFunctionBeginUser;
      PetscCall(solver.create(PETSC_COMM_WORLD, op, op.assembled_mat()));
      PetscCall(KSPSetTolerances(solver.ksp(), rtol, 1e-50, PETSC_CURRENT, 3000));
      PetscCall(KSPGMRESSetRestart(solver.ksp(), 200));
      PetscCall(VecZeroEntries(x));
      PetscCall(solver.solve(b, x));
      if (solver.converged_reason() <= 0) {
         *ok = PETSC_FALSE;
         PetscCall(PetscPrintf(PETSC_COMM_WORLD, "  a solve did not converge FAILED\n"));
      }
      if (its) PetscCall(KSPGetIterationNumber(solver.ksp(), its));
      PetscCall(solver.destroy());
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   PetscErrorCode destroy()
   {
      PetscFunctionBeginUser;
      PetscCall(op.destroy());
      PetscCall(disc.destroy());
      PetscFunctionReturn(PETSC_SUCCESS);
   }
};

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 1
static PetscErrorCode CheckGeometry(MeshKind kind, PetscInt refine, DGBasis basis, PetscBool *ok)
{
   Problem p;
   const PlexMeshSpec mesh = MakeMesh(kind, refine);
   PetscReal area[2] = {0.0, 0.0}, off = 0.0, open = 0.0;
   DMLabel cell_sets = NULL;

   PetscFunctionBeginUser;

   PetscCall(p.create(mesh, BCSpec(), 2, 1, basis, 1.0, 0.0, 0.0));
   PetscCall(DMGetLabel(p.disc.dm(), "Cell Sets", &cell_sets));
   const PetscInt nq = p.disc.n_face_quad();
   for (PetscInt c = 0; c < p.ps.local_cells; c++) {
      PetscInt set = -1;
      PetscCall(DMLabelGetValue(cell_sets, p.disc.cell_point_host()[c], &set));
      PetscCheck(set == 1 || set == 2, PETSC_COMM_SELF, PETSC_ERR_PLIB, "a refined cell lost its Cell Sets value");
      area[set - 1] += p.disc.volume_host()[c];
      PetscReal sum[2] = {0.0, 0.0}, size = 0.0;
      for (PetscInt k = p.disc.cell_face_offset_host()[c]; k < p.disc.cell_face_offset_host()[c + 1]; k++) {
         const PetscInt label = p.disc.face_label_host()[k];
         const PetscBool boundary = (PetscBool)(p.disc.face_neighbour_row_host()[k] < 0);
         PetscCheck(!boundary || label > 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "a refined face lost its Face Sets value");
         for (PetscInt q = k * nq; q < (k + 1) * nq; q++) {
            for (PetscInt d = 0; d < 2; d++) {
               sum[d] += PetscRealPart(p.disc.face_quad_n_host()[3 * q + d]);
               size += PetscAbsScalar(p.disc.face_quad_n_host()[3 * q + d]);
            }
            if (!boundary || kind != MeshKind::ANNULUS) continue;
            const PetscReal *x = &p.disc.face_quad_x_host()[2 * q];
            off = PetscMax(off, PetscAbsReal(PetscSqrtReal(x[0] * x[0] + x[1] * x[1]) - (label == 1 ? 1.0 : 2.0)));
         }
      }
      open = PetscMax(open, (PetscAbsReal(sum[0]) + PetscAbsReal(sum[1])) / size);
   }
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, area, 2, MPIU_REAL, MPIU_SUM, PETSC_COMM_WORLD));
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &off, 1, MPIU_REAL, MPIU_MAX, PETSC_COMM_WORLD));
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &open, 1, MPIU_REAL, MPIU_MAX, PETSC_COMM_WORLD));

   const PetscReal exact[2] = {kind == MeshKind::ANNULUS ? 3.0 * PETSC_PI : 0.25 * PETSC_PI, \
      kind == MeshKind::ANNULUS ? 0.0 : 4.0 - 0.25 * PETSC_PI};
   const PetscReal err = PetscMax(PetscAbsReal(area[0] - exact[0]), PetscAbsReal(area[1] - exact[1]));
   const PetscReal tol = 1e-12;
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Geometry, %s, %" PetscInt_FMT " cells, %s\n", \
      kind == MeshKind::ANNULUS ? "annulus" : "disc in square", p.disc.n_global_cells(), BasisName(1, basis)));
   PetscCall(Report((PetscBool)(err <= tol), ok, "area error", err, tol));
   PetscCall(Report((PetscBool)(off <= 1e-13), ok, "boundary points off their circle", off, 1e-13));
   PetscCall(Report((PetscBool)(open <= 1e-12), ok, "cells whose normals do not close", open, 1e-12));
   PetscCall(p.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 2
static PetscErrorCode CheckAgainstAffine(PetscBool *ok)
{
   Problem p[2];
   BCSpec bcs;
   Mat A[2];
   Vec b[2];
   PetscReal norm = 0.0, diff = 0.0, rhs_norm = 0.0, rhs_diff = 0.0;

   PetscFunctionBeginUser;

   bcs.set(StructuredFD2D::FACE_LEFT, BCType::REFLECT);
   bcs.set(StructuredFD2D::FACE_TOP, BCType::REFLECT);
   bcs.set_inflow(StructuredFD2D::FACE_RIGHT, 1.7);
   bcs.set_inflow(StructuredFD2D::FACE_BOTTOM, 0.4);
   for (PetscInt v = 0; v < 2; v++) {
      PetscCall(p[v].create(MakeMesh(MeshKind::BOX, 0), bcs, 4, 1, DGBasis::P, 1.5, 0.0, 1.0, (PetscBool)(v == 1)));
      PetscCall(MatConvert(p[v].op.assembled_mat(), MATAIJ, MAT_INITIAL_MATRIX, &A[v]));
      PetscCall(MatCreateVecs(p[v].op.assembled_mat(), NULL, &b[v]));
      PetscCall(p[v].library_rhs(b[v]));
   }
   PetscCall(MatNorm(A[0], NORM_FROBENIUS, &norm));
   PetscCall(MatAXPY(A[1], -1.0, A[0], DIFFERENT_NONZERO_PATTERN));
   PetscCall(MatNorm(A[1], NORM_FROBENIUS, &diff));
   PetscCall(VecNorm(b[0], NORM_2, &rhs_norm));
   PetscCall(VecAXPY(b[1], -1.0, b[0]));
   PetscCall(VecNorm(b[1], NORM_2, &rhs_diff));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Quadrature geometry against the affine P1 backend, 5x4 box\n"));
   PetscCall(Report((PetscBool)(diff <= 1e-13 * norm), ok, "matrix, relative", diff / norm, 1e-13));
   PetscCall(Report((PetscBool)(rhs_diff <= 1e-13 * rhs_norm), ok, "inflow rhs, relative", rhs_diff / rhs_norm, 1e-13));
   for (PetscInt v = 0; v < 2; v++) {
      PetscCall(MatDestroy(&A[v]));
      PetscCall(VecDestroy(&b[v]));
      PetscCall(p[v].destroy());
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 3
static PetscErrorCode CheckTranspose(MeshKind kind, PetscInt refine, PetscInt order, DGBasis basis, PetscBool *ok)
{
   Problem p;
   Mat A = NULL, At = NULL, PAP = NULL;
   Vec vol = NULL, psi = NULL, d = NULL, d_mat = NULL;
   IS perm = NULL;
   PetscReal norm = 0.0, diff = 0.0, diag_diff = 0.0;
   PetscInt rstart = 0, rend = 0, n_two_way = 0;

   PetscFunctionBeginUser;

   PetscCall(p.create(MakeMesh(kind, refine), BCSpec(), 4, order, basis, 1.5, 0.0, 0.0));
   const PetscInt na = p.quad.n_angles(), rows_per_cell = p.ps.rows_per_cell(), nq = p.disc.n_face_quad();
   const PetscScalar *omega = p.quad.omega_host();

   for (PetscInt k = 0; k < p.disc.cell_face_offset_host()[p.ps.local_cells]; k++) {
      if (p.disc.face_neighbour_row_host()[k] < 0) continue;
      for (PetscInt a = 0; a < na; a++) {
         PetscReal lo = 0.0, hi = 0.0;
         for (PetscInt q = k * nq; q < (k + 1) * nq; q++) {
            const PetscReal s = PetscRealPart(omega[3 * a] * p.disc.face_quad_n_host()[3 * q] + \
               omega[3 * a + 1] * p.disc.face_quad_n_host()[3 * q + 1]);
            lo = PetscMin(lo, s);
            hi = PetscMax(hi, s);
         }
         if (lo < -1e-6 && hi > 1e-6) n_two_way++;
      }
   }
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &n_two_way, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));

   PetscCall(MatConvert(p.op.assembled_mat(), MATAIJ, MAT_INITIAL_MATRIX, &A));
   PetscCall(MatCreateVecs(A, &psi, &vol));
   PetscCall(MatGetOwnershipRange(A, &rstart, &rend));
   std::vector<PetscInt> idx;
   PetscScalar *v;
   PetscCall(VecGetArray(vol, &v));
   for (PetscInt r = rstart; r < rend; r++) {
      const PetscInt a = r % na;
      PetscInt opp = -1;
      for (PetscInt o = 0; o < na; o++) {
         if (omega[3 * o] == -omega[3 * a] && omega[3 * o + 1] == -omega[3 * a + 1]) opp = o;
      }
      PetscCheck(opp >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "no opposite ordinate");
      idx.push_back(r - a + opp);
      v[r - rstart] = p.disc.volume_host()[(r - rstart) / rows_per_cell];
   }
   PetscCall(VecRestoreArray(vol, &v));

   // The composed diagonal is the assembled one, bitwise
   PetscCall(VecDuplicate(psi, &d_mat));
   PetscCall(MatCreateVecs(p.op.assembled_mat(), NULL, &d));
   PetscCall(p.op.diagonal(d));
   PetscCall(MatGetDiagonal(A, d_mat));
   PetscCall(VecAXPY(d_mat, -1.0, d));
   PetscCall(VecNorm(d_mat, NORM_INFINITY, &diag_diff));

   PetscCall(MatDiagonalScale(A, vol, NULL));
   PetscCall(ISCreateGeneral(PETSC_COMM_WORLD, (PetscInt)idx.size(), idx.data(), PETSC_COPY_VALUES, &perm));
   PetscCall(ISSetPermutation(perm));
   PetscCall(MatTranspose(A, MAT_INITIAL_MATRIX, &At));
   PetscCall(MatPermute(A, perm, perm, &PAP));
   PetscCall(MatNorm(A, NORM_FROBENIUS, &norm));
   PetscCall(MatAXPY(At, -1.0, PAP, DIFFERENT_NONZERO_PATTERN));
   PetscCall(MatNorm(At, NORM_FROBENIUS, &diff));

   const PetscReal tol = 1e-11;
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Transpose identity, %s, %s, refined %" PetscInt_FMT ", %" PetscInt_FMT \
      " two-way face-angles (seen from both sides)\n", kind == MeshKind::ANNULUS ? "annulus" : "disc in square", \
      BasisName(order, basis), refine, n_two_way));
   if (n_two_way == 0) *ok = PETSC_FALSE;
   PetscCall(Report((PetscBool)(n_two_way > 0 && diff <= tol * norm), ok, "|(V A)^T - P (V A) P| / |V A|", diff / norm, tol));
   PetscCall(Report((PetscBool)(diag_diff == 0.0), ok, "composed diagonal, max difference", diag_diff, 0.0));

   PetscCall(MatDestroy(&A));
   PetscCall(MatDestroy(&At));
   PetscCall(MatDestroy(&PAP));
   PetscCall(VecDestroy(&vol));
   PetscCall(VecDestroy(&psi));
   PetscCall(VecDestroy(&d));
   PetscCall(VecDestroy(&d_mat));
   PetscCall(ISDestroy(&perm));
   PetscCall(p.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A pure absorber (sigma 1) whose exact angular flux is f(x, Omega), given with
// its gradient: solve with f's own source and inflow, and measure the relative
// L2 error over space and angle
typedef std::function<PetscReal(const PetscReal *x, const PetscScalar *omega, PetscReal *grad)> Exact;

static PetscErrorCode SolveExact(MeshKind kind, PetscInt refine, PetscInt order, DGBasis basis, const Exact &f, \
   PetscReal *err, PetscBool *ok)
{
   Problem p;
   Vec psi = NULL, b = NULL;
   std::vector<PetscReal> x, w, value;
   PetscReal grad[2], sum[2] = {0.0, 0.0};

   PetscFunctionBeginUser;

   PetscCall(p.create(MakeMesh(kind, refine), BCSpec(), 4, order, basis, 1.0, 0.0, 0.0));
   PetscCall(MatCreateVecs(p.op.assembled_mat(), &psi, &b));
   const PetscInt na = p.quad.n_angles(), nb = p.ps.n_basis, nq = p.disc.n_face_quad();
   const PetscScalar *omega = p.quad.omega_host();

   PetscScalar *b_a;
   PetscCall(VecGetArrayWrite(b, &b_a));
   for (PetscInt c = 0; c < p.ps.local_cells; c++) {
      PetscCall(p.disc.cell_quadrature(c, x, w, value));
      for (PetscInt i = 0; i < nb; i++) {
         for (PetscInt a = 0; a < na; a++) {
            PetscReal rhs = 0.0;
            for (size_t q = 0; q < w.size(); q++) {
               const PetscReal u = f(&x[2 * q], &omega[3 * a], grad);
               rhs += w[q] / p.disc.volume_host()[c] * value[q * nb + i] * \
                  (PetscRealPart(omega[3 * a]) * grad[0] + PetscRealPart(omega[3 * a + 1]) * grad[1] + u);
            }
            for (PetscInt k = p.disc.cell_face_offset_host()[c]; k < p.disc.cell_face_offset_host()[c + 1]; k++) {
               if (p.disc.face_neighbour_row_host()[k] >= 0) continue;
               for (PetscInt q = k * nq; q < (k + 1) * nq; q++) {
                  const PetscReal s = PetscRealPart(omega[3 * a] * p.disc.face_quad_n_host()[3 * q] + \
                     omega[3 * a + 1] * p.disc.face_quad_n_host()[3 * q + 1]);
                  if (s < 0.0) rhs -= s * PetscRealPart(p.disc.face_quad_own_host()[q * nb + i]) * \
                     f(&p.disc.face_quad_x_host()[2 * q], &omega[3 * a], grad);
               }
            }
            b_a[(c * nb + i) * na + a] = rhs;
         }
      }
   }
   PetscCall(VecRestoreArrayWrite(b, &b_a));
   PetscCall(p.solve(b, psi, 1e-13, ok));

   const PetscScalar *psi_a;
   PetscCall(VecGetArrayRead(psi, &psi_a));
   for (PetscInt c = 0; c < p.ps.local_cells; c++) {
      PetscCall(p.disc.cell_quadrature(c, x, w, value));
      for (PetscInt a = 0; a < na; a++) {
         for (size_t q = 0; q < w.size(); q++) {
            PetscReal u = 0.0;
            for (PetscInt i = 0; i < nb; i++) u += value[q * nb + i] * PetscRealPart(psi_a[(c * nb + i) * na + a]);
            const PetscReal e = f(&x[2 * q], &omega[3 * a], grad);
            sum[0] += w[q] * PetscSqr(u - e);
            sum[1] += w[q] * PetscSqr(e);
         }
      }
   }
   PetscCall(VecRestoreArrayRead(psi, &psi_a));
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, sum, 2, MPIU_REAL, MPIU_SUM, PETSC_COMM_WORLD));
   *err = PetscSqrtReal(sum[0] / sum[1]);

   PetscCall(VecDestroy(&psi));
   PetscCall(VecDestroy(&b));
   PetscCall(p.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Check 4
static PetscErrorCode CheckExactness(MeshKind kind, PetscInt refine, PetscInt order, DGBasis basis, PetscBool *ok)
{
   const PetscReal tol = 1e-11;
   PetscReal err = 0.0;

   PetscFunctionBeginUser;

   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Exactness, %s, %s\n", kind == MeshKind::ANNULUS ? "annulus" : \
      "disc in square", BasisName(order, basis)));
   PetscCall(SolveExact(kind, refine, order, basis, [](const PetscReal *, const PetscScalar *, PetscReal *g) { \
      g[0] = g[1] = 0.0; return 1.0; }, &err, ok));
   PetscCall(Report((PetscBool)(err <= tol), ok, "constant", err, tol));
   if (order == 1 && basis == DGBasis::P) {
      PetscCall(SolveExact(kind, refine, order, basis, [](const PetscReal *x, const PetscScalar *, PetscReal *g) { \
         g[0] = 0.7; g[1] = -1.1; return 3.0 + 0.7 * x[0] - 1.1 * x[1]; }, &err, ok));
      PetscCall(Report((PetscBool)(err <= tol), ok, "linear field", err, tol));
   }

   // The constant through the library's own inflow and source
   Problem p;
   BCSpec bcs;
   Vec psi = NULL, b = NULL;
   for (PetscInt id = 1; id <= (kind == MeshKind::ANNULUS ? 2 : 4); id++) bcs.set_inflow(id, 2.0);
   PetscCall(p.create(MakeMesh(kind, refine), bcs, 4, order, basis, 1.5, 0.5, 2.0));
   PetscCall(MatCreateVecs(p.op.assembled_mat(), &psi, &b));
   PetscCall(p.library_rhs(b));
   PetscCall(p.solve(b, psi, 1e-13, ok));
   const PetscScalar *a;
   const PetscScalar expected = 2.0 / p.quad.sum_weights();
   err = 0.0;
   PetscCall(VecGetArrayRead(psi, &a));
   for (PetscInt r = 0; r < p.ps.local_rows(); r++) {
      const PetscBool average = (PetscBool)((r / p.ps.n_angles) % p.ps.n_basis == 0);
      err = PetscMax(err, PetscAbsScalar(a[r] - (average ? expected : 0.0)) / PetscAbsScalar(expected));
   }
   PetscCall(VecRestoreArrayRead(psi, &a));
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &err, 1, MPIU_REAL, MPIU_MAX, PETSC_COMM_WORLD));
   PetscCall(Report((PetscBool)(err <= tol), ok, "constant through the library rhs, with scatter", err, tol));
   PetscCall(VecDestroy(&psi));
   PetscCall(VecDestroy(&b));
   PetscCall(p.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Check 5
static PetscErrorCode CheckOrder(PetscInt order, DGBasis basis, PetscReal min_order, PetscBool *ok)
{
   PetscReal err[4];

   PetscFunctionBeginUser;

   for (PetscInt l = 0; l < 4; l++) {
      PetscCall(SolveExact(MeshKind::ANNULUS, l, order, basis, [](const PetscReal *x, const PetscScalar *o, PetscReal *g) { \
         const PetscReal mu = PetscRealPart(o[0]), arg = 1.3 * x[0] + 0.9 * x[1] + mu; \
         g[0] = 1.3 * PetscCosReal(arg); \
         g[1] = 0.9 * PetscCosReal(arg); \
         return 2.0 + PetscSinReal(arg); }, &err[l], ok));
   }
   const PetscReal observed = PetscLog2Real(err[2] / err[3]);
   const PetscBool pass = (PetscBool)(observed >= min_order);
   if (!pass) *ok = PETSC_FALSE;
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Order, annulus, %s: L2 error %.3e / %.3e / %.3e / %.3e on 8 / 32 / 128 / 512 " \
      "cells, observed order %.2f (min %.1f)%s\n", BasisName(order, basis), (double)err[0], (double)err[1], (double)err[2], \
      (double)err[3], (double)observed, (double)min_order, pass ? "" : " FAILED"));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 6. Diffusion with a unit source, zero at the extrapolated boundary. On
// the annulus phi = 3 sigma (A ln r + B - r^2 / 4); on a unit square, the sine
// series
static PetscReal Diffusion(MeshKind kind, PetscReal sigma, const PetscReal *x)
{
   const PetscReal ext = 0.7104 / sigma;
   if (kind == MeshKind::ANNULUS) {
      const PetscReal r0 = 1.0 - ext, r1 = 2.0 + ext, r = PetscSqrtReal(x[0] * x[0] + x[1] * x[1]);
      const PetscReal A = 0.25 * (r1 * r1 - r0 * r0) / PetscLogReal(r1 / r0), B = 0.25 * r0 * r0 - A * PetscLogReal(r0);
      return 3.0 * sigma * (A * PetscLogReal(r) + B - 0.25 * r * r);
   }
   const PetscReal L = 1.0 + 2.0 * ext;
   PetscReal phi = 0.0;
   for (PetscInt m = 1; m < 60; m += 2) {
      for (PetscInt n = 1; n < 60; n += 2) {
         phi += PetscSinReal(m * PETSC_PI * (x[0] + ext) / L) * PetscSinReal(n * PETSC_PI * (x[1] + ext) / L) * 16.0 / \
            (m * n * PETSC_PI * PETSC_PI) / ((m * m + n * n) * PETSC_PI * PETSC_PI / (L * L));
      }
   }
   return 3.0 * sigma * phi;
}

static PetscErrorCode ThickError(MeshKind kind, DGBasis basis, PetscInt refine, PetscReal sigma, PetscReal *err, \
   PetscInt *its, PetscBool *ok)
{
   Problem p;
   Vec psi = NULL, b = NULL;
   PlexMeshSpec mesh = MakeMesh(kind, refine);

   PetscFunctionBeginUser;

   if (kind == MeshKind::BOX) {
      mesh.n_cells[0] = mesh.n_cells[1] = 4;
      mesh.lengths[0] = mesh.lengths[1] = 1.0;
   }
   PetscCall(p.create(mesh, BCSpec(), 4, 1, basis, sigma, sigma, 1.0, PETSC_TRUE));
   PetscCall(MatCreateVecs(p.op.assembled_mat(), &psi, &b));
   PetscCall(p.library_rhs(b));
   PetscCall(p.solve(b, psi, 1e-8, ok, its));

   auto w_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), p.quad.w_d());
   Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), w_h, p.quad.w_d());
   PetscGetKokkosExecutionSpace().fence();
   std::vector<PetscReal> x, w, value;
   PetscReal sum[2] = {0.0, 0.0};
   const PetscScalar *a;
   PetscCall(VecGetArrayRead(psi, &a));
   for (PetscInt c = 0; c < p.ps.local_cells; c++) {
      PetscCall(p.disc.cell_quadrature(c, x, w, value));
      PetscReal phi = 0.0, exact = 0.0;
      for (PetscInt n = 0; n < p.ps.n_angles; n++) phi += PetscRealPart(w_h(n, 0) * a[c * p.ps.rows_per_cell() + n]);
      for (size_t q = 0; q < w.size(); q++) exact += w[q] / p.disc.volume_host()[c] * Diffusion(kind, sigma, &x[2 * q]);
      sum[0] += p.disc.volume_host()[c] * PetscSqr(phi - exact);
      sum[1] += p.disc.volume_host()[c] * PetscSqr(exact);
   }
   PetscCall(VecRestoreArrayRead(psi, &a));
   PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, sum, 2, MPIU_REAL, MPIU_SUM, PETSC_COMM_WORLD));
   *err = PetscSqrtReal(sum[0] / sum[1]);
   PetscCall(VecDestroy(&psi));
   PetscCall(VecDestroy(&b));
   PetscCall(p.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckThick(PetscBool *ok)
{
   const PetscReal q_max[2] = {0.03, 0.30}, p_min[2] = {0.40, 0.40};
   const MeshKind kinds[2] = {MeshKind::BOX, MeshKind::ANNULUS};

   PetscFunctionBeginUser;

   for (PetscInt k = 0; k < 2; k++) {
      PetscReal err[2];
      PetscInt its[2];
      PetscCall(ThickError(kinds[k], DGBasis::P, 1, 1000.0, &err[0], &its[0], ok));
      PetscCall(ThickError(kinds[k], DGBasis::Q, 1, 1000.0, &err[1], &its[1], ok));
      const PetscBool pass = (PetscBool)(err[0] >= p_min[k] && err[1] <= q_max[k]);
      if (!pass) *ok = PETSC_FALSE;
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Thick quads, pure scatter, %s: error against diffusion P1 %.3e (at least " \
         "%.2f: it has no thick limit here), Q1 %.3e (at most %.2f)%s\n", k == 0 ? "8x8 box, 125 mean free paths a cell" : \
         "annulus, 2 cells of 500 across", (double)err[0], (double)p_min[k], (double)err[1], (double)q_max[k], \
         pass ? "" : " FAILED"));
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 7
// The diffusion matrix of the problem's one material, as an AIJ copy
static PetscErrorCode DiffusionMatrix(Problem &p, const BCSpec &bcs, Mat *D)
{
   DSAPrecon dsa;
   Mat own = NULL;

   PetscFunctionBeginUser;

   PetscCall(dsa.create(PETSC_COMM_WORLD, p.ps, p.disc, p.quad, bcs));
   PetscCall(dsa.set_group(p.xs.sigma_t(0), p.xs.sigma_s(0, 0)));
   PetscCall(KSPGetOperators(dsa.ksp(), &own, NULL));
   PetscCall(MatConvert(own, MATAIJ, MAT_INITIAL_MATRIX, D));
   PetscCall(dsa.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// A function of x in the modal basis: its L2 projection, cell by cell
static PetscErrorCode Project(const UnstructuredDG &disc, const std::function<PetscReal(const PetscReal *)> &f, Vec u)
{
   const PetscInt nb = disc.n_basis();
   std::vector<PetscReal> x, w, value;
   PetscScalar *a = nullptr;

   PetscFunctionBeginUser;

   PetscCall(VecGetArrayWrite(u, &a));
   for (size_t c = 0; c < disc.volume_host().size(); c++) {
      PetscCall(disc.cell_quadrature((PetscInt)c, x, w, value));
      for (PetscInt i = 0; i < nb; i++) {
         PetscReal sum = 0.0;
         for (size_t q = 0; q < w.size(); q++) sum += w[q] * value[q * nb + i] * f(&x[2 * q]);
         a[c * nb + i] = sum / disc.volume_host()[c];
      }
   }
   PetscCall(VecRestoreArrayWrite(u, &a));

   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckDSAAgainstAffine(PetscInt order, PetscBool *ok)
{
   Problem p[2];
   BCSpec bcs;
   Mat D[2];
   PetscReal norm = 0.0, diff = 0.0;

   PetscFunctionBeginUser;

   bcs.set(StructuredFD2D::FACE_LEFT, BCType::REFLECT);
   bcs.set(StructuredFD2D::FACE_TOP, BCType::REFLECT);
   for (PetscInt v = 0; v < 2; v++) {
      SNQuadrature2D &quad = p[v].quad;
      PetscCall(quad.create(4));
      PetscCall(p[v].disc.create_mesh(PETSC_COMM_WORLD, MakeMesh(MeshKind::BOX, 0)));
      PetscCall(p[v].ps.create(PETSC_COMM_WORLD, p[v].disc.n_global_cells(), quad.n_angles()));
      if (v == 1) p[v].disc.force_quadrature();
      PetscCall(p[v].disc.create(p[v].ps, quad, bcs, order, DGBasis::P));
      PetscCall(p[v].mats.create(1, 1));
      PetscCall(p[v].mats.set_sigma_t(0, 0, 1.5));
      PetscCall(p[v].mats.set_sigma_s(0, 0, 0, 1.1));
      p[v].mat_id_d = PetscIntKokkosView("mat_id_d", p[v].ps.local_cells);
      PetscCall(p[v].xs.create(p[v].ps));
      PetscCall(p[v].xs.set_from_materials(p[v].mats, p[v].mat_id_d));
      PetscCall(DiffusionMatrix(p[v], bcs, &D[v]));
   }
   PetscCall(MatNorm(D[0], NORM_FROBENIUS, &norm));
   PetscCall(MatAXPY(D[1], -1.0, D[0], DIFFERENT_NONZERO_PATTERN));
   PetscCall(MatNorm(D[1], NORM_FROBENIUS, &diff));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " DSA matrix, quadrature geometry against the affine %s backend, 5x4 box\n", \
      BasisName(order, DGBasis::P)));
   PetscCall(Report((PetscBool)(diff <= 1e-13 * norm), ok, "matrix, relative", diff / norm, 1e-13));
   for (PetscInt v = 0; v < 2; v++) {
      PetscCall(MatDestroy(&D[v]));
      PetscCall(p[v].disc.destroy());
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckDSAExact(MeshKind kind, PetscInt refine, PetscInt order, DGBasis basis, PetscBool *ok)
{
   Problem p;
   Mat D = NULL, Dt = NULL;
   Vec u = NULL, Du = NULL;
   PetscReal norm = 0.0, sym = 0.0;
   const PetscReal sigma_a = 0.4, tol = 1e-11;
   const PetscBool linear = (PetscBool)(order == 1 && (basis == DGBasis::P || kind == MeshKind::BOX));

   PetscFunctionBeginUser;

   PetscCall(p.create(MakeMesh(kind, refine), BCSpec(), 4, order, basis, 1.5, 1.5 - sigma_a, 0.0, PETSC_TRUE));
   PetscCall(DiffusionMatrix(p, BCSpec(), &D));
   PetscCall(MatNorm(D, NORM_FROBENIUS, &norm));
   PetscCall(MatTranspose(D, MAT_INITIAL_MATRIX, &Dt));
   PetscCall(MatAXPY(Dt, -1.0, D, DIFFERENT_NONZERO_PATTERN));
   PetscCall(MatNorm(Dt, NORM_FROBENIUS, &sym));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " DSA matrix, %s, refined %" PetscInt_FMT ", %s\n", kind == MeshKind::ANNULUS ? \
      "annulus" : (kind == MeshKind::DISC ? "disc in square" : "box"), refine, BasisName(order, basis)));
   PetscCall(Report((PetscBool)(sym <= tol * norm), ok, "|D - D^T| / |D|", sym / norm, tol));

   PetscCall(MatCreateVecs(D, &u, &Du));
   for (PetscInt field = 0; field < (linear ? 2 : 1); field++) {
      const PetscReal slope = (field == 0) ? 0.0 : 1.0;
      const PetscInt nb = p.ps.n_basis;
      const PetscScalar *u_a, *Du_a;
      PetscReal err = 0.0, size = 0.0;
      PetscInt n_interior = 0;
      PetscCall(Project(p.disc, [slope](const PetscReal *x) { return 3.0 + slope * (0.7 * x[0] - 1.1 * x[1]); }, u));
      PetscCall(MatMult(D, u, Du));
      PetscCall(VecNorm(Du, NORM_INFINITY, &size));
      PetscCall(VecGetArrayRead(u, &u_a));
      PetscCall(VecGetArrayRead(Du, &Du_a));
      for (PetscInt c = 0; c < p.ps.local_cells; c++) {
         PetscBool interior = PETSC_TRUE;
         for (PetscInt k = p.disc.cell_face_offset_host()[c]; k < p.disc.cell_face_offset_host()[c + 1]; k++) {
            if (p.disc.face_neighbour_row_host()[k] < 0) interior = PETSC_FALSE;
         }
         if (!interior) continue;
         n_interior++;
         for (PetscInt r = c * nb; r < (c + 1) * nb; r++) {
            err = PetscMax(err, PetscAbsScalar(Du_a[r] - p.disc.volume_host()[c] * sigma_a * u_a[r]));
         }
      }
      PetscCall(VecRestoreArrayRead(u, &u_a));
      PetscCall(VecRestoreArrayRead(Du, &Du_a));
      PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &err, 1, MPIU_REAL, MPIU_MAX, PETSC_COMM_WORLD));
      PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &n_interior, 1, MPIU_INT, MPI_SUM, PETSC_COMM_WORLD));
      PetscCall(Report((PetscBool)(n_interior > 0 && err <= tol * size), ok, field == 0 ? \
         "constant, interior rows past absorption" : "linear field, interior rows past absorption", err / size, tol));
   }
   PetscCall(MatDestroy(&D));
   PetscCall(MatDestroy(&Dt));
   PetscCall(VecDestroy(&u));
   PetscCall(VecDestroy(&Du));
   PetscCall(p.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// v^T D u against int D grad u . grad v + sigma_a u v. The DSA is told both
// circles are reflective, its natural boundary: a vacuum face's terms are not
// in that integral. (The backend refuses a reflective arc, the DSA need not)
static PetscErrorCode CheckDSAForm(PetscBool *ok)
{
   const PetscReal sigma_t = 1.5, sigma_a = 0.4;
   const auto u_f = [](const PetscReal *x) { return PetscSinReal(1.3 * x[0] + 0.9 * x[1] + 0.2); };
   const auto v_f = [](const PetscReal *x) { return PetscExpReal(0.8 * x[0] - 0.5 * x[1]); };
   BCSpec natural;
   PetscReal err[3];

   PetscFunctionBeginUser;

   natural.set(1, BCType::REFLECT);
   natural.set(2, BCType::REFLECT);
   for (PetscInt l = 0; l < 3; l++) {
      Problem p;
      Mat D = NULL;
      Vec u = NULL, v = NULL, Du = NULL;
      PetscScalar form = 0.0;
      PetscReal exact = 0.0;
      std::vector<PetscReal> x, w, value;
      PetscCall(p.create(MakeMesh(MeshKind::ANNULUS, l + 1), BCSpec(), 2, 1, DGBasis::Q, sigma_t, sigma_t - sigma_a, 0.0));
      PetscCall(DiffusionMatrix(p, natural, &D));
      PetscCall(MatCreateVecs(D, &u, &Du));
      PetscCall(VecDuplicate(u, &v));
      PetscCall(Project(p.disc, u_f, u));
      PetscCall(Project(p.disc, v_f, v));
      PetscCall(MatMult(D, u, Du));
      PetscCall(VecDot(Du, v, &form));
      for (PetscInt c = 0; c < p.ps.local_cells; c++) {
         PetscCall(p.disc.cell_quadrature(c, x, w, value));
         for (size_t q = 0; q < w.size(); q++) {
            const PetscReal *y = &x[2 * q], g = PetscCosReal(1.3 * y[0] + 0.9 * y[1] + 0.2);
            exact += w[q] * v_f(y) * ((1.3 * 0.8 - 0.9 * 0.5) * g / (3.0 * sigma_t) + sigma_a * u_f(y));
         }
      }
      PetscCallMPI(MPIU_Allreduce(MPI_IN_PLACE, &exact, 1, MPIU_REAL, MPIU_SUM, PETSC_COMM_WORLD));
      err[l] = PetscAbsReal(PetscRealPart(form) - exact) / PetscAbsReal(exact);
      PetscCall(MatDestroy(&D));
      PetscCall(VecDestroy(&u));
      PetscCall(VecDestroy(&v));
      PetscCall(VecDestroy(&Du));
      PetscCall(p.destroy());
   }
   const PetscReal observed = PetscLog2Real(err[1] / err[2]);
   const PetscBool pass = (PetscBool)(observed >= 1.8);
   if (!pass) *ok = PETSC_FALSE;
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " DSA form, annulus, Q1: relative error %.3e / %.3e / %.3e on 32 / 128 / 512 cells, " \
      "observed order %.2f (min 1.8)%s\n", (double)err[0], (double)err[1], (double)err[2], (double)observed, \
      pass ? "" : " FAILED"));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 8
// The arrays of a .vtu by name, all its pieces joined, every type as a double
// (connectivity and offsets shifted to count through the pieces). Rank 0 only
static PetscErrorCode ReadVTU(const char *filename, std::map<std::string, std::vector<double>> &arrays)
{
   PetscFunctionBeginUser;

   FILE *fp = fopen(filename, "rb");
   PetscCheck(fp, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "%s was not written", filename);
   std::string text;
   char buf[4096];
   size_t n_read = 0;
   while ((n_read = fread(buf, 1, sizeof(buf), fp)) > 0) text.append(buf, n_read);
   fclose(fp);

   const size_t data = text.find("<AppendedData encoding=\"raw\">\n_") + 31;
   auto attribute = [&](size_t at, const std::string &name) -> std::string {
      const size_t from = text.find(name + "=\"", at) + name.size() + 2;
      return text.substr(from, text.find('"', from) - from);
   };
   double n_points = 0.0, piece_points = 0.0, n_conn = 0.0;
   for (size_t at = text.find('<'); at < data; at = text.find('<', at + 1)) {
      if (text.compare(at, 6, "<Piece") == 0) {
         n_points += piece_points;
         const std::string piece = text.substr(at, text.find('>', at) - at);
         if (piece.find(" Extent=") != std::string::npos) {
            std::istringstream extent(attribute(at, " Extent"));
            for (double v; extent >> v;) arrays["Extent"].push_back(v);
            continue;
         }
         piece_points = std::stod(attribute(at, "NumberOfPoints"));
         n_conn = (double)arrays["connectivity"].size();
      }
      if (text.compare(at, 10, "<DataArray") != 0) continue;
      const std::string name = attribute(at, "Name"), type = attribute(at, "type");
      const size_t from = data + std::stoul(attribute(at, "offset"));
      const size_t width = type == "Float64" ? 8 : (type == "Int32" ? 4 : 1);
      PetscInt64 n_bytes = 0;
      memcpy(&n_bytes, &text[from], 8);
      const double shift = name == "connectivity" ? n_points : (name == "offsets" ? n_conn : 0.0);
      for (size_t b = from + 8; b < from + 8 + (size_t)n_bytes; b += width) {
         double v = 0.0;
         int i = 0;
         if (width == 8) memcpy(&v, &text[b], 8);
         else if (width == 4) { memcpy(&i, &text[b], 4); v = i; }
         else v = (unsigned char)text[b];
         arrays[name].push_back(v + shift);
      }
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscReal Linear(const PetscReal *x) { return 1.5 + 0.7 * x[0] - 0.4 * x[1] + 0.3 * x[2]; }

// Write a known field, read it back: the largest error at the file's points.
// `smooth` is a curved function, for an order, the linear one otherwise
static PetscErrorCode VTUError(const PlexMeshSpec &mesh, PetscInt order, DGBasis basis, PetscBool smooth, \
   PetscReal volume, PetscReal radius, PetscReal *err, PetscBool *ok)
{
   const PetscInt dim = mesh.dimension;
   SNQuadrature2D quad_2d;
   SNQuadrature3D quad_3d;
   PhaseSpace ps;
   UnstructuredDG disc;
   char filename[64];
   PetscMPIInt rank, size;

   PetscFunctionBeginUser;

   PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
   PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
   PetscCall(PetscSNPrintf(filename, sizeof(filename), "verify_curvedk_tmp_%d.vtu", (int)size));
   if (dim == 2) PetscCall(quad_2d.create(2));
   else PetscCall(quad_3d.create(2));
   const AngularQuadrature &quad = dim == 2 ? (const AngularQuadrature &)quad_2d : (const AngularQuadrature &)quad_3d;
   PetscCall(disc.create_mesh(PETSC_COMM_WORLD, mesh));
   PetscCall(ps.create(PETSC_COMM_WORLD, disc.n_global_cells(), quad.n_angles()));
   PetscCall(disc.create(ps, quad, BCSpec(), order, basis));
   const PetscInt nb = ps.n_basis;
   auto f = [&](const PetscReal *x) -> PetscReal { return smooth ? PetscSinReal(x[0]) * PetscCosReal(0.7 * x[1]) : Linear(x); };

   // The field's coefficients: its L2 projection, or the one linear function
   // with this gradient where the basis is linear with a known gradient
   PetscScalar2DKokkosView phi_d("phi_d", ps.local_nodes(), 1);
   auto phi_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), phi_d);
   if (disc.uses_quadrature()) {
      Vec u;
      const PetscScalar *a = nullptr;
      PetscCall(VecCreateMPI(PETSC_COMM_WORLD, ps.local_nodes(), PETSC_DETERMINE, &u));
      PetscCall(Project(disc, [&](const PetscReal *x) -> PetscReal {
         const PetscReal x3[3] = {x[0], x[1], 0.0};
         return f(x3);
      }, u));
      PetscCall(VecGetArrayRead(u, &a));
      for (PetscInt i = 0; i < ps.local_nodes(); i++) phi_h(i, 0) = a[i];
      PetscCall(VecRestoreArrayRead(u, &a));
      PetscCall(VecDestroy(&u));
   } else {
      const PetscReal slope[3] = {0.7, -0.4, 0.3};
      for (PetscInt c = 0; c < ps.local_cells; c++) {
         PetscReal A[3][4] = {{0.0}};
         for (PetscInt d = 0; d < dim; d++) {
            for (PetscInt i = 0; i < dim; i++) A[d][i] = PetscRealPart(disc.basis_grad_host()[(c * nb + 1 + i) * 3 + d]);
            A[d][3] = slope[d];
         }
         for (PetscInt i = 0; i < dim; i++) {
            PetscInt p = i;
            for (PetscInt r = i; r < dim; r++) p = PetscAbsReal(A[r][i]) > PetscAbsReal(A[p][i]) ? r : p;
            for (PetscInt k = 0; k < 4; k++) std::swap(A[i][k], A[p][k]);
            for (PetscInt r = 0; r < dim; r++) {
               const PetscReal m = A[r][i] / A[i][i];
               for (PetscInt k = 0; k < 4 && r != i; k++) A[r][k] -= m * A[i][k];
            }
         }
         phi_h(c * nb, 0) = Linear(&disc.centroid_host()[3 * c]);
         for (PetscInt i = 0; i < dim; i++) phi_h(c * nb + 1 + i, 0) = A[i][3] / A[i][i];
      }
   }
   Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), phi_d, phi_h);
   PetscScalarKokkosView cell_d("cell_d", ps.local_cells);
   Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), cell_d, 2.5);
   const UboltCellField extra = {"sigma_t", cell_d};
   PetscCall(UboltWriteScalarFluxVTKFromPhi(ps, disc, phi_d, 1, &extra, filename));
   PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));

   PetscReal out[4] = {0.0, 0.0, 0.0, 0.0};
   if (rank == 0) {
      std::map<std::string, std::vector<double>> file;
      PetscCall(ReadVTU(filename, file));
      remove(filename);
      const std::vector<double> &x = file["Position"], &flux = file["scalar_flux"], &conn = file["connectivity"], \
         &ends = file["offsets"];
      const size_t n_cells = ends.size(), n_points = x.size() / 3;
      PetscBool whole = (PetscBool)((PetscInt)n_cells == disc.n_global_cells() && file["sigma_t"].size() == n_cells && \
         flux.size() == (nb == 1 ? n_cells : n_points) && conn.size() == n_points);
      for (double v : file["sigma_t"]) whole = (PetscBool)(whole && v == 2.5);
      PetscReal total = 0.0, off_circle = radius > 0.0 ? PETSC_MAX_REAL : 0.0;
      for (size_t c = 0; c < n_cells && whole; c++) {
         const size_t from = c == 0 ? 0 : (size_t)ends[c - 1], n = (size_t)ends[c] - from;
         const size_t corners = n == 9 ? 4 : n;
         auto X = [&](size_t k, PetscInt d) -> PetscReal { return x[3 * (size_t)conn[from + k] + d]; };
         if (dim == 2) {
            // By the corners, plus each edge's parabola past its chord
            for (size_t k = 0; k < corners; k++) {
               const size_t next = (k + 1) % corners;
               total += 0.5 * (X(k, 0) * X(next, 1) - X(next, 0) * X(k, 1));
               if (n != 9) continue;
               const PetscReal dx = X(4 + k, 0) - 0.5 * (X(k, 0) + X(next, 0)), dy = X(4 + k, 1) - 0.5 * (X(k, 1) + X(next, 1));
               total += 2.0 / 3.0 * (dx * (X(next, 1) - X(k, 1)) - dy * (X(next, 0) - X(k, 0)));
            }
         } else {
            // A box's hexes: the edges from corner 0, in VTK's order
            PetscReal e[3][3];
            for (PetscInt d = 0; d < 3; d++) {
               e[0][d] = X(1, d) - X(0, d);
               e[1][d] = X(3, d) - X(0, d);
               e[2][d] = X(4, d) - X(0, d);
            }
            total += e[0][0] * (e[1][1] * e[2][2] - e[1][2] * e[2][1]) - e[0][1] * (e[1][0] * e[2][2] - e[1][2] * e[2][0]) + \
               e[0][2] * (e[1][0] * e[2][1] - e[1][1] * e[2][0]);
         }
         PetscReal mean = 0.0;
         for (size_t k = 0; k < n; k++) {
            const size_t p = (size_t)conn[from + k];
            mean += f(&x[3 * p]) / (PetscReal)n;
            if (nb > 1) out[0] = PetscMax(out[0], PetscAbsReal(flux[p] - f(&x[3 * p])));
            // The inner circle's points are the closest to its centre
            if (radius > 0.0) off_circle = PetscMin(off_circle, PetscSqrtReal(x[3 * p] * x[3 * p] + x[3 * p + 1] * x[3 * p + 1]) - radius);
         }
         if (nb == 1) out[0] = PetscMax(out[0], PetscAbsReal(flux[c] - mean));
      }
      out[1] = whole ? 0.0 : 1.0;
      out[2] = PetscAbsReal(total / volume - 1.0);
      out[3] = PetscAbsReal(off_circle);
   }
   PetscCallMPI(MPI_Bcast(out, 4, MPIU_REAL, 0, PETSC_COMM_WORLD));
   *err = out[0];
   PetscCall(Report((PetscBool)(out[1] == 0.0), ok, "cells or values missing or repeated", out[1], 0.0));
   // Parabolas for arcs: the area is theirs, not the circle's
   const PetscReal tol = mesh.circles.empty() ? 1e-12 : 1e-3;
   PetscCall(Report((PetscBool)(out[2] < tol), ok, "the drawn cells' area, relative", out[2], tol));
   if (radius > 0.0) PetscCall(Report((PetscBool)(out[3] < 1e-13), ok, "the circle's points off it", out[3], 1e-13));
   PetscCall(disc.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

// A structured backend's file: each cell of the file, placed by its points, must
// hold the value set on the mesh cell there, and the cells must fill the box
static PetscErrorCode CheckStructuredFile(PetscInt dim, PetscBool rectilinear, PetscBool *ok)
{
   const PetscInt n[3] = {5, dim > 1 ? 4 : 1, dim > 2 ? 6 : 1};
   const PetscReal length[3] = {1.0, 1.3, 0.7};
   SNQuadrature quad_1d;
   SNQuadrature2D quad_2d;
   SNQuadrature3D quad_3d;
   StructuredFD1D fd_1d;
   StructuredFD2D fd_2d;
   StructuredFD3D fd_3d;
   PhaseSpace ps;
   char filename[64];
   PetscMPIInt rank, size;
   PetscInt start[3], m[3];

   PetscFunctionBeginUser;

   PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
   PetscCallMPI(MPI_Comm_size(PETSC_COMM_WORLD, &size));
   PetscCall(PetscSNPrintf(filename, sizeof(filename), "verify_curvedk_tmp_%d.%s", (int)size, rectilinear ? "vtr" : "vts"));
   PetscCall(quad_1d.create(2));
   PetscCall(quad_2d.create(2));
   PetscCall(quad_3d.create(2));
   PetscCall(ps.create(PETSC_COMM_WORLD, n[0] * n[1] * n[2], dim == 1 ? quad_1d.n_angles() : (dim == 2 ? \
      quad_2d.n_angles() : quad_3d.n_angles())));
   if (dim == 1) PetscCall(fd_1d.create(PETSC_COMM_WORLD, ps, length[0], quad_1d));
   else if (dim == 2) PetscCall(fd_2d.create(PETSC_COMM_WORLD, ps, n[0], n[1], length[0], length[1], quad_2d));
   else PetscCall(fd_3d.create(PETSC_COMM_WORLD, ps, n[0], n[1], n[2], length[0], length[1], length[2], quad_3d));
   const Discretisation &disc = dim == 1 ? (const Discretisation &)fd_1d : (dim == 2 ? (const Discretisation &)fd_2d : \
      (const Discretisation &)fd_3d);

   PetscScalar2DKokkosView phi_d("phi_d", ps.local_nodes(), 1);
   auto phi_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), phi_d);
   PetscCall(DMDAGetCorners(disc.dm(), &start[0], &start[1], &start[2], &m[0], &m[1], &m[2]));
   for (PetscInt c = 0; c < ps.local_cells; c++) {
      const PetscInt at[3] = {c % m[0], (c / m[0]) % m[1], c / (m[0] * m[1])};
      PetscReal x[3] = {0.0, 0.0, 0.0};
      for (PetscInt d = 0; d < dim; d++) x[d] = ((PetscReal)(start[d] + at[d]) + 0.5) * length[d] / (PetscReal)n[d];
      phi_h(c, 0) = Linear(x);
   }
   Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), phi_d, phi_h);
   PetscCall(UboltWriteScalarFluxVTKFromPhi(ps, disc, phi_d, 0, NULL, filename));
   PetscCallMPI(MPI_Barrier(PETSC_COMM_WORLD));

   PetscReal out[3] = {0.0, 0.0, 0.0};
   if (rank == 0) {
      std::map<std::string, std::vector<double>> file;
      PetscCall(ReadVTU(filename, file));
      remove(filename);
      const std::vector<double> &extent = file["Extent"], &flux = file["scalar_flux"];
      size_t cell = 0, point = 0, along[3] = {0, 0, 0};
      const std::vector<double> *axis[3] = {&file["x"], &file["y"], &file["z"]};
      for (size_t e = 0; e < extent.size(); e += 6) {
         PetscInt p[3];
         for (PetscInt d = 0; d < 3; d++) p[d] = (PetscInt)(extent[e + 2 * d + 1] - extent[e + 2 * d]) + 1;
         for (PetscInt c = 0; c < PetscMax(p[0] - 1, 1) * PetscMax(p[1] - 1, 1) * PetscMax(p[2] - 1, 1); c++, cell++) {
            const PetscInt cx = p[0] - 1, cy = PetscMax(p[1] - 1, 1), i[3] = {c % cx, (c / cx) % cy, c / (cx * cy)};
            PetscReal x[3] = {0.0, 0.0, 0.0}, volume = 1.0;
            for (PetscInt d = 0; d < dim; d++) {
               const PetscInt stride = d == 0 ? 1 : (d == 1 ? p[0] : p[0] * p[1]);
               const size_t lo = point + (size_t)(i[0] + p[0] * (i[1] + p[1] * i[2]));
               const PetscReal a = rectilinear ? (*axis[d])[along[d] + (size_t)i[d]] : file["Position"][3 * lo + d], \
                  b = rectilinear ? (*axis[d])[along[d] + (size_t)i[d] + 1] : file["Position"][3 * (lo + (size_t)stride) + d];
               x[d] = 0.5 * (a + b);
               volume *= b - a;
            }
            if (cell < flux.size()) out[0] = PetscMax(out[0], PetscAbsReal(flux[cell] - Linear(x)));
            out[1] += volume;
         }
         point += (size_t)(p[0] * p[1] * p[2]);
         for (PetscInt d = 0; d < 3; d++) along[d] += (size_t)p[d];
      }
      out[1] = PetscAbsReal(out[1] / (length[0] * (dim > 1 ? length[1] : 1.0) * (dim > 2 ? length[2] : 1.0)) - 1.0);
      out[2] = (PetscReal)(cell != (size_t)ps.n_cells || flux.size() != cell);
   }
   PetscCallMPI(MPI_Bcast(out, 3, MPIU_REAL, 0, PETSC_COMM_WORLD));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Output, the structured backend in %" PetscInt_FMT "D, %s\n", dim, \
      rectilinear ? ".vtr" : ".vts"));
   PetscCall(Report((PetscBool)(out[2] == 0.0), ok, "cells missing or repeated", out[2], 0.0));
   PetscCall(Report((PetscBool)(out[1] < 1e-13), ok, "the cells' volume, relative", out[1], 1e-13));
   PetscCall(Report((PetscBool)(out[0] < 1e-13), ok, "each cell's value in its place", out[0], 1e-13));
   PetscCall(fd_1d.destroy());
   PetscCall(fd_2d.destroy());
   PetscCall(fd_3d.destroy());

   PetscFunctionReturn(PETSC_SUCCESS);
}

static PetscErrorCode CheckVTU(PetscBool *ok)
{
   const PetscReal box = 1.3, ring = 3.0 * PETSC_PI;
   PetscReal err[2];

   PetscFunctionBeginUser;

   for (PetscInt dim = 1; dim <= 3; dim++) {
      PetscCall(CheckStructuredFile(dim, PETSC_FALSE, ok));
      PetscCall(CheckStructuredFile(dim, PETSC_TRUE, ok));
   }
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, P1 on the affine backend, 5x4 box\n"));
   PetscCall(VTUError(MakeMesh(MeshKind::BOX, 0), 1, DGBasis::P, PETSC_FALSE, box, 0.0, err, ok));
   PetscCall(Report((PetscBool)(err[0] < 1e-13), ok, "a linear field at the points", err[0], 1e-13));
   {
      PlexMeshSpec tri, hex;
      tri.dimension = 2;
      tri.file = "meshes/square_irregular_tri.msh";
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, P1 on triangles\n"));
      PetscCall(VTUError(tri, 1, DGBasis::P, PETSC_FALSE, 1.0, 0.0, err, ok));
      PetscCall(Report((PetscBool)(err[0] < 1e-13), ok, "a linear field at the points", err[0], 1e-13));
      hex.dimension = 3;
      for (PetscInt d = 0; d < 3; d++) {
         hex.n_cells[d] = 2 + d;
         hex.lengths[d] = 1.0 + 0.5 * d;
      }
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, P1 on hexes\n"));
      PetscCall(VTUError(hex, 1, DGBasis::P, PETSC_FALSE, 3.0, 0.0, err, ok));
      PetscCall(Report((PetscBool)(err[0] < 1e-13), ok, "a linear field at the points", err[0], 1e-13));
   }
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, Q1 on the box\n"));
   PetscCall(VTUError(MakeMesh(MeshKind::BOX, 0), 1, DGBasis::Q, PETSC_FALSE, box, 0.0, err, ok));
   PetscCall(Report((PetscBool)(err[0] < 1e-13), ok, "a linear field at the points", err[0], 1e-13));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, P1 on the annulus\n"));
   PetscCall(VTUError(MakeMesh(MeshKind::ANNULUS, 2), 1, DGBasis::P, PETSC_FALSE, ring, 1.0, err, ok));
   PetscCall(Report((PetscBool)(err[0] < 1e-13), ok, "a linear field at the points", err[0], 1e-13));
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, Q1 on the annulus, refinements 2 and 3\n"));
   for (PetscInt r = 0; r < 2; r++) PetscCall(VTUError(MakeMesh(MeshKind::ANNULUS, 2 + r), 1, DGBasis::Q, PETSC_TRUE, \
      ring, 1.0, &err[r], ok));
   const PetscReal order = PetscLog2Real(err[0] / err[1]);
   PetscCall(Report((PetscBool)(order > 1.8), ok, "order of a smooth field's error at the points, at least", order, 1.8));
   // A cell's constant is the field's mean over it, the points' mean to O(h^2)
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, " .vtu output, DG0 on the annulus, refinement 3\n"));
   PetscCall(VTUError(MakeMesh(MeshKind::ANNULUS, 3), 0, DGBasis::P, PETSC_FALSE, ring, 1.0, err, ok));
   PetscCall(Report((PetscBool)(err[0] < 1e-2), ok, "the cell values", err[0], 1e-2));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Check 9. What must be refused, with the error printing silenced
static PetscErrorCode CheckErrorPaths(PetscBool *ok)
{
   PetscFunctionBeginUser;

   for (PetscInt path = 0; path < 4; path++) {
      static const char *what[4] = {"a circle no edge lies on", "the Q1 basis on triangles", "a reflective arc", \
         "the affine DG1 term on quadrature geometry"};
      PlexMeshSpec mesh = MakeMesh(MeshKind::ANNULUS, 1);
      BCSpec bcs;
      SNQuadrature2D quad;
      PhaseSpace ps;
      UnstructuredDG disc;
      StreamingTermDG1 affine;
      PetscErrorCode ierr = PETSC_SUCCESS;

      if (path == 0) mesh.circles[0].radius = 1.1;
      if (path == 1) {
         mesh = PlexMeshSpec();
         mesh.dimension = 2;
         mesh.file = "meshes/square_2x2_tri.msh";
      }
      if (path == 2) bcs.set(1, BCType::REFLECT);
      PetscCall(quad.create(2));
      PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
      ierr = disc.create_mesh(PETSC_COMM_WORLD, mesh);
      if (!ierr) ierr = ps.create(PETSC_COMM_WORLD, disc.n_global_cells(), quad.n_angles());
      if (!ierr) ierr = disc.create(ps, quad, bcs, 1, DGBasis::Q);
      if (!ierr && path == 3) ierr = affine.create(ps, disc);
      PetscCall(PetscPopErrorHandler());
      const PetscBool refused = (PetscBool)(ierr != PETSC_SUCCESS);
      if (!refused) *ok = PETSC_FALSE;
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Refused, %s: %s\n", what[path], refused ? "yes" : "no FAILED"));
      PetscCall(disc.destroy());
   }

   // A cell with three 157 degree arcs, whose map would have a pole
   {
      const PetscReal corner[4][2] = {{0.0, 0.0}, {1.0, 0.0}, {1.0, 1.0}, {0.0, 1.0}};
      const PetscReal radius = PetscSqrtReal(0.26);
      const MeshCircle arc[3] = {{{0.5, 0.1}, radius}, {{0.9, 0.5}, radius}, {{0.5, 0.9}, radius}};
      const MeshCircle *const edge[4] = {&arc[0], &arc[1], &arc[2], nullptr};
      PatchMap2D patch;
      PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
      const PetscErrorCode ierr = patch.create(corner, edge);
      PetscCall(PetscPopErrorHandler());
      const PetscBool refused = (PetscBool)(ierr != PETSC_SUCCESS);
      if (!refused) *ok = PETSC_FALSE;
      PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Refused, a cell with three nearly half-circle edges: %s\n", \
         refused ? "yes" : "no FAILED"));
   }

   // A file that cannot be opened and one that cannot be written (/dev/full,
   // behind a link, takes the open and fails the write; where there is none the
   // open fails): a write error on EVERY rank, and no rank left waiting
   {
      static const char *file[2] = {"no_such_directory/flux.vtu", "verify_curvedk_full.vtu"};
      PetscMPIInt rank;
      SNQuadrature2D quad;
      PhaseSpace ps;
      UnstructuredDG disc;
      PetscCall(quad.create(2));
      PetscCall(disc.create_mesh(PETSC_COMM_WORLD, MakeMesh(MeshKind::ANNULUS, 2)));
      PetscCall(ps.create(PETSC_COMM_WORLD, disc.n_global_cells(), quad.n_angles()));
      PetscCall(disc.create(ps, quad, BCSpec(), 1, DGBasis::Q));
      PetscCallMPI(MPI_Comm_rank(PETSC_COMM_WORLD, &rank));
      if (rank == 0) {
         std::remove(file[1]);
         PetscCheck(symlink("/dev/full", file[1]) == 0, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not link %s", file[1]);
      }
      for (PetscInt i = 0; i < 2; i++) {
         PetscCall(PetscPushErrorHandler(PetscReturnErrorHandler, NULL));
         int refused = UboltWritePointFieldsVTU(disc, 0, nullptr, 0, nullptr, file[i]) == PETSC_ERR_FILE_WRITE;
         PetscCall(PetscPopErrorHandler());
         PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &refused, 1, MPI_INT, MPI_MIN, PETSC_COMM_WORLD));
         if (!refused) *ok = PETSC_FALSE;
         PetscCall(PetscPrintf(PETSC_COMM_WORLD, " Refused on every rank, writing %s: %s\n", file[i], \
            refused ? "yes" : "no FAILED"));
      }
      if (rank == 0) std::remove(file[1]);
      PetscCall(disc.destroy());
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

int main(int argc, char **args)
{
   PetscBool ok = PETSC_TRUE;

   PetscFunctionBeginUser;

   PetscCall(PetscInitialize(&argc, &args, NULL, NULL));
   PCRegister_PFLARE();
   {
      for (PetscInt refine = 0; refine <= 3; refine++) {
         PetscCall(CheckGeometry(MeshKind::ANNULUS, refine, DGBasis::Q, &ok));
         PetscCall(CheckGeometry(MeshKind::DISC, refine, DGBasis::P, &ok));
      }
      PetscCall(CheckAgainstAffine(&ok));
      for (PetscInt refine = 0; refine <= 1; refine++) {
         PetscCall(CheckTranspose(MeshKind::ANNULUS, refine + 1, 1, DGBasis::Q, &ok));
         PetscCall(CheckTranspose(MeshKind::DISC, refine, 1, DGBasis::P, &ok));
      }
      PetscCall(CheckTranspose(MeshKind::DISC, 1, 0, DGBasis::P, &ok));
      PetscCall(CheckExactness(MeshKind::ANNULUS, 1, 1, DGBasis::Q, &ok));
      PetscCall(CheckExactness(MeshKind::ANNULUS, 1, 1, DGBasis::P, &ok));
      PetscCall(CheckExactness(MeshKind::DISC, 1, 1, DGBasis::Q, &ok));
      PetscCall(CheckExactness(MeshKind::DISC, 1, 1, DGBasis::P, &ok));
      PetscCall(CheckExactness(MeshKind::DISC, 1, 0, DGBasis::P, &ok));
      PetscCall(CheckOrder(1, DGBasis::Q, 1.8, &ok));
      PetscCall(CheckOrder(1, DGBasis::P, 1.8, &ok));
      PetscCall(CheckOrder(0, DGBasis::P, 0.8, &ok));
      PetscCall(CheckThick(&ok));
      PetscCall(CheckDSAAgainstAffine(0, &ok));
      PetscCall(CheckDSAAgainstAffine(1, &ok));
      PetscCall(CheckDSAExact(MeshKind::BOX, 0, 1, DGBasis::Q, &ok));
      PetscCall(CheckDSAExact(MeshKind::ANNULUS, 2, 1, DGBasis::Q, &ok));
      PetscCall(CheckDSAExact(MeshKind::ANNULUS, 2, 1, DGBasis::P, &ok));
      PetscCall(CheckDSAExact(MeshKind::DISC, 1, 1, DGBasis::Q, &ok));
      PetscCall(CheckDSAExact(MeshKind::DISC, 1, 1, DGBasis::P, &ok));
      PetscCall(CheckDSAExact(MeshKind::DISC, 1, 0, DGBasis::P, &ok));
      PetscCall(CheckDSAForm(&ok));
      PetscCall(CheckVTU(&ok));
      PetscCall(CheckErrorPaths(&ok));
   }
   PetscCall(PetscPrintf(PETSC_COMM_WORLD, "%s\n", ok ? "verify_curvedk: all checks passed" : "verify_curvedk: FAILED"));
   PetscCall(PetscFinalize());
   return ok ? 0 : 1;
}
