// types.hpp pulls in petscvec_kokkos.hpp, which must come before any other
// PETSc header in a C++ file (see docs/dev/kokkos.md)
#include "ubolt/types.hpp"
#include "ubolt/patch_map.hpp"

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The homogeneous middle control point of the edge from a to b
static PetscErrorCode MiddlePoint(const PetscReal a[2], const PetscReal b[2], const MeshCircle *circle, PetscReal p[3])
{
   PetscFunctionBeginUser;

   if (!circle) {
      for (PetscInt d = 0; d < 2; d++) p[d] = 0.5 * (a[d] + b[d]);
      p[2] = 1.0;
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   PetscReal u[2], v[2], dot = 0.0;
   for (PetscInt d = 0; d < 2; d++) {
      u[d] = a[d] - circle->centre[d];
      v[d] = b[d] - circle->centre[d];
      dot += u[d] * v[d];
   }
   const PetscReal one_plus_cos = 1.0 + dot / (circle->radius * circle->radius);
   // The end tangents of a half circle are parallel, and near one the weight
   // goes to zero
   PetscCheck(one_plus_cos > 1e-2, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "an edge spans (nearly) half of the " \
      "circle of radius %g about (%g, %g) - split it, a single arc is at most about 170 degrees", \
      (double)circle->radius, (double)circle->centre[0], (double)circle->centre[1]);
   p[2] = PetscSqrtReal(0.5 * one_plus_cos);
   for (PetscInt d = 0; d < 2; d++) p[d] = p[2] * (circle->centre[d] + (u[d] + v[d]) / one_plus_cos);

   PetscFunctionReturn(PETSC_SUCCESS);
}

PetscErrorCode PatchMap2D::create(const PetscReal corner[4][2], const MeshCircle *const circle[4])
{
   // Where corner k and the middle of edge k -> k + 1 sit in the net
   static const PetscInt ci[4] = {0, 2, 2, 0}, cj[4] = {0, 0, 2, 2};
   static const PetscInt mi[4] = {1, 2, 1, 0}, mj[4] = {0, 1, 2, 1};

   PetscFunctionBeginUser;

   for (PetscInt k = 0; k < 4; k++) {
      for (PetscInt d = 0; d < 2; d++) net[ci[k]][cj[k]][d] = corner[k][d];
      net[ci[k]][cj[k]][2] = 1.0;
      PetscCall(MiddlePoint(corner[k], corner[(k + 1) % 4], circle[k], net[mi[k]][mj[k]]));
   }
   for (PetscInt d = 0; d < 3; d++) {
      net[1][1][d] = 0.5 * (net[1][0][d] + net[1][2][d] + net[0][1][d] + net[2][1][d]) - \
         0.25 * (net[0][0][d] + net[2][0][d] + net[2][2][d] + net[0][2][d]);
   }
   // With every weight positive the map has no pole. Only three or more nearly
   // half-circle edges on one cell get here
   PetscCheck(net[1][1][2] > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "the arcs on the edges of the cell with a " \
      "corner at (%g, %g) are too long together to map it - refine the coarse mesh there", (double)corner[0][0], \
      (double)corner[0][1]);

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

void PatchMap2D::evaluate(PetscReal s, PetscReal t, PetscReal x[2], PetscReal dxds[2], PetscReal dxdt[2]) const
{
   const PetscReal bs[3] = {(1.0 - s) * (1.0 - s), 2.0 * s * (1.0 - s), s * s};
   const PetscReal bt[3] = {(1.0 - t) * (1.0 - t), 2.0 * t * (1.0 - t), t * t};
   const PetscReal ds[3] = {-2.0 * (1.0 - s), 2.0 * (1.0 - 2.0 * s), 2.0 * s};
   const PetscReal dt[3] = {-2.0 * (1.0 - t), 2.0 * (1.0 - 2.0 * t), 2.0 * t};
   PetscReal h[3] = {0.0, 0.0, 0.0}, hs[3] = {0.0, 0.0, 0.0}, ht[3] = {0.0, 0.0, 0.0};

   for (PetscInt i = 0; i < 3; i++) {
      for (PetscInt j = 0; j < 3; j++) {
         for (PetscInt d = 0; d < 3; d++) {
            h[d] += bs[i] * bt[j] * net[i][j][d];
            hs[d] += ds[i] * bt[j] * net[i][j][d];
            ht[d] += bs[i] * dt[j] * net[i][j][d];
         }
      }
   }
   // The quotient rule
   for (PetscInt d = 0; d < 2; d++) {
      x[d] = h[d] / h[2];
      dxds[d] = (hs[d] - x[d] * hs[2]) / h[2];
      dxdt[d] = (ht[d] - x[d] * ht[2]) / h[2];
   }
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Newton on the bilinear map of the corners
PetscErrorCode PatchMap2D::bilinear_inverse(const PetscReal x[2], PetscReal st[2]) const
{
   const PetscReal *c[4] = {net[0][0], net[2][0], net[2][2], net[0][2]};

   PetscFunctionBeginUser;

   st[0] = st[1] = 0.5;
   for (PetscInt it = 0; it < 50; it++) {
      const PetscReal s = st[0], t = st[1];
      const PetscReal n[4] = {(1.0 - s) * (1.0 - t), s * (1.0 - t), s * t, (1.0 - s) * t};
      const PetscReal ns[4] = {-(1.0 - t), 1.0 - t, t, -t}, nt[4] = {-(1.0 - s), -s, s, 1.0 - s};
      PetscReal f[2] = {-x[0], -x[1]}, js[2] = {0.0, 0.0}, jt[2] = {0.0, 0.0};
      for (PetscInt k = 0; k < 4; k++) {
         for (PetscInt d = 0; d < 2; d++) {
            f[d] += n[k] * c[k][d];
            js[d] += ns[k] * c[k][d];
            jt[d] += nt[k] * c[k][d];
         }
      }
      const PetscReal det = js[0] * jt[1] - js[1] * jt[0];
      PetscCheck(det != 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "a coarse mesh cell is degenerate");
      const PetscReal d_s = (jt[1] * f[0] - jt[0] * f[1]) / det, d_t = (js[0] * f[1] - js[1] * f[0]) / det;
      st[0] -= d_s;
      st[1] -= d_t;
      if (PetscAbsReal(d_s) + PetscAbsReal(d_t) < 1e-13) PetscFunctionReturn(PETSC_SUCCESS);
   }
   SETERRQ(PETSC_COMM_SELF, PETSC_ERR_NOT_CONVERGED, "could not invert a coarse mesh cell's bilinear map - is the " \
      "cell convex?");
}
