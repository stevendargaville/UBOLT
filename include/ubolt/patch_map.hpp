#ifndef UBOLT_PATCH_MAP_HPP
#define UBOLT_PATCH_MAP_HPP

#include <petscsys.h>

// A circle some of the mesh's edges lie on: an edge of the COARSE mesh with
// both ends on it IS the (shorter) arc between them, not the chord
struct PETSC_VISIBILITY_PUBLIC MeshCircle {
   PetscReal centre[2] = {0.0, 0.0};
   PetscReal radius = 0.0;
};

// The exact map of one four-sided 2D patch from the unit square: a biquadratic
// rational Bezier patch (one NURBS element), so a circular edge is the circle
// itself and not a polynomial fit to it
//
//   x(s, t) = sum_ij B_i(s) B_j(t) P_ij / sum_ij B_i(s) B_j(t) w_ij
//
// net holds (w x, w y, w), [i][j] with i along s. An edge is its two corners
// and one middle control point: the chord's midpoint with weight 1 on a
// straight edge, the intersection of the end tangents with weight
// cos(angle / 2) on an arc. The interior point is the Coons blend of the edges
// in homogeneous coordinates, which for a patch with one curved edge is the
// linear blend between it and the opposite one
//
// An edge's parametrisation depends on its two ends and its circle only, and is
// symmetric under swapping the ends, so two patches sharing an edge agree on it
// point by point - as do their refinements, bisections in (s, t)
//
// Host only: the DG backend evaluates it once, when it builds its geometry
struct PETSC_VISIBILITY_PUBLIC PatchMap2D {
   PetscReal net[3][3][3];

   // corner: anticlockwise, (s, t) = (0,0), (1,0), (1,1), (0,1). Edge e runs
   // from corner e to corner e + 1; circle[e] is its circle, or nullptr
   PetscErrorCode create(const PetscReal corner[4][2], const MeshCircle *const circle[4]);
   // The point and the two parameter derivatives
   void evaluate(PetscReal s, PetscReal t, PetscReal x[2], PetscReal dxds[2], PetscReal dxdt[2]) const;
   // (s, t) of a point given on the STRAIGHT-SIDED patch, the bilinear map of
   // the corners - where uniform refinement of a straight-sided mesh puts its
   // vertices
   PetscErrorCode bilinear_inverse(const PetscReal x[2], PetscReal st[2]) const;
};

#endif
