#ifndef UBOLT_PLEX_MESH_SPEC_HPP
#define UBOLT_PLEX_MESH_SPEC_HPP

#include <petscsys.h>
#include "ubolt/patch_map.hpp"
#include <string>
#include <vector>

// How the plex backends get their mesh: a box built in code, or a file PETSc
// can read (Gmsh .msh, ...). A box's "Face Sets" are PETSc's box ids, the
// structured backends' FACE_* constants
struct PETSC_VISIBILITY_PUBLIC PlexMeshSpec {
   PetscInt dimension = 0;                 // 2 or 3
   PetscInt n_cells[3] = {0, 0, 0};        // box: cells per axis (ignored with a file)
   PetscReal lengths[3] = {0.0, 0.0, 0.0}; // box: extents from the origin
   PetscBool simplex = PETSC_FALSE;        // box: triangles/tets instead of quads/hexes
   std::string file;                       // non-empty: DMPlexCreateFromFile, interpolated
   // The DG backend only (UnstructuredDG::create_mesh): uniform refinements of
   // the box or file mesh, each splitting a 2D cell in 4 and a 3D one in 8
   PetscInt refine = 0;
   // 2D quads, the DG backend only: every edge of the UNREFINED mesh with both
   // ends on one of these circles is the arc, exactly, at every refinement
   // (PatchMap2D). Includes a chord through the inside, so keep those out of
   // the coarse mesh
   std::vector<MeshCircle> circles;
};

#endif
