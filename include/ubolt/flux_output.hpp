#ifndef UBOLT_FLUX_OUTPUT_HPP
#define UBOLT_FLUX_OUTPUT_HPP

#include "ubolt/types.hpp"
#include "ubolt/phase_space.hpp"
#include "ubolt/discretisation.hpp"
#include "ubolt/sn_quadrature.hpp"
#include <petscvec.h>
#include <vector>

class UnstructuredDG;

// One extra field to write alongside the scalar flux: a name and one value per
// material entry - the local cells in the backends' local cell order, the
// local elements on CG-SUPG - i.e. what GroupXSections::sigma_t and
// UboltFillCellSource hand back. The name is what the field is labelled with
// in the file
struct UboltCellField {
   const char *name;
   PetscScalarKokkosView values;
};

// Write the scalar flux of an angular flux Vec to a VTK file, for looking at
// the solution in ParaView/VisIt, plus any number of extra per-cell fields on
// the same mesh - the data that went INTO the solve (sigma_t, the external
// source), so a file can be read without going back to the problem definition
// to find out what was solved
//
// The file holds the discrete solution itself, whatever the discretisation:
// - one constant per cell (the structured backends, DG0): cell data
// - P1 or Q1 in each cell (DG1): point data, every cell with points of its own,
//   so the in-cell variation and the jumps between cells are both in the file
//   (see UnstructuredDG::output_cells). Merge the points in ParaView (Clean to
//   Grid) before anything that needs one value per point, like a stream tracer
// - continuous P1 or Q1 (CG-SUPG): point data on the shared vertices
// Exactly curved cells are drawn curved, DG0 included
//
// The angular integral is UboltAngularIntegral - the same one the terms use.
// The filename extension picks the format, and the format is the mesh's:
// - a DMDA backend (the structured ones) is a structured grid: .vts or .vtr,
//   the box's own cells
// - a DMPlex backend is an unstructured grid: .vtu. The twin is a DMClone
//   with one dof per cell, and only OWNED cells are written (PETSc's VTU
//   writer would otherwise write the overlap twice). On CG-SUPG the unknowns
//   live on vertices, so the flux is POINT data, "scalar_flux.nodal" (PETSc
//   appends a component name to a point array), and the extras are cell data
// The wrong extension for the backend is an error saying which one to use
//
// Collective on psi's communicator. Allocates its own device scratch, so this
// is for after a solve, not inside one
PETSC_EXTERN PetscErrorCode UboltWriteScalarFluxVTK(const PhaseSpace &ps, \
   const Discretisation &disc, const AngularQuadrature &quad, Vec psi, PetscInt n_extra, \
   const UboltCellField *extra, const char *filename);

// The same file from a scalar flux already integrated: scalar_flux_d is
// (local_nodes, 1), per node in local node order - what UboltAngularIntegral
// writes and GroupTransfer::scalar_flux caches. For a caller that keeps the
// moments rather than the angular flux (tests/transportk -outer_store
// moments); UboltWriteScalarFluxVTK is this after the integral. Collective on
// the discretisation's communicator
PETSC_EXTERN PetscErrorCode UboltWriteScalarFluxVTKFromPhi(const PhaseSpace &ps, \
   const Discretisation &disc, const PetscScalar2DKokkosView &scalar_flux_d, PetscInt n_extra, \
   const UboltCellField *extra, const char *filename);

// A named field with one value per output point, host side, in the order
// UnstructuredDG::output_cells lists them
struct UboltPointField {
   const char *name;
   std::vector<PetscReal> values;
};

// Write point fields on a DG backend's own cells to a .vtu, plus any number of
// per-cell fields, for a caller whose fields are not the plain scalar flux (a
// ratio of moments, say, has to be evaluated at the points first). What UboltWriteScalarFluxVTK uses on DG1 and on curved cells.
// Collective on the discretisation's communicator
PETSC_EXTERN PetscErrorCode UboltWritePointFieldsVTU(const UnstructuredDG &disc, PetscInt n_point, \
   const UboltPointField *point, PetscInt n_extra, const UboltCellField *extra, const char *filename);

#endif
