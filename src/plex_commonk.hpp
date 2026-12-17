#ifndef UBOLT_PLEX_COMMON_HPP
#define UBOLT_PLEX_COMMON_HPP

// The DMPlex helpers the two unstructured backends (and their PlexDiscretisation
// base) share: building and distributing the mesh, point ownership, global
// offsets and the layout check, the collective failure idiom, boundary-face
// geometry and BC validation, and the painting kernels. Anything both plex
// backends need belongs here
//
// INTERNAL: it lives under src/ so it can never enter the public include tree.
// Everything is static inline (no unused-function warning in a TU that skips
// a helper), so each TU gets its own copy; the Makefile declares the objects'
// dependency on it by hand

#include "ubolt/types.hpp"
#include "ubolt/bc_spec.hpp"
#include "ubolt/phase_space.hpp"
#include "ubolt/plex_discretisation.hpp"
#include "petsc_kokkos.hpp"
#include <petscdmplex.h>
#include <petscsf.h>
#include <cstdarg>
#include <map>
#include <vector>

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Which points in [start, end) of the local mesh this rank OWNS: everything
// that is not a leaf of the point SF. After a distribution with overlap the
// local mesh also holds the neighbouring ranks' points across the partition
// boundary, and those are the SF's leaves. An SF with no graph (one rank,
// never distributed) has no leaves at all. Works on any stratum
static inline PetscErrorCode MarkOwnedPoints(DM dm, PetscInt start, PetscInt end, std::vector<PetscInt> &owned)
{
   PetscSF sf = NULL;
   PetscInt n_roots = 0, n_leaves = 0;
   const PetscInt *leaves = nullptr;

   PetscFunctionBeginUser;

   owned.assign(end - start, 1);
   PetscCall(DMGetPointSF(dm, &sf));
   PetscCall(PetscSFGetGraph(sf, &n_roots, &n_leaves, &leaves, NULL));
   if (n_roots >= 0) {
      for (PetscInt l = 0; l < n_leaves; l++) {
         const PetscInt p = leaves ? leaves[l] : l;
         if (p >= start && p < end) owned[p - start] = 0;
      }
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// The number of points in [start, end) owned over all ranks - collective
static inline PetscErrorCode CountOwnedPoints(DM dm, MPI_Comm comm, PetscInt start, PetscInt end, PetscInt *n_global)
{
   std::vector<PetscInt> owned;
   PetscInt n_owned = 0;

   PetscFunctionBeginUser;

   PetscCall(MarkOwnedPoints(dm, start, end, owned));
   for (const PetscInt o : owned) n_owned += o;
   PetscCallMPI(MPI_Allreduce(&n_owned, n_global, 1, MPIU_INT, MPI_SUM, comm));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The four vertices of a 2D quad cell, anticlockwise, and their coordinates.
// PETSc's closure of a cell lists its vertices last, in order round the cell; a
// cell whose order is clockwise is turned over, first vertex kept. Distribution
// keeps a cell's cone, so a ghost's vertices come out in its owner's order
static inline PetscErrorCode QuadVertices(DM dm, PetscSection csec, const PetscScalar *coords, PetscInt c, \
   PetscInt vertex[4], PetscReal x[4][2])
{
   PetscInt n_closure = 0, v_start = 0, v_end = 0, n = 0;
   PetscInt *closure = nullptr;

   PetscFunctionBeginUser;

   PetscCall(DMPlexGetDepthStratum(dm, 0, &v_start, &v_end));
   PetscCall(DMPlexGetTransitiveClosure(dm, c, PETSC_TRUE, &n_closure, &closure));
   for (PetscInt q = 0; q < n_closure; q++) {
      const PetscInt p = closure[2 * q];
      if (p < v_start || p >= v_end) continue;
      if (n < 4) vertex[n] = p;
      n++;
   }
   PetscCall(DMPlexRestoreTransitiveClosure(dm, c, PETSC_TRUE, &n_closure, &closure));
   PetscCheck(n == 4, PETSC_COMM_SELF, PETSC_ERR_SUP, "cell %" PetscInt_FMT " has %" PetscInt_FMT " vertices - " \
      "circles and the Q1 basis need a mesh of quads", c, n);

   for (PetscInt pass = 0; pass < 2; pass++) {
      PetscReal area = 0.0;
      for (PetscInt k = 0; k < 4; k++) {
         PetscInt off = 0;
         PetscCall(PetscSectionGetOffset(csec, vertex[k], &off));
         for (PetscInt d = 0; d < 2; d++) x[k][d] = PetscRealPart(coords[off + d]);
      }
      for (PetscInt k = 0; k < 4; k++) area += x[k][0] * x[(k + 1) % 4][1] - x[k][1] * x[(k + 1) % 4][0];
      if (area > 0.0) break;
      PetscCheck(pass == 0 && area < 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "cell %" PetscInt_FMT " has no area", c);
      const PetscInt swap = vertex[1];
      vertex[1] = vertex[3];
      vertex[3] = swap;
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Build the exact patch of every cell of the coarse mesh (PatchMap2D), an edge
// with both ends on a circle being the arc, and label each cell "ubolt_patch"
// with its index into `patches`. Refinement and distribution carry the label
// down, so every fine cell names its patch. All ranks get every patch: the
// coarse mesh is the small one. A circle that no edge lies on is an error - it
// would silently be a polygon. Collective, before any distribution with overlap
static inline PetscErrorCode LabelPatches(MPI_Comm comm, DM dm, const std::vector<MeshCircle> &circles, \
   std::vector<PatchMap2D> &patches)
{
   DMLabel label = NULL;
   PetscSection csec = NULL;
   Vec coords_vec = NULL;
   const PetscScalar *coords = nullptr;
   PetscInt c_start = 0, c_end = 0, dim = 0;
   PetscMPIInt size = 1, rank = 0;

   PetscFunctionBeginUser;

   PetscCall(DMGetDimension(dm, &dim));
   PetscCheck(dim == 2, comm, PETSC_ERR_SUP, "circles are for a 2D mesh, this one is %" PetscInt_FMT "D", dim);
   PetscCallMPI(MPI_Comm_size(comm, &size));
   PetscCallMPI(MPI_Comm_rank(comm, &rank));
   PetscCall(DMGetCoordinatesLocalSetUp(dm));
   PetscCall(DMGetCoordinateSection(dm, &csec));
   PetscCall(DMGetCoordinatesLocal(dm, &coords_vec));
   PetscCall(VecGetArrayRead(coords_vec, &coords));
   PetscCall(DMPlexGetHeightStratum(dm, 0, &c_start, &c_end));

   std::vector<PatchMap2D> local(c_end - c_start);
   std::vector<PetscInt> n_arcs(circles.size(), 0);
   for (PetscInt c = c_start; c < c_end; c++) {
      PetscInt vertex[4];
      PetscReal x[4][2];
      const MeshCircle *edge[4];
      PetscCall(QuadVertices(dm, csec, coords, c, vertex, x));
      for (PetscInt k = 0; k < 4; k++) {
         edge[k] = nullptr;
         for (size_t i = 0; i < circles.size(); i++) {
            const PetscReal *a = x[k], *b = x[(k + 1) % 4], *o = circles[i].centre, r = circles[i].radius;
            if (PetscAbsReal(PetscSqrtReal(PetscSqr(a[0] - o[0]) + PetscSqr(a[1] - o[1])) - r) > 1e-8 * r) continue;
            if (PetscAbsReal(PetscSqrtReal(PetscSqr(b[0] - o[0]) + PetscSqr(b[1] - o[1])) - r) > 1e-8 * r) continue;
            PetscCheck(!edge[k], PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "an edge has both ends on two circles");
            edge[k] = &circles[i];
            n_arcs[i]++;
         }
      }
      PetscCall(local[c - c_start].create(x, edge));
   }
   PetscCall(VecRestoreArrayRead(coords_vec, &coords));

   for (size_t i = 0; i < circles.size(); i++) {
      PetscCallMPI(MPI_Allreduce(MPI_IN_PLACE, &n_arcs[i], 1, MPIU_INT, MPI_SUM, comm));
      PetscCheck(n_arcs[i] > 0, comm, PETSC_ERR_ARG_WRONG, "no edge of the mesh lies on the circle of radius %g " \
         "about (%g, %g) - both ends of an edge have to be on it", (double)circles[i].radius, \
         (double)circles[i].centre[0], (double)circles[i].centre[1]);
   }

   std::vector<PetscMPIInt> count(size, 0), displ(size + 1, 0);
   const PetscInt n_real = (PetscInt)(sizeof(PatchMap2D) / sizeof(PetscReal));
   PetscCall(PetscMPIIntCast(n_real * (PetscInt)local.size(), &count[rank]));
   PetscCallMPI(MPI_Allgather(MPI_IN_PLACE, 1, MPI_INT, count.data(), 1, MPI_INT, comm));
   for (PetscMPIInt p = 0; p < size; p++) displ[p + 1] = displ[p] + count[p];
   patches.resize(displ[size] / n_real);
   PetscCallMPI(MPI_Allgatherv(local.data(), count[rank], MPIU_REAL, patches.data(), count.data(), displ.data(), \
      MPIU_REAL, comm));

   PetscCall(DMCreateLabel(dm, "ubolt_patch"));
   PetscCall(DMGetLabel(dm, "ubolt_patch", &label));
   for (PetscInt c = c_start; c < c_end; c++) \
      PetscCall(DMLabelSetValue(label, c, displ[rank] / n_real + c - c_start));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// One uniform refinement in place of the DM
static inline PetscErrorCode RefineUniform(DM *dm)
{
   DM fine = NULL;

   PetscFunctionBeginUser;

   PetscCall(DMPlexSetRefinementUniform(*dm, PETSC_TRUE));
   PetscCall(DMRefine(*dm, PetscObjectComm((PetscObject)*dm), &fine));
   PetscCheck(fine, PetscObjectComm((PetscObject)*dm), PETSC_ERR_PLIB, "DMRefine returned no mesh");
   PetscCall(DMDestroy(dm));
   *dm = fine;

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Build (or read) the mesh and distribute it with a one-cell overlap, under
// the given adjacency - (useCone, !useClosure) is face adjacency, the DG
// backend's: the overlap is the face neighbours only. (!useCone, useClosure)
// is PETSc's FEM adjacency, the CG backend's: every cell sharing any point -
// so any vertex - with an owned cell, which puts the whole star of every owned
// vertex on this rank
//
// As in the DMDA backends we deliberately do NOT call DMSetFromOptions: it
// would expose -dm_plex_box_faces, -dm_refine and friends, any of which could
// resize the mesh out from under the PhaseSpace
//
// mesh.refine uniform refinements: on one rank while the mesh is small, then
// the distributed mesh, so no step holds the fine mesh on one rank
static inline PetscErrorCode UboltCreatePlexMesh(MPI_Comm comm, const PlexMeshSpec &mesh, PetscBool use_cone, \
   PetscBool use_closure, std::vector<PatchMap2D> *patches, DM *dm_out)
{
   DM dm = NULL, dm_dist = NULL;
   PetscPartitioner part = NULL;
   PetscInt dm_dim = 0;

   PetscFunctionBeginUser;

   PetscCheck(mesh.dimension == 2 || mesh.dimension == 3, comm, PETSC_ERR_ARG_OUTOFRANGE, \
      "the unstructured backend is 2D or 3D, was asked for dimension %" PetscInt_FMT \
      " (the FD slab is the 1D backend)", mesh.dimension);

   if (!mesh.file.empty()) {

      // Interpolated, so the faces exist as points - the DG0 fluxes live on
      // them, and the CG boundary integrals too. Gmsh files come with "Cell
      // Sets" and "Face Sets" labels from their physical groups
      PetscCall(DMPlexCreateFromFile(comm, mesh.file.c_str(), "ubolt_mesh", PETSC_TRUE, &dm));

   } else {

      for (PetscInt d = 0; d < mesh.dimension; d++) {
         PetscCheck(mesh.n_cells[d] > 0 && mesh.lengths[d] > 0.0, comm, PETSC_ERR_ARG_OUTOFRANGE, \
            "box axis %" PetscInt_FMT " needs a positive cell count and length, was given %" \
            PetscInt_FMT " cells over %g", d, mesh.n_cells[d], (double)mesh.lengths[d]);
      }
      // A simplex box is a generated mesh: PETSc triangulates the box
      // surface with an external mesher, so it has to have been configured in
      if (mesh.simplex && mesh.dimension == 2) {
#if !defined(PETSC_HAVE_TRIANGLE)
         SETERRQ(comm, PETSC_ERR_SUP, "a 2D simplex box mesh needs PETSc configured with " \
            "--download-triangle");
#endif
      }
      if (mesh.simplex && mesh.dimension == 3) {
#if !defined(PETSC_HAVE_CTETGEN) && !defined(PETSC_HAVE_TETGEN)
         SETERRQ(comm, PETSC_ERR_SUP, "a 3D simplex box mesh needs PETSc configured with " \
            "--download-ctetgen");
#endif
      }

      // Interpolated, which is also what gives the box its "Face Sets" label
      // with PETSc's box ids (DMPlexSetBoxLabel_Internal in plexcreate.c) -
      // for simplex and tensor cells alike
      const PetscReal lower[3] = {0.0, 0.0, 0.0};
      const DMBoundaryType periodicity[3] = {DM_BOUNDARY_NONE, DM_BOUNDARY_NONE, DM_BOUNDARY_NONE};
      PetscCall(DMPlexCreateBoxMesh(comm, mesh.dimension, mesh.simplex, mesh.n_cells, lower, mesh.lengths, \
         periodicity, PETSC_TRUE, 0, PETSC_FALSE, &dm));
   }

   PetscCall(DMGetDimension(dm, &dm_dim));
   PetscCheck(dm_dim == mesh.dimension, comm, PETSC_ERR_ARG_INCOMP, \
      "the mesh is %" PetscInt_FMT "D but dimension %" PetscInt_FMT " was asked for", dm_dim, mesh.dimension);

   // Off the coarse mesh: its vertices are the ones that sit on the circles
   if (!mesh.circles.empty()) PetscCall(LabelPatches(comm, dm, mesh.circles, *patches));

   // Refine before distributing until every rank will get a fair share of
   // cells, the rest after
   PetscCheck(mesh.refine >= 0, comm, PETSC_ERR_ARG_OUTOFRANGE, "a mesh cannot be refined %" PetscInt_FMT \
      " times", mesh.refine);
   PetscMPIInt size = 1;
   PetscInt refine = mesh.refine;
   PetscCallMPI(MPI_Comm_size(comm, &size));
   for (; refine > 0; refine--) {
      PetscInt start = 0, end = 0, n_global = 0;
      PetscCall(DMPlexGetHeightStratum(dm, 0, &start, &end));
      PetscCall(CountOwnedPoints(dm, comm, start, end, &n_global));
      if (size > 1 && n_global >= 8 * (PetscInt)size) break;
      PetscCall(RefineUniform(&dm));
   }

   // Set BEFORE distributing: it decides what the overlap brings in
   PetscCall(DMSetAdjacency(dm, PETSC_DEFAULT, use_cone, use_closure));

   // Simple rather than whatever PETSc would pick: deterministic across
   // machines and CI images (ParMETIS may be absent there) and so iteration
   // counts pinned in parallel stay put. -petscpartitioner_type still wins
   PetscCall(DMPlexGetPartitioner(dm, &part));
   PetscCall(PetscPartitionerSetType(part, PETSCPARTITIONERSIMPLE));
   PetscCall(PetscPartitionerSetFromOptions(part));

   // On one rank there is nothing to distribute and PETSc hands back NULL:
   // the serial mesh is the mesh
   PetscCall(DMPlexDistribute(dm, refine > 0 ? 0 : 1, NULL, &dm_dist));
   if (dm_dist) {
      PetscCall(DMDestroy(&dm));
      dm = dm_dist;
   }
   if (refine > 0) {
      for (; refine > 0; refine--) PetscCall(RefineUniform(&dm));
      // The overlap last, and the adjacency again: a refined DM is a new DM
      PetscCall(DMSetAdjacency(dm, PETSC_DEFAULT, use_cone, use_closure));
      dm_dist = NULL;
      PetscCall(DMPlexDistributeOverlap(dm, 1, NULL, &dm_dist));
      if (dm_dist) {
         PetscCall(DMDestroy(&dm));
         dm = dm_dist;
      }
   }
   PetscCall(DMGetCoordinatesLocalSetUp(dm));
   PetscCall(DMViewFromOptions(dm, NULL, "-ubolt_dm_view"));

   *dm_out = dm;

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Where a point's first dof sits in the GLOBAL numbering. The global section
// encodes a point this rank does not own - an overlap ghost - as -(g + 1), so
// the one lookup serves owned points and the ghosts a column points into alike
static inline PetscErrorCode GlobalPointOffset(PetscSection gsec, PetscInt p, PetscInt *g_out, PetscBool *is_owned)
{
   PetscInt g = 0;

   PetscFunctionBeginUser;

   PetscCall(PetscSectionGetOffset(gsec, p, &g));
   *is_owned = (PetscBool)(g >= 0);
   *g_out = (g >= 0) ? g : -(g + 1);

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Check the DM's layout on one stratum (cells for DG, vertices for CG) is the
// one everything downstream is written against - the sibling of the DMDA
// backends' CheckDALayout, asserted rather than assumed:
//   (i)   every point carries dof_per_point dof, and the global section agrees
//         with the point SF about which points are owned,
//   (ii)  walking the owned points in increasing POINT order, their offsets
//         are rstart + k * dof_per_point - contiguous, dof inside a point
//         in the section's order,
//   (iii) the owned points over all ranks number n_global_expected.
// (ii) is what makes "local unit k = the k-th owned point in point order" the
// indexing every per-row kernel uses. PETSc builds the global section in point
// order today; this is what stops a change there from surfacing as a wrong
// answer
static inline PetscErrorCode CheckPlexStratumLayout(DM dm, PetscSection gsec, PetscInt p_start, PetscInt p_end, \
   const std::vector<PetscInt> &owned, PetscInt dof_per_point, PetscInt n_global_expected, const char *what, \
   PetscInt *rstart_out)
{
   MPI_Comm comm = PetscObjectComm((PetscObject)dm);
   PetscInt rstart = 0, rend = 0, n_global = 0, k = 0;
   Vec gv = NULL;

   PetscFunctionBeginUser;

   // A transient global vector, only to read the ownership range - it never
   // reaches the solve (see docs/dev/kokkos.md)
   PetscCall(DMCreateGlobalVector(dm, &gv));
   PetscCall(VecGetOwnershipRange(gv, &rstart, &rend));
   PetscCall(VecDestroy(&gv));

   for (PetscInt p = p_start; p < p_end; p++) {
      PetscInt g = 0, dof = 0;
      PetscBool is_owned = PETSC_FALSE;
      PetscCall(GlobalPointOffset(gsec, p, &g, &is_owned));
      PetscCall(PetscSectionGetDof(gsec, p, &dof));
      // A ghost's dof is encoded as -(dof + 1) in a global section too
      if (dof < 0) dof = -(dof + 1);
      PetscCheck(dof == dof_per_point, PETSC_COMM_SELF, PETSC_ERR_PLIB, "%s %" PetscInt_FMT " carries %" \
         PetscInt_FMT " dof, not %" PetscInt_FMT, what, p, dof, dof_per_point);
      PetscCheck(is_owned == (PetscBool)(owned[p - p_start] != 0), PETSC_COMM_SELF, PETSC_ERR_PLIB, \
         "the global section and the point SF disagree about who owns %s %" PetscInt_FMT, what, p);
      if (!is_owned) continue;
      PetscCheck(g == rstart + k * dof_per_point, PETSC_COMM_SELF, PETSC_ERR_PLIB, "owned %s %" PetscInt_FMT \
         " (local %" PetscInt_FMT ") starts at global row %" PetscInt_FMT ", not the point-ordered %" PetscInt_FMT, \
         what, p, k, g, rstart + k * dof_per_point);
      k++;
   }

   PetscCheck(rend - rstart == k * dof_per_point, PETSC_COMM_SELF, PETSC_ERR_PLIB, "the DM owns %" PetscInt_FMT \
      " rows but %" PetscInt_FMT " owned %s points x %" PetscInt_FMT " dof", rend - rstart, k, what, dof_per_point);
   PetscCallMPI(MPI_Allreduce(&k, &n_global, 1, MPIU_INT, MPI_SUM, comm));
   PetscCheck(n_global == n_global_expected, comm, PETSC_ERR_PLIB, "the mesh has %" PetscInt_FMT " %s points, " \
      "the phase space %" PetscInt_FMT, n_global, what, n_global_expected);

   if (rstart_out) *rstart_out = rstart;

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A configuration create() cannot build (a bad cell, a reflective face that is
// not axis-aligned, a window of the wrong shape) is found by whichever rank
// owns the offending point - but create() is collective, and a rank that
// returned early would leave the others waiting in the next collective call.
// So the first failure is recorded, create() carries on to a CollectiveFailure
// on every rank, and everybody errors together: the rank that found it with
// its message, the rest pointing at it
static inline PetscErrorCode RecordFailure(PetscBool *failed, char *message, size_t len, const char *format, ...)
{
   va_list args;

   PetscFunctionBeginUser;

   if (*failed) PetscFunctionReturn(PETSC_SUCCESS);
   *failed = PETSC_TRUE;
   va_start(args, format);
   PetscCall(PetscVSNPrintf(message, len, format, NULL, args));
   va_end(args);

   PetscFunctionReturn(PETSC_SUCCESS);
}

static inline PetscErrorCode CollectiveFailure(MPI_Comm comm, PetscBool local_fail, const char *message)
{
   PetscMPIInt local = local_fail ? 1 : 0, any = 0;

   PetscFunctionBeginUser;

   PetscCallMPI(MPI_Allreduce(&local, &any, 1, MPI_INT, MPI_MAX, comm));
   PetscCheck(!local_fail, PETSC_COMM_SELF, PETSC_ERR_SUP, "%s", message);
   PetscCheck(!any, comm, PETSC_ERR_SUP, "the unstructured backend cannot build this mesh or boundary " \
      "configuration - another rank's error says why");

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Boundary faces
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The dominant axis of a face normal: the one its largest component is on,
// lowest axis on a tie. On a box every boundary face is axis-aligned and this
// is simply its axis
static inline PetscInt DominantAxis(const PetscScalar *n, PetscInt dim)
{
   PetscInt best = 0;
   for (PetscInt d = 1; d < dim; d++) {
      if (PetscAbsScalar(n[d]) > PetscAbsScalar(n[best])) best = d;
   }
   return best;
}

// The outward area-weighted normal nA of a face (area, centroid fcen and
// PETSc's normal, whose sign is the mesh orientation) seen from a cell with
// centroid cen: pointed out of the cell by the centroid test. False if the
// normal is zero
static inline bool OutwardAreaNormal(PetscInt dim, PetscReal area, const PetscReal normal[3], \
   const PetscReal fcen[3], const PetscReal cen[3], PetscScalar nA[3])
{
   PetscReal norm = 0.0, outward = 0.0;
   for (PetscInt d = 0; d < dim; d++) norm += normal[d] * normal[d];
   norm = PetscSqrtReal(norm);
   for (PetscInt d = 0; d < dim; d++) outward += normal[d] * (fcen[d] - cen[d]);
   const PetscReal sign = (outward < 0.0) ? -1.0 : 1.0;
   for (PetscInt d = 0; d < 3; d++) nA[d] = 0.0;
   if (!(norm > 0.0)) return false;
   for (PetscInt d = 0; d < dim; d++) nA[d] = sign * area * normal[d] / norm;
   return true;
}

// Omega_a . nA_f - the upwind test. Written with the same terms in the same
// order as the kernels in StreamingTermDG0, so the host classification and the
// device fill agree on the sign; where they could not (|s| at rounding level on
// a face tangent to the ordinate) the coefficient concerned is itself at
// rounding level
static inline PetscScalar FaceFlux(const PetscScalar *omega, PetscInt a, const PetscScalar *nA, PetscInt k)
{
   return omega[3 * a] * nA[3 * k] + omega[3 * a + 1] * nA[3 * k + 1] + omega[3 * a + 2] * nA[3 * k + 2];
}

// A boundary face's BC must fit it: a window of dim - 1 tangential pairs (or
// none), and a reflective face must be AXIS-ALIGNED - the mirror of an
// ordinate in a general plane is not an ordinate of the set. Rank-local, so a
// failure is recorded (see RecordFailure)
static inline PetscErrorCode CheckBoundaryFaceBC(const BCSpec &bcs, PetscInt dim, PetscInt label, \
   const PetscScalar nA[3], PetscInt axis, PetscReal area, PetscInt face_point, PetscBool *failed, char *message, \
   size_t len)
{
   PetscFunctionBeginUser;

   const BCFace bc = bcs.face(label);
   if (bc.n_window_pairs != 0 && bc.n_window_pairs != dim - 1) PetscCall(RecordFailure(failed, message, len, \
      "a %" PetscInt_FMT "D face takes %" PetscInt_FMT " tangential [lo, hi] window pairs, face set %" PetscInt_FMT \
      " was given %" PetscInt_FMT, dim, dim - 1, label, bc.n_window_pairs));
   if (bc.type == BCType::REFLECT && PetscAbsScalar(nA[axis]) < (1.0 - 1e-10) * area) \
      PetscCall(RecordFailure(failed, message, len, "face %" PetscInt_FMT " (face set %" PetscInt_FMT ") is " \
      "reflective but not axis-aligned - reflection maps an ordinate onto an ordinate only across a face normal " \
      "to x, y or z", face_point, label));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Every label the BCSpec names has to be on some boundary face of the mesh,
// somewhere: a boundary condition on a "Face Sets" value no face carries is a
// mistyped id that would otherwise leave a face silently cold. Collective - a
// rank may see no boundary faces at all
static inline PetscErrorCode CheckBCLabelsSeen(MPI_Comm comm, const BCSpec &bcs, const std::vector<PetscInt> &labels)
{
   PetscFunctionBeginUser;

   for (const auto &entry : bcs.faces()) {
      PetscMPIInt seen = 0, any = 0;
      for (const PetscInt value : labels) {
         if (value == entry.first) seen = 1;
      }
      PetscCallMPI(MPI_Allreduce(&seen, &any, 1, MPI_INT, MPI_MAX, comm));
      PetscCheck(any, comm, PETSC_ERR_ARG_WRONG, "a boundary condition was given for \"Face Sets\" value %" \
         PetscInt_FMT " but no boundary face of the mesh carries it", entry.first);
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// A face centroid's coordinates along the axes other than the face's
// (dominant) one, ascending - what its window is tested on. Returns how many
static inline PetscInt FaceWindowCoords(const PetscReal *centroid, PetscInt axis, PetscInt dim, PetscReal t[2])
{
   PetscInt n_t = 0;
   for (PetscInt d = 0; d < dim; d++) {
      if (d != axis) t[n_t++] = centroid[d];
   }
   return n_t;
}

// Does a face whose centroid has these tangential coordinates let this face
// family's inflow in? Inclusive at both ends, one [lo, hi] pair per tangential
// axis in ascending axis order - the structured backends' test, with the face
// centroid standing in for the boundary cell's centre (they coincide on a
// quad/hex box)
static inline bool InWindow(const BCFace &face, const PetscReal *t, PetscInt n_t)
{
   if (face.n_window_pairs == 0) return true;
   for (PetscInt p = 0; p < n_t; p++) {
      if (t[p] < face.window[2 * p] || t[p] > face.window[2 * p + 1]) return false;
   }
   return true;
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Painting
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A free function rather than a local lambda: an extended device lambda can't
// be defined inside another lambda. The boxes ride along flat
// (UboltFlattenBoxes)
static inline void PaintBoxesKernel(PetscIntKokkosView mat_id_d, PetscScalarKokkosView centroid_d, \
   PetscScalarKokkosView box_lohi_d, PetscIntKokkosView box_material_d, PetscInt n_boxes, \
   PetscInt dim, PetscInt n_cells)
{
   Kokkos::parallel_for(
      Kokkos::RangePolicy<>(PetscGetKokkosExecutionSpace(), 0, n_cells), KOKKOS_LAMBDA(PetscInt c) {

         PetscInt m = mat_id_d(c);
         for (PetscInt b = 0; b < n_boxes; b++) {
            bool inside = true;
            for (PetscInt d = 0; d < dim; d++) {
               const PetscScalar x = centroid_d(3 * c + d);
               if (PetscRealPart(x) < PetscRealPart(box_lohi_d(2 * dim * b + 2 * d)) || \
                   PetscRealPart(x) > PetscRealPart(box_lohi_d(2 * dim * b + 2 * d + 1))) inside = false;
            }
            if (inside) m = box_material_d(b);
         }
         mat_id_d(c) = m;
      });
}

// Check and upload the flattened boxes and paint them over mat_id_d (n_cells
// entries, centroids 3 per cell), later ones winning
static inline PetscErrorCode PaintFlatBoxes(MPI_Comm comm, PetscInt dim, PetscInt n_cells, \
   const PetscScalarKokkosView &centroid_d, PetscInt n_boxes, const std::vector<PetscScalar> &box_lohi, \
   const std::vector<PetscInt> &box_material, PetscIntKokkosView &mat_id_d)
{
   PetscFunctionBeginUser;

   // We allocate device memory below, and PETSc brings Kokkos up lazily
   PetscCall(PetscKokkosInitializeCheck());

   PetscCheck((PetscInt)mat_id_d.extent(0) == n_cells, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, \
      "mat_id_d covers %" PetscInt_FMT " cells but there are %" PetscInt_FMT " local cells", \
      (PetscInt)mat_id_d.extent(0), n_cells);
   for (PetscInt b = 0; b < n_boxes; b++) {
      PetscCheck(box_material[b] >= 0, comm, PETSC_ERR_ARG_OUTOFRANGE, \
         "box %" PetscInt_FMT "'s material index %" PetscInt_FMT " is negative", b, box_material[b]);
      for (PetscInt d = 0; d < dim; d++) {
         PetscCheck(PetscRealPart(box_lohi[2 * dim * b + 2 * d]) <= PetscRealPart(box_lohi[2 * dim * b + 2 * d + 1]), \
            comm, PETSC_ERR_ARG_OUTOFRANGE, "box %" PetscInt_FMT " is inside out on axis %" PetscInt_FMT \
            " - give each axis as lo, hi with lo <= hi", b, d);
      }
   }

   PetscScalarKokkosView box_lohi_d("box_lohi_d", 2 * dim * n_boxes);
   PetscIntKokkosView box_material_d("box_material_d", n_boxes);
   if (n_boxes > 0) {
      PetscScalarKokkosViewHostUnmanaged box_lohi_h(const_cast<PetscScalar *>(box_lohi.data()), 2 * dim * n_boxes);
      PetscIntKokkosViewHostUnmanaged box_material_h(const_cast<PetscInt *>(box_material.data()), n_boxes);
      Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), box_lohi_d, box_lohi_h);
      Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), box_material_d, box_material_h);
      // The copies are asynchronous and the host boxes are the caller's
      PetscGetKokkosExecutionSpace().fence();
   }

   PaintBoxesKernel(mat_id_d, centroid_d, box_lohi_d, box_material_d, n_boxes, dim, n_cells);

   PetscFunctionReturn(PETSC_SUCCESS);
}

// "Cell Sets" label value -> material, over the given cell points (any
// subset of the local mesh, in the order the mat_id_d view is indexed in).
// The background everywhere else; errors if the map is non-empty and the mesh
// has no "Cell Sets" label
static inline PetscErrorCode PaintCellSets(DM dm, MPI_Comm comm, PetscInt background_material, \
   const std::map<PetscInt, PetscInt> &label_to_material, const std::vector<PetscInt> &cell_points, \
   PetscIntKokkosView &mat_id_d)
{
   DMLabel cell_sets = NULL;

   PetscFunctionBeginUser;

   // We allocate device memory below, and PETSc brings Kokkos up lazily
   PetscCall(PetscKokkosInitializeCheck());

   PetscCheck(background_material >= 0, comm, PETSC_ERR_ARG_OUTOFRANGE, \
      "background material index %" PetscInt_FMT " is negative", background_material);
   for (const auto &entry : label_to_material) {
      PetscCheck(entry.second >= 0, comm, PETSC_ERR_ARG_OUTOFRANGE, "cell set %" PetscInt_FMT \
         " maps to a negative material index %" PetscInt_FMT, entry.first, entry.second);
   }

   PetscCall(DMGetLabel(dm, "Cell Sets", &cell_sets));
   PetscCheck(cell_sets || label_to_material.empty(), comm, PETSC_ERR_ARG_WRONG, \
      "cell sets were given materials but the mesh has no \"Cell Sets\" label");

   const PetscInt n_cells = (PetscInt)cell_points.size();
   std::vector<PetscInt> mat_id(n_cells, background_material);
   if (cell_sets) {
      for (PetscInt k = 0; k < n_cells; k++) {
         PetscInt value = -1;
         PetscCall(DMLabelGetValue(cell_sets, cell_points[k], &value));
         const auto found = label_to_material.find(value);
         if (found != label_to_material.end()) mat_id[k] = found->second;
      }
   }

   mat_id_d = PetscIntKokkosView("mat_id_d", n_cells);
   PetscIntKokkosViewHostUnmanaged mat_id_h(mat_id.data(), n_cells);
   Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), mat_id_d, mat_id_h);
   // The copy is asynchronous and mat_id dies here
   PetscGetKokkosExecutionSpace().fence();

   PetscFunctionReturn(PETSC_SUCCESS);
}

#endif
