#include "ubolt/flux_output.hpp"
#include "petsc_kokkos.hpp"
#include "ubolt/structured_fd_1d.hpp"
#include "ubolt/structured_fd_2d.hpp"
#include "ubolt/structured_fd_3d.hpp"
#include "ubolt/unstructured_cg.hpp"
#include "ubolt/unstructured_dg.hpp"
#include <petscdmda.h>
#include <petscdmplex.h>
#include <petscviewer.h>
#include <algorithm>
#include <cstdio>
#include <string>
#include <vector>

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// One array of a VTK XML file: the element it sits in, and this rank's data in
// the file's own type
struct VTKArray {
   const char *section;
   std::string name;
   const char *type;
   int n_components;
   const void *data;
   PetscInt64 n_bytes;
};

// Write a VTK XML file: one piece per rank that has cells, its arrays as raw
// binary after the XML, each behind its size in bytes. `grid` is the dataset
// type with its attributes, `piece` this rank's piece's attributes (empty for a
// rank with no cells); arrays of one section are adjacent. PETSc's own VTK
// viewer has one value per mesh node and straight-sided cells, which is not
// enough for a cell with a solution of its own
static PetscErrorCode WriteVTKXML(MPI_Comm comm, const std::string &type, const std::string &grid, const std::string &piece, \
   const std::vector<VTKArray> &arrays, const char *filename)
{
   constexpr size_t PIECE_LEN = 128;
   constexpr PetscMPIInt TAG = 0;
   const size_t n_arrays = arrays.size();
   PetscMPIInt rank, size;
   MPI_Comm own = MPI_COMM_NULL;
   FILE *fp = NULL;

   PetscFunctionBeginUser;

   PetscCallMPI(MPI_Comm_dup(comm, &own));
   PetscCallMPI(MPI_Comm_rank(own, &rank));
   PetscCallMPI(MPI_Comm_size(own, &size));

   std::vector<char> mine(PIECE_LEN, '\0'), pieces(PIECE_LEN * (size_t)size);
   PetscCheck(piece.size() < PIECE_LEN, PETSC_COMM_SELF, PETSC_ERR_PLIB, "a piece's attributes are too long");
   std::copy(piece.begin(), piece.end(), mine.begin());
   PetscCallMPI(MPI_Allgather(mine.data(), (PetscMPIInt)PIECE_LEN, MPI_CHAR, pieces.data(), (PetscMPIInt)PIECE_LEN, MPI_CHAR, own));
   std::vector<PetscInt64> n_bytes(n_arrays), all_bytes(n_arrays * (size_t)size);
   for (size_t a = 0; a < n_arrays; a++) n_bytes[a] = arrays[a].n_bytes;
   PetscCallMPI(MPI_Allgather(n_bytes.data(), (PetscMPIInt)n_arrays, MPIU_INT64, all_bytes.data(), (PetscMPIInt)n_arrays, MPIU_INT64, own));

   // The same on every rank; only rank 0 writes it
   std::string header = "<?xml version=\"1.0\"?>\n<VTKFile type=\"" + type + "\" version=\"0.1\" byte_order=\"" + \
      (PetscBinaryBigEndian() ? "BigEndian" : "LittleEndian") + "\" header_type=\"UInt64\">\n  <" + grid + ">\n";
   PetscInt64 at = 0;
   for (PetscMPIInt r = 0; r < size; r++) {
      const char *r_piece = &pieces[PIECE_LEN * (size_t)r];
      if (!r_piece[0]) continue;
      header += std::string("    <Piece ") + r_piece + ">\n";
      for (size_t a = 0; a < n_arrays; a++) {
         const std::string section = arrays[a].section;
         if (a == 0 || section != arrays[a - 1].section) header += "      <" + section + ">\n";
         header += std::string("        <DataArray type=\"") + arrays[a].type + "\" Name=\"" + arrays[a].name + \
            "\" NumberOfComponents=\"" + std::to_string(arrays[a].n_components) + "\" format=\"appended\" offset=\"" + \
            std::to_string(at) + "\" />\n";
         at += (PetscInt64)sizeof(PetscInt64) + all_bytes[n_arrays * (size_t)r + a];
         if (a + 1 == n_arrays || section != arrays[a + 1].section) header += "      </" + section + ">\n";
      }
      header += "    </Piece>\n";
   }
   header += "  </" + type + ">\n  <AppendedData encoding=\"raw\">\n_";

   // Rank 0 receives everyone's arrays, in file order, and writes. A write that
   // fails (a full disk, a path that cannot be opened) must not leave the loop:
   // the other ranks are sending. It is every rank's error at the end
   int written = 1;
   auto write = [&](const void *data, size_t n) {
      if (written && fwrite(data, 1, n, fp) != n) written = 0;
   };
   if (rank == 0) {
      fp = fopen(filename, "wb");
      if (!fp) written = 0;
      write(header.data(), header.size());
   }
   for (PetscMPIInt r = 0; r < size; r++) {
      if (!pieces[PIECE_LEN * (size_t)r]) continue;
      for (size_t a = 0; a < n_arrays; a++) {
         const PetscInt64 n = all_bytes[n_arrays * (size_t)r + a];
         const void *data = arrays[a].data;
         std::vector<char> received;
         if (rank == r && rank != 0) PetscCallMPI(MPIU_Send(data, (MPIU_Count)n, MPI_BYTE, 0, TAG, own));
         if (rank != 0) continue;
         if (r != 0) {
            received.resize((size_t)n);
            PetscCallMPI(MPIU_Recv(received.data(), (MPIU_Count)n, MPI_BYTE, r, TAG, own, MPI_STATUS_IGNORE));
            data = received.data();
         }
         write(&n, sizeof(n));
         write(data, (size_t)n);
      }
   }
   if (rank == 0) {
      const std::string footer = "\n  </AppendedData>\n</VTKFile>\n";
      write(footer.data(), footer.size());
      // What is still buffered is written here
      if (fp && fclose(fp) != 0) written = 0;
   }
   PetscCallMPI(MPI_Bcast(&written, 1, MPI_INT, 0, own));
   PetscCallMPI(MPI_Comm_free(&own));
   PetscCheck(written, comm, PETSC_ERR_FILE_WRITE, "could not write %s", filename);

   PetscFunctionReturn(PETSC_SUCCESS);
}

// Per-cell fields on the host as the file's doubles
static PetscErrorCode CellFieldsToHost(PetscInt n_fields, const UboltCellField *fields, std::vector<std::vector<double>> &host)
{
   PetscFunctionBeginUser;

   host.resize(n_fields);
   for (PetscInt f = 0; f < n_fields; f++) {
      auto values_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), fields[f].values);
      Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), values_h, fields[f].values);
      PetscGetKokkosExecutionSpace().fence();
      for (size_t c = 0; c < values_h.extent(0); c++) host[f].push_back((double)PetscRealPart(values_h(c)));
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The structured path: the box's true cells, [i dx, (i + 1) dx] on each axis,
// one constant in each. (PETSc's viewer would make every cell a POINT of a grid
// one cell smaller.) The local cells are the owned patch, x fastest, which is
// VTK's order for a piece's cells. .vts spells out the points, .vtr the axes
static PetscErrorCode WriteStructuredVTK(const Discretisation &disc, PetscInt n_fields, const UboltCellField *fields, \
   PetscBool rectilinear, const char *filename)
{
   PetscInt dim = 0, n[3] = {1, 1, 1}, start[3] = {0, 0, 0}, m[3] = {1, 1, 1};
   PetscReal h[3] = {0.0, 0.0, 0.0};
   std::vector<std::vector<double>> values;
   std::vector<double> axis[3], points;
   std::vector<VTKArray> arrays;

   PetscFunctionBeginUser;

   if (const StructuredFD1D *fd = dynamic_cast<const StructuredFD1D *>(&disc)) {
      h[0] = PetscRealPart(fd->dx());
   } else if (const StructuredFD2D *fd = dynamic_cast<const StructuredFD2D *>(&disc)) {
      h[0] = PetscRealPart(fd->dx());
      h[1] = PetscRealPart(fd->dy());
   } else if (const StructuredFD3D *fd = dynamic_cast<const StructuredFD3D *>(&disc)) {
      h[0] = PetscRealPart(fd->dx());
      h[1] = PetscRealPart(fd->dy());
      h[2] = PetscRealPart(fd->dz());
   } else SETERRQ(disc.comm(), PETSC_ERR_SUP, "no output for this DMDA backend");
   PetscCall(DMDAGetInfo(disc.dm(), &dim, &n[0], &n[1], &n[2], NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL));
   PetscCall(DMDAGetCorners(disc.dm(), &start[0], &start[1], &start[2], &m[0], &m[1], &m[2]));

   // An extent counts points; an axis the problem does not have is one point
   std::string whole, mine;
   for (PetscInt d = 0; d < 3; d++) {
      const PetscInt lo = d < dim ? start[d] : 0, hi = d < dim ? start[d] + m[d] : 0;
      whole += std::to_string(0) + " " + std::to_string(d < dim ? n[d] : 0) + (d < 2 ? " " : "");
      mine += std::to_string(lo) + " " + std::to_string(hi) + (d < 2 ? " " : "");
      for (PetscInt i = lo; i <= hi; i++) axis[d].push_back((double)(h[d] * (PetscReal)i));
   }
   const std::string type = rectilinear ? "RectilinearGrid" : "StructuredGrid";
   const PetscBool empty = (PetscBool)(m[0] * m[1] * m[2] == 0);
   if (rectilinear) {
      const char *names[3] = {"x", "y", "z"};
      for (PetscInt d = 0; d < 3; d++) arrays.push_back({"Coordinates", names[d], "Float64", 1, axis[d].data(), (PetscInt64)(8 * axis[d].size())});
   } else {
      for (double z : axis[2]) for (double y : axis[1]) for (double x : axis[0]) points.insert(points.end(), {x, y, z});
      arrays.push_back({"Points", "Position", "Float64", 3, points.data(), (PetscInt64)(8 * points.size())});
   }
   PetscCall(CellFieldsToHost(n_fields, fields, values));
   for (PetscInt f = 0; f < n_fields; f++) arrays.push_back({"CellData", fields[f].name, "Float64", 1, values[f].data(), (PetscInt64)(8 * values[f].size())});
   PetscCall(WriteVTKXML(disc.comm(), type, type + " WholeExtent=\"" + whole + "\"", \
      empty ? "" : "Extent=\"" + mine + "\"", arrays, filename));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A dof-1 twin of a plex backend's mesh: a clone (it shares the topology and
// copies the labels and coordinates, so nothing here touches the backend's DM)
// with one dof on every point of the stratum [start, end) - cells, or the
// vertices for the CG flux - under one field with an EMPTY name: the writer
// names each array vec name + field name, and on a section with no fields at
// all it prints a null field name ("scalar_flux(null)"). A POINT array is
// named vec name + field name + "." + component name whatever the component
// count, so `component` gives it a real one
static PetscErrorCode CreateStratumTwin(DM dm, PetscInt start, PetscInt end, const char *component, DM *twin)
{
   MPI_Comm comm = PetscObjectComm((PetscObject)dm);
   PetscSection sec = NULL;
   PetscInt p_start = 0, p_end = 0;

   PetscFunctionBeginUser;

   PetscCall(DMClone(dm, twin));
   PetscCall(DMPlexGetChart(*twin, &p_start, &p_end));
   PetscCall(PetscSectionCreate(comm, &sec));
   PetscCall(PetscSectionSetNumFields(sec, 1));
   PetscCall(PetscSectionSetFieldName(sec, 0, ""));
   if (component) PetscCall(PetscSectionSetComponentName(sec, 0, 0, component));
   PetscCall(PetscSectionSetChart(sec, p_start, p_end));
   for (PetscInt p = start; p < end; p++) {
      PetscCall(PetscSectionSetDof(sec, p, 1));
      PetscCall(PetscSectionSetFieldDof(sec, p, 0, 1));
   }
   PetscCall(PetscSectionSetUp(sec));
   PetscCall(DMSetLocalSection(*twin, sec));
   PetscCall(PetscSectionDestroy(&sec));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// PETSc's VTU writer writes EVERY cell of each rank's local mesh unless a "vtk"
// label marks the ones to write, and the plex backends' meshes carry an
// overlap - so the twin labels the cells this rank owns (owned[c - c_start])
// and each cell appears in the file exactly once
static PetscErrorCode LabelOwnedCells(DM twin, PetscInt c_start, const std::vector<PetscInt> &owned)
{
   DMLabel vtk_label = NULL;

   PetscFunctionBeginUser;

   PetscCall(DMCreateLabel(twin, "vtk"));
   PetscCall(DMGetLabel(twin, "vtk", &vtk_label));
   for (size_t k = 0; k < owned.size(); k++) {
      if (owned[k]) PetscCall(DMLabelSetValue(vtk_label, c_start + (PetscInt)k, 1));
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The DG0 path: every field a global Vec on the cell twin, written as a .vtu.
// A cell's vector index is read from the twin's own global section (offset -
// rstart) rather than assumed: the backend's local cell k is the k-th owned
// cell in point order (CheckPlexStratumLayout asserts the global numbering
// follows that), and this map is what ties the two together here
static PetscErrorCode WritePlexVTU(DM dm, PetscInt local_cells, PetscInt n_fields, \
   const char *const names[], const PetscScalar *const values[], const char *filename)
{
   MPI_Comm comm = PetscObjectComm((PetscObject)dm);
   DM flux_dm = NULL;
   PetscSection gsec = NULL;
   PetscViewer viewer = NULL;
   Vec probe = NULL;
   PetscInt c_start = 0, c_end = 0, rstart = 0, k = 0;
   std::vector<PetscInt> vec_index(local_cells, -1);
   std::vector<Vec> fields(n_fields, NULL);

   PetscFunctionBeginUser;

   PetscCall(DMPlexGetHeightStratum(dm, 0, &c_start, &c_end));
   PetscCall(CreateStratumTwin(dm, c_start, c_end, NULL, &flux_dm));
   PetscCall(DMGetGlobalSection(flux_dm, &gsec));

   PetscCall(DMCreateGlobalVector(flux_dm, &probe));
   PetscCall(VecGetOwnershipRange(probe, &rstart, NULL));
   PetscCall(VecDestroy(&probe));

   std::vector<PetscInt> owned(c_end - c_start, 0);
   for (PetscInt c = c_start; c < c_end; c++) {
      PetscInt g = 0;
      PetscCall(PetscSectionGetOffset(gsec, c, &g));
      // Overlap ghosts are encoded negative - someone else writes them
      if (g < 0) continue;
      PetscCheck(k < local_cells, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, \
         "the mesh owns more cells than the phase space's %" PetscInt_FMT, local_cells);
      vec_index[k++] = g - rstart;
      owned[c - c_start] = 1;
   }
   PetscCheck(k == local_cells, PETSC_COMM_SELF, PETSC_ERR_ARG_INCOMP, "the mesh owns %" PetscInt_FMT \
      " cells but the phase space has %" PetscInt_FMT, k, local_cells);
   PetscCall(LabelOwnedCells(flux_dm, c_start, owned));

   // The VTK viewer queues each Vec and writes them all as fields of the one
   // file when it is destroyed, so the viewer goes first and the Vecs after
   PetscCall(PetscViewerVTKOpen(comm, filename, FILE_MODE_WRITE, &viewer));
   for (PetscInt f = 0; f < n_fields; f++) {
      PetscScalar *field_a = nullptr;
      PetscCall(DMCreateGlobalVector(flux_dm, &fields[f]));
      PetscCall(PetscObjectSetName((PetscObject)fields[f], names[f]));
      PetscCall(VecGetArray(fields[f], &field_a));
      for (PetscInt c = 0; c < local_cells; c++) field_a[vec_index[c]] = values[f][c];
      PetscCall(VecRestoreArray(fields[f], &field_a));
      PetscCall(VecView(fields[f], viewer));
   }

   PetscCall(PetscViewerDestroy(&viewer));
   for (auto &field : fields) PetscCall(VecDestroy(&field));
   PetscCall(DMDestroy(&flux_dm));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The CG path: the flux lives on VERTICES, so it is POINT data on a vertex
// twin ("scalar_flux.nodal"), and the per-element extras CELL data on a cell
// twin. Each rank writes the cells it owns and their vertices, so the overlap
// vertices of those cells need their owners' values: the owned flux goes into
// the vertex twin's global Vec by its own global section and out to its local
// Vec. Fields from two grids in one file are queued through
// PetscViewerVTKAddField directly with checkdm off, since VecView would refuse
// the second grid; the writer reads each field through its own Vec's DM, and
// the viewer takes over the local Vecs
static PetscErrorCode WriteCGVTU(const PhaseSpace &ps, const UnstructuredCG &disc, const PetscScalar *flux, \
   PetscInt n_extra, const UboltCellField *extra, const char *filename)
{
   MPI_Comm comm = PetscObjectComm((PetscObject)disc.dm());
   PetscInt v_start = 0, v_end = 0, c_start = 0, c_end = 0, rstart = 0;
   DM vertex_twin = NULL, cell_twin = NULL;
   PetscSection gsec = NULL, lsec = NULL;
   PetscViewer viewer = NULL;
   Vec flux_global = NULL, flux_local = NULL;

   PetscFunctionBeginUser;

   PetscCall(DMPlexGetDepthStratum(disc.dm(), 0, &v_start, &v_end));
   PetscCall(DMPlexGetHeightStratum(disc.dm(), 0, &c_start, &c_end));
   const std::vector<PetscInt> &cell_owned = disc.element_owned_host();

   PetscCall(CreateStratumTwin(disc.dm(), v_start, v_end, "nodal", &vertex_twin));
   PetscCall(LabelOwnedCells(vertex_twin, c_start, cell_owned));
   PetscCall(DMGetGlobalSection(vertex_twin, &gsec));
   PetscCall(DMCreateGlobalVector(vertex_twin, &flux_global));
   PetscCall(VecGetOwnershipRange(flux_global, &rstart, NULL));
   {
      PetscScalar *a = nullptr;
      const std::vector<PetscInt> &owned_lv = disc.owned_local_vertex_host();
      PetscCall(VecGetArray(flux_global, &a));
      for (PetscInt k = 0; k < ps.local_cells; k++) {
         PetscInt g = 0;
         PetscCall(PetscSectionGetOffset(gsec, v_start + owned_lv[k], &g));
         PetscCheck(g >= 0, PETSC_COMM_SELF, PETSC_ERR_PLIB, "owned vertex %" PetscInt_FMT " has no global offset", k);
         a[g - rstart] = flux[k];
      }
      PetscCall(VecRestoreArray(flux_global, &a));
   }
   PetscCall(DMCreateLocalVector(vertex_twin, &flux_local));
   PetscCall(DMGlobalToLocal(vertex_twin, flux_global, INSERT_VALUES, flux_local));
   PetscCall(VecDestroy(&flux_global));
   PetscCall(PetscObjectSetName((PetscObject)flux_local, "scalar_flux"));

   PetscCall(PetscViewerVTKOpen(comm, filename, FILE_MODE_WRITE, &viewer));
   PetscCall(PetscViewerVTKAddField(viewer, (PetscObject)vertex_twin, DMPlexVTKWriteAll, 0, PETSC_VTK_POINT_FIELD, \
      PETSC_FALSE, (PetscObject)flux_local));

   if (n_extra > 0) {
      PetscCall(CreateStratumTwin(disc.dm(), c_start, c_end, NULL, &cell_twin));
      PetscCall(LabelOwnedCells(cell_twin, c_start, cell_owned));
      PetscCall(DMGetLocalSection(cell_twin, &lsec));
      for (PetscInt f = 0; f < n_extra; f++) {
         Vec loc = NULL;
         PetscScalar *a = nullptr;
         auto values_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), extra[f].values);
         Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), values_h, extra[f].values);
         PetscGetKokkosExecutionSpace().fence();
         PetscCall(DMCreateLocalVector(cell_twin, &loc));
         PetscCall(PetscObjectSetName((PetscObject)loc, extra[f].name));
         PetscCall(VecGetArray(loc, &a));
         for (PetscInt c = c_start; c < c_end; c++) {
            PetscInt off = 0;
            PetscCall(PetscSectionGetOffset(lsec, c, &off));
            a[off] = values_h(c - c_start);
         }
         PetscCall(VecRestoreArray(loc, &a));
         PetscCall(PetscViewerVTKAddField(viewer, (PetscObject)vertex_twin, DMPlexVTKWriteAll, 0, \
            PETSC_VTK_CELL_FIELD, PETSC_FALSE, (PetscObject)loc));
      }
   }

   PetscCall(PetscViewerDestroy(&viewer));
   PetscCall(DMDestroy(&cell_twin));
   PetscCall(DMDestroy(&vertex_twin));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PetscErrorCode UboltWritePointFieldsVTU(const UnstructuredDG &disc, PetscInt n_point, const UboltPointField *point, \
   PetscInt n_extra, const UboltCellField *extra, const char *filename)
{
   MPI_Comm comm = disc.comm();
   PetscMPIInt rank;
   PetscBool is_vtu = PETSC_FALSE;
   std::vector<PetscInt> type, offset;
   std::vector<PetscReal> x, value;

   PetscFunctionBeginUser;

   PetscCall(PetscStrendswith(filename, ".vtu", &is_vtu));
   PetscCheck(is_vtu, comm, PETSC_ERR_ARG_WRONG, "'%s' must end in .vtu", filename);
   PetscCall(disc.output_cells(type, offset, x, value));
   const size_t nc = type.size(), np = (size_t)offset.back();
   for (PetscInt f = 0; f < n_point; f++) {
      PetscCheck(point[f].values.size() == np, comm, PETSC_ERR_ARG_INCOMP, "point field '%s' has %zu values but " \
         "there are %zu output points", point[f].name, point[f].values.size(), np);
   }
   for (PetscInt f = 0; f < n_extra; f++) {
      PetscCheck(extra[f].values.extent(0) == nc, comm, PETSC_ERR_ARG_INCOMP, "extra field '%s' covers %zu " \
         "entries but there are %zu local cells", extra[f].name, (size_t)extra[f].values.extent(0), nc);
   }
   PetscCallMPI(MPI_Comm_rank(comm, &rank));

   // The file's own types, whatever PETSc's are
   std::vector<int> conn(np), ends(nc), owner(nc, (int)rank);
   std::vector<unsigned char> types(nc);
   std::vector<double> position(x.begin(), x.end());
   std::vector<std::vector<double>> cell_values, point_values(n_point);
   for (size_t p = 0; p < np; p++) conn[p] = (int)p;
   for (size_t c = 0; c < nc; c++) {
      ends[c] = (int)offset[c + 1];
      types[c] = (unsigned char)type[c];
   }
   PetscCall(CellFieldsToHost(n_extra, extra, cell_values));
   for (PetscInt f = 0; f < n_point; f++) point_values[f].assign(point[f].values.begin(), point[f].values.end());

   std::vector<VTKArray> arrays = {{"Points", "Position", "Float64", 3, position.data(), (PetscInt64)(24 * np)}, \
      {"Cells", "connectivity", "Int32", 1, conn.data(), (PetscInt64)(4 * np)}, \
      {"Cells", "offsets", "Int32", 1, ends.data(), (PetscInt64)(4 * nc)}, \
      {"Cells", "types", "UInt8", 1, types.data(), (PetscInt64)nc}, \
      {"CellData", "Rank", "Int32", 1, owner.data(), (PetscInt64)(4 * nc)}};
   for (PetscInt f = 0; f < n_extra; f++) arrays.push_back({"CellData", extra[f].name, "Float64", 1, cell_values[f].data(), (PetscInt64)(8 * nc)});
   for (PetscInt f = 0; f < n_point; f++) arrays.push_back({"PointData", point[f].name, "Float64", 1, point_values[f].data(), (PetscInt64)(8 * np)});
   PetscCall(WriteVTKXML(comm, "UnstructuredGrid", "UnstructuredGrid", nc == 0 ? "" : "NumberOfPoints=\"" + \
      std::to_string(np) + "\" NumberOfCells=\"" + std::to_string(nc) + "\"", arrays, filename));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PetscErrorCode UboltWriteScalarFluxVTK(const PhaseSpace &ps, \
   const Discretisation &disc, const AngularQuadrature &quad, Vec psi, PetscInt n_extra, \
   const UboltCellField *extra, const char *filename)
{
   MPI_Comm comm = PetscObjectComm((PetscObject)psi);
   PetscInt local_rows = 0;

   PetscFunctionBeginUser;

   PetscCall(ps.check_decomposed());
   PetscCheck(quad.n_angles() == ps.n_angles, comm, PETSC_ERR_ARG_INCOMP, \
      "quadrature has %" PetscInt_FMT " angles but the phase space has %" PetscInt_FMT, \
      quad.n_angles(), ps.n_angles);
   PetscCall(VecGetLocalSize(psi, &local_rows));
   PetscCheck(local_rows == ps.local_rows(), comm, PETSC_ERR_ARG_INCOMP, \
      "psi has %" PetscInt_FMT " local rows but the phase space says %" PetscInt_FMT, \
      local_rows, ps.local_rows());

   // The shared angular integral, so what gets written is bit-identical with
   // what the terms integrate. Per node - (cell, basis), or vertex on CG
   PetscScalar2DKokkosView scalar_flux_d("scalar_flux_d", ps.local_nodes(), 1);
   PetscCall(UboltAngularIntegral(psi, ps.n_angles, quad.w_d(), scalar_flux_d));
   PetscCall(UboltWriteScalarFluxVTKFromPhi(ps, disc, scalar_flux_d, n_extra, extra, filename));

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PetscErrorCode UboltWriteScalarFluxVTKFromPhi(const PhaseSpace &ps, \
   const Discretisation &disc, const PetscScalar2DKokkosView &scalar_flux_d, PetscInt n_extra, \
   const UboltCellField *extra, const char *filename)
{
   MPI_Comm comm = disc.comm();
   PetscBool is_plex = PETSC_FALSE, is_vts = PETSC_FALSE, is_vtr = PETSC_FALSE, is_vtu = PETSC_FALSE;
   // Host side, output time: the one backend whose unknowns are not per cell
   const UnstructuredCG *cg = dynamic_cast<const UnstructuredCG *>(&disc);

   PetscFunctionBeginUser;

   PetscCall(ps.check_decomposed());
   PetscCheck((PetscInt)scalar_flux_d.extent(0) == ps.local_nodes() && scalar_flux_d.extent(1) == 1, comm, \
      PETSC_ERR_ARG_INCOMP, "the scalar flux is (%" PetscInt_FMT ", %" PetscInt_FMT ") but the phase space " \
      "has %" PetscInt_FMT " local nodes", (PetscInt)scalar_flux_d.extent(0), (PetscInt)scalar_flux_d.extent(1), \
      ps.local_nodes());
   PetscCheck(n_extra == 0 || extra, comm, PETSC_ERR_ARG_NULL, \
      "%" PetscInt_FMT " extra fields asked for but none given", n_extra);
   for (PetscInt f = 0; f < n_extra; f++) {
      PetscCheck((PetscInt)extra[f].values.extent(0) == disc.n_material_entries(), comm, PETSC_ERR_ARG_INCOMP, \
         "extra field '%s' covers %" PetscInt_FMT " entries but the backend has %" PetscInt_FMT \
         " (local cells, local elements on CG-SUPG)", extra[f].name, (PetscInt)extra[f].values.extent(0), \
         disc.n_material_entries());
   }

   // The extension is what tells PETSc's VTK viewer which format to write, and
   // the format is the mesh's: fail up front with the reason rather than
   // letting the viewer refuse the file at destroy time
   PetscCall(PetscObjectTypeCompare((PetscObject)disc.dm(), DMPLEX, &is_plex));
   PetscCall(PetscStrendswith(filename, ".vts", &is_vts));
   PetscCall(PetscStrendswith(filename, ".vtr", &is_vtr));
   PetscCall(PetscStrendswith(filename, ".vtu", &is_vtu));
   if (is_plex) {
      PetscCheck(is_vtu, comm, PETSC_ERR_ARG_WRONG, \
         "'%s': a scalar flux on the unstructured (DMPlex) backends writes the VTK unstructured " \
         "format, so the filename must end in .vtu (.vts/.vtr are for the structured backends)", filename);
   } else {
      PetscCheck(is_vts || is_vtr, comm, PETSC_ERR_ARG_WRONG, \
         "'%s': a scalar flux on a DMDA writes the VTK structured formats, so the " \
         "filename must end in .vts or .vtr (.vtu is for the unstructured DMPlex backends)", filename);
   }

   // The (nodes, 1) view is contiguous (a trailing extent of 1 is the same
   // under either layout), so the mirror's data() is the field in local node
   // order
   auto flux_h = Kokkos::create_mirror_view(Kokkos::HostSpace(), scalar_flux_d);
   Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), flux_h, scalar_flux_d);
   PetscGetKokkosExecutionSpace().fence();

   if (cg) {
      PetscCall(WriteCGVTU(ps, *cg, flux_h.data(), n_extra, extra, filename));
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   // More than a constant per cell, or curved cells: the DG backend's own cells
   const UnstructuredDG *dg = dynamic_cast<const UnstructuredDG *>(&disc);
   if (dg && dg->n_basis() > 1) {
      const PetscInt nb = dg->n_basis();
      std::vector<PetscInt> type, offset;
      std::vector<PetscReal> x, value;
      UboltPointField flux = {"scalar_flux", {}};
      PetscCall(dg->output_cells(type, offset, x, value));
      flux.values.assign(offset.back(), 0.0);
      for (PetscInt c = 0; c < ps.local_cells; c++) {
         for (PetscInt p = offset[c]; p < offset[c + 1]; p++) {
            for (PetscInt i = 0; i < nb; i++) flux.values[p] += value[p * nb + i] * PetscRealPart(flux_h.data()[c * nb + i]);
         }
      }
      PetscCall(UboltWritePointFieldsVTU(*dg, 1, &flux, n_extra, extra, filename));
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   // One constant per cell from here
   const PetscBool curved = (PetscBool)(dg && dg->uses_quadrature());
   if (!is_plex || curved) {
      PetscScalarKokkosView flux_d("flux_d", ps.local_cells);
      Kokkos::parallel_for(Kokkos::RangePolicy<>(PetscGetKokkosExecutionSpace(), 0, ps.local_cells), \
         KOKKOS_LAMBDA(PetscInt c) { flux_d(c) = scalar_flux_d(c, 0); });
      std::vector<UboltCellField> fields = {{"scalar_flux", flux_d}};
      fields.insert(fields.end(), extra, extra + n_extra);
      if (curved) PetscCall(UboltWritePointFieldsVTU(*dg, 0, NULL, 1 + n_extra, fields.data(), filename));
      else PetscCall(WriteStructuredVTK(disc, 1 + n_extra, fields.data(), is_vtr, filename));
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   std::vector<PetscScalar> cell_flux(flux_h.data(), flux_h.data() + ps.local_cells);
   std::vector<decltype(Kokkos::create_mirror_view(Kokkos::HostSpace(), extra[0].values))> extra_h;
   std::vector<const char *> names(1 + n_extra);
   std::vector<const PetscScalar *> values(1 + n_extra);
   names[0] = "scalar_flux";
   values[0] = cell_flux.data();
   for (PetscInt f = 0; f < n_extra; f++) {
      extra_h.push_back(Kokkos::create_mirror_view(Kokkos::HostSpace(), extra[f].values));
      Kokkos::deep_copy(PetscGetKokkosExecutionSpace(), extra_h.back(), extra[f].values);
      names[1 + f] = extra[f].name;
      values[1 + f] = extra_h.back().data();
   }
   PetscGetKokkosExecutionSpace().fence();

   // Every field rides the same twin DM, which is what lets them share one file
   PetscCall(WritePlexVTU(disc.dm(), ps.local_cells, 1 + n_extra, names.data(), values.data(), filename));

   PetscFunctionReturn(PETSC_SUCCESS);
}
