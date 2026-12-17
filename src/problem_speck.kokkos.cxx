#include "ubolt/problem_spec.hpp"
// The vendored parser lives under src/external so it cannot be included from
// the public headers - a quote include resolves against this file's directory
#include "external/nlohmann/json.hpp"
#include <fstream>
#include <sstream>
#include <cstring>
#include <cstdint>
#include <limits>

using json = nlohmann::json;

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// JSON access helpers
//
// Every access is preceded by an explicit contains()/type check and the parse
// runs with exceptions disabled, so no nlohmann exception can ever cross a
// PetscCall frame. `file` in each signature is only for the error messages
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

static PetscErrorCode JsonGetInt(const json &obj, const char *key, const char *file, PetscInt *value)
{
   PetscFunctionBeginUser;

   PetscCheck(obj.contains(key), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: missing required key \"%s\"", file, key);
   const json &v = obj.at(key);
   PetscCheck(v.is_number_integer(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: \"%s\" must be an integer", file, key);
   // Read wide and range-check into PetscInt for the 32-bit-index builds
   const std::int64_t raw = v.get<std::int64_t>();
   PetscCheck(raw >= std::numeric_limits<PetscInt>::min() && raw <= std::numeric_limits<PetscInt>::max(), \
      PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "%s: \"%s\" = %" PetscInt64_FMT " does not fit in PetscInt", \
      file, key, (PetscInt64)raw);
   *value = (PetscInt)raw;

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

static PetscErrorCode JsonGetReal(const json &obj, const char *key, const char *file, PetscReal *value)
{
   PetscFunctionBeginUser;

   PetscCheck(obj.contains(key), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: missing required key \"%s\"", file, key);
   const json &v = obj.at(key);
   PetscCheck(v.is_number(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: \"%s\" must be a number", file, key);
   *value = (PetscReal)v.get<double>();

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A fixed-length array of numbers - mesh entries, intervals, boxes, xsection
// rows. The array itself must exist; expected_len is what the schema says
static PetscErrorCode JsonGetRealArray(const json &arr, const char *key, const char *file, \
   size_t expected_len, std::vector<PetscScalar> &values)
{
   PetscFunctionBeginUser;

   PetscCheck(arr.is_array() && arr.size() == expected_len, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: \"%s\" must be an array of %zu numbers", file, key, expected_len);
   values.resize(expected_len);
   for (size_t i = 0; i < expected_len; i++) {
      PetscCheck(arr.at(i).is_number(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: \"%s\"[%zu] must be a number", file, key, i);
      values[i] = (PetscScalar)arr.at(i).get<double>();
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The problem file is strict: any key not in `allowed` is a typo and an
// error. "_comment" is always allowed and ignored (JSON has no comments)
static PetscErrorCode JsonCheckKeys(const json &obj, const char *what, const char *file, \
   std::initializer_list<const char *> allowed)
{
   PetscFunctionBeginUser;

   for (const auto &item : obj.items()) {
      if (item.key() == "_comment") continue;
      bool known = false;
      for (const char *k : allowed) known = known || (item.key() == k);
      PetscCheck(known, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: unknown key \"%s\" in %s", file, item.key().c_str(), what);
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// Rank 0's half: read the problem file, splice in a path-valued materials
// file, and hand back one resolved JSON string for the broadcast
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

static PetscErrorCode ReadWholeFile(const char *path, std::string &contents)
{
   PetscFunctionBeginUser;

   std::ifstream f(path, std::ios::binary);
   PetscCheck(f.good(), PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, "could not open %s", path);
   std::ostringstream ss;
   ss << f.rdbuf();
   PetscCheck(!f.fail(), PETSC_COMM_SELF, PETSC_ERR_FILE_READ, "could not read %s", path);
   contents = ss.str();

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A relative path inside a problem file is relative to the problem file's own
// directory, not the working directory - materials paths and mesh files alike
static std::string ResolveRelative(const char *problem_path, const std::string &ref)
{
   if (ref.empty() || ref[0] == '/') return ref;
   const char *slash = strrchr(problem_path, '/');
   if (!slash) return ref;
   return std::string(problem_path, slash - problem_path + 1) + ref;
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

static PetscErrorCode ReadAndResolve(const char *problem_path, std::string &resolved)
{
   std::string text;

   PetscFunctionBeginUser;

   PetscCall(ReadWholeFile(problem_path, text));
   json root = json::parse(text, nullptr, /*allow_exceptions=*/false);
   PetscCheck(!root.is_discarded(), PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED, \
      "%s: not valid JSON", problem_path);

   // A string-valued materials entry is a path, relative to the problem
   // file's own directory - splice the file it names in so the broadcast
   // carries one self-contained tree
   if (root.contains("materials") && root.at("materials").is_string()) {
      const std::string mat_path = ResolveRelative(problem_path, root.at("materials").get<std::string>());
      PetscCall(ReadWholeFile(mat_path.c_str(), text));
      json mats = json::parse(text, nullptr, /*allow_exceptions=*/false);
      PetscCheck(!mats.is_discarded(), PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED, \
         "%s: not valid JSON (materials file named by %s)", mat_path.c_str(), problem_path);
      root["materials"] = std::move(mats);
   }

   // dump() writes doubles shortest-round-trip, so nothing is lost re-parsing
   resolved = root.dump();

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// The materials schema - the multigroup table plus UBOLT's Source.
// Tolerant of unknown keys: materials files authored by other codes carry
// fission fields and bookkeeping UBOLT has no use for yet
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

static PetscErrorCode ParseMaterials(const json &mats_j, const char *file, PetscInt *n_groups, \
   MaterialSpec &materials, std::vector<std::string> &material_names)
{
   std::vector<PetscScalar> row;

   PetscFunctionBeginUser;

   PetscCheck(mats_j.is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: \"materials\" must be a path string or an object", file);

   // The only representation UBOLT reads is the plain multigroup table -
   // absent means multigroup, so files that omit the key keep working
   if (mats_j.contains("representation")) {
      const json &rep = mats_j.at("representation");
      PetscCheck(rep.is_string() && rep.get<std::string>() == "multigroup", PETSC_COMM_SELF, \
         PETSC_ERR_SUP, "%s: only the \"multigroup\" materials representation is supported", file);
   }

   PetscCall(JsonGetInt(mats_j, "n_groups", file, n_groups));
   PetscCheck(*n_groups > 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
      "%s: n_groups must be positive, was given %" PetscInt_FMT, file, *n_groups);
   const size_t ng = (size_t)*n_groups;

   PetscCheck(mats_j.contains("materials") && mats_j.at("materials").is_array() && \
      !mats_j.at("materials").empty(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: \"materials\" must contain a non-empty materials array", file);
   const json &list = mats_j.at("materials");
   const PetscInt n_materials = (PetscInt)list.size();

   PetscCall(materials.create(n_materials, *n_groups));
   material_names.assign((size_t)n_materials, "");

   // ids must be dense 0..n-1 - they ARE the MaterialSpec indices, because
   // the tables reach device kernels (see material_spec.hpp). seen[] gives
   // the duplicate check
   std::vector<bool> seen((size_t)n_materials, false);
   for (const json &m : list) {

      PetscCheck(m.is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: each materials entry must be an object", file);
      PetscInt id = 0;
      PetscCall(JsonGetInt(m, "id", file, &id));
      PetscCheck(id >= 0 && id < n_materials, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
         "%s: material ids must be dense 0..%" PetscInt_FMT ", was given %" PetscInt_FMT, \
         file, n_materials - 1, id);
      PetscCheck(!seen[(size_t)id], PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: duplicate material id %" PetscInt_FMT, file, id);
      seen[(size_t)id] = true;

      if (m.contains("name")) {
         PetscCheck(m.at("name").is_string(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: material %" PetscInt_FMT ": \"name\" must be a string", file, id);
         material_names[(size_t)id] = m.at("name").get<std::string>();
      }

      PetscCheck(m.contains("Sigma_t"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: material %" PetscInt_FMT ": missing \"Sigma_t\"", file, id);
      PetscCall(JsonGetRealArray(m.at("Sigma_t"), "Sigma_t", file, ng, row));
      for (size_t g = 0; g < ng; g++) PetscCall(materials.set_sigma_t(id, (PetscInt)g, row[g]));

      // Sigma_s[from][to]: row g is everything scattering OUT of g, which is
      // exactly MaterialSpec's (g_from, g_to) ordering
      PetscCheck(m.contains("Sigma_s") && m.at("Sigma_s").is_array() && m.at("Sigma_s").size() == ng, \
         PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: material %" PetscInt_FMT ": \"Sigma_s\" must be an array of %zu rows", file, id, ng);
      for (size_t g_from = 0; g_from < ng; g_from++) {
         PetscCall(JsonGetRealArray(m.at("Sigma_s").at(g_from), "Sigma_s row", file, ng, row));
         for (size_t g_to = 0; g_to < ng; g_to++) {
            PetscCall(materials.set_sigma_s(id, (PetscInt)g_from, (PetscInt)g_to, row[g_to]));
         }
      }

      // UBOLT's one extension: the isotropic external source. Absent = 0
      if (m.contains("Source")) {
         PetscCall(JsonGetRealArray(m.at("Source"), "Source", file, ng, row));
         for (size_t g = 0; g < ng; g++) PetscCall(materials.set_source(id, (PetscInt)g, row[g]));
      }
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// A region's material is an id or a name from the materials table
static PetscErrorCode LookupMaterial(const json &ref, const char *file, \
   const std::vector<std::string> &material_names, PetscInt *material)
{
   PetscFunctionBeginUser;

   if (ref.is_string()) {
      const std::string name = ref.get<std::string>();
      for (size_t i = 0; i < material_names.size(); i++) {
         if (material_names[i] == name) {
            *material = (PetscInt)i;
            PetscFunctionReturn(PETSC_SUCCESS);
         }
      }
      SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: no material named \"%s\"", file, name.c_str());
   }

   PetscCheck(ref.is_number_integer(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: a material reference must be an id or a name", file);
   const std::int64_t raw = ref.get<std::int64_t>();
   PetscCheck(raw >= 0 && raw < (std::int64_t)material_names.size(), PETSC_COMM_SELF, \
      PETSC_ERR_ARG_OUTOFRANGE, "%s: material id %" PetscInt64_FMT " out of range, there are %zu materials", \
      file, (PetscInt64)raw, material_names.size());
   *material = (PetscInt)raw;

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// Does an object key name a DMPlex label value ("Cell Sets" / "Face Sets")?
// Those are non-negative integers written as decimal strings, digits only, so
// "3" is a label value and "left", "-1", "+3" and "3.0" are not. A digit
// string too big for PetscInt is an error rather than "not a label value" -
// it can only be a mistyped one. `what` names the key's object for the message
static PetscErrorCode ParseLabelKey(const std::string &key, const char *what, const char *file, \
   PetscBool *is_label, PetscInt *value)
{
   PetscFunctionBeginUser;

   *is_label = PETSC_FALSE;
   *value = -1;
   if (key.empty()) PetscFunctionReturn(PETSC_SUCCESS);
   for (const char c : key) {
      if (c < '0' || c > '9') PetscFunctionReturn(PETSC_SUCCESS);
   }
   std::int64_t raw = 0;
   for (const char c : key) {
      PetscCheck(raw <= ((std::int64_t)std::numeric_limits<PetscInt>::max() - (c - '0')) / 10, \
         PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, "%s: %s key \"%s\" does not fit in PetscInt", \
         file, what, key.c_str());
      raw = 10 * raw + (c - '0');
   }
   *is_label = PETSC_TRUE;
   *value = (PetscInt)raw;

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// One boundary_conditions entry, keyed by a face name or (unstructured only)
// a "Face Sets" value - `name` is the key as the file wrote it, for the
// messages, and `id` the label id it maps onto. A face is either the bare
// family string - "vacuum" meaning a cold vacuum face, inflow 0 - or an
// object carrying that family plus what a vacuum face lets in
static PetscErrorCode ParseFaceBC(const json &v, const char *name, PetscInt id, PetscInt dimension, \
   const char *file, BCSpec &bcs)
{
   PetscFunctionBeginUser;

   std::string kind;
   if (v.is_string()) kind = v.get<std::string>();
   else {
      PetscCheck(v.is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: boundary condition \"%s\" must be \"vacuum\", \"reflect\" or an object", \
         file, name);
      PetscCall(JsonCheckKeys(v, "a boundary condition", file, {"type", "inflow", "window"}));
      PetscCheck(v.contains("type") && v.at("type").is_string(), PETSC_COMM_SELF, \
         PETSC_ERR_ARG_WRONG, "%s: boundary condition \"%s\" is missing a string \"type\"", \
         file, name);
      kind = v.at("type").get<std::string>();
   }

   PetscCheck(kind == "vacuum" || kind == "reflect", PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: boundary condition \"%s\" must be \"vacuum\", \"reflect\" or an object, was " \
      "given \"%s\"", file, name, kind.c_str());

   if (kind == "reflect") {
      PetscCheck(v.is_string() || (!v.contains("inflow") && !v.contains("window")), \
         PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: boundary condition \"%s\" is " \
         "reflective - a \"reflect\" face takes no \"inflow\" or \"window\"", \
         file, name);
      bcs.set(id, BCType::REFLECT);
      PetscFunctionReturn(PETSC_SUCCESS);
   }

   // Vacuum. The bare string form and an object with no "inflow" are the
   // same thing: a cold face, the BCSpec default
   if (v.is_string()) PetscFunctionReturn(PETSC_SUCCESS);

   if (v.contains("inflow")) {
      PetscReal value = 0.0;
      PetscCall(JsonGetReal(v, "inflow", file, &value));
      bcs.set_inflow(id, value);
   }

   if (v.contains("window")) {
      PetscCheck(v.contains("inflow"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: boundary condition \"%s\" has a \"window\" without an \"inflow\" - a window " \
         "without an inflow restricts nothing", file, name);
      PetscCheck(dimension >= 2, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: boundary condition \"%s\" has a \"window\" - a 1D face is a point and takes " \
         "no \"window\"", file, name);
      // One [lo, hi] pair per tangential axis, in ascending global-axis
      // order: 2 numbers on a 2D face, 4 on a 3D one
      std::vector<PetscScalar> lo_hi;
      PetscCall(JsonGetRealArray(v.at("window"), "window", file, 2 * (size_t)(dimension - 1), lo_hi));
      std::vector<PetscReal> window(lo_hi.size());
      for (size_t p = 0; p < lo_hi.size(); p += 2) {
         window[p]     = PetscRealPart(lo_hi[p]);
         window[p + 1] = PetscRealPart(lo_hi[p + 1]);
         PetscCheck(window[p] <= window[p + 1], PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
            "%s: boundary condition \"%s\" has an inside-out \"window\" - give it as " \
            "[lo, hi] per tangential axis, ascending axis order, with lo <= hi", file, name);
      }
      bcs.set_window(id, dimension - 1, window.data());
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~
// ProblemSpec
// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

PetscErrorCode ProblemSpec::create(MPI_Comm comm, const char *problem_path)
{
   PetscMPIInt rank, count;
   PetscInt64 len = 0;
   std::string resolved;
   std::vector<PetscScalar> vals;

   PetscFunctionBeginUser;

   PetscCallMPI(MPI_Comm_rank(comm, &rank));

   // Rank 0 reads and resolves; everyone parses the same broadcast bytes, so
   // the spec cannot disagree across ranks. Under MPIUNI the broadcasts are
   // no-ops
   if (rank == 0) PetscCall(ReadAndResolve(problem_path, resolved));
   len = (PetscInt64)resolved.size();
   PetscCallMPI(MPI_Bcast(&len, 1, MPIU_INT64, 0, comm));
   resolved.resize((size_t)len);
   PetscCall(PetscMPIIntCast(len, &count));
   PetscCallMPI(MPI_Bcast(resolved.data(), count, MPI_CHAR, 0, comm));

   json root = json::parse(resolved, nullptr, /*allow_exceptions=*/false);
   PetscCheck(!root.is_discarded(), PETSC_COMM_SELF, PETSC_ERR_FILE_UNEXPECTED, \
      "%s: not valid JSON after resolution", problem_path);

   // A file from before inflow went per face would parse into different
   // physics rather than failing, so name it rather than letting the strict
   // key check call it a typo
   PetscCheck(!root.contains("inflow"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: the global \"inflow\" key was removed - inflow is per face now, and " \
      "angle-integrated like \"Source\" (the old key was per-angle): " \
      "\"boundary_conditions\": {\"left\": {\"type\": \"vacuum\", \"inflow\": 1.0}, ...}", problem_path);

   // The problem file is strict - an unknown key is a typo, not an extension
   PetscCall(JsonCheckKeys(root, "the problem file", problem_path, \
      {"dimension", "mesh", "sn_order", "materials", "regions", "boundary_conditions", \
       "vacuum_treatment", "output"}));

   PetscCall(JsonGetInt(root, "dimension", problem_path, &dimension));
   PetscCheck(dimension >= 1 && dimension <= 3, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
      "%s: dimension must be 1, 2 or 3, was given %" PetscInt_FMT, problem_path, dimension);
   const size_t dim = (size_t)dimension;

   // ~~~~~~~~~~~~~
   // Mesh: the backend family, then either n_cells and lengths (one entry
   // per dimension - every structured mesh, and an unstructured box) or, on
   // an unstructured mesh only, a file that decides the mesh itself
   // ~~~~~~~~~~~~~
   PetscCheck(root.contains("mesh") && root.at("mesh").is_object(), PETSC_COMM_SELF, \
      PETSC_ERR_ARG_WRONG, "%s: missing required object \"mesh\"", problem_path);
   const json &mesh_j = root.at("mesh");
   mesh.dimension = dimension;

   PetscBool unstructured = PETSC_FALSE;
   if (mesh_j.contains("type")) {
      const json &t = mesh_j.at("type");
      PetscCheck(t.is_string() && (t.get<std::string>() == "structured" || \
         t.get<std::string>() == "unstructured"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"type\" must be \"structured\" (the default) or \"unstructured\"", problem_path);
      unstructured = (t.get<std::string>() == "unstructured") ? PETSC_TRUE : PETSC_FALSE;
   }

   if (!unstructured) {
      // Name the missing "type" rather than calling the key a typo - these
      // are real keys, just not for this backend
      for (const char *k : {"file", "simplex", "order", "discretisation", "supg_zeta", "basis", "refine", "circles"}) {
         PetscCheck(!mesh_j.contains(k), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: mesh \"%s\" is for an unstructured mesh only - add \"type\": \"unstructured\" " \
            "to \"mesh\"", problem_path, k);
      }
      PetscCall(JsonCheckKeys(mesh_j, "\"mesh\"", problem_path, {"type", "n_cells", "lengths"}));
   }
   else {
      PetscCall(JsonCheckKeys(mesh_j, "\"mesh\"", problem_path, \
         {"type", "n_cells", "lengths", "simplex", "file", "order", "discretisation", "supg_zeta", "basis", \
         "refine", "circles"}));
      PetscCheck(dimension >= 2, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
         "%s: an unstructured mesh must have dimension 2 or 3, was given %" PetscInt_FMT \
         " - the 1D backend is the structured slab, drop \"type\": \"unstructured\"", \
         problem_path, dimension);
   }

   // Which unstructured discretisation: upwind DG (the default) or
   // continuous Galerkin with consistent SUPG
   if (unstructured) backend = BackendKind::UNSTRUCTURED_DG;
   if (unstructured && mesh_j.contains("discretisation")) {
      const json &t = mesh_j.at("discretisation");
      PetscCheck(t.is_string() && (t.get<std::string>() == "dg" || t.get<std::string>() == "cg_supg"), \
         PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: mesh \"discretisation\" must be \"dg\" (the default) " \
         "or \"cg_supg\"", problem_path);
      if (t.get<std::string>() == "cg_supg") backend = BackendKind::UNSTRUCTURED_CG;
   }
   const PetscBool cg_supg = (backend == BackendKind::UNSTRUCTURED_CG) ? PETSC_TRUE : PETSC_FALSE;

   // The order of the unstructured backend: DG 0 (the default) or 1; CG is
   // linear only (P1/Q1), so 1 - its default - is the one value it takes
   if (cg_supg) order = 1;
   if (unstructured && mesh_j.contains("order")) {
      const json &o = mesh_j.at("order");
      PetscCheck(o.is_number_integer() && (o.get<std::int64_t>() == 0 || o.get<std::int64_t>() == 1), \
         PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: mesh \"order\" must be 0 (DG0, the default) or 1 (DG1)", \
         problem_path);
      order = (PetscInt)o.get<std::int64_t>();
      PetscCheck(!cg_supg || order == 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: a \"cg_supg\" mesh is linear (P1/Q1) - \"order\" can only be 1 there, or left out", problem_path);
   }

   // The DG backend's own keys: the order 1 basis, uniform refinement and the
   // circles the mesh's edges are really arcs of
   for (const char *k : {"basis", "refine", "circles"}) {
      PetscCheck(!cg_supg || !mesh_j.contains(k), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"%s\" is for the \"dg\" discretisation only", problem_path, k);
   }
   if (unstructured && mesh_j.contains("basis")) {
      const json &t = mesh_j.at("basis");
      PetscCheck(t.is_string() && (t.get<std::string>() == "p1" || t.get<std::string>() == "q1"), PETSC_COMM_SELF, \
         PETSC_ERR_ARG_WRONG, "%s: mesh \"basis\" must be \"p1\" (the default) or \"q1\"", problem_path);
      PetscCheck(order == 1, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"basis\" picks the linear basis - it needs \"order\": 1", problem_path);
      if (t.get<std::string>() == "q1") {
         PetscCheck(dimension == 2, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: mesh \"basis\": \"q1\" is 2D only", \
            problem_path);
         basis = DGBasis::Q;
      }
   }
   if (unstructured && mesh_j.contains("refine")) {
      const json &o = mesh_j.at("refine");
      PetscCheck(o.is_number_integer() && o.get<std::int64_t>() >= 0 && o.get<std::int64_t>() <= 20, PETSC_COMM_SELF, \
         PETSC_ERR_ARG_WRONG, "%s: mesh \"refine\" must be an integer from 0 to 20", problem_path);
      mesh.refine = (PetscInt)o.get<std::int64_t>();
   }
   if (unstructured && mesh_j.contains("circles")) {
      PetscCheck(dimension == 2, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: mesh \"circles\" are 2D only", \
         problem_path);
      PetscCheck(mesh_j.at("circles").is_array(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"circles\" must be an array of {\"centre\": [x, y], \"radius\": r}", problem_path);
      for (const json &o : mesh_j.at("circles")) {
         MeshCircle circle;
         PetscCheck(o.is_object() && o.contains("centre") && o.contains("radius") && o.at("radius").is_number(), \
            PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: each of mesh \"circles\" must be " \
            "{\"centre\": [x, y], \"radius\": r}", problem_path);
         PetscCall(JsonCheckKeys(o, "mesh \"circles\"", problem_path, {"centre", "radius"}));
         PetscCall(JsonGetRealArray(o.at("centre"), "centre", problem_path, 2, vals));
         for (PetscInt d = 0; d < 2; d++) circle.centre[d] = PetscRealPart(vals[d]);
         circle.radius = (PetscReal)o.at("radius").get<double>();
         PetscCheck(circle.radius > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
            "%s: a circle's radius must be positive", problem_path);
         mesh.circles.push_back(circle);
      }
   }

   // The SUPG thin-cell parameter: tau = min(1 / sigma_t, h / zeta). It
   // changes the solution, so it is the problem's, not a solver knob
   if (unstructured && mesh_j.contains("supg_zeta")) {
      PetscCheck(cg_supg, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"supg_zeta\" is for a \"cg_supg\" mesh only", problem_path);
      PetscCheck(mesh_j.at("supg_zeta").is_number(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"supg_zeta\" must be a number", problem_path);
      supg_zeta = (PetscReal)mesh_j.at("supg_zeta").get<double>();
      PetscCheck(supg_zeta > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
         "%s: mesh \"supg_zeta\" must be positive, was given %g", problem_path, (double)supg_zeta);
   }

   if (unstructured && mesh_j.contains("file")) {
      // The file decides the mesh - sizes alongside it would be ignored, and
      // an ignored key is a lie about the problem
      for (const char *k : {"n_cells", "lengths", "simplex"}) {
         PetscCheck(!mesh_j.contains(k), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: mesh has both \"file\" and \"%s\" - a mesh file decides its own cells, so " \
            "\"n_cells\", \"lengths\" and \"simplex\" describe a box and cannot go with it", \
            problem_path, k);
      }
      PetscCheck(mesh_j.at("file").is_string() && !mesh_j.at("file").get<std::string>().empty(), \
         PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, "%s: mesh \"file\" must be a non-empty path string", \
         problem_path);
      // Relative to the problem file's directory, the materials rule. Every
      // rank resolves the same broadcast bytes the same way; rank 0 checks the
      // file opens and says so for everyone, so a bad path fails here, naming
      // the problem file, rather than deep inside the mesh reader
      mesh.file = ResolveRelative(problem_path, mesh_j.at("file").get<std::string>());
      PetscInt opens = 0;
      if (rank == 0) opens = std::ifstream(mesh.file).good() ? 1 : 0;
      PetscCallMPI(MPI_Bcast(&opens, 1, MPIU_INT, 0, comm));
      PetscCheck(opens, PETSC_COMM_SELF, PETSC_ERR_FILE_OPEN, \
         "%s: could not open mesh \"file\" %s (a relative path is relative to the problem " \
         "file's directory)", problem_path, mesh.file.c_str());
   }
   else {

      if (unstructured && mesh_j.contains("simplex")) {
         PetscCheck(mesh_j.at("simplex").is_boolean(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: mesh \"simplex\" must be true or false", problem_path);
         mesh.simplex = mesh_j.at("simplex").get<bool>() ? PETSC_TRUE : PETSC_FALSE;
      }

      PetscCheck(mesh_j.contains("n_cells"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh is missing \"n_cells\"", problem_path);
      const json &n_cells = mesh_j.at("n_cells");
      PetscCheck(n_cells.is_array() && n_cells.size() == dim, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh \"n_cells\" must be an array of %zu integers", problem_path, dim);
      for (size_t d = 0; d < dim; d++) {
         PetscCheck(n_cells.at(d).is_number_integer(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: mesh \"n_cells\"[%zu] must be an integer", problem_path, d);
         const std::int64_t raw = n_cells.at(d).get<std::int64_t>();
         PetscCheck(raw > 0 && raw <= std::numeric_limits<PetscInt>::max(), PETSC_COMM_SELF, \
            PETSC_ERR_ARG_OUTOFRANGE, "%s: mesh \"n_cells\"[%zu] must be a positive PetscInt", \
            problem_path, d);
         mesh.n_cells[d] = (PetscInt)raw;
      }

      PetscCheck(mesh_j.contains("lengths"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: mesh is missing \"lengths\"", problem_path);
      PetscCall(JsonGetRealArray(mesh_j.at("lengths"), "lengths", problem_path, dim, vals));
      for (size_t d = 0; d < dim; d++) {
         mesh.lengths[d] = (PetscReal)PetscRealPart(vals[d]);
         PetscCheck(mesh.lengths[d] > 0.0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
            "%s: mesh lengths must be positive", problem_path);
      }
   }

   // The SN order, not the ordinate count - which orders exist is the
   // quadrature's business, so only the obvious nonsense is caught here
   PetscCall(JsonGetInt(root, "sn_order", problem_path, &sn_order));

   // How every vacuum face is discretised - "ghost_flux" (the default, the cell
   // stays an unknown and the inflow enters through the upwind flux) or
   // "dirichlet_cell" (the boundary cell's row replaced by the identity). See
   // VacuumTreatment in bc_spec.hpp and docs/problem_files.md
   if (root.contains("vacuum_treatment")) {
      PetscCheck(root.at("vacuum_treatment").is_string(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: vacuum_treatment must be a string", problem_path);
      const std::string treatment = root.at("vacuum_treatment").get<std::string>();
      if (treatment == "dirichlet_cell") bcs.set_vacuum_treatment(VacuumTreatment::DIRICHLET_CELL);
      else if (treatment == "ghost_flux") bcs.set_vacuum_treatment(VacuumTreatment::GHOST_FLUX);
      else SETERRQ(PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: vacuum_treatment must be \"dirichlet_cell\" or \"ghost_flux\", was \"%s\"", \
         problem_path, treatment.c_str());
   }
   // CG-SUPG imposes every boundary condition weakly: there is no
   // Dirichlet-cell row on a vertex shared by several faces' worth of angles
   PetscCheck(!cg_supg || bcs.ghost_flux_vacuum(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: a \"cg_supg\" mesh imposes its boundary conditions weakly - \"vacuum_treatment\": " \
      "\"dirichlet_cell\" does not apply, drop it", problem_path);
   PetscCheck(sn_order > 0 && sn_order % 2 == 0, PETSC_COMM_SELF, PETSC_ERR_ARG_OUTOFRANGE, \
      "%s: sn_order must be a positive even integer, was given %" PetscInt_FMT, problem_path, \
      sn_order);

   // ~~~~~~~~~~~~~
   // Materials (already spliced in if it was a path)
   // ~~~~~~~~~~~~~
   PetscCheck(root.contains("materials"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s: missing required key \"materials\"", problem_path);
   PetscCall(ParseMaterials(root.at("materials"), problem_path, &n_groups, materials, material_names));

   // ~~~~~~~~~~~~~
   // Regions: the background material plus the paint list
   // ~~~~~~~~~~~~~
   if (root.contains("regions")) {

      PetscCheck(root.at("regions").is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: \"regions\" must be an object", problem_path);
      const json &regions = root.at("regions");
      PetscCheck(unstructured || !regions.contains("cell_sets"), PETSC_COMM_SELF, \
         PETSC_ERR_ARG_WRONG, "%s: regions \"cell_sets\" paints by \"Cell Sets\" label value, " \
         "which only an unstructured mesh has - add \"type\": \"unstructured\" to \"mesh\", or " \
         "paint boxes instead", problem_path);
      if (unstructured) PetscCall(JsonCheckKeys(regions, "\"regions\"", problem_path, \
         {"background", "cell_sets", "paint"}));
      else PetscCall(JsonCheckKeys(regions, "\"regions\"", problem_path, {"background", "paint"}));

      if (regions.contains("background")) {
         PetscCall(LookupMaterial(regions.at("background"), problem_path, material_names, \
            &background_material));
      }

      // "Cell Sets" label value -> material. The driver paints these OVER
      // the background and UNDER the paint list, so a box can still carve a
      // region out of a labelled one
      if (regions.contains("cell_sets")) {
         PetscCheck(regions.at("cell_sets").is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: regions \"cell_sets\" must be an object mapping \"Cell Sets\" values to " \
            "materials, e.g. {\"1\": \"absorber\"}", problem_path);
         for (const auto &item : regions.at("cell_sets").items()) {
            if (item.key() == "_comment") continue;
            PetscBool is_label = PETSC_FALSE;
            PetscInt label = -1;
            PetscCall(ParseLabelKey(item.key(), "regions \"cell_sets\"", problem_path, &is_label, &label));
            PetscCheck(is_label, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: regions \"cell_sets\" key \"%s\" is not a \"Cell Sets\" value - the keys are " \
               "non-negative integers written as strings, e.g. \"1\"", problem_path, item.key().c_str());
            PetscCheck(cell_sets.find(label) == cell_sets.end(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: regions \"cell_sets\" gives \"Cell Sets\" value %" PetscInt_FMT " twice", \
               problem_path, label);
            PetscInt material = 0;
            PetscCall(LookupMaterial(item.value(), problem_path, material_names, &material));
            cell_sets[label] = material;
         }
      }

      if (regions.contains("paint")) {

         PetscCheck(regions.at("paint").is_array(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: regions \"paint\" must be an array", problem_path);
         const char *shape_key = (dimension == 1) ? "interval" : "box";

         for (const json &p : regions.at("paint")) {

            PetscCheck(p.is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: each paint entry must be an object", problem_path);
            PetscCall(JsonCheckKeys(p, "a paint entry", problem_path, {"material", shape_key}));
            PetscCheck(p.contains("material"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: a paint entry is missing \"material\"", problem_path);
            PetscInt material = 0;
            PetscCall(LookupMaterial(p.at("material"), problem_path, material_names, &material));

            PetscCheck(p.contains(shape_key), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: a paint entry is missing \"%s\" (dimension is %" PetscInt_FMT ")", \
               problem_path, shape_key, dimension);
            if (dimension == 1) {
               PetscCall(JsonGetRealArray(p.at(shape_key), shape_key, problem_path, 2, vals));
               intervals.push_back({vals[0], vals[1], material});
            }
            else if (dimension == 2) {
               PetscCall(JsonGetRealArray(p.at(shape_key), shape_key, problem_path, 4, vals));
               boxes.push_back({vals[0], vals[1], vals[2], vals[3], material});
            }
            else {
               PetscCall(JsonGetRealArray(p.at(shape_key), shape_key, problem_path, 6, vals));
               boxes_3d.push_back({vals[0], vals[1], vals[2], vals[3], vals[4], vals[5], material});
            }
         }
      }
   }

   // ~~~~~~~~~~~~~
   // Boundary conditions, keyed by face name for the dimension. Unset faces
   // are vacuum, matching BCSpec's default
   // ~~~~~~~~~~~~~
   if (root.contains("boundary_conditions")) {

      PetscCheck(root.at("boundary_conditions").is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: \"boundary_conditions\" must be an object", problem_path);
      const json &bcj = root.at("boundary_conditions");

      // CAREFUL: the face names follow PETSc's box-mesh convention per
      // dimension, and bottom/top move axis - they are the Y faces in 2D but
      // the Z faces in 3D, where the y faces are front/back (see the FACE_*
      // comments on the backends)
      struct Face { const char *name; PetscInt id; };
      const Face faces_1d[] = {{"left", StructuredFD1D::FACE_LEFT}, \
                               {"right", StructuredFD1D::FACE_RIGHT}};
      const Face faces_2d[] = {{"left", StructuredFD2D::FACE_LEFT}, \
                               {"right", StructuredFD2D::FACE_RIGHT}, \
                               {"bottom", StructuredFD2D::FACE_BOTTOM}, \
                               {"top", StructuredFD2D::FACE_TOP}};
      const Face faces_3d[] = {{"left", StructuredFD3D::FACE_LEFT}, \
                               {"right", StructuredFD3D::FACE_RIGHT}, \
                               {"front", StructuredFD3D::FACE_FRONT}, \
                               {"back", StructuredFD3D::FACE_BACK}, \
                               {"bottom", StructuredFD3D::FACE_BOTTOM}, \
                               {"top", StructuredFD3D::FACE_TOP}};
      const Face *faces = (dimension == 1) ? faces_1d : ((dimension == 2) ? faces_2d : faces_3d);
      const size_t n_faces = 2 * (size_t)dimension;

      if (!unstructured) {

         // A "Face Sets" value is a real key, just not for this backend - say
         // so rather than calling it a typo
         for (const auto &item : bcj.items()) {
            PetscBool is_label = PETSC_FALSE;
            PetscInt label = -1;
            PetscCall(ParseLabelKey(item.key(), "\"boundary_conditions\"", problem_path, &is_label, &label));
            PetscCheck(!is_label, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: boundary condition \"%s\" is keyed by a \"Face Sets\" value, which only an " \
               "unstructured mesh has - use the face names, or add \"type\": \"unstructured\" to " \
               "\"mesh\"", problem_path, item.key().c_str());
         }

         if (dimension == 1) PetscCall(JsonCheckKeys(bcj, "\"boundary_conditions\"", problem_path, \
            {"left", "right"}));
         else if (dimension == 2) PetscCall(JsonCheckKeys(bcj, "\"boundary_conditions\"", problem_path, \
            {"left", "right", "bottom", "top"}));
         else PetscCall(JsonCheckKeys(bcj, "\"boundary_conditions\"", problem_path, \
            {"left", "right", "front", "back", "bottom", "top"}));

         for (size_t f = 0; f < n_faces; f++) {
            if (!bcj.contains(faces[f].name)) continue;
            PetscCall(ParseFaceBC(bcj.at(faces[f].name), faces[f].name, faces[f].id, dimension, \
               problem_path, bcs));
         }
      }
      else {

         // Unstructured: the names still work - they ARE PETSc's box
         // "Face Sets" ids, so they are right on a box mesh - and any
         // non-negative integer key is a "Face Sets" value taken as given (a
         // file mesh's own ids). Both spellings land in one id space, so two
         // keys reaching the same id is an error, never a silent overwrite
         std::map<PetscInt, std::string> key_of_id;
         for (const auto &item : bcj.items()) {
            if (item.key() == "_comment") continue;
            PetscInt id = -1;
            for (size_t f = 0; f < n_faces; f++) {
               if (item.key() == faces[f].name) id = faces[f].id;
            }
            if (id < 0) {
               PetscBool is_label = PETSC_FALSE;
               PetscCall(ParseLabelKey(item.key(), "\"boundary_conditions\"", problem_path, &is_label, &id));
               PetscCheck(is_label, PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
                  "%s: unknown key \"%s\" in \"boundary_conditions\" - on an unstructured mesh a key " \
                  "is a face name for the dimension or a non-negative \"Face Sets\" value", \
                  problem_path, item.key().c_str());
            }
            const auto seen = key_of_id.find(id);
            PetscCheck(seen == key_of_id.end(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
               "%s: boundary conditions \"%s\" and \"%s\" both name \"Face Sets\" value %" \
               PetscInt_FMT " - the face names are PETSc's box ids, so give each face once", \
               problem_path, seen == key_of_id.end() ? "" : seen->second.c_str(), item.key().c_str(), id);
            key_of_id[id] = item.key();
         }
         for (const auto &[id, key] : key_of_id) {
            PetscCall(ParseFaceBC(bcj.at(key), key.c_str(), id, dimension, problem_path, bcs));
         }
      }
   }

   // ~~~~~~~~~~~~~
   // Output
   // ~~~~~~~~~~~~~
   if (root.contains("output")) {
      PetscCheck(root.at("output").is_object(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
         "%s: \"output\" must be an object", problem_path);
      const json &output = root.at("output");
      PetscCall(JsonCheckKeys(output, "\"output\"", problem_path, {"flux_vtk"}));
      if (output.contains("flux_vtk")) {
         PetscCheck(output.at("flux_vtk").is_string(), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
            "%s: output \"flux_vtk\" must be a string", problem_path);
         flux_vtk = output.at("flux_vtk").get<std::string>();
         PetscCall(check_flux_vtk(flux_vtk, (std::string(problem_path) + ": output \"flux_vtk\"").c_str()));
      }
   }

   PetscFunctionReturn(PETSC_SUCCESS);
}

// ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

// The writer picks its format off the DM, so the extension has to match the
// backend - checked where the file is named, not after the solve
PetscErrorCode ProblemSpec::check_flux_vtk(const std::string &filename, const char *source) const
{
   PetscFunctionBeginUser;

   const auto ends_with = [&](const char *ext) {
      const size_t n = strlen(ext);
      return filename.size() > n && filename.compare(filename.size() - n, n, ext) == 0;
   };
   if (backend != BackendKind::STRUCTURED_FD) PetscCheck(ends_with(".vtu"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s \"%s\" must end in .vtu on an unstructured mesh (.vts/.vtr " \
      "are the structured backends' formats)", source, filename.c_str());
   else PetscCheck(ends_with(".vts") || ends_with(".vtr"), PETSC_COMM_SELF, PETSC_ERR_ARG_WRONG, \
      "%s \"%s\" must end in .vts or .vtr on a structured mesh (.vtu is " \
      "the unstructured backend's format)", source, filename.c_str());

   PetscFunctionReturn(PETSC_SUCCESS);
}
