# ~~~~~~~~~~~~~~~~~
# UBOLT - Steven Dargaville
# Makefile for tests
# Copied from $PETSC_DIR/share/petsc/Makefile.basic.user
# This uses the compilers and flags defined in the PETSc configuration
# ~~~~~~~~~~~~~~~~~

# Where to find a built PFLARE (exported by the top Makefile, defaulted
# here so make can also be called directly in tests/)
PFLARE_DIR ?= $(CURDIR)/../../PFLARE
# Where the top Makefile puts libubolt (also exported, defaulted the same way)
LIBDIR ?= $(CURDIR)/../lib

# Get the flags we have on input
# These are appended to the flags set by PETSc
# so that users can add their own flags
# but not override the PETSc ones which we use for our builds
CFLAGS_INPUT := $(CFLAGS)
CPPFLAGS_INPUT := $(CPPFLAGS)
CXXPPFLAGS_INPUT := $(CXXPPFLAGS)
CXXFLAGS_INPUT := $(CXXFLAGS)
CUDAC_FLAGS_INPUT := $(CUDAC_FLAGS)
MPICXX_INCLUDES_INPUT := $(MPICXX_INCLUDES)
HIPC_FLAGS_INPUT := $(HIPC_FLAGS)
SYCLC_FLAGS_INPUT := $(SYCLC_FLAGS)

# ~~~~~~~~~~~
# UBOLT specific changes
# ~~~~~~~~~~~
# Include directories - include top level directory in case compilers output modules there
INCLUDE := -I$(CURDIR)/../ -I../include -I$(PFLARE_DIR)/include

# Read in the petsc compile/linking variables and makefile rules
include ${PETSC_DIR}/lib/petsc/conf/variables
include ${PETSC_DIR}/lib/petsc/conf/rules

# We then have to add the flags back in after the petsc rules/variables
# have overwritten
override CFLAGS += $(CFLAGS_INPUT) $(INCLUDE)
override CPPFLAGS += $(CPPFLAGS_INPUT) $(INCLUDE)
override CXXPPFLAGS += $(CXXPPFLAGS_INPUT) $(INCLUDE)
override CXXFLAGS += $(CXXFLAGS_INPUT) $(INCLUDE)
override CUDAC_FLAGS += $(CUDAC_FLAGS_INPUT) $(INCLUDE)
override MPICXX_INCLUDES += $(MPICXX_INCLUDES_INPUT) $(INCLUDE)
override HIPC_FLAGS += $(HIPC_FLAGS_INPUT) $(INCLUDE)
override SYCLC_FLAGS += $(SYCLC_FLAGS_INPUT) $(INCLUDE)

# Detect if PETSc was configured without MPI - exported by the top Makefile,
# derived here the same way so make can also be called directly in tests/
PETSC_HAVE_MPIUNI ?= $(if $(shell awk '/^[[:space:]]*\#define[[:space:]]+PETSC_HAVE_MPIUNI[[:space:]]+1/{print 1; exit}' $(PETSCCONF_H)),1,0)

# The generated simplex boxes ("simplex": true) need PETSc's external meshers,
# triangle in 2D and (c)tetgen in 3D. The CI images have neither, so those
# recipes are skipped there; mesh FILES need no mesher and always run
PETSC_HAVE_TRIANGLE ?= $(if $(shell awk '/^[[:space:]]*.define[[:space:]]+PETSC_HAVE_TRIANGLE[[:space:]]+1/{print 1; exit}' $(PETSCCONF_H)),1,0)
PETSC_HAVE_TETMESHER ?= $(if $(shell awk '/^[[:space:]]*.define[[:space:]]+PETSC_HAVE_C?TETGEN[[:space:]]+1/{print 1; exit}' $(PETSCCONF_H)),1,0)

# Link to ubolt and pflare - order is important
# ubolt and then pflare must come first for static linking
LDFLAGS += -Wl,-rpath,$(LIBDIR) -Wl,-rpath,$(PFLARE_DIR)/lib
LDLIBS  := -L$(LIBDIR) -lubolt -L$(PFLARE_DIR)/lib -lpflare $(LDLIBS)

EXISTING_LD := $(LD_LIBRARY_PATH)
EXISTING_DYLD := $(DYLD_FALLBACK_LIBRARY_PATH)

ifeq ($(shell uname -s 2>/dev/null),Darwin)
  export DYLD_FALLBACK_LIBRARY_PATH=$(LIBDIR):$(PFLARE_DIR)/lib$(if $(EXISTING_DYLD),:$(EXISTING_DYLD))
else
  export LD_LIBRARY_PATH=$(LIBDIR):$(PFLARE_DIR)/lib$(if $(EXISTING_LD),:$(EXISTING_LD))
endif

clean::
	$(RM) -f $(TEST_TARGETS)

# ~~~~~~~~~~~
# Run UBOLT tests
#
# Pass/fail is the process exit code. The drivers exit non-zero unless
# KSPGetConvergedReason > 0, and every recipe pins -ksp_max_it to the
# baseline iteration count, so an iteration-count regression fails the run.
# The pins are mirrored in ../docs/dev/iteration_counts.md; the policy is
# ../docs/dev/testing.md
#
# Every solve is RIGHT preconditioned (TransportSolver's default since
# 2026-10-13, so it stops on the true residual) and every pin is that count.
# A count quoted in a comment below that is not one of the identities it
# states is a dated measurement: before 2026-10-13 it was taken under left
# preconditioning, except on the recipes that passed -ksp_pc_side right by
# hand (the streaming-only twins). The old -> new table is in
# ../docs/dev/history.md, "Right preconditioning by default"
# ~~~~~~~~~~~

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_check:
#
	@echo ""
	@echo "Check the generated quadrature sets against their defining moments"
	./verify_quadraturek
	@echo "Check 1D slab streaming/removal + matrix-free scatter with AIRG"
	./transportk -problem problems/slab_st2.json -ksp_max_it 5
ifeq ($(PETSC_HAVE_MPIUNI),0)
	@echo "Check 1D slab preconditioned with streaming only in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -precon_stream -ksp_max_it 8
endif
	@echo "Check 1D slab multigroup, 4 groups with downscatter"
	./transportk -problem problems/slab_mg4_t05.json -ksp_max_it 5
	@echo "Check the matrix-free removal against the assembled operator, per group"
	./transportk -problem problems/slab_mg4_t05.json -check_matfree -ksp_max_it 5
	@echo "Check the reference-shifted pmat covering both group ratios exactly (the full-pmat count)"
	./transportk -problem problems/slab_mg4_t05.json -matfree_removal -precon_ref_shift -precon_ref_k 2 -ksp_max_it 5
	@echo "Check 1D slab, 3 groups with upscatter: the outer iteration against the infinite-medium solution"
	./transportk -problem problems/slab_up3_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 13 -outer_max_it 19
	@echo "Check 2D box against the closed form and a reference matrix"
	./verify_2dk
	@echo "Check 2D box streaming/removal + matrix-free scatter with AIRG"
	./transportk -problem problems/box_50_st2.json -ksp_max_it 6
	@echo "Check 2D box, reflective left + bottom faces"
	./transportk -problem problems/box_50_reflect_lb.json -ksp_max_it 6
	@echo "Check 2D box, ghost-flux vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/box_50_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
	@echo "Check 3D cube against the closed form and a reference matrix"
	./verify_3dk
	@echo "Check the unstructured DG0/DG1 backend against the structured twins, closed forms and identities"
	./verify_plexk
	@echo "Check 2D unstructured quad box, the DG0 twin of box_50_st2"
	./transportk -problem problems/plex_box_50_st2.json -ksp_max_it 6
	@echo "Check 2D unstructured quad box at DG1"
	./transportk -problem problems/plex_box_50_st2_dg1.json -ksp_max_it 7
	@echo "Check exactly curved cells and the Q1 basis: geometry, identities, exactness, order and thick quads"
	./verify_curvedk
	@echo "Check the CG-SUPG backend: element tables, consistency, order and the two slab benchmarks"
	./verify_cgk
	@echo "Check 2D unstructured quad box, CG-SUPG, the twin of plex_box_50_st2"
	./transportk -problem problems/cg_box_50_st2.json -ksp_max_it 7
	@echo "Check 3D cube streaming/removal + matrix-free scatter with AIRG"
	./transportk -problem problems/cube_10_st2.json -ksp_max_it 6
	@echo "Check 3D cube, reflective left + front + bottom faces"
	./transportk -problem problems/cube_10_reflect_3faces.json -ksp_max_it 5

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_short_serial:
#
	@echo ""
# The quadratures themselves. 1D is generated by Newton at create() time and
# 2D/3D read the generated level-symmetric table, so this checks the sets
# against their defining moments at every order they have - nothing downstream
# of it can tell a subtly wrong set from a right one
	@echo "Test the generated quadrature sets against their defining moments"
	./verify_quadraturek
	@echo "Test 1D slab, streaming/removal pmat, strong removal"
	./transportk -problem problems/slab_st2.json -ksp_max_it 5
	@echo "Test 1D slab, streaming-only pmat, strong removal"
	./transportk -problem problems/slab_st2.json -precon_stream -ksp_max_it 8
	@echo "Test 1D slab, matrix-free removal (the twin of the line above - same count, by design)"
	./transportk -problem problems/slab_st2.json -matfree_removal -ksp_max_it 8
# One group is the degenerate case of the reference-shifted pmat: alpha is 1,
# there is one bin, and L + 1 * D_ref IS the full pmat - so this has to land on
# the full-pmat count above (6), not the streaming-only one (9)
	@echo "Test 1D slab, reference-shifted pmat with one group - the full pmat, rebuilt"
	./transportk -problem problems/slab_st2.json -matfree_removal -precon_ref_shift -ksp_max_it 5
	@echo "Test 1D slab, streaming/removal pmat, weak removal (advection dominated)"
	./transportk -problem problems/slab_st0.json -ksp_max_it 1
	@echo "Test 1D slab, diagonally scaled"
	./transportk -problem problems/slab_st0.json -diag_scale -ksp_max_it 1
	@echo "Test 1D slab, option prefix reaches PCAIR at composite index 1"
	./transportk -problem problems/slab_st2.json -ksp_max_it 5 -sub_1_pc_air_print_stats_timings
	@echo "Test 1D slab, S2 on a coarser slab"
	./transportk -problem problems/slab_s2_coarse.json -ksp_max_it 9
	@echo "Test 1D slab, one MatSetValuesCOO per term instead of a single summed one"
	./transportk -problem problems/slab_st2.json -ksp_max_it 5 -ubolt_coo_two_call
#
# Reflective boundaries. The infinite-medium runs also check the solution
# against the exact per-group constant; all-reflect needs absorption, so those
# problem files carry within-group Sigma_s below Sigma_t - see
# ../docs/dev/testing.md
	@echo "Test 1D slab, reflective left face"
	./transportk -problem problems/slab_st2_reflect_left.json -ksp_max_it 8
	@echo "Test 1D slab, all faces reflective against the infinite-medium solution"
	./transportk -problem problems/slab_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 10
	@echo "Test 1D slab, reflective face with one MatSetValuesCOO per term"
	./transportk -problem problems/slab_st2_reflect_left.json -ksp_max_it 8 -ubolt_coo_two_call
#
# At 1e-9, not 1e-12: the streaming-only pmat is nearly singular here, so the
# true residual stops at about 1e-11 of ||b|| and a tighter test counts rounding
	@echo "Test 1D slab, matrix-free removal against the infinite-medium solution (all faces reflective)"
	./transportk -problem problems/slab_inf_medium.json -matfree_removal -check_inf_medium -ksp_rtol 1e-9 -ksp_max_it 7
#
# The ghost-flux vacuum treatment (the default since Sep 2026; these files
# still say "vacuum_treatment": "ghost_flux" explicitly, the oracle is theirs).
# The *_inf_medium_ghost files swap some or all reflective faces for vacuum
# faces whose inflow IS the infinite-medium flux, so the constant stays exact
# and the same oracle checks the ghost rows AND the rhs they get through
# UboltFillInflow; the 2D/3D files keep reflective faces too, so the mixed
# corners, where a reflective face's mirror coupling meets a vacuum face's
# inflow, are in the solve
	@echo "Test 1D slab, ghost-flux vacuum faces against the infinite-medium solution"
	./transportk -problem problems/slab_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 8
	@echo "Test 1D slab, ghost-flux vacuum faces, matrix-free removal against the infinite-medium solution"
	./transportk -problem problems/slab_inf_medium_ghost.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 18
#
# The Dirichlet-cell vacuum treatment (opt-in, "vacuum_treatment":
# "dirichlet_cell"; the default until Sep 2026). One twin of the st2 workhorse
# per dimension and backend, plus DSA on it: the counts are the pre-switch
# ones, which is what shows the opt-in path did not move
	@echo "Test 1D slab, Dirichlet-cell vacuum treatment"
	./transportk -problem problems/slab_st2_dirichlet_cell.json -ksp_max_it 6
	@echo "Test 2D box, Dirichlet-cell vacuum treatment"
	./transportk -problem problems/box_50_st2_dirichlet_cell.json -ksp_max_it 8
	@echo "Test 2D box, Dirichlet-cell vacuum treatment with DSA"
	./transportk -problem problems/box_50_st2_dirichlet_cell.json -precon_dsa -ksp_max_it 7
	@echo "Test 3D cube, Dirichlet-cell vacuum treatment"
	./transportk -problem problems/cube_10_st2_dirichlet_cell.json -ksp_max_it 6
	@echo "Test 2D unstructured quad box, Dirichlet-cell vacuum treatment"
	./transportk -problem problems/plex_box_50_st2_dirichlet_cell.json -ksp_max_it 8
#
# DSA. slab_diffusive.json is ten mean free paths per cell at a scattering
# ratio of 0.99 - the regime nothing in the composite preconditioner addressed
# before, so it is run BOTH ways and the pair is the demonstration. The
# infinite-medium file is the correctness oracle (all-reflect, so every face is
# a zero-Neumann one, and the solution is still checked against the exact
# constant), and slab_st2 says DSA does not break an easy problem. Counts and
# the pins' slack: ../docs/dev/testing.md
	@echo "Test 1D slab, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/slab_diffusive.json -ksp_max_it 23
	@echo "Test 1D slab, diffusive regime with the DSA correction"
	./transportk -problem problems/slab_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 1D slab, DSA against the infinite-medium solution (all faces reflective)"
	./transportk -problem problems/slab_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 9
	@echo "Test 1D slab, DSA on a problem that never needed it"
	./transportk -problem problems/slab_st2.json -precon_dsa -ksp_max_it 5
#
# Multigroup. -ksp_max_it is a single pin for the whole sweep, so it is the MAX
# over the groups - see ../docs/dev/testing.md. The uncoupled t0 file carries
# Source 2.0, so each group's solve is byte-identical to slab_st2.json's
	@echo "Test 1D slab multigroup, uncoupled groups each reproduce the single-group problem"
	./transportk -problem problems/slab_mg4_t0.json -ksp_max_it 5
	@echo "Test 1D slab multigroup, 4 groups with downscatter"
	./transportk -problem problems/slab_mg4_t05.json -ksp_max_it 5
	@echo "Test 1D slab multigroup, strong downscatter"
	./transportk -problem problems/slab_mg4_t2.json -ksp_max_it 5
	@echo "Test 1D slab multigroup, streaming-only pmat reused across the sweep"
	./transportk -problem problems/slab_mg4_t05.json -precon_stream -ksp_max_it 9
	@echo "Test 1D slab multigroup, matrix-free removal - not one assembly in the whole sweep"
	./transportk -problem problems/slab_mg4_t05.json -matfree_removal -ksp_max_it 9
#
# The reference-shifted streaming pmat (-precon_ref_shift): put a
# REPRESENTATIVE removal back onto the streaming-only matrix the line above
# leaves behind, in k shared copies. Two claims, and both are identities rather
# than "it got better":
#  - EXACT COVERAGE. This file's Sigma_t is 2.5, 2.5, 2.5, 2.0, so there are
#    exactly two distinct group ratios and k = 2 covers them exactly (the driver
#    prints worst mismatch 1). The pmat is then the full one, group by group, so
#    this run has to land on the FULL-pmat count (5), not the matrix-free twin's
#    9 - a whole sweep of full-pmat quality out of two assembled matrices and
#    no assembly at all inside the sweep
#  - slab_decades4 is where mismatch actually costs something: four groups
#    spanning three decades of Sigma_t, up to 10 mean free paths per cell, where
#    the bare streaming pmat above does not converge at all. k = 4 is exact and
#    reproduces the full pmat's counts exactly; the default rule picks k = 2 and
#    pays roughly a factor of two for it. Counts, the bare-L comparison and the
#    pins' slack: ../docs/dev/testing.md
#  - DSA on top of it, at k = 4 (exact) and at the default k = 2. The mismatched
#    one used to be fragile (2D took 179 on the thick group under Dirichlet-cell
#    vacuum); under ghost-flux the DSA correction absorbs the mismatch on the
#    thick groups. With the consistent-D DSA (Sep 2026) the exact k takes 6 in
#    1D and 2D and the default k 12 and 9, set by the THIN groups' mismatch,
#    which DSA does not address (the physical-D DSA took 11 and 10-11 on both,
#    left preconditioned)
	@echo "Test 1D slab multigroup, reference-shifted pmat covering both group ratios exactly"
	./transportk -problem problems/slab_mg4_t05.json -matfree_removal -precon_ref_shift -precon_ref_k 2 -ksp_max_it 5
	@echo "Test 1D decades multigroup, reference-shifted pmat, one hierarchy per group (exact)"
	./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 23
	@echo "Test 1D decades multigroup, reference-shifted pmat, default number of hierarchies"
	./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -ksp_max_it 44
	@echo "Test 1D decades multigroup, reference-shifted pmat with the DSA correction on top"
	./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -precon_dsa -ksp_max_it 6
	@echo "Test 1D decades multigroup, MISMATCHED reference-shifted pmat (default k) with DSA"
	./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 12
# A streaming-only group (Sigma_t identically zero) costs the reference shift
# nothing: it is preconditioned with the streaming matrix itself, which is its
# EXACT operator, the reference falls to the first group with removal, and the
# rest bin as usual. slab_decades4_stream0 is slab_decades4 with the top group
# made pure streaming - it solves in 1 iteration and groups 1-3 land on the
# full pmat's counts exactly (1, 8, 14, 20). The single-group corner is
# slab_st0: every group streaming-only, one unshifted bin, same count as the
# matrix-free run without the flag
	@echo "Test 1D decades multigroup with a streaming-only top group, reference-shifted pmat"
	./transportk -problem problems/slab_decades4_stream0.json -matfree_removal -precon_ref_shift -ksp_max_it 23
	@echo "Test 1D slab, streaming-only everywhere, reference-shifted pmat degenerates to bare L"
	./transportk -problem problems/slab_st0.json -matfree_removal -precon_ref_shift -ksp_max_it 1
	@echo "Test 1D slab multigroup, weak removal (advection dominated)"
	./transportk -problem problems/slab_mg4_t05_st0.json -ksp_max_it 1
	@echo "Test 1D slab multigroup, S2 on a coarser slab"
	./transportk -problem problems/slab_mg2_coarse.json -ksp_max_it 9
	@echo "Test 1D slab multigroup, per-group refill with one MatSetValuesCOO per term"
	./transportk -problem problems/slab_mg4_t05.json -ksp_max_it 5 -ubolt_coo_two_call
	@echo "Test 1D slab multigroup, reflective left face (right stays vacuum - the last group has ratio 1)"
	./transportk -problem problems/slab_mg4_t05_reflect_left.json -ksp_max_it 8
	@echo "Test 1D slab multigroup, a double-density region painted mid-slab"
	./transportk -problem problems/slab_mg4_t05_dense.json -ksp_max_it 6
#
# 2D. verify_2dk is the discretisation check (closed form + reference matrix);
# the box recipes pin iteration counts the same way the 1D ones do. st2 alone
# is a scattering ratio of exactly 1 (no absorption); st2 with Sigma_s 1.0 is
# ratio 0.5. Both are mesh independent on every grid shape - see
# ../docs/dev/testing.md
	@echo "Test 2D box, closed form and reference matrix"
	./verify_2dk
	@echo "Test 2D box, streaming/removal pmat, pure scattering (ratio 1)"
	./transportk -problem problems/box_50_st2.json -ksp_max_it 6
	@echo "Test 2D box, scattering ratio 0.5"
	./transportk -problem problems/box_50_ratio05.json -ksp_max_it 5
	@echo "Test 2D box, non-square grid (dx is not dy)"
	./transportk -problem problems/box_40x20_st2.json -ksp_max_it 6
	@echo "Test 2D box, non-square box with square cells"
	./transportk -problem problems/box_80x20_st2.json -ksp_max_it 5
	@echo "Test 2D box, weak removal (advection dominated)"
	./transportk -problem problems/box_50_st0.json -ksp_max_it 3
	@echo "Test 2D box, streaming-only pmat"
	./transportk -problem problems/box_50_st2.json -precon_stream -ksp_max_it 7
	@echo "Test 2D box, matrix-free removal (the twin of the line above - same count, by design)"
	./transportk -problem problems/box_50_st2.json -matfree_removal -ksp_max_it 7
#
# The reference-shifted pmat in 2D. box_decades4.json is slab_decades4.json's
# twin - the same four groups over the same 0.1-wide cells, one axis wider - so
# the two are directly comparable, and the bare streaming pmat fails on both.
# One hierarchy per group reproduces the full pmat's counts exactly here too
	@echo "Test 2D decades multigroup, reference-shifted pmat, one hierarchy per group (exact)"
	./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 30
	@echo "Test 2D decades multigroup, reference-shifted pmat, default number of hierarchies"
	./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -ksp_max_it 52
# k = 3 on four equally spaced log-alphas is a TIE (any adjacent pair can share
# the merged bin at the same worst mismatch). The binning resolves it the same
# way on every rank count: the thin pair shares, the thick groups get the spare
# bin and are exact (7, 8, 15, 29). Before the tie tolerance this was decided by
# rounding - 51 serially, 29 at -n 2
	@echo "Test 2D decades multigroup, reference-shifted pmat, three hierarchies (a binning tie)"
	./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 3 -ksp_max_it 30
	@echo "Test 2D decades multigroup, reference-shifted pmat with the DSA correction on top"
	./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -precon_dsa -ksp_max_it 6
	@echo "Test 2D decades multigroup, MISMATCHED reference-shifted pmat (default k) with DSA"
	./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 9
	@echo "Test 2D box, S4 (12 angles)"
	./transportk -problem problems/box_30_s4_st2.json -ksp_max_it 6
	@echo "Test 2D box, one MatSetValuesCOO per term instead of a single summed one"
	./transportk -problem problems/box_50_st2.json -ksp_max_it 6 -ubolt_coo_two_call
	@echo "Test 2D box, reflective left + bottom faces"
	./transportk -problem problems/box_50_reflect_lb.json -ksp_max_it 6
	@echo "Test 2D box, S4 with reflective left + bottom faces"
	./transportk -problem problems/box_30_s4_reflect_lb.json -ksp_max_it 6
# S8 is the first order whose level-symmetric weights are not all equal (three
# distinct values), so this is the one recipe that puts unequal weights through
# a solve - the angular integral, the reflection maps and the reflect partner
# columns all see them. Coarse on purpose: none of that is about resolution
	@echo "Test 2D box, S8 (40 ordinates, unequal weights) with reflective left + bottom faces"
	./transportk -problem problems/box_s8_reflect_coarse.json -ksp_max_it 6
	@echo "Test 2D box, all faces reflective against the infinite-medium solution"
	./transportk -problem problems/box_50_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 2D box, matrix-free removal against the assembled operator (reflective faces)"
	./transportk -problem problems/box_50_reflect_lb.json -check_matfree -ksp_max_it 6
	@echo "Test 2D box, matrix-free removal against the infinite-medium solution (all faces reflective)"
	./transportk -problem problems/box_50_inf_medium.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 30
	@echo "Test 2D box, ghost-flux vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/box_50_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
	@echo "Test 2D box, ghost-flux vacuum + reflective faces, matrix-free removal against the infinite-medium solution"
	./transportk -problem problems/box_50_inf_medium_ghost.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 26
#
# DSA in 2D. box_diffusive.json is slab_diffusive.json's twin - the same ten
# mean free paths per cell at a scattering ratio of 0.99, on a 50x50 box - so
# it is run BOTH ways here too and the pair is the demonstration. The
# infinite-medium file is the correctness oracle (all-reflect, so every face of
# the diffusion operator is a zero-Neumann one, and the solution is still
# checked against the exact constant) and st2 says DSA does not break an easy
# problem. The last two pin the CLI generality rather than a regime: the
# paper's additive combination is reachable because the shell goes in before
# KSPSetFromOptions, and the inner solve is reachable under its own prefix.
# Counts and the pins' slack: ../docs/dev/testing.md
	@echo "Test 2D box, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/box_diffusive.json -ksp_max_it 29
	@echo "Test 2D box, diffusive regime with the DSA correction"
	./transportk -problem problems/box_diffusive.json -precon_dsa -ksp_max_it 6
# The same pair on a reference-shifted pmat rather than the assembled one. This
# file is single-group, so the shift is exact and both lines have to reproduce
# the two counts above (29 and 6) - which is the structural claim: DSA needs a
# pmat that carries a removal to attach to, and cannot attach to a bare
# streaming one at all (-matfree_removal alone does not converge on this file,
# with or without -precon_dsa - see ../docs/dev/testing.md)
	@echo "Test 2D box, diffusive regime on a reference-shifted pmat, no DSA (the reference)"
	./transportk -problem problems/box_diffusive.json -matfree_removal -precon_ref_shift -ksp_max_it 29
	@echo "Test 2D box, diffusive regime on a reference-shifted pmat with the DSA correction"
	./transportk -problem problems/box_diffusive.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 2D box, DSA against the infinite-medium solution (all faces reflective)"
	./transportk -problem problems/box_50_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 9
	@echo "Test 2D box, DSA on a problem that never needed it"
	./transportk -problem problems/box_50_st2.json -precon_dsa -ksp_max_it 5
	@echo "Test 2D box, DSA combined additively instead of multiplicatively (the paper's form)"
	./transportk -problem problems/box_diffusive.json -precon_dsa -pc_composite_type additive -ksp_max_it 8
	@echo "Test 2D box, option prefix reaches the DSA inner solve"
	./transportk -problem problems/box_diffusive.json -precon_dsa -dsa_ksp_type cg -dsa_ksp_max_it 5 -ksp_max_it 4
# The DSA's D is discretisation-consistent by default (the upwind scheme's
# numerical diffusion blended into each face, see DSAPrecon); these keep the
# physical-D operator it replaced reachable and pinned - 12 and 30 against the
# default's 6 and 9 - and the exact-sum blend (power 1) on the same file
	@echo "Test 2D box, diffusive regime with the physical-D DSA (-dsa_consistent_d 0)"
	./transportk -problem problems/box_diffusive.json -precon_dsa -dsa_consistent_d 0 -ksp_max_it 12
	@echo "Test 2D box, diffusive regime with the exact-sum consistent D (power 1)"
	./transportk -problem problems/box_diffusive.json -precon_dsa -dsa_consistent_d_power 1 -ksp_max_it 6
	@echo "Test 2D crooked pipe benchmark with the physical-D DSA (-dsa_consistent_d 0)"
	./transportk -problem problems/box_crooked_pipe.json -precon_dsa -dsa_consistent_d 0 -ksp_max_it 30
#
# DSA literature benchmarks - heterogeneous regimes none of the pins above
# reach. The crooked pipe is a strongly discontinuous diffusion coefficient
# through the harmonic face mean (Southworth et al. Table I set 2), the layers
# alternate thick/thin (the Warsa mixed regime), the lattice is ratio exactly
# 1 with painted pure absorbers, and random8 is a fixed-seed blockwise random
# mix. Each runs both ways and the pair is the demonstration, like the
# diffusive pair above. Counts and provenance: ../docs/dev/testing.md
	@echo "Test 2D crooked pipe benchmark WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/box_crooked_pipe.json -ksp_max_it 231
	@echo "Test 2D crooked pipe benchmark with the DSA correction"
	./transportk -problem problems/box_crooked_pipe.json -precon_dsa -ksp_max_it 9
	@echo "Test 2D layered thick/thin benchmark WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/box_layers.json -ksp_max_it 29
	@echo "Test 2D layered thick/thin benchmark with the DSA correction"
	./transportk -problem problems/box_layers.json -precon_dsa -ksp_max_it 13
	@echo "Test 2D lattice benchmark WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/box_lattice.json -ksp_max_it 9
	@echo "Test 2D lattice benchmark with the DSA correction"
	./transportk -problem problems/box_lattice.json -precon_dsa -ksp_max_it 5
	@echo "Test 2D random-media benchmark WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/box_random8.json -ksp_max_it 24
	@echo "Test 2D random-media benchmark with the DSA correction"
	./transportk -problem problems/box_random8.json -precon_dsa -ksp_max_it 7
#
# DSA with VOIDS. The diffusive files again with a Sigma_t = 0 region painted
# in - a gap across the slab, a channel in from the box's left face, a duct in
# from the cube's, and the channel on the plex at DG0 and DG1. -precon_dsa
# refused any void before; now the void cells are BRIDGED by default (kept in
# the diffusion operator with the free-flight D = L / 3 of the voids' mean
# chord L = 4 V / S, so the correction couples the regions a void separates;
# at DG1 the faces touching a void take the harmonic-D weighted interior
# penalty), and -dsa_void_bridge 0 masks them out instead (identity rows,
# nothing restricted or corrected there, a Marshak face into the void). Each
# triple is the reference, the bridged correction and the mask. Bridging wins
# at DG0 on every backend (8 / 8 / 7 / 8 -> 7 / 6 / 5 / 6 serial) and ties the
# mask at DG1 (10). Counts: ../docs/dev/testing.md, "DSA with voids"
	@echo "Test 1D slab with a void gap WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/slab_void_gap.json -ksp_max_it 23
	@echo "Test 1D slab with a void gap with the void-bridged DSA correction"
	./transportk -problem problems/slab_void_gap.json -precon_dsa -ksp_max_it 7
	@echo "Test 1D slab with a void gap with the void-masked DSA correction"
	./transportk -problem problems/slab_void_gap.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 8
	@echo "Test 2D box with a void channel WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/box_void_channel.json -ksp_max_it 31
	@echo "Test 2D box with a void channel with the void-bridged DSA correction"
	./transportk -problem problems/box_void_channel.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D box with a void channel with the void-masked DSA correction"
	./transportk -problem problems/box_void_channel.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 8
	@echo "Test 3D cube with a void duct WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/cube_void_duct.json -ksp_max_it 22
	@echo "Test 3D cube with a void duct with the void-bridged DSA correction"
	./transportk -problem problems/cube_void_duct.json -precon_dsa -ksp_max_it 5
	@echo "Test 3D cube with a void duct with the void-masked DSA correction"
	./transportk -problem problems/cube_void_duct.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 7
	@echo "Test 2D unstructured quad box with a void channel WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/plex_box_void_channel.json -ksp_max_it 31
	@echo "Test 2D unstructured quad box with a void channel with the void-bridged DSA correction"
	./transportk -problem problems/plex_box_void_channel.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box with a void channel with the void-masked DSA correction"
	./transportk -problem problems/plex_box_void_channel.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 8
	@echo "Test 2D unstructured quad box at DG1 with a void channel WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/plex_box_void_channel_dg1.json -ksp_max_it 37
	@echo "Test 2D unstructured quad box at DG1 with a void channel with the void-bridged DSA correction"
	./transportk -problem problems/plex_box_void_channel_dg1.json -precon_dsa -ksp_max_it 10
	@echo "Test 2D unstructured quad box at DG1 with a void channel with the void-masked DSA correction"
	./transportk -problem problems/plex_box_void_channel_dg1.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 11
# A group that is void EVERYWHERE used to be refused too: now the whole
# diffusion operator is masked, the correction is zero, and the count is the
# no-DSA one (slab_st0: 1). The decades file's void top group rides along with
# three real ones, and the pin is the max over the sweep (1, 5, 6, 6). An
# all-void group is masked even with bridging on: there is nothing on the
# far side of the void to couple to
	@echo "Test 1D slab, all-void group with the DSA correction (fully masked, no-DSA count)"
	./transportk -problem problems/slab_st0.json -precon_dsa -ksp_max_it 1
	@echo "Test 1D slab, one void group among four with the DSA correction"
	./transportk -problem problems/slab_decades4_stream0.json -precon_dsa -ksp_max_it 6
# The reference-shifted pmat (-precon_ref_shift) on VOIDS, which it refused
# until 27 Sep 2026. The groups are sorted by their void cells, one reference
# per pattern, zero in the void, so a void cell's pmat row is the bare
# streaming row the operator has there. The single-group void files are exact
# coverage, so each count is the DEFAULT (full-pmat) recipe's above, with and
# without DSA, where bare -matfree_removal takes 277 in 1D and diverges in 2D.
# The decades void files: slab_decades4_void has a void in every group (one
# reference, exact at k = 4, the default k costs what it does without the
# void); box/plex_decades4_void add a block transparent in group 0 only, so
# group 0 gets a reference and a bin of its own ("2 void patterns") and the
# default rule is exact - -check_ref_shift then checks every pmat IS the full
# operator (9e-14; the single-reference alternative is O(1) off and takes the
# thick group 801 iterations). -precon_ref_k counts bins per pattern, so k = 1
# is two hierarchies there. Counts: ../docs/dev/testing.md, "Voids"
	@echo "Test 1D slab with a void gap, reference-shifted pmat (exact: the full-pmat count)"
	./transportk -problem problems/slab_void_gap.json -matfree_removal -precon_ref_shift -check_ref_shift -ksp_max_it 23
	@echo "Test 1D slab with a void gap, reference-shifted pmat with the void-bridged DSA correction"
	./transportk -problem problems/slab_void_gap.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 7
	@echo "Test 2D box with a void channel, reference-shifted pmat"
	./transportk -problem problems/box_void_channel.json -matfree_removal -precon_ref_shift -ksp_max_it 31
	@echo "Test 2D box with a void channel, reference-shifted pmat with the void-bridged DSA correction"
	./transportk -problem problems/box_void_channel.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 3D cube with a void duct, reference-shifted pmat"
	./transportk -problem problems/cube_void_duct.json -matfree_removal -precon_ref_shift -check_ref_shift -ksp_max_it 22
	@echo "Test 3D cube with a void duct, reference-shifted pmat with the void-bridged DSA correction"
	./transportk -problem problems/cube_void_duct.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 5
	@echo "Test 2D unstructured quad box with a void channel, reference-shifted pmat with the void-bridged DSA correction"
	./transportk -problem problems/plex_box_void_channel.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box at DG1 with a void channel, reference-shifted pmat with the void-bridged DSA correction"
	./transportk -problem problems/plex_box_void_channel_dg1.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 10
	@echo "Test 1D decades multigroup with a void gap, reference-shifted pmat, one hierarchy per group (exact)"
	./transportk -problem problems/slab_decades4_void.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -check_ref_shift -ksp_max_it 23
	@echo "Test 1D decades multigroup with a void gap, reference-shifted pmat, default number of hierarchies"
	./transportk -problem problems/slab_decades4_void.json -matfree_removal -precon_ref_shift -ksp_max_it 44
	@echo "Test 1D decades multigroup with a void gap, MISMATCHED reference-shifted pmat (default k) with DSA"
	./transportk -problem problems/slab_decades4_void.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 12
	@echo "Test 2D decades multigroup with two void patterns, reference-shifted pmat (default k, exact)"
	./transportk -problem problems/box_decades4_void.json -matfree_removal -precon_ref_shift -check_ref_shift -ksp_max_it 35
	@echo "Test 2D decades multigroup with two void patterns, reference-shifted pmat with DSA"
	./transportk -problem problems/box_decades4_void.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 7
	@echo "Test 2D decades multigroup with two void patterns, one reference-shifted pmat per pattern"
	./transportk -problem problems/box_decades4_void.json -matfree_removal -precon_ref_shift -precon_ref_k 1 -ksp_max_it 68
	@echo "Test 2D unstructured decades multigroup with two void patterns, reference-shifted pmat (default k, exact)"
	./transportk -problem problems/plex_decades4_void.json -matfree_removal -precon_ref_shift -check_ref_shift -ksp_max_it 32
	@echo "Test 2D unstructured decades multigroup with two void patterns, reference-shifted pmat with DSA"
	./transportk -problem problems/plex_decades4_void.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 7
#
# Painted regions. The identity file's regions carry the background values, so
# it must land exactly where the uniform 50x50 recipe does - painting and
# expansion change nothing but which table entry a cell reads. The overlap file
# pins the later-paint-wins rule the same way: an extreme material is painted
# first and a copy of the background over a box containing it, so the result is
# uniform and it must land where the uniform ratio-0.5 recipe does - if an
# earlier box won anywhere the masked material would survive. The absorber is
# a genuinely heterogeneous pin: a sourceless absorber in a scattering box
	@echo "Test 2D box, two regions equal to the background (painting identity)"
	./transportk -problem problems/box_50_identity.json -ksp_max_it 6
	@echo "Test 2D box, overlapping paint boxes (later paint wins)"
	./transportk -problem problems/box_30_overlap.json -ksp_max_it 5
	@echo "Test 2D box, an absorbing sourceless block painted mid-box"
	./transportk -problem problems/box_50_absorber.json -ksp_max_it 5
	@echo "Test 2D box, cold box: zero inflow, a central 0.1 x 0.1 source region and nothing else"
	./transportk -problem problems/box_60_cold.json -ksp_max_it 5
#
# 3D. verify_3dk is the discretisation check (closed form + reference matrix,
# including the three-reflective-face corner). The cube recipes pin iteration
# counts the same way the 1D and 2D ones do. CAREFUL with face names: in 3D
# bottom/top are the Z faces (PETSc's box convention), not y as in 2D
	@echo "Test 3D cube, closed form and reference matrix"
	./verify_3dk
	@echo "Test 3D cube, streaming/removal pmat, pure scattering (ratio 1)"
	./transportk -problem problems/cube_10_st2.json -ksp_max_it 6
	@echo "Test 3D cube, scattering ratio 0.5"
	./transportk -problem problems/cube_10_ratio05.json -ksp_max_it 4
	@echo "Test 3D cube, non-cubic grid (dx, dy and dz all differ)"
	./transportk -problem problems/cube_10x5x5_st2.json -ksp_max_it 7
	@echo "Test 3D cube, streaming-only pmat"
	./transportk -problem problems/cube_10_st2.json -precon_stream -ksp_max_it 6
	@echo "Test 3D cube, matrix-free removal (the twin of the line above - same count, by design)"
	./transportk -problem problems/cube_10_st2.json -matfree_removal -ksp_max_it 6
	@echo "Test 3D cube, S4 (24 angles)"
	./transportk -problem problems/cube_10_s4_st2.json -ksp_max_it 6
	@echo "Test 3D cube, one MatSetValuesCOO per term instead of a single summed one"
	./transportk -problem problems/cube_10_st2.json -ksp_max_it 6 -ubolt_coo_two_call
	@echo "Test 3D cube, reflective left + front + bottom faces (a three-face reflective corner)"
	./transportk -problem problems/cube_10_reflect_3faces.json -ksp_max_it 5
	@echo "Test 3D cube, matrix-free removal against the assembled operator (reflective corner)"
	./transportk -problem problems/cube_10_reflect_3faces.json -check_matfree -ksp_max_it 5
	@echo "Test 3D cube, all faces reflective against the infinite-medium solution"
	./transportk -problem problems/cube_10_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 3D cube, ghost-flux vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/cube_10_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 3D cube, ghost-flux vacuum + reflective faces, matrix-free removal against the infinite-medium solution"
	./transportk -problem problems/cube_10_inf_medium_ghost.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 22
#
# DSA in 3D. cube_diffusive.json is the third twin of slab_diffusive.json -
# the same ten mean free paths per cell at a scattering ratio of 0.99 - so it
# is run BOTH ways here too and the pair is the demonstration. The
# infinite-medium file is the correctness oracle and st2 says DSA does not
# break an easy problem, the same two roles they play in 1D and 2D. The
# yreflect file is the FACE CONVENTION pin, and the only recipe that can catch
# a y/z mix-up: reflective Y faces on an anisotropic box, where swapping the
# axes in the diffusion operator costs three iterations. Counts and the pins'
# slack: ../docs/dev/testing.md
# The streaming-only pmat + DSA line is the regression pin for the amat/pmat
# interaction: under Dirichlet-cell vacuum this file went from 35 (-precon_stream
# alone) to divergence at 300 with DSA added; under ghost-flux both took 44 with
# the physical-D DSA, and the consistent-D one (Sep 2026) takes it to 25
	@echo "Test 3D cube, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/cube_diffusive.json -ksp_max_it 18
	@echo "Test 3D cube, diffusive regime with the DSA correction"
	./transportk -problem problems/cube_diffusive.json -precon_dsa -ksp_max_it 5
	@echo "Test 3D cube, diffusive regime, DSA on a streaming-only pmat"
	./transportk -problem problems/cube_diffusive.json -precon_stream -precon_dsa -ksp_max_it 32
	@echo "Test 3D cube, DSA against the infinite-medium solution (all faces reflective)"
	./transportk -problem problems/cube_10_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 8
	@echo "Test 3D cube, DSA on a problem that never needed it"
	./transportk -problem problems/cube_10_st2.json -precon_dsa -ksp_max_it 4
	@echo "Test 3D cube, DSA with reflective Y faces on an anisotropic box (the face convention)"
	./transportk -problem problems/cube_diffusive_yreflect.json -precon_dsa -ksp_max_it 5
	@echo "Test 3D cube, two regions equal to the background (painting identity)"
	./transportk -problem problems/cube_10_identity.json -ksp_max_it 6
	@echo "Test 3D cube, overlapping paint boxes (later paint wins)"
	./transportk -problem problems/cube_10_overlap.json -ksp_max_it 4
	@echo "Test 3D cube, an absorbing sourceless block painted mid-cube"
	./transportk -problem problems/cube_10_absorber.json -ksp_max_it 4
	@echo "Test 3D cube multigroup, 4 groups with downscatter"
	./transportk -problem problems/cube_10_mg4_t05.json -ksp_max_it 6
	@echo "Test 3D cube, cold cube: zero inflow, a central 0.1 x 0.1 x 0.1 source region and nothing else"
	./transportk -problem problems/cube_10_cold.json -ksp_max_it 4
# The unstructured DG0 backend (Phase 6a). The quad/hex files are the
# structured recipes' twins with "type": "unstructured" added - the same
# stencil to rounding, but the rows are permuted and PCAIR is not permutation
# invariant, so a count can land one off the structured one (plex_box_50_st2
# did under the old Dirichlet-cell default; under ghost-flux both take 7, and
# its _dirichlet_cell twin still shows the old gap); the simplex boxes and the
# mesh file have no structured twin. Pinned on the local count, green on every
# CI arch since Sep 2026 - see ../docs/dev/testing.md, "Unstructured iteration
# counts"
	@echo "Test 2D unstructured quad box, pure scattering (ratio 1), twin of box_50_st2"
	./transportk -problem problems/plex_box_50_st2.json -ksp_max_it 6
	@echo "Test 2D unstructured quad box, streaming-only pmat"
	./transportk -problem problems/plex_box_50_st2.json -precon_stream -ksp_max_it 7
	@echo "Test 2D unstructured quad box, matrix-free removal (the twin of the line above)"
	./transportk -problem problems/plex_box_50_st2.json -matfree_removal -ksp_max_it 7
	@echo "Test 2D unstructured quad box, reflective left + bottom faces"
	./transportk -problem problems/plex_box_50_reflect_lb.json -ksp_max_it 5
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, S4, scattering ratio 0.5"
	./transportk -problem problems/plex_tri_30_st2.json -ksp_max_it 5
endif
	@echo "Test 3D unstructured hex box, pure scattering (ratio 1), twin of cube_10_st2"
	./transportk -problem problems/plex_cube_10_st2.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, scattering ratio 0.5"
	./transportk -problem problems/plex_tet_6_st2.json -ksp_max_it 5
endif
	@echo "Test 2D unstructured Gmsh file, Cell Sets materials and Face Sets boundary conditions"
	./transportk -problem problems/plex_square_msh.json -ksp_max_it 4
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, ghost-flux vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/plex_tri_30_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
endif
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, ghost-flux, matrix-free removal against the infinite-medium solution"
	./transportk -problem problems/plex_tri_30_inf_medium_ghost.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 35
endif
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, ghost-flux vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/plex_tet_6_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
endif
# The old simplex iteration creep: under Dirichlet-cell and WITHOUT the element-
# block scaling (-precon_block_scale 0) this takes 12, because PCAIR's relative
# R drop throws away the couplings beside the identity rows - see
# ../docs/dev/testing.md, "Unstructured iteration counts"
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, Dirichlet-cell pure absorber at rtol 1e-12 (the block scaling keeps it mesh independent)"
	./transportk -problem problems/plex_tet_12_absorber_dirichlet_cell.json -ksp_rtol 1e-12 -ksp_max_it 7
endif
	@echo "Test 2D unstructured reference-shifted pmat, one hierarchy per group (twin of box_decades4)"
	./transportk -problem problems/plex_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 30
	@echo "Test 2D unstructured reference-shifted pmat, the default k"
	./transportk -problem problems/plex_decades4.json -matfree_removal -precon_ref_shift -ksp_max_it 52
# DSA on the plex: a two-point-flux diffusion operator on the cells, which on
# the quad/hex twins IS the structured star times the cell volume (verify_plexk
# checks it to rounding), so every twin line below takes the structured
# recipe's count; the simplex boxes have no twin
	@echo "Test 2D unstructured quad box, diffusive regime WITHOUT the DSA correction (the reference, twin of box_diffusive)"
	./transportk -problem problems/plex_box_diffusive.json -ksp_max_it 29
	@echo "Test 2D unstructured quad box, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_box_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box, diffusive regime, DSA on a reference-shifted pmat"
	./transportk -problem problems/plex_box_diffusive.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box, DSA as an additive stage"
	./transportk -problem problems/plex_box_diffusive.json -precon_dsa -pc_composite_type additive -ksp_max_it 8
	@echo "Test 2D unstructured quad box, DSA under the Dirichlet-cell vacuum treatment"
	./transportk -problem problems/plex_box_50_st2_dirichlet_cell.json -precon_dsa -ksp_max_it 7
	@echo "Test 3D unstructured hex cube, diffusive regime with the DSA correction (twin of cube_diffusive)"
	./transportk -problem problems/plex_cube_diffusive.json -precon_dsa -ksp_max_it 5
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/plex_tri_diffusive.json -ksp_max_it 34
	@echo "Test 2D unstructured triangles, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_tri_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured triangles, DSA against the infinite-medium solution"
	./transportk -problem problems/plex_tri_30_inf_medium_ghost.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 9
endif
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_tet_diffusive.json -precon_dsa -ksp_max_it 6
endif
# The DG1 (linear) twins of the recipes above: "order": 1 in the mesh, three
# dofs per cell in 2D, four in 3D. No structured twin at this order, and DG1
# has no BC rows (a reflective face is a face coupling), so the counts are
# pinned on their own - local opt counts, see ../docs/dev/testing.md,
# "Unstructured iteration counts". PCAIR runs at its default strong threshold:
# the driver builds it on the element-block-scaled pmat on the DG backend
# (-precon_block_scale, the default there), without which the coarsening
# stalls on DG1 - the AIR levels grow linearly with n. These lines passed
# -sub_1_pc_air_strong_threshold 0.25 as a stopgap until that landed
	@echo "Test 2D unstructured quad box at DG1, pure scattering"
	./transportk -problem problems/plex_box_50_st2_dg1.json -ksp_max_it 7
	@echo "Test 2D unstructured quad box at DG1, one MatSetValuesCOO per term"
	./transportk -problem problems/plex_box_50_st2_dg1.json -ubolt_coo_two_call -ksp_max_it 7
	@echo "Test 2D unstructured quad box at DG1, streaming-only pmat"
	./transportk -problem problems/plex_box_50_st2_dg1.json -precon_stream -ksp_max_it 9
	@echo "Test 2D unstructured quad box at DG1, matrix-free removal (the twin of the line above)"
	./transportk -problem problems/plex_box_50_st2_dg1.json -matfree_removal -ksp_max_it 9
	@echo "Test 2D unstructured quad box at DG1, the matrix-free removal is the same operator and diagonal"
	./transportk -problem problems/plex_box_50_st2_dg1.json -check_matfree -ksp_max_it 7
	@echo "Test 2D unstructured quad box at DG1, reflective left + bottom faces"
	./transportk -problem problems/plex_box_50_reflect_lb_dg1.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles at DG1, S4, scattering ratio 0.5"
	./transportk -problem problems/plex_tri_30_st2_dg1.json -ksp_max_it 5
endif
	@echo "Test 3D unstructured hex box at DG1, pure scattering"
	./transportk -problem problems/plex_cube_10_st2_dg1.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra at DG1, scattering ratio 0.5"
	./transportk -problem problems/plex_tet_6_st2_dg1.json -ksp_max_it 5
endif
	@echo "Test 2D annulus between exact circles at DG1, Q1 basis"
	./transportk -problem problems/plex_annulus_q1.json -ksp_max_it 6
	@echo "Test 2D annulus between exact circles, matrix-free removal against the assembled one"
	./transportk -problem problems/plex_annulus_q1.json -check_matfree -ksp_max_it 6
	@echo "Test 2D annulus between exact circles, matrix-free removal on a reference-shifted pmat"
	./transportk -problem problems/plex_annulus_q1.json -matfree_removal -precon_ref_shift -ksp_max_it 6
	@echo "Test 2D disc source in a square, its edge an exact circle, at DG1"
	./transportk -problem problems/plex_disc_p1.json -ksp_max_it 8
	@echo "Test 2D unstructured quad box, Q1 basis against the infinite-medium solution"
	./transportk -problem problems/plex_box_30_inf_medium_q1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 13
	@echo "Test 2D annulus between exact circles, Q1 basis, DSA correction"
	./transportk -problem problems/plex_annulus_q1.json -precon_dsa -ksp_max_it 5
	@echo "Test 2D annulus between exact circles, Q1 basis, thick pure scattering"
	./transportk -problem problems/plex_annulus_thick_q1.json -ksp_max_it 50
	@echo "Test 2D annulus between exact circles, Q1 basis, thick pure scattering with the DSA correction"
	./transportk -problem problems/plex_annulus_thick_q1.json -precon_dsa -ksp_max_it 14
	@echo "Test 2D annulus between exact circles, Q1 basis, thick pure scattering with the DSA solved to 0.1"
	./transportk -problem problems/plex_annulus_thick_q1.json -precon_dsa -ksp_type fgmres -dsa_ksp_type cg -dsa_ksp_rtol 0.1 -dsa_ksp_max_it 100 -ksp_max_it 11
	@echo "Test 2D annulus between exact circles, Q1 basis, DSA correction on a reference-shifted pmat"
	./transportk -problem problems/plex_annulus_thick_q1.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 14
	@echo "Test 2D unstructured quad box, Q1 basis, thick pure scattering with the DSA correction"
	./transportk -problem problems/plex_box_thick_q1.json -precon_dsa -ksp_max_it 14
	@echo "Test 2D disc source in a square, its edge an exact circle, at DG1, DSA correction"
	./transportk -problem problems/plex_disc_p1.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D thin disc in a thick scatterer, its edge an exact circle, at DG0, DSA correction"
	./transportk -problem problems/plex_disc_thick_dg0.json -precon_dsa -ksp_max_it 9
	@echo "Test 2D void disc in a thick scatterer, its edge an exact circle, Q1 basis, the DSA bridging the void"
	./transportk -problem problems/plex_disc_void_q1.json -precon_dsa -ksp_max_it 24
	@echo "Test 2D void disc in a thick scatterer, its edge an exact circle, Q1 basis, the DSA masking the void"
	./transportk -problem problems/plex_disc_void_q1.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 26
	@echo "Test 2D unstructured Gmsh file at DG1, Cell Sets materials and Face Sets boundary conditions"
	./transportk -problem problems/plex_square_msh_dg1.json -ksp_max_it 5
	@echo "Test 2D unstructured quad box at DG1, vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/plex_box_30_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
	@echo "Test 2D unstructured quad box at DG1, matrix-free removal against the infinite-medium solution"
	./transportk -problem problems/plex_box_30_inf_medium_dg1.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 42
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles at DG1 against the infinite-medium solution"
	./transportk -problem problems/plex_tri_30_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 13
endif
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra at DG1 against the infinite-medium solution"
	./transportk -problem problems/plex_tet_6_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
endif
	@echo "Test 2D unstructured reference-shifted pmat at DG1, one hierarchy per group"
	./transportk -problem problems/plex_decades4_dg1.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 36
	@echo "Test 2D unstructured reference-shifted pmat at DG1, the default k"
	./transportk -problem problems/plex_decades4_dg1.json -matfree_removal -precon_ref_shift -ksp_max_it 65
# DSA at DG1 is an interior penalty (MIP) diffusion operator in the DG1 space
# itself, every basis node restricted and corrected (verify_plexk check 11).
# It takes the diffusive problems below further than DSA does at DG0 (the
# quad box 34 -> 6, where the cell-average correction it replaced took it
# 34 -> 34). The thin, c = 0.5 infinite-medium box barely needs DSA (12
# without it) and pins 11
	@echo "Test 2D unstructured quad box at DG1, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/plex_box_diffusive_dg1.json -ksp_max_it 34
	@echo "Test 2D unstructured quad box at DG1, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_box_diffusive_dg1.json -precon_dsa -ksp_max_it 7
	@echo "Test 3D unstructured hex cube at DG1, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/plex_cube_diffusive_dg1.json -ksp_max_it 32
	@echo "Test 3D unstructured hex cube at DG1, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_cube_diffusive_dg1.json -precon_dsa -ksp_max_it 8
	@echo "Test 2D unstructured quad box at DG1, DSA against the infinite-medium solution"
	./transportk -problem problems/plex_box_30_inf_medium_dg1.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles at DG1, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_tri_diffusive_dg1.json -precon_dsa -ksp_max_it 8
endif
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra at DG1, diffusive regime with the DSA correction"
	./transportk -problem problems/plex_tet_diffusive_dg1.json -precon_dsa -ksp_max_it 10
endif

# The CG-SUPG backend (mesh.discretisation "cg_supg", Phase 6b): P1/Q1 nodal
# values at the vertices, consistent SUPG with tau = min(1/sigma_t, h/zeta).
# Each cg_*.json is the twin of the plex_*.json of the same name (the slab
# benchmarks and the infinite medium are CG-only). PCAIR runs on the
# point-Jacobi (element-block at one dof per vertex) scaled pmat by default,
# as on the DG backend; on CG it changes nothing measurable (the unscaled
# lines match). The counts sit on the DG0 twins' except the diffusive quad
# box (39 against 29) and the void channel (46-47 against 26), which the CG
# DSA (-precon_dsa, a P1/Q1 diffusion operator on the same vertices) takes to
# the DG0 twins' DSA counts, the void channel to 8 against 6. -matfree_removal,
# -precon_stream, -precon_ref_shift and -check_matfree are refused on this
# backend (the operator refills per group). Counts and the measurements
# behind the defaults: docs/dev/testing.md, "CG-SUPG"
	@echo "Test 2D unstructured quad box, CG-SUPG, pure scattering"
	./transportk -problem problems/cg_box_50_st2.json -ksp_max_it 7
	@echo "Test 2D unstructured quad box, CG-SUPG, reflective left + bottom faces"
	./transportk -problem problems/cg_box_50_reflect_lb.json -ksp_max_it 5
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, CG-SUPG, S4, scattering ratio 0.5"
	./transportk -problem problems/cg_tri_30_st2.json -ksp_max_it 5
endif
	@echo "Test 3D unstructured hex box, CG-SUPG, pure scattering"
	./transportk -problem problems/cg_cube_10_st2.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, CG-SUPG, scattering ratio 0.5"
	./transportk -problem problems/cg_tet_6_st2.json -ksp_max_it 5
endif
	@echo "Test 2D unstructured Gmsh file, CG-SUPG, Cell Sets materials and Face Sets boundary conditions"
	./transportk -problem problems/cg_square_msh.json -ksp_max_it 4
	@echo "Test 2D unstructured quad box, CG-SUPG, vacuum + reflective faces against the infinite-medium solution"
	./transportk -problem problems/cg_box_20_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 2D unstructured quad box, CG-SUPG, four groups over four decades of Sigma_t (a per-group refill)"
	./transportk -problem problems/cg_decades4.json -ksp_max_it 42
	@echo "Test 2D unstructured quad box, CG-SUPG, four groups with the DSA correction"
	./transportk -problem problems/cg_decades4.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box, CG-SUPG, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/cg_box_diffusive.json -ksp_max_it 38
	@echo "Test 2D unstructured quad box, CG-SUPG, diffusive regime with the DSA correction"
	./transportk -problem problems/cg_box_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box, CG-SUPG, DSA with reflective left + bottom faces (zero Neumann)"
	./transportk -problem problems/cg_box_50_reflect_lb.json -precon_dsa -ksp_max_it 4
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, CG-SUPG, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/cg_tri_diffusive.json -ksp_max_it 35
	@echo "Test 2D unstructured triangles, CG-SUPG, diffusive regime with the DSA correction"
	./transportk -problem problems/cg_tri_diffusive.json -precon_dsa -ksp_max_it 6
endif
	@echo "Test 3D unstructured hex cube, CG-SUPG, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/cg_cube_diffusive.json -ksp_max_it 47
	@echo "Test 3D unstructured hex cube, CG-SUPG, diffusive regime with the DSA correction"
	./transportk -problem problems/cg_cube_diffusive.json -precon_dsa -ksp_max_it 6
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, CG-SUPG, diffusive regime WITHOUT the DSA correction (the reference)"
	./transportk -problem problems/cg_tet_diffusive.json -ksp_max_it 38
	@echo "Test 3D unstructured tetrahedra, CG-SUPG, diffusive regime with the DSA correction"
	./transportk -problem problems/cg_tet_diffusive.json -precon_dsa -ksp_max_it 6
endif
	@echo "Test 2D unstructured quad box, CG-SUPG, a void channel (tau = h / zeta there)"
	./transportk -problem problems/cg_box_void_channel.json -ksp_max_it 48
	@echo "Test 2D unstructured quad box, CG-SUPG, a void channel with the DSA correction (voids bridged)"
	./transportk -problem problems/cg_box_void_channel.json -precon_dsa -ksp_max_it 8
	@echo "Test 2D unstructured quad box, CG-SUPG, a void channel with the DSA correction (the SUPG D in the void)"
	./transportk -problem problems/cg_box_void_channel.json -precon_dsa -dsa_void_bridge 0 -ksp_max_it 7
	@echo "Test the SAAF-LS void slab benchmark, CG-SUPG (GMRES + BoomerAMG took 801-8120 on SAAF-tau)"
	./transportk -problem problems/cg_slab_saaf_ls_void.json -ksp_max_it 4
	@echo "Test the SAAF-LS void slab benchmark, CG-SUPG at zeta 2 (the classical h/2 in the void)"
	./transportk -problem problems/cg_slab_saaf_ls_void.json -supg_zeta 2 -ksp_max_it 4
	@echo "Test the SAAF-LS void slab benchmark, CG-SUPG, PCAIR on the unscaled pmat"
	./transportk -problem problems/cg_slab_saaf_ls_void.json -precon_block_scale 0 -ksp_max_it 4
	@echo "Test the SAAF-LS void slab benchmark, CG-SUPG, diagonally scaled (no scattering, so a consistent scaling)"
	./transportk -problem problems/cg_slab_saaf_ls_void.json -diag_scale -ksp_max_it 4
	@echo "Test the thin/thick slab benchmark, CG-SUPG"
	./transportk -problem problems/cg_slab_thin_thick.json -ksp_max_it 4
#
# Upscatter: the outer iteration (block Gauss-Seidel over the thermal groups,
# see transportk). -ksp_max_it pins the max over every inner solve of every
# sweep and -outer_max_it the number of sweeps, the first included - running
# out of sweeps fails the run. The outer iteration stops on an error estimate,
# change * rho / (1 - rho) with rho the ratio of successive changes, so it
# never stops before sweep 3, and only on a sweep run at the inner rtol. The
# inner rtol is adaptive by default (-outer_inner_gamma 0.01: a thermal solve
# at max(inner rtol, 0.01 * the last sweep's change), so loose and warm started
# in the early sweeps), which is why the thermal-only *_up2 files pin 1-2 inner
# iterations; a fast group (above g_up) is solved once at the inner rtol from a
# zero guess and is usually the max. The *_inf_medium files are the exact
# oracle: the per-group constants of the G x G infinite-medium group system, so
# they run with tight inner and outer tolerances (-outer_rtol below the inner
# rtol is refused). The *_up3_layers files are heterogeneous regressions at the
# upscatter defaults (-outer_rtol 1e-8, inner rtol 1e-10). The two
# -outer_inner_gamma 0 recipes keep every solve at the inner rtol (the
# behaviour before the adaptive tolerance, bitwise): their pins are the
# pre-adaptive ones
	@echo "Test 1D slab, upscatter, matrix-free removal against the infinite-medium solution"
	./transportk -problem problems/slab_up3_inf_medium.json -matfree_removal -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 8 -outer_max_it 19
	@echo "Test 2D box, upscatter into every group, against the infinite-medium solution"
	./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D box, upscatter into every group, with the DSA correction against the infinite-medium solution"
	./transportk -problem problems/box_up2_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 1 -outer_max_it 27
	@echo "Test 2D unstructured quad box, CG-SUPG, upscatter against the infinite-medium solution"
	./transportk -problem problems/cg_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 1D slab, three groups with upscatter, a moderator painted over half the slab"
	./transportk -problem problems/slab_up3_layers.json -ksp_max_it 12 -outer_max_it 34
	@echo "Test 1D slab, three groups with upscatter, with the DSA correction"
	./transportk -problem problems/slab_up3_layers.json -precon_dsa -ksp_max_it 8 -outer_max_it 34
	@echo "Test 2D box, three groups with upscatter, a painted moderator"
	./transportk -problem problems/box_up3_layers.json -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D box, three groups with upscatter, reference-shifted pmats (one solver per bin, each warm started)"
	./transportk -problem problems/box_up3_layers.json -matfree_removal -precon_ref_shift -ksp_max_it 15 -outer_max_it 16
	@echo "Test 2D box, upscatter into every group, every inner solve at the inner rtol, against the infinite-medium solution"
	./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_inner_gamma 0 -ksp_max_it 12 -outer_max_it 27
	@echo "Test 2D box, three groups with upscatter, every inner solve at the inner rtol"
	./transportk -problem problems/box_up3_layers.json -outer_inner_gamma 0 -ksp_max_it 15 -outer_max_it 15
	@echo "Test 2D unstructured quad box, DG0, three groups with upscatter (the twin of box_up3_layers)"
	./transportk -problem problems/plex_box_up3_layers.json -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, CG-SUPG, three groups with upscatter"
	./transportk -problem problems/cg_box_up3_layers.json -ksp_max_it 12 -outer_max_it 17
	@echo "Test 2D unstructured quad box, DG0, upscatter into every group, against the infinite-medium solution"
	./transportk -problem problems/plex_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG1, upscatter into every group, against the infinite-medium solution"
	./transportk -problem problems/plex_box_up2_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG1, three groups with upscatter"
	./transportk -problem problems/plex_box_up3_layers_dg1.json -ksp_max_it 12 -outer_max_it 17
#
# The moments store (-outer_store moments): no angular flux kept per group
# between sweeps, only its scalar flux and current; a thermal solve after the
# first sweep starts from the P1 expansion of them, refined by Richardson
# V-cycles on L_g to the solve's own rtol (-outer_recon tol, the default), or
# not refined (-outer_recon none), or by a fixed count (-outer_recon <m>).
# Every inner solve still stops on its own residual, so the answer is the
# angular store's: the infinite-medium files are the exact oracle, and the
# sweep counts match the angular recipes above. -ksp_max_it is still the max
# over every inner solve, which is the fast group's (solved once, from zero,
# exactly as in the angular store) or a sweep-0 solve, so most pins match the
# angular twin; where the reconstruction makes the thermal solves cheaper than
# the stored psi did (the oracles, whose max is a thermal solve) the pin drops.
# The shared-hierarchy pair: reference-shifted pmats (the reconstruction
# converges, more slowly) and a streaming-only pmat (every reconstruction
# stops on the stall safeguard and the solve starts from the P1 guess; this
# relies on the right-preconditioned default - under -ksp_pc_side left the
# preconditioned stopping test costs the outer iteration sweeps)
	@echo "Test 1D slab, upscatter, the moments store against the infinite-medium solution"
	./transportk -problem problems/slab_up3_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 13 -outer_max_it 19
	@echo "Test 1D slab, upscatter, the moments store from the P1 guess alone against the infinite-medium solution"
	./transportk -problem problems/slab_up3_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -outer_recon none -ksp_max_it 13 -outer_max_it 19
	@echo "Test 2D box, upscatter into every group, the moments store against the infinite-medium solution"
	./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D box, upscatter into every group, the moments store from the P1 guess alone against the infinite-medium solution"
	./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -outer_recon none -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG0, upscatter, the moments store against the infinite-medium solution"
	./transportk -problem problems/plex_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG0, upscatter, the moments store from the P1 guess alone against the infinite-medium solution"
	./transportk -problem problems/plex_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -outer_recon none -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG1, upscatter, the moments store against the infinite-medium solution"
	./transportk -problem problems/plex_box_up2_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 2 -outer_max_it 27
	@echo "Test 1D slab, three groups with upscatter, the moments store"
	./transportk -problem problems/slab_up3_layers.json -outer_store moments -ksp_max_it 12 -outer_max_it 34
	@echo "Test 2D box, three groups with upscatter, the moments store"
	./transportk -problem problems/box_up3_layers.json -outer_store moments -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D box, three groups with upscatter, the moments store with two reconstruction steps per solve"
	./transportk -problem problems/box_up3_layers.json -outer_store moments -outer_recon 2 -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, DG0, three groups with upscatter, the moments store"
	./transportk -problem problems/plex_box_up3_layers.json -outer_store moments -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, DG1, three groups with upscatter, the moments store"
	./transportk -problem problems/plex_box_up3_layers_dg1.json -outer_store moments -ksp_max_it 12 -outer_max_it 17
	@echo "Test 2D box, three groups with upscatter, the moments store on reference-shifted pmats (shared hierarchies)"
	./transportk -problem problems/box_up3_layers.json -matfree_removal -precon_ref_shift -outer_store moments -ksp_max_it 15 -outer_max_it 16
	@echo "Test 2D box, upscatter, the moments store on a streaming-only pmat (the stall safeguard) against the infinite-medium solution"
	./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -precon_stream -outer_store moments -ksp_max_it 5 -outer_max_it 27

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_short_parallel:
#
	@echo ""
# The quadrature is replicated on every rank, so this says nothing new about
# the sets - it says the driver itself is clean under MPI
	@echo "Test the generated quadrature sets in parallel"
	$(MPIEXEC) -n 2 ./verify_quadraturek
	@echo "Test 1D slab, streaming/removal pmat, strong removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -ksp_max_it 5
	@echo "Test 1D slab, streaming/removal pmat, weak removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json -ksp_max_it 1
	@echo "Test 1D slab, streaming-only pmat, strong removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -precon_stream -ksp_max_it 8
	@echo "Test 1D slab, matrix-free removal in parallel (the twin of the line above)"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -matfree_removal -ksp_max_it 8
	@echo "Test 1D slab, S2 on a coarser slab in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_s2_coarse.json -ksp_max_it 9
	@echo "Test 1D slab, one MatSetValuesCOO per term in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -ksp_max_it 5 -ubolt_coo_two_call
	@echo "Test 1D slab, all faces reflective against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 1D slab, matrix-free removal against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_inf_medium.json -matfree_removal -check_inf_medium -ksp_rtol 1e-9 -ksp_max_it 8
	@echo "Test 1D slab, ghost-flux vacuum faces against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 8
	@echo "Test 1D slab, diffusive regime without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_diffusive.json -ksp_max_it 23
	@echo "Test 1D slab, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 1D slab, DSA against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 10
	@echo "Test 1D slab multigroup, 4 groups with downscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json -ksp_max_it 5
	@echo "Test 1D slab multigroup, streaming-only pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json -precon_stream -ksp_max_it 9
	@echo "Test 1D slab multigroup, matrix-free removal in parallel (the twin of the line above)"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json -matfree_removal -ksp_max_it 9
# The reference-shifted pmat in parallel. The alphas are a log-mean over EVERY
# cell, so they come off an MPI reduction and the binning is then computed
# redundantly on each rank - these have to reproduce the serial counts exactly
# or the ranks have disagreed about which pmat a group belongs to
	@echo "Test 1D slab multigroup, reference-shifted pmat covering both group ratios exactly in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json -matfree_removal -precon_ref_shift -precon_ref_k 2 -ksp_max_it 5
	@echo "Test 1D decades multigroup, reference-shifted pmat in parallel, one hierarchy per group"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 23
	@echo "Test 1D decades multigroup, reference-shifted pmat in parallel, default hierarchies"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -ksp_max_it 44
	@echo "Test 1D decades multigroup, reference-shifted pmat with DSA in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -precon_dsa -ksp_max_it 6
	@echo "Test 1D decades multigroup, mismatched reference-shifted pmat with DSA in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_decades4.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 13
	@echo "Test 1D decades multigroup with a streaming-only top group in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_decades4_stream0.json -matfree_removal -precon_ref_shift -ksp_max_it 23
	@echo "Test 1D slab multigroup, matrix-free removal against the assembled operator in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json -check_matfree -ksp_max_it 5
	@echo "Test 1D slab multigroup, uncoupled groups in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t0.json -ksp_max_it 5
#
# 2D. -n 4 as well as -n 2 for the closed form: a 2D DMDA splits in one
# direction only at -n 2, so -n 4 is the first decomposition with a genuinely
# 2D processor grid, and the patch-lexicographic global numbering the layout
# assert pins is at its least like the natural one there.
# The reference matrix check is serial (it is written in natural ordering)
	@echo "Test 2D box, closed form in parallel"
	$(MPIEXEC) -n 2 ./verify_2dk -skip_reference
	@echo "Test 2D box, closed form on a 2D processor grid"
	$(MPIEXEC) -n 4 ./verify_2dk -skip_reference
	@echo "Test 2D box, pure scattering in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st2.json -ksp_max_it 6
	@echo "Test 2D box, Dirichlet-cell vacuum treatment in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st2_dirichlet_cell.json -ksp_max_it 8
	@echo "Test 2D box, ghost-flux vacuum + reflective faces against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
	@echo "Test 2D box, scattering ratio 0.5 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_ratio05.json -ksp_max_it 5
	@echo "Test 2D box, non-square grid in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_40x20_st2.json -ksp_max_it 6
	@echo "Test 2D box, weak removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st0.json -ksp_max_it 3
	@echo "Test 2D box, streaming-only pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st2.json -precon_stream -ksp_max_it 7
	@echo "Test 2D box, matrix-free removal in parallel (the twin of the line above)"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st2.json -matfree_removal -ksp_max_it 7
	@echo "Test 2D decades multigroup, reference-shifted pmat in parallel, one hierarchy per group"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 30
	@echo "Test 2D decades multigroup, reference-shifted pmat in parallel, default hierarchies"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -ksp_max_it 52
	@echo "Test 2D decades multigroup, reference-shifted pmat in parallel, three hierarchies (a binning tie)"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 3 -ksp_max_it 30
	@echo "Test 2D decades multigroup, reference-shifted pmat with DSA in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -precon_dsa -ksp_max_it 6
	@echo "Test 2D decades multigroup, mismatched reference-shifted pmat with DSA in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_decades4.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 9
	@echo "Test 2D box, matrix-free removal against the assembled operator in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st2.json -check_matfree -ksp_max_it 6
	@echo "Test 2D box, S4 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_30_s4_st2.json -ksp_max_it 6
	@echo "Test 2D box, one MatSetValuesCOO per term in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_st2.json -ksp_max_it 6 -ubolt_coo_two_call
	@echo "Test 2D box, reflective left + bottom faces in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_reflect_lb.json -ksp_max_it 6
	@echo "Test 2D box, S8 with unequal weights and reflective faces in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_s8_reflect_coarse.json -ksp_max_it 6
	@echo "Test 2D box, all faces reflective against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 2D box, diffusive regime without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_diffusive.json -ksp_max_it 29
	@echo "Test 2D box, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D box, DSA against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 9
	@echo "Test 2D crooked pipe benchmark without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_crooked_pipe.json -ksp_max_it 237
	@echo "Test 2D crooked pipe benchmark with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_crooked_pipe.json -precon_dsa -ksp_max_it 9
	@echo "Test 2D layered thick/thin benchmark without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_layers.json -ksp_max_it 29
	@echo "Test 2D layered thick/thin benchmark with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_layers.json -precon_dsa -ksp_max_it 13
	@echo "Test 2D lattice benchmark without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_lattice.json -ksp_max_it 9
	@echo "Test 2D lattice benchmark with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_lattice.json -precon_dsa -ksp_max_it 5
	@echo "Test 2D random-media benchmark without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_random8.json -ksp_max_it 24
	@echo "Test 2D random-media benchmark with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_random8.json -precon_dsa -ksp_max_it 7
#
# DSA with voids in parallel: the void-bridged correction on both backends,
# the voids' mean chord summed over the ranks and (on the plex) the void flag
# - a negative D - crossing the rank boundary in the ghosted D
	@echo "Test 1D slab with a void gap with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_void_gap.json -precon_dsa -ksp_max_it 7
	@echo "Test 2D box with a void channel with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_void_channel.json -precon_dsa -ksp_max_it 6
	@echo "Test 3D cube with a void duct with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_void_duct.json -precon_dsa -ksp_max_it 5
	@echo "Test 2D unstructured quad box with a void channel with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_void_channel.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box at DG1 with a void channel with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_void_channel_dg1.json -precon_dsa -ksp_max_it 10
# The reference-shifted pmat on voids in parallel: the support classes are
# decided by reductions, so a -n 2 run that did not reproduce the serial count
# would mean the ranks had disagreed about a group's void pattern
	@echo "Test 1D slab with a void gap, reference-shifted pmat with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_void_gap.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 7
	@echo "Test 2D box with a void channel, reference-shifted pmat with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_void_channel.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 3D cube with a void duct, reference-shifted pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_void_duct.json -matfree_removal -precon_ref_shift -ksp_max_it 22
	@echo "Test 2D unstructured quad box with a void channel, reference-shifted pmat with the void-bridged DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_void_channel.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 1D decades multigroup with a void gap, reference-shifted pmat, default number of hierarchies in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_decades4_void.json -matfree_removal -precon_ref_shift -ksp_max_it 44
	@echo "Test 2D decades multigroup with two void patterns, reference-shifted pmat (default k, exact) in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_decades4_void.json -matfree_removal -precon_ref_shift -check_ref_shift -ksp_max_it 35
	@echo "Test 2D unstructured decades multigroup with two void patterns, reference-shifted pmat (default k, exact) in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_decades4_void.json -matfree_removal -precon_ref_shift -check_ref_shift -ksp_max_it 32
#
# Painted regions in parallel. The identity runs at -n 4: painting maps cell
# centres through the patch-lexicographic local ordering, and the 2D processor
# grid is where that ordering is least like the natural one
	@echo "Test 2D box, painting identity on a 2D processor grid"
	$(MPIEXEC) -n 4 ./transportk -problem problems/box_50_identity.json -ksp_max_it 6
	@echo "Test 2D box, an absorbing sourceless block in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_50_absorber.json -ksp_max_it 5
	@echo "Test 2D box, cold box with a central source region in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_60_cold.json -ksp_max_it 5
	@echo "Test 1D slab multigroup, a double-density region in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05_dense.json -ksp_max_it 6
#
# 3D. A 3D DMDA splits in one direction only at -n 2 and two at -n 4, so -n 8
# would be the first genuinely 3D processor grid - that stays out of the
# recipes (CI runners have few cores) and -n 4 is where the closed form and
# the painting identity run, the decompositions where the patch-lexicographic
# global numbering the layout assert pins already differs from the natural one.
# The reference matrix check is serial (it is written in natural ordering)
	@echo "Test 3D cube, closed form in parallel"
	$(MPIEXEC) -n 2 ./verify_3dk -skip_reference
	@echo "Test 3D cube, closed form on a 2D processor grid"
	$(MPIEXEC) -n 4 ./verify_3dk -skip_reference
	@echo "Test 3D cube, pure scattering in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_st2.json -ksp_max_it 6
	@echo "Test 3D cube, scattering ratio 0.5 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_ratio05.json -ksp_max_it 5
	@echo "Test 3D cube, non-cubic grid in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10x5x5_st2.json -ksp_max_it 7
	@echo "Test 3D cube, streaming-only pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_st2.json -precon_stream -ksp_max_it 6
	@echo "Test 3D cube, matrix-free removal in parallel (the twin of the line above)"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_st2.json -matfree_removal -ksp_max_it 6
	@echo "Test 3D cube, S4 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_s4_st2.json -ksp_max_it 6
	@echo "Test 3D cube, one MatSetValuesCOO per term in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_st2.json -ksp_max_it 6 -ubolt_coo_two_call
	@echo "Test 3D cube, reflective left + front + bottom faces in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_reflect_3faces.json -ksp_max_it 5
	@echo "Test 3D cube, all faces reflective against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 3D cube, ghost-flux vacuum + reflective faces against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 3D cube, diffusive regime without the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_diffusive.json -ksp_max_it 18
	@echo "Test 3D cube, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_diffusive.json -precon_dsa -ksp_max_it 5
	@echo "Test 3D cube, diffusive regime, DSA on a streaming-only pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_diffusive.json -precon_stream -precon_dsa -ksp_max_it 32
	@echo "Test 3D cube, DSA against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_inf_medium.json -precon_dsa -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 8
	@echo "Test 3D cube, painting identity on a 2D processor grid"
	$(MPIEXEC) -n 4 ./transportk -problem problems/cube_10_identity.json -ksp_max_it 6
	@echo "Test 3D cube, an absorbing sourceless block in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_absorber.json -ksp_max_it 4
	@echo "Test 3D cube multigroup, 4 groups with downscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_mg4_t05.json -ksp_max_it 6
	@echo "Test 3D cube, cold cube with a central source region in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_10_cold.json -ksp_max_it 4
# The unstructured DG0 backend (Phase 6a). The parallel lines pass nothing
# extra: the backend's default partitioner is PETSc's "simple", deterministic
# on every machine. verify_plexk at -n 4 is the first run where both twins
# split in two directions
	@echo "Test the unstructured DG0/DG1 backend against its structured twins and identities in parallel"
	$(MPIEXEC) -n 2 ./verify_plexk
	@echo "Test the unstructured DG0/DG1 backend against its structured twins and identities on 4 ranks"
	$(MPIEXEC) -n 4 ./verify_plexk
	@echo "Test 2D unstructured quad box, pure scattering in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_st2.json -ksp_max_it 6
	@echo "Test 2D unstructured quad box, streaming-only pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_st2.json -precon_stream -ksp_max_it 7
	@echo "Test 2D unstructured quad box, matrix-free removal in parallel (the twin of the line above)"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_st2.json -matfree_removal -ksp_max_it 7
	@echo "Test 2D unstructured quad box, reflective left + bottom faces in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_reflect_lb.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, S4, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tri_30_st2.json -ksp_max_it 5
endif
	@echo "Test 3D unstructured hex box, pure scattering in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_cube_10_st2.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tet_6_st2.json -ksp_max_it 5
endif
	@echo "Test 2D unstructured Gmsh file in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_square_msh.json -ksp_max_it 4
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, ghost-flux against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tri_30_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
endif
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, ghost-flux against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tet_6_inf_medium_ghost.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
endif
	@echo "Test 2D unstructured reference-shifted pmat, one hierarchy per group, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_decades4.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 30
	@echo "Test 2D unstructured reference-shifted pmat, the default k, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_decades4.json -matfree_removal -precon_ref_shift -ksp_max_it 52
# DSA on the plex in parallel: a face across the partition reads the
# neighbour's diffusion coefficient through the DSA's own scatter
	@echo "Test 2D unstructured quad box, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box, DSA on a reference-shifted pmat in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_diffusive.json -matfree_removal -precon_ref_shift -precon_dsa -ksp_max_it 6
	@echo "Test 3D unstructured hex cube, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_cube_diffusive.json -precon_dsa -ksp_max_it 5
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tri_diffusive.json -precon_dsa -ksp_max_it 6
endif
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tet_diffusive.json -precon_dsa -ksp_max_it 6
endif
# DG1 in parallel: the upwind block of a face across the partition reads the
# overlap ghost's basis, which the backend builds on every cell of the local mesh
	@echo "Test 2D unstructured quad box at DG1 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_st2_dg1.json -ksp_max_it 7
	@echo "Test 2D unstructured quad box at DG1, matrix-free removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_st2_dg1.json -matfree_removal -ksp_max_it 9
	@echo "Test 2D unstructured quad box at DG1, reflective left + bottom faces in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_50_reflect_lb_dg1.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TRIANGLE),1)
	@echo "Test 2D unstructured triangles at DG1 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tri_30_st2_dg1.json -ksp_max_it 5
endif
	@echo "Test 3D unstructured hex box at DG1 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_cube_10_st2_dg1.json -ksp_max_it 6
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra at DG1 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tet_6_st2_dg1.json -ksp_max_it 5
endif
	@echo "Test exactly curved cells and the Q1 basis in parallel"
	$(MPIEXEC) -n 2 ./verify_curvedk
	@echo "Test exactly curved cells and the Q1 basis on 4 ranks"
	$(MPIEXEC) -n 4 ./verify_curvedk
	@echo "Test 2D annulus between exact circles at DG1, Q1 basis, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_annulus_q1.json -ksp_max_it 6
	@echo "Test 2D disc source in a square, its edge an exact circle, at DG1 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_disc_p1.json -ksp_max_it 8
	@echo "Test 2D unstructured quad box, Q1 basis against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_30_inf_medium_q1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 13
	@echo "Test 2D annulus between exact circles, Q1 basis, DSA correction, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_annulus_q1.json -precon_dsa -ksp_max_it 5
	@echo "Test 2D annulus between exact circles, Q1 basis, thick pure scattering with the DSA correction, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_annulus_thick_q1.json -precon_dsa -ksp_max_it 15
	@echo "Test 2D unstructured quad box, Q1 basis, thick pure scattering with the DSA correction, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_thick_q1.json -precon_dsa -ksp_max_it 14
	@echo "Test 2D disc source in a square, its edge an exact circle, at DG1, DSA correction, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_disc_p1.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D thin disc in a thick scatterer, its edge an exact circle, at DG0, DSA correction, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_disc_thick_dg0.json -precon_dsa -ksp_max_it 9
	@echo "Test 2D void disc in a thick scatterer, its edge an exact circle, Q1 basis, the DSA bridging the void, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_disc_void_q1.json -precon_dsa -ksp_max_it 24
	@echo "Test 2D unstructured Gmsh file at DG1 in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_square_msh_dg1.json -ksp_max_it 5
	@echo "Test 2D unstructured quad box at DG1 against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_30_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra at DG1 against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_tet_6_inf_medium_dg1.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 12
endif
	@echo "Test 2D unstructured reference-shifted pmat at DG1, one hierarchy per group, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_decades4_dg1.json -matfree_removal -precon_ref_shift -precon_ref_k 4 -ksp_max_it 36
	@echo "Test 2D unstructured quad box at DG1, DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_diffusive_dg1.json -precon_dsa -ksp_max_it 7
	@echo "Test 3D unstructured hex cube at DG1, DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_cube_diffusive_dg1.json -precon_dsa -ksp_max_it 8
	@echo "Test the CG-SUPG backend's checks in parallel"
	$(MPIEXEC) -n 2 ./verify_cgk
	@echo "Test the CG-SUPG backend's checks on 4 ranks"
	$(MPIEXEC) -n 4 ./verify_cgk
	@echo "Test 2D unstructured quad box, CG-SUPG, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_50_st2.json -ksp_max_it 7
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, CG-SUPG, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_tet_6_st2.json -ksp_max_it 5
endif
	@echo "Test 2D unstructured Gmsh file, CG-SUPG, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_square_msh.json -ksp_max_it 4
	@echo "Test 2D unstructured quad box, CG-SUPG, against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_20_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -ksp_max_it 11
	@echo "Test 2D unstructured quad box, CG-SUPG, four groups in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_decades4.json -ksp_max_it 42
	@echo "Test 2D unstructured quad box, CG-SUPG, a void channel in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_void_channel.json -ksp_max_it 48
	@echo "Test 2D unstructured quad box, CG-SUPG, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_diffusive.json -precon_dsa -ksp_max_it 6
	@echo "Test 2D unstructured quad box, CG-SUPG, a void channel with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_void_channel.json -precon_dsa -ksp_max_it 8
ifeq ($(PETSC_HAVE_TETMESHER),1)
	@echo "Test 3D unstructured tetrahedra, CG-SUPG, diffusive regime with the DSA correction in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_tet_diffusive.json -precon_dsa -ksp_max_it 6
endif
	@echo "Test the thin/thick slab benchmark, CG-SUPG, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_slab_thin_thick.json -ksp_max_it 4
#
# Upscatter in parallel: the outer change and its error estimate come from a
# global norm, so the sweep counts match serial
	@echo "Test 1D slab, upscatter against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_up3_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 13 -outer_max_it 19
	@echo "Test 2D box, upscatter into every group, against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, CG-SUPG, upscatter against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 1D slab, three groups with upscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_up3_layers.json -ksp_max_it 12 -outer_max_it 34
	@echo "Test 2D box, three groups with upscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_up3_layers.json -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, DG0, three groups with upscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up3_layers.json -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, CG-SUPG, three groups with upscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cg_box_up3_layers.json -ksp_max_it 12 -outer_max_it 17
	@echo "Test 2D unstructured quad box, DG0, upscatter against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG1, three groups with upscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up3_layers_dg1.json -ksp_max_it 12 -outer_max_it 17
#
# The moments store in parallel: the P1 expansion and the reconstruction are
# rank-local apart from L_g's and P_L's own halo exchanges, and the sweep
# counts match serial
	@echo "Test 1D slab, upscatter, the moments store against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_up3_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 13 -outer_max_it 19
	@echo "Test 1D slab, upscatter, the moments store from the P1 guess alone against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_up3_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -outer_recon none -ksp_max_it 13 -outer_max_it 19
	@echo "Test 2D box, upscatter, the moments store against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D box, upscatter, the moments store from the P1 guess alone against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -outer_recon none -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG0, upscatter, the moments store against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -ksp_max_it 2 -outer_max_it 27
	@echo "Test 2D unstructured quad box, DG0, upscatter, the moments store from the P1 guess alone against the infinite-medium solution in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up2_inf_medium.json -check_inf_medium -ksp_rtol 1e-12 -outer_rtol 1e-11 -outer_store moments -outer_recon none -ksp_max_it 2 -outer_max_it 27
	@echo "Test 1D slab, three groups with upscatter, the moments store in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_up3_layers.json -outer_store moments -ksp_max_it 12 -outer_max_it 34
	@echo "Test 2D box, three groups with upscatter, the moments store in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_up3_layers.json -outer_store moments -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, DG0, three groups with upscatter, the moments store in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up3_layers.json -outer_store moments -ksp_max_it 11 -outer_max_it 16
	@echo "Test 2D unstructured quad box, DG1, three groups with upscatter, the moments store in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/plex_box_up3_layers_dg1.json -outer_store moments -ksp_max_it 12 -outer_max_it 17

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_serial:
#
	@echo ""
	@echo "Test 1D slab, streaming-only pmat, weak removal"
	./transportk -problem problems/slab_st0.json -precon_stream -ksp_max_it 1
	@echo "Test 1D slab, diagonally scaled, streaming-only pmat"
	./transportk -problem problems/slab_st0.json -diag_scale -precon_stream -ksp_max_it 2
	@echo "Test 2D box, non-square grid, four times as fine (mesh independence)"
	./transportk -problem problems/box_80x40_st2.json -ksp_max_it 6
	@echo "Test 2D box, S4 on a larger grid"
	./transportk -problem problems/box_60_s4_st2.json -ksp_max_it 6
	@echo "Test 2D box, streaming-only pmat on a larger grid"
	./transportk -problem problems/box_80x40_st2.json -precon_stream -ksp_max_it 7
	@echo "Test 2D box, matrix-free removal on a larger grid (the twin of the line above)"
	./transportk -problem problems/box_80x40_st2.json -matfree_removal -ksp_max_it 7
	@echo "Test 2D box, pure scattering on a larger grid"
	./transportk -problem problems/box_60_st2.json -ksp_max_it 6
	@echo "Test 3D cube, three-halves as fine in each direction (mesh independence)"
	./transportk -problem problems/cube_15_st2.json -ksp_max_it 6

# ~~~~~~~~~~~
# ~~~~~~~~~~~
run_tests_parallel:
#
	@echo ""
	@echo "Test 1D slab, weak removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json -ksp_max_it 1
	@echo "Test 1D slab, diagonally scaled in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json -diag_scale -ksp_max_it 1
	@echo "Test 1D slab multigroup, weak removal in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05_st0.json -ksp_max_it 1
	@echo "Test 1D slab multigroup, strong downscatter in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t2.json -ksp_max_it 5
	@echo "Test 2D box, non-square grid, four times as fine, in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_80x40_st2.json -ksp_max_it 6
	@echo "Test 2D box, S4 on a larger grid in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_60_s4_st2.json -ksp_max_it 6
	@echo "Test 2D box, weak removal on a larger grid in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_60_st0.json -ksp_max_it 3
	@echo "Test 2D box, pure scattering on a larger grid in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/box_60_st2.json -ksp_max_it 6
	@echo "Test 3D cube, three-halves as fine in parallel"
	$(MPIEXEC) -n 2 ./transportk -problem problems/cube_15_st2.json -ksp_max_it 6

# ~~~~~~~~~~~
# Re-capture reference baselines into baselines/
# Only do this deliberately - see ../docs/dev/testing.md
# The full matrix: {default pc, precon_stream} x {sigma_t 0, 2}
#                  x {np 1, 2} x {diag_scale off, on}
# Capped at 200 iterations: the four st=2 diag_scale configs are slow or
# pathological, and a 200-iteration residual history is a strong enough
# fingerprint for refactor comparison
#
# Right preconditioned (the default since 2026-10-13), all four hit the cap
# (the default-pc pair converged at 174 / 173 under left preconditioning, on
# the preconditioned residual), so the driver exits 1 on them by design. All
# four lines carry a || true so the capture runs to completion either way
# ~~~~~~~~~~~
BASE := -ksp_monitor -ksp_converged_reason -ksp_max_it 200
capture_baselines:
	./transportk -problem problems/slab_st0.json $(BASE) > baselines/slab1d_default_st0_np1.log
	./transportk -problem problems/slab_st2.json $(BASE) > baselines/slab1d_default_st2_np1.log
	./transportk -problem problems/slab_st0.json -diag_scale $(BASE) > baselines/slab1d_default_st0_np1_ds.log
	./transportk -problem problems/slab_st2.json -diag_scale $(BASE) > baselines/slab1d_default_st2_np1_ds.log || true
	./transportk -problem problems/slab_st0.json -precon_stream $(BASE) > baselines/slab1d_stream_st0_np1.log
	./transportk -problem problems/slab_st2.json -precon_stream $(BASE) > baselines/slab1d_stream_st2_np1.log
	./transportk -problem problems/slab_st0.json -precon_stream -diag_scale $(BASE) > baselines/slab1d_stream_st0_np1_ds.log
	./transportk -problem problems/slab_st2.json -precon_stream -diag_scale $(BASE) > baselines/slab1d_stream_st2_np1_ds.log || true
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json $(BASE) > baselines/slab1d_default_st0_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json $(BASE) > baselines/slab1d_default_st2_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json -diag_scale $(BASE) > baselines/slab1d_default_st0_np2_ds.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -diag_scale $(BASE) > baselines/slab1d_default_st2_np2_ds.log || true
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json -precon_stream $(BASE) > baselines/slab1d_stream_st0_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -precon_stream $(BASE) > baselines/slab1d_stream_st2_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st0.json -precon_stream -diag_scale $(BASE) > baselines/slab1d_stream_st0_np2_ds.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_st2.json -precon_stream -diag_scale $(BASE) > baselines/slab1d_stream_st2_np2_ds.log || true
#
# Multigroup: 4 groups, {default pc, precon_stream} x {transfer 0, 0.5} x {np 1, 2}.
# Each log is the whole group sweep, one KSP history after another. The
# transfer 0 logs are 4 copies of the single-group history, which is the
# uncoupled-groups verification; the transfer 0.5 logs are the fingerprint of
# the downscatter source itself. slab_mg4_t0.json carries Source 2.0: the
# isotropic strength that puts 1.0 on each ordinate (sum_weights is 2 in 1D),
# i.e. exactly the rhs the single-group files carry, which is what keeps those
# logs byte-for-byte copies of the single-group ones
	./transportk -problem problems/slab_mg4_t0.json $(BASE) > baselines/slab1dmg_default_st2_g4_t0_np1.log
	./transportk -problem problems/slab_mg4_t05.json $(BASE) > baselines/slab1dmg_default_st2_g4_t05_np1.log
	./transportk -problem problems/slab_mg4_t05_st0.json $(BASE) > baselines/slab1dmg_default_st0_g4_t05_np1.log
	./transportk -problem problems/slab_mg4_t05.json -precon_stream $(BASE) > baselines/slab1dmg_stream_st2_g4_t05_np1.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t0.json $(BASE) > baselines/slab1dmg_default_st2_g4_t0_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json $(BASE) > baselines/slab1dmg_default_st2_g4_t05_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05_st0.json $(BASE) > baselines/slab1dmg_default_st0_g4_t05_np2.log
	$(MPIEXEC) -n 2 ./transportk -problem problems/slab_mg4_t05.json -precon_stream $(BASE) > baselines/slab1dmg_stream_st2_g4_t05_np2.log
	@echo "Baselines captured in baselines/"
