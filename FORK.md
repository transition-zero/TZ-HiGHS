# TZ-HiGHS: how this fork differs from HiGHS

TZ-HiGHS is TransitionZero's fork of [HiGHS](https://github.com/ERGO-Code/HiGHS). It aims to solve large energy-system LPs (TIMES, PyPSA, GenX, OSeMOSYS and similar) faster and more reliably with HiGHS's interior point solver HiPO, and to hand every general improvement back upstream.

This document lists every change the fork makes to upstream HiGHS. Each entry says what the patch does, what we measured, how it was tested, which bucket it is in, and its upstream status. It is the hand-over document for upstream: each entry can become one issue or pull request.

## At a glance

- **Base:** upstream branch `latest` at `a7a2225cd1`. HiGHS version 1.15.1.
- **Series:** 51 patches on branch `release/series`, followed by the packaging and CI commits (fork-only). Each patch builds on its own and passes the HiPO unit tests. The full `check/` suite (169 tests) passes at the tip.
- **Fork version:** TZ-HiGHS 1.0.0 (`TZ_HIGHS_VERSION` in `Version.txt`). The log header says `Running HiGHS 1.15.1 (TZ-HiGHS 1.0.0)`, and `highsVersion()` returns `1.15.1+tz1.0.0`.
- **Upstream status:** nothing has been submitted upstream yet. We are sharing this series with the HiGHS team first, and would like to agree with them which patches to offer upstream and in what form.

## Buckets

| Bucket | Meaning | How it ships in the fork |
| --- | --- | --- |
| **U** | Upstream candidate: a plain fix, or a speed-up that leaves iterates bit-identical | On, no option |
| **U?** | Upstream candidate that changes iterates or output, and needs public evidence before it is offered | On, no option |
| **E** | Heuristic or threshold tuned on energy models | A constant in `highs/ipm/hipo/ipm/Parameters.h`, or an option where the trade-off is real |
| **F** | Fork-only: packaging, CI, build settings | Never offered upstream, except where noted |

Only one patch got an option: `hipo_scaling_implied_bounds` (patch 24, default `true` in the fork). We would offer it upstream with default `false`. Every other tuned threshold stays a constant because it only gates speed or analyse work and leaves the solver's choices unchanged on every test set, or because an existing option already overrides it (`hipo_system` for the normal-equations versus augmented-system choice).

## How we measured

- **Speed figures** come from the TransitionZero performance loop. Each figure is a wall-time ratio, fork divided by baseline, so 0.95 means 5 % faster. Each was measured when the change was merged, against the fork as it stood then, on the loop's energy LP sets: about 30 large TIMES, PyPSA, GenX, OSeMOSYS and DC-OPF models, plus a set of the largest energy models (minutes to an hour per solve). They are not re-measured patch by patch on the release series. A patch whose gain shows only on models above a size threshold says so.
- **Whole-series check:** a solve-for-solve comparison of the release series against the loop's development branch found about equal run times. Presolve differs a little between the two, because the series sits on newer upstream code, so iteration paths differ on some models.
- **Identity checks** run on 12 netlib LPs × 6 HiPO settings (augmented system, normal equations, automatic choice, up-looking factorisation, tree and node parallelism on both systems): 72 runs per commit, comparing iteration logs (without timings) and solution files with the previous commit. A second set of 72 runs, with presolve and crossover on, covers IPX, crossover, the simplex clean-up and presolve. "Bit-identical" below means identical on these checks. These logs are compared as text, without a bitwise hash of every iterate.
- **Platforms:** the series checks ran on macOS (Apple Silicon, Accelerate BLAS). The loop's speed figures come from Linux (OpenBLAS) and macOS. Release builds also pass an AddressSanitizer + UndefinedBehaviorSanitizer build and a ThreadSanitizer build on macOS (169/169, no reports). On Linux and Windows, the patches have so far been checked only by CI builds.

Netlib is small. It sits below most size thresholds in this series, so the parallel and large-model paths still need a run on large public models with a reproducible setup before they are offered upstream. Each entry with that caveat says so.

## The patches

Patch numbers are stable identifiers: a number is never reused, and the gaps (4, 37) are patches that left the series (see "Keeping up with upstream").

Grouped by theme. The number is the position in the series (41–53 follow 40). Hashes are commits on `release/series`.

### Fixes

These come first because they are small, apply to plain upstream, and are the easiest to hand over.

**1. hipo/factorhighs: fix Bunch-Kaufman pivot interchange and regularisation sign** (`9e74606460`, U)
In FactorHighs' Bunch-Kaufman pivoting, the "use pivot r" case lost the max-diagonal interchange and its regularisation. The 2×2 pivot test also used the opposite regularisation sign to the static regularisation. The total 1×1 regularisation is now recorded only for the augmented system: recording it for the normal equations doubled the regularisation there.
*Gain:* correctness. Recording the regularisation for the normal equations as well had cost about 5 % on TIMES models.
*Tests:* two new unit tests in `check/TestHipo.cpp`. The 2×2 sign test fails without the fix. The "use pivot r" test passes on upstream either way, so it does not yet demonstrate that part.

**2. hipo analyse: fail cleanly on Int overflow; accept AMD_OK_BUT_JUMBLED** (`a31b019ac0`, U)
The supernode merge cost is computed in double, because the int32 version overflowed on large fronts. Analyse fails with a clear error when the normal-equations structure or the full matrix for ordering would overflow. AMD's `AMD_OK_BUT_JUMBLED` is treated as success, and AMD failures report status, size and nonzeros.
*Gain:* correctness on very large models.
*Tests:* none. A test needs a model with more than 2^31 nonzeros.

**3. postsolve: zero-cost singleton keeps the row dual without a basis** (`1f6c122334`, U)
In primal-dual postsolve of a zero-cost singleton column, keep the row dual and choose the bound that is consistent with the duals.
*Gain:* correctness. Upstream now switches this presolve rule off under dual postsolve, so the fix is reached only with crossover on or with the rule forced on.
*Tests:* none yet.

**5. hipo: require a certificate before an infeasible or unbounded verdict** (`5ae25a756a`, U?)
HiPO declares primal infeasibility only with a Farkas certificate, and dual infeasibility only with a primal ray (the last direction projected onto the bounds). Without one, it hands the problem on instead of returning a verdict.
*Gain:* correctness. It guards against false verdicts that we saw on energy models during development.
*Tests:* a unit test for the dual-infeasible verdict (unbounded LPs, and a bounded LP with a diverging iterate). It does not reproduce a false verdict on upstream. A public model that shows one is still needed.

**6. check: HiPO on LPs that become rowless after its own reductions** (`6ec429e279`, U)
A test only: HiPO on LPs that lose all their rows after HiPO's own reductions.
*Tests:* the test itself.

**7. solution file: write primal values below 1 with relative precision** (`68623d68a9`, U?, user-visible output)
Primal values below 1 in absolute value are written with relative precision in solution files, so small values keep their significant digits. Row activities and duals keep the old format.
*Gain:* output accuracy only. The solve path is unchanged.
*Tests:* on the 72-run check every log is identical, and solution-file values change by at most 1e-13.

### Factorisation and solve speed-ups (bit-identical)

**8. hipo: cache the permuted KKT pattern and value map across factorisations** (`175fea746d`, U)
The permuted KKT pattern and the value map are built once and reused by every factorisation. The up-looking factorisation also caches its row patterns.
*Gain:* together with patch 9: 0.97 on the large energy set (0.89 on one GenX model, 0.92 on a PyPSA model).
*Tests:* bit-identical.

**9. hipo: reuse scratch buffers in the factorisation and solves** (`736b3f7e16`, U)
Thread-local scratch is reused, buffers that are fully overwritten are no longer zero-filled, and FactorHighs makes no per-supernode or per-solve allocations.
*Gain:* about 0.94 on the large energy set (0.88–0.92 on single models), on top of patch 8.
*Tests:* bit-identical.

**10. hipo: tree-parallel factorisation scheduling and per-factorisation setup** (`273f0db64a`, U; the root-split size 2048 is E)
Small subtrees of the elimination tree are processed serially in one task with a two-ended clique stack. Tree roots, and supernodes with many children, are split recursively. The per-factorisation setup (value scatter, pattern checks) runs in fixed parallel blocks. Waits on stolen tasks no longer sleep. Tree parallelism is now on for non-Apple BLAS unless the factorisation is tiny, without the earlier floor on the estimated tree speed-up. Per-factorisation objects (children lists, solve handler, Schur buffers) are cached.
*Gain:* removing the tree speed-up floor gave 0.89 on the models it affects, and 1.00 elsewhere. The other parts were measured as part of the per-supernode overhead work (patch 11).
*Tests:* bit-identical.

**11. hipo: faster dense factorisation of fronts (small-block kernels, node parallelism, assembly)** (`c4ae1812f1`, U)
Scalar kernels for blocks of 1–3 columns, closed-form block starts, and in-place regularisation and swaps cut the per-supernode overhead on PyPSA-class trees (about a million supernodes of 1–3 columns). Large fronts get node parallelism over column blocks and row chunks. The assembly of child contributions is faster. The tiny scalar kernels are off on Apple, because they round differently from Accelerate's BLAS.
*Gain:* 0.81–0.90 on the large energy set (0.75 on a 3-hourly PyPSA-DE model).
*Tests:* bit-identical. The scalar kernels are not exercised on Accelerate, and netlib's fronts may be too small for the node-parallel paths.

**12. hipo: faster triangular solves** (`e630020715`, U)
Fast paths for supernodes of 1–7 columns, a finer task tree for the parallel backward solve, explicit fma, and fused diagonal solves and right-hand-side permutation.
*Gain:* measured together with patch 11.
*Tests:* bit-identical. The parallel backward solve gives a result that does not depend on the partition.

**13. hipo: parallel up-looking factorisation over the elimination tree** (`4cc19cb5a7`, U)
The up-looking factorisation runs serial subtree tasks below a work cutoff, then the top rows as a DAG over the elimination tree.
*Gain:* 0.98 on the large energy set, 0.945 on the largest models (factorisation time 2.2× faster on one GenX model).
*Tests:* bit-identical.

**41. hipo: scalar kernels for small fronts** (`893803143b`, U)
Fronts with at most 7 pivot columns and fewer than 64 rows are factorised with scalar loops instead of BLAS calls, whose per-call overhead dominates at that size. The loops reproduce the operation order of the bundled OpenBLAS (Haswell kernels). Off on Apple, as for patch 11.
*Gain:* about 0.99 on the large energy set (9 of 10 models faster).
*Tests:* bit-identical with OpenBLAS on x86-64; other BLAS libraries round differently. Not exercised on Accelerate.

**42. hipo: supernode-blocked row factorisation in the up-looking solver** (`8442628b59`, U)
`factorRow` treats the rows of a supernode as one block and sweeps four shared rows at a time as independent chains.
*Gain:* per-iteration time 0.88 on the largest energy models.
*Tests:* bit-identical.

**43. hipo: row-order panel passes in the dense frontal factorisation** (`c7a41aa13a`, U)
`denseFactFH` applies swaps, the copy and the 1x1 scaling in row-order panel passes, and `swapCols` is inlined.
*Gain:* 0.986 on the large energy set.
*Tests:* bit-identical.

### Per-iteration IPM work

**14. hipo: cheaper iterative refinement** (`404cb5375d`, U)
Fused residual and backward-error passes, early rejection of a refinement step that does not help, lists of bounded columns, and parallelism above a size threshold.
*Gain:* about 0.97 on the large energy set (0.93 on TIMES).
*Tests:* bit-identical.

**44. hipo: fused residual and omega pass in parallel iterative refinement** (`a79b3167fe`, U)
On the parallel refinement path (patch 14), the 6x6 residuals and the backward error omega are computed in one pass over the matrix.
*Gain:* 0.982 on the large energy set (8 of 9 models faster, best 0.959).
*Tests:* bit-identical. Netlib is below the parallel threshold.

### Analyse, ordering and the normal-equations / augmented-system choice

**15. hipo: choose AS or NE by estimated cost; analyse NE alongside AS** (`33d5c09953`, U?; thresholds E)
HiPO picks the augmented system (AS) or the normal equations (NE) by the estimated factorisation cost plus a fixed per-supernode overhead (ratio 1.3), instead of an operation count alone. NE analyse runs in parallel with AS analyse. NE is skipped when a lower bound on nnz(AAᵀ) exceeds 20× nnz(AS).
*Gain:* the NE skip took the analyse of a 100-node, 12-hourly PyPSA-Eur model from 94 to 15 s and its memory from 17.7 to 10 GB. Large energy set 0.98.
*Tests:* identical on netlib (the choice does not change). The 1.3 ratio can be overridden with `hipo_system`.

**16. hipo: memory guard on the NE/AS choice** (`0ba4a5858d`, U)
HiPO uses AS when the NE factor would exceed half the available memory (cgroup limits included) and AS fits.
*Gain:* avoids running out of memory on large models. Speed neutral.
*Tests:* a unit test in `check/TestHipo.cpp`.

**17. hipo: border ordering candidate for AS with dense columns of A** (`1c9ffee1f6`, U?)
Adds a METIS ordering with a border for the dense columns of A as one more candidate for AS. It is kept only when the factor will be multifrontal.
*Gain:* about 0.96–0.98 on the models whose ordering it changes. Neutral elsewhere.
*Tests:* identical on netlib, where it does not trigger.

**18. metis: block-parallel CreateCoarseGraph, bit-identical** (`70853fdf43`, U)
METIS's coarse-graph construction, which uses no random numbers, runs on a small dedicated thread pool with two-pass block placement, while the random stream stays serial. The orderings are identical for any thread count. Adds `METIS_OPTION_NTHREADS`.
*Gain:* 0.99 on the large energy set.
*Tests:* bit-identical. Permutations checked identical at 1, 2 and 8 threads on 7 graphs.

**19. ipx: cross over from the final iterate when IPX makes no progress from a HiPO iterate** (`8087366853`, U)
When IPX is started from a stalled HiPO iterate and makes no progress, it recovers a basis from the final iterate instead of failing.
*Gain:* robustness.
*Tests:* bit-identical on both identity checks.

**45. hipo analyse: stop the symbolic of an ordering that cannot be chosen** (`b777578277`, U)
Once one ordering has finished, the symbolic phase of another stops as soon as a lower bound on its flops (from column counts, without relaxation) exceeds 1.2x the finished one: it cannot be chosen. The screened AMD keeps its own recheck ratio (patch 30).
*Gain:* peak memory 0.94–0.97 on the largest energy models; the choice of ordering is unchanged.
*Tests:* bit-identical.

### IPM robustness (these change iterates)

**20. hipo: static regularisation of the augmented system with FactorHighs** (`094689f5cc`, U?)
Static regularisation Rp = 1e-9 (primal block), Rd = 1e-8 (dual block) on the augmented system. Also fixes the sign of the primal-block regularisation that FactorHighs reported back to the refinement.
*Gain:* robustness. On netlib, greenbea on AS goes from Unknown to Optimal.

**21. hipo: stagnation and linear-solver breakdown handling** (`942cca0645`, U?; constants E)
HiPO stops on a linear-solver breakdown (backward error above 1e-2 without progress), retries from the best iterate with 100× regularisation, ranks iterates by summed log-excess over the tolerances, postpones short-step stagnation while the solve still converges, and hands over to IPX from the best iterate after NaN or Inf. Accepting a stagnated iterate as optimal needs checker-level residual and gap tests (10× and 500× the user tolerances).
*Gain:* robustness. On netlib it fixes upstream's "Solve error" with `hipo_factor=uplooking` on 25fv47, perold and stair, and saves 31 iterations in total.
*Caveat:* the verdict on cplex1 weakens from Infeasible to "Primal infeasible or unbounded". HiPO finds no unboundedness certificate, counts that as stagnation and hands over to IPX. To look at before offering upstream.

**22. hipo: dual polish after convergence; exact inequality-row duals in postprocess** (`cc15325ec3`, U?)
After convergence, one dual-only polish step is kept if it passes the KKT tests and lowers the componentwise dual residual. Postprocessing computes exact inequality-row duals.
*Gain:* correctness. A 1-hourly PyPSA-DE model now passes an independent dual check with HiPO alone (column dual infeasibility 4.9e-6 → 3.7e-7).
*Tests:* on netlib, solution files change and logs do not.

**23. hipo: at least 2 centrality correctors unless the solves dominate** (`38d90bc464`, E)
Use at least 2 multiple-centrality correctors when the factorisation costs at least 0.4× the solves.
*Gain:* 166 fewer iterations on netlib. On energy models the ratio is either below 0.14 or above 0.84, so the 0.4 threshold is not close to any of them.

**24. hipo: narrow-bound column scaling also uses row-implied bounds** (`72b15f7287`, E; option `hipo_scaling_implied_bounds`, default `true`)
Columns whose row-implied range is below `feasibility_tol` divided by a scaling constant are scaled like columns with explicitly narrow bounds.
*Gain:* robustness on TIMES models with tiny-capacity clusters. A county-level TIMES Ireland model solves with HiPO alone (wall 0.80). Neutral on the large energy set.
*Caveat:* it does not pay on netlib: +34 iterations, and greenbea on AS goes Unknown (patch 25 brings it back). Hence the option. With the option off the series is identical to the series without this patch.

**25. hipo: hand-off to IPX and crossover from HiPO's iterate** (`261dd261b8`, U?)
When HiPO stalls near the optimum it hands over to crossover from its own best point, skipping IPX's IPM when that cannot help. With `run_crossover=on`, presolve drops the same reductions as under `choose`, so the reduced LP matches. The hand-over uses IPX's own start test.
*Gain:* robustness, and a much cheaper clean-up where it fires (one TIMES model: crossover clean-up 74.6k → 525 simplex iterations).

**26. hipo: regularisation for absorbed rows, dropped pivots and collapsed steps** (`1fc834f734`, U?/E)
The AS dual-block regularisation is scaled by 0.1 once a row's residual has been absorbed by it. After an inaccurate short step on NE, sub-threshold pivots are dropped instead of perturbed. On a collapsed step (below 0.01), nearly free columns that block the step are guarded.
*Gain:* county-level TIMES Ireland model 124 → 102 iterations (wall 0.82). Large energy set 0.96. On netlib, +2 iterations.

**27. hipo: dual polish treats interior columns as free; second-stage fallback** (`2d23b19680`, U?)
Columns whose Θ⁻¹ is below the primal regularisation are treated as free in the polish. When the first stage removes less than 90 % of the residual, a second factorisation with a larger free-column pivot follows.
*Gain:* the dual check on a 1-hourly PyPSA-DE model passes on all 18 path settings we tried (10 of 18 before).
*Tests:* bit-identical on netlib.

**28. hipo: exit certificate at every optimal exit without crossover** (`5a7010f2c1`, U?)
Every HiPO optimal exit without crossover runs a certificate aligned with an independent checker (primal, dual and gap limits). A failing point goes on to crossover. Bounds implied by presolve excuse only the solver's own column dual.
*Gain:* correctness. Three models moved from a failing checker verdict to a passing one. Speed neutral (1.00 large, 0.995 largest).
*Tests:* on netlib, one model (shell) returns a different point with the same objective.

### Speculative analyse

**29. hipo: speculative start on AS while NE analyse runs** (`39bbf1d604`, U; constants E)
When AS analyse finishes first, the IPM starts on AS while NE analyse continues, and restarts on NE only if NE turns out cheaper and the restart is early enough. It speculates only when NE analyse would not add too much memory.
*Gain:* about 0.96 on the models where analyse is on the critical path, 1.00 elsewhere.
*Tests:* identical iterations and solutions on netlib. One log line moves, depending on timing.

**30. hipo analyse: screen AMD with a lower dense-row threshold on large systems** (`3a9499ffea`, U; constants E)
On systems where the near-dense rows' rescan work would reach 1e11, AMD first runs with a lower dense-row threshold.
*Gain:* on the largest energy models, analyse time 0.59 (geomean); on one TZ capacity-expansion model, analyse 891 → 159 s and wall 1559 → 821 s. The gate keeps it off the large energy set (1.00).
*Tests:* netlib is below the threshold.

**31. hipo: speculative ordering start on AS** (`6610a0894a`, U)
The IPM starts on the first usable finished AS ordering while other orderings still run, and restarts if a better one finishes.
*Gain:* on the largest energy models, analyse 0.90 and wall 0.98. Memory is up to 16 % higher on one model.
*Tests:* bit-identical. Timing-dependent, so one run per setting covers only one order.

**32. hipo analyse: start NE analyse at once; large orderings on their own threads** (`3c635a9281`, U)
NE analyse starts at once when it cannot be interrupted, and orderings of large systems get their own threads.
*Gain:* measured with patch 10's tree floor change.
*Tests:* netlib is below the threshold.

### More per-iteration work

**33. hipo: fused and block-parallel per-iteration passes** (`b4f7312e0e`, U)
The step, residual, indicator and Θ passes are fused and run in parallel blocks above 1e6 nonzeros.
*Gain:* about 0.95–0.99 on the large energy set, depending on the pass.
*Tests:* bit-identical. Netlib is below every parallel gate.

**34. hipo: adaptive iterative-refinement stop** (`4dff26a0df`, U?; constants E)
Refinement stops once the backward error is small enough relative to the IPM's current progress (forcing factor 1e-2, tolerance cap 1e-6), instead of running a fixed number of steps.
*Gain:* fewer refinement solves when factorisations are expensive.
*Tests:* 67 of 72 netlib runs are identical, with no change in status or iteration count. On israel (NE, automatic choice) the final gap goes from 7.1e-9 to 2.8e-9.

### IPX, crossover, simplex and presolve

**35. ipx: GuessBasis skips columns visited by failed augmenting-path searches** (`bc24d3ea3d`, U)
Same matching, less search.
*Tests:* bit-identical on both identity checks.

**36. ipx: parallel tableau row product in crossover** (`bebff778ee`, U)
Crossover's tableau row product is split over the HiGHS scheduler above 1e5 columns or 2e4 row nonzeros. The result is bitwise identical to the serial product.
*Gain:* on large crossover runs.
*Tests:* bit-identical. Netlib is below the threshold.

**38. presolve: parallel, bit-identical scales and hashes in parallel rows/columns detection** (`35ab8773ad`, U)
The row and column scales and hashes in `detectParallelRowsAndCols` are computed in parallel at 1e6 nonzeros and above, with per-owner writes. Also used by MIP presolve.
*Gain:* 0.975 on the large energy set.
*Tests:* bit-identical. Netlib is below the threshold.

**39. simplex: cheaper clean-up after crossover** (`4fca076d34`, U?; constants E)
After crossover, the clean-up uses primal simplex when the basic solution has no primal infeasibilities, Devex instead of exact initial steepest edge for dual simplex, and no cost perturbation when few dual infeasibilities remain (at most 5 % of the nonbasic columns, summing to at most 1).
*Gain:* on one multi-stage TIMES Europe model, the clean-up tail fell from 1013 to 14 s. Neutral elsewhere (the rule did not fire on 22 other models).
*Tests:* identical on netlib, where crossover always ends optimal and the clean-up never runs. Needs large public models.

**46. ipx: crossover dual pushes over a screened watch set** (`c42cfd7cad`, U)
`PushDual` keeps a safe-screened watch set of nonbasic columns. The tableau row, the ratio test and the z update run over the watch set; unwatched entries of z are synced from y at refreshes. The screen drops only columns that cannot block a push, so the pivot sequence is unchanged.
*Gain:* dual push phase 0.86–0.89 on the largest crossover runs.
*Tests:* bit-identical. Netlib's crossovers are too small for the screen to matter.

**47. basiclu: btran-for-update drops entries with |x| <= 1e-14** (`dc6e31478f`, U?)
BasicLU's btran-for-update neither propagates nor keeps entries with magnitude at most 1e-14 (R etas, L' starts and the sweep), the rule HFactor applies with `kHighsTiny`. The factorisation and the stored row eta are unchanged.
*Gain:* on the crossover of the largest models.
*Tests:* changes crossover values below 1e-14; same statuses and objectives on the loop's validation set.

**48. presolve: release spare LP and postsolve capacity after LP presolve** (`414c2913eb`, U)
After LP presolve, the reduced LP and the postsolve stack are shrunk to fit, and the original LP's spare capacity is released before presolve copies it.
*Gain:* peak RSS 0.93 (geometric mean) on the largest models, up to 3.4 GB less; wall time unchanged.
*Tests:* bit-identical.

**49. presolve: skip singleton column stuffing on unchanged rows** (`dc47af6122`, U)
Column stuffing is skipped on rows that have not changed since a call that found nothing to do. A per-row stamp is invalidated by every change to the row, its columns or their bounds.
*Gain:* about 0.98 on a wide set of energy models; presolve on the largest DLR model 366 s → 185 s.
*Tests:* bit-identical.

### Memory

These reduce peak memory, the fork's second goal after speed.

**50. hipo: contiguous storage for factor columns, swaps and 2x2 pivots** (`783aa03ef1`, U)
Factor columns of all supernodes live in one buffer with offsets; swaps, 2x2 pivots and the any-swaps flag are stored one entry per column instead of one vector per supernode.
*Gain:* fewer allocations and less fragmentation on the largest models.
*Tests:* bit-identical.

**51. hipo: smaller permuted-matrix cache** (`32ab3ba567`, U)
The cached permuted KKT matrix (patch 8) keeps only what refactorisation needs.
*Gain:* 0.6–3 GB less on the largest models.
*Tests:* bit-identical.

**52. hipo: store the diagonal blocks of the factor packed** (`ca1a4fe6fe`, U)
Diagonal blocks of the factor are stored as packed lower triangles.
*Gain:* about 2 GB less on the largest models (with patch 53).
*Tests:* bit-identical.

**53. hipo: sync children before a frontal takes scratch space** (`9849dedb7f`, U)
In the parallel tree, all children of a supernode finish before its frontal takes scratch space, so scratch frontals never nest and patch 52 saves memory under tree parallelism too.
*Gain:* needed for patch 52's saving on models with a wide parallel tree.
*Tests:* bit-identical.

### Build

**40. cmake: LTO for static HiPO builds on Linux** (`39ada24c39`, F; may be offered upstream later)
Link-time optimisation and `-fno-semantic-interposition` for static HiPO builds on Linux. Upstream leaves LTO off for static libraries because a consumer may link without LTO; the commit message explains this.
*Tests:* build only. Not exercised on macOS.

## Fork-only packaging

These two commits follow the patch series and are never offered upstream.

- **packaging: release as TZ-HiGHS 1.0.0** (`c4ec687ef8`): Python distributions `tz-highspy` and `tz-highspy-extras`. The import names stay `highspy` and `highspy_extras`, so linopy, PyPSA and other tools work unchanged. Versions are `1.0.0+highs1.15.1`. The extras library reports `1.15.1+tz1.0.0`, so highspy refuses to load upstream extras and the other way round. The fork's METIS has one more option (`METIS_OPTION_NTHREADS`, so `METIS_NOPTIONS` is 14), which changes the extras ABI. CPack archives are named `tz-highs-1.0.0-highs1.15.1-<platform>-...`. Never install `tz-highspy` and upstream `highspy` in the same environment: both provide the `highspy` module.
- **ci: prune to the release and test set** (`67d262ff96`): build and test on Linux, macOS and Windows; HiPO, Python, clang-format and sanitizer checks; wheels and static binaries built on `v*` tags and attached to the GitHub Release. Wheels are not published to PyPI: the local version label (`+highs1.15.1`) is not allowed there.

Install:

```bash
pip install "tz-highspy[extras]" --find-links https://github.com/transition-zero/TZ-HiGHS/releases/expanded_assets/v1.0.0
```

## Open items

- Large public models with a reproducible setup (Linux, OpenBLAS) for the paths netlib does not reach: patches 10, 11, 13, 15, 17, 18, 30–33, 36, 38, 39, 41, 42, 44–46 and 49. This is the check that could overturn the tuned constants, especially the 0.4 corrector threshold (patch 23) and the 1.3 NE/AS ratio (patch 15).
- Unit tests for patch 3, and a public model that shows a false verdict for patch 5.
- The cplex1 verdict change in patch 21.
- A possible small patch: `printSummary` reporting `getStatus()`, which also reflects the phase-2 status.

## Keeping up with upstream

The series is rebuilt on each new upstream `latest`: the patches are rebased in the order above, and every commit is rebuilt and rechecked. Patches that upstream accepts drop out of the series. The fork's version (`TZ_HIGHS_VERSION`) moves on its own; the `+highsX.Y.Z` label says which HiGHS release it is based on.

Left the series so far:

- **4. presolve: initial sweep's emptyCol adds cost * value to the offset**: upstream made the same fix (HiGHS issue 3545), so the patch was dropped at the rebase.
- **37. basiclu: cached L' closure for btrans within a factorisation**: withdrawn. A later validation run showed it costing one model its optimal solve (time limit reached), so it was reverted.
