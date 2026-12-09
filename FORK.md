# TZ-HiGHS: how this fork differs from HiGHS

TZ-HiGHS is TransitionZero's fork of [HiGHS](https://github.com/ERGO-Code/HiGHS). It aims to solve large energy-system LPs (TIMES, PyPSA, GenX, OSeMOSYS and similar) faster and more reliably with HiGHS's interior point solver HiPO, and to hand every general improvement back upstream.

This document lists every change the fork makes to upstream HiGHS. Each entry says what the patch does, what we measured, how it was tested, which bucket it is in, and its upstream status. It is the hand-over document for upstream: each entry can become one issue or pull request.

## At a glance

- **Base:** upstream release tag `v1.16.1` (`ae2dc9ee98`). HiGHS version 1.16.1.
- **Series:** 73 patches on branch `release/series`, followed by fork-only commits (packaging, CI, docs, the Windows OpenBLAS build fix and a bell5 test value). Each patch builds on its own and passes the HiPO unit tests. The full `check/` suite (169 tests) passes at the tip.
- **Finding a patch:** each patch carries a `TZ-Patch: <slug>` trailer, and each entry below gives its slug in brackets after the title. `git log --grep='^TZ-Patch: <slug>$' release/series` finds the patch on any series tip; commit hashes change whenever the series is rebased.
- **Fork version:** TZ-HiGHS 1.0.0 (`TZ_HIGHS_VERSION` in `Version.txt`). The log header says `Running HiGHS 1.16.1 (TZ-HiGHS 1.0.0)`. `highsVersion()` still returns `1.16.1`; the highspy / highspy_extras compatibility check uses `1.16.1+tz1.0.0`.
- **Upstream status:** nothing has been submitted upstream yet. We are sharing this series with the HiGHS team first, and would like to agree with them which patches to offer upstream and in what form.

## Buckets

| Bucket | Meaning | How it ships in the fork |
| --- | --- | --- |
| **U** | Upstream candidate: a plain fix, or a speed-up that leaves iterates bit-identical | On, no option |
| **U?** | Upstream candidate that changes iterates or output, and needs public evidence before it is offered | On, no option |
| **E** | Heuristic or threshold tuned on energy models | A constant in `highs/ipm/hipo/ipm/Parameters.h`, or an option where the trade-off is real |
| **F** | Fork-only: packaging, CI, build settings | Never offered upstream, except where noted |

Only one patch got an option: `hipo_scaling_implied_bounds` (patch 24, default `true` in the fork). We would offer it upstream with default `false`. Every other tuned threshold stays a constant in `Parameters.h`. Most only gate speed or analyse work; those that change iterates (patches 21, 23, 26 and 34) are marked U? or E, and each entry says what it changed on netlib. For the normal-equations versus augmented-system choice (patch 15), `hipo_system` can force either system.

## How we measured

- **Speed figures** come from the TransitionZero performance loop. Each figure is a wall-time ratio, fork divided by baseline, so 0.95 means 5 % faster. Each was measured when the change was merged, against the fork as it stood then, on the loop's energy LP sets: about 30 large TIMES, PyPSA, GenX, OSeMOSYS and DC-OPF models, plus a set of the largest energy models (minutes to an hour per solve). They are not re-measured patch by patch on the release series. A patch whose gain shows only on models above a size threshold says so.
- **Whole-series check:** a solve-for-solve comparison of the release series against the loop's development branch found about equal run times. Presolve differs a little between the two, because the series sits on newer upstream code, so iteration paths differ on some models.
- **Identity checks** run on 12 netlib LPs × 6 HiPO settings (augmented system, normal equations, automatic choice, up-looking factorisation, tree and node parallelism on both systems): 72 runs per commit, comparing iteration logs (without timings) and solution files with the previous commit. A second set of 72 runs, with presolve and crossover on, covers IPX, crossover, the simplex clean-up and presolve. "Bit-identical" below means identical on these checks. These logs are compared as text, without a bitwise hash of every iterate.
- **Platforms:** the series checks ran on macOS (Apple Silicon, Accelerate BLAS). The loop's speed figures come from Linux (OpenBLAS) and macOS. Release builds also pass an AddressSanitizer + UndefinedBehaviorSanitizer build and a ThreadSanitizer build on macOS (169/169, no reports). On Linux and Windows, the patches have so far been checked only by CI builds.

For patches 54–76, "bit-identical" and "iterates identical" come from the loop's own checks when each change was merged: iterate and solution hashes on its energy LP sets, at 1, 6 and 8 threads where the change is parallel. Every one of these commits builds on its own and passes the HiPO unit tests; they have not yet had the per-commit netlib identity check described above.

Netlib is small. It sits below most size thresholds in this series, so the parallel and large-model paths still need a run on large public models with a reproducible setup before they are offered upstream. Each entry with that caveat says so.

## The patches

Patch numbers are stable identifiers: a number is never reused, and the gaps (4, 37, 73) are patches that left the series (see "Keeping up with upstream").

Grouped by theme. The number is the position in the series (41–76 follow 40). Hashes are commits on `release/series`.

### Fixes

These come first because they are small, apply to plain upstream, and are the easiest to hand over.

**1. hipo/factorhighs: fix Bunch-Kaufman pivot interchange and regularisation sign** (`factorhighs-bunch-kaufman-fix`, U)
In FactorHighs' Bunch-Kaufman pivoting, the "use pivot r" case lost the max-diagonal interchange and its regularisation. The pivot test regularised a candidate with the opposite sign convention to the static regularisation, and the column moved in a 2×2 pivot (or by "use pivot r") was regularised with the sign of the column it replaced. With pivoting, a 1×1 pivot is regularised twice (Bunch-Kaufman, then the kernel's static shift). A new FactorHighs option, `record_total_reg` (default false), makes `getRegularisation` report that total; HiPO turns it on for the augmented system, so refinement and the factor agree, and keeps reporting only the static shift for the normal equations, as upstream does.
*Gain:* correctness.
*Tests:* two new unit tests in `check/TestHipo.cpp` (`test-hipo-bk-use-pivot-r`, `test-hipo-bk-2x2-sign`) reconstruct the factor of a 3×3 matrix and check the off-diagonals and the regularisation applied to each pivot.

**2. hipo analyse: fail cleanly on Int overflow; accept AMD_OK_BUT_JUMBLED** (`hipo-analyse-overflow-amd-jumbled`, U)
The supernode merge cost is computed in double, because the int32 version overflowed on large fronts. Analyse fails with a clear error when the normal-equations structure or the full matrix for ordering would overflow. AMD's `AMD_OK_BUT_JUMBLED` is treated as success, and AMD failures report status, size and nonzeros.
*Gain:* correctness on very large models.
*Tests:* none. A test needs a model with more than 2^31 nonzeros.

**3. postsolve: zero-cost singleton keeps the row dual without a basis** (`postsolve-singleton-row-dual`, U)
In primal-dual postsolve of a zero-cost singleton column, keep the row dual and choose the bound that is consistent with the duals.
*Gain:* correctness. Upstream now switches this presolve rule off under dual postsolve, so the fix is reached only with crossover on or with the rule forced on.
*Tests:* none yet.

**5. hipo: require a certificate before an infeasible or unbounded verdict** (`hipo-certificate-before-infeasible`, U?)
HiPO declares primal infeasibility only with a Farkas certificate, and dual infeasibility only with a primal ray (the last direction projected onto the bounds). Without one, it hands the problem on instead of returning a verdict.
*Gain:* correctness. It guards against false verdicts that we saw on energy models during development.
*Tests:* a unit test for the dual-infeasible verdict (unbounded LPs, and a bounded LP with a diverging iterate). It does not reproduce a false verdict on upstream. A public model that shows one is still needed.

**6. check: HiPO on LPs that become rowless after its own reductions** (`check-hipo-rowless-lp`, U)
A test only: HiPO on LPs that lose all their rows after HiPO's own reductions.
*Tests:* the test itself.

**7. solution file: write primal values below 1 with relative precision** (`solution-file-small-value-precision`, U?, user-visible output)
Primal values below 1 in absolute value are written with relative precision (`%.15g`) in solution files, so small values keep their significant digits. Row activities and duals keep the old format. The same writer produces the MIP solver's improving-solution files, so those change too.
*Gain:* output accuracy only. The solve path is unchanged.
*Tests:* on the 72-run check every log is identical, and solution-file values change by at most 1e-13.

**76. lp_data: readSolutionFile checks the row dual count against num_row** (`lp-data-solution-file-row-duals`, U)
The `Rows` line of the dual section of a solution file was checked against the number of columns, so the duals of every non-square LP were dropped, and duals that were read were not marked valid.
*Tests:* no new unit test yet; found when reading crossover start points from solution files.

### Factorisation and solve speed-ups (bit-identical)

**8. hipo: cache the permuted KKT pattern and value map across factorisations** (`hipo-kkt-pattern-cache`, U)
The permuted KKT pattern and the value map are built once and reused by every factorisation. The up-looking factorisation also caches its row patterns.
*Gain:* together with patch 9: 0.97 on the large energy set (0.89 on one GenX model, 0.92 on a PyPSA model).
*Tests:* bit-identical.

**9. hipo: reuse scratch buffers in the factorisation and solves** (`hipo-scratch-reuse`, U)
Thread-local scratch is reused, buffers that are fully overwritten are no longer zero-filled, and FactorHighs makes no per-supernode or per-solve allocations.
*Gain:* about 0.94 on the large energy set (0.88–0.92 on single models), on top of patch 8.
*Tests:* bit-identical.

**10. hipo: tree-parallel factorisation scheduling and per-factorisation setup** (`hipo-tree-parallel-factorisation`, U; the root-split size 2048 is E)
Small subtrees of the elimination tree are processed serially in one task with a two-ended clique stack. A supernode with more than 2048 children, and a forest with more than 2048 roots, is split recursively instead of spawning one task per child; this also fixes an overflow of a thread's 8192-entry task deque. When tree parallelism is off, the subtrees below the cutoff can still run in parallel (a new `parallel_subtrees` mode, shown as "t" in the parallelism log line). The per-factorisation setup (value scatter, pattern checks) runs in fixed parallel blocks. Waits on stolen tasks no longer sleep: a new `HighsTaskExecutor::NoSleepScope` in `highs/parallel/HighsTaskExecutor.h` makes a waiting thread steal or yield instead, which touches the shared scheduler. Tree parallelism is now on for non-Apple BLAS unless the factorisation is tiny, without the earlier floor on the estimated tree speed-up (three thresholds leave `Parameters.h`). Per-factorisation objects (children lists, solve handler, Schur buffers) are cached.
*Gain:* removing the tree speed-up floor gave 0.89 on the models it affects, and 1.00 elsewhere. The other parts were measured as part of the per-supernode overhead work (patch 11).
*Tests:* bit-identical.

**11. hipo: faster dense factorisation of fronts (small-block kernels, node parallelism, assembly)** (`hipo-dense-front-kernels`, U)
Scalar kernels for blocks of 1–3 columns, closed-form block starts, and swaps applied inside the per-row-chunk loop cut the per-supernode overhead on PyPSA-class trees (about a million supernodes of 1–3 columns). Large fronts get node parallelism over column blocks and row chunks. The assembly of child contributions is faster. Node parallelism starts at 4e6 operations and 256 rows. The tiny scalar kernels are off on Apple platforms (`__APPLE__`), because they round differently from Accelerate's BLAS. On x86-64 Linux with GCC they are compiled as `fma` / default clones, except under ThreadSanitizer, whose runtime is not yet initialised when the clones are resolved at load time.
*Gain:* 0.81–0.90 on the large energy set (0.75 on a 3-hourly PyPSA-DE model).
*Tests:* bit-identical, except for the scalar kernels on non-Apple BLAS, which round differently from the BLAS calls they replace. The scalar kernels are not exercised on Apple, and netlib's fronts may be too small for the node-parallel paths.

**12. hipo: faster triangular solves** (`hipo-faster-triangular-solves`, U)
Fast paths for supernodes of 1–7 columns, a finer task tree for the parallel backward solve, explicit fma, and fused diagonal solves and right-hand-side permutation.
*Gain:* measured together with patch 11.
*Tests:* bit-identical. The parallel backward solve gives a result that does not depend on the partition.

**13. hipo: parallel up-looking factorisation over the elimination tree** (`hipo-parallel-up-looking`, U)
Above 1e7 operations, the up-looking factorisation runs serial subtree tasks below a work cutoff (the larger of 1e5 and the total work / (64 × threads)), then the top rows as a DAG over the elimination tree.
*Gain:* 0.98 on the large energy set, 0.945 on the largest models (factorisation time 2.2× faster on one GenX model).
*Tests:* bit-identical.

**41. hipo: scalar kernels for small fronts** (`hipo-small-front-scalar-kernels`, U)
Fronts with at most 7 pivot columns and fewer than 64 rows are factorised with scalar loops instead of BLAS calls, whose per-call overhead dominates at that size. The loops reproduce the operation order of the bundled OpenBLAS (Haswell kernels). Off on Apple, as for patch 11.
*Gain:* about 0.99 on the large energy set (9 of 10 models faster).
*Tests:* bit-identical with OpenBLAS on x86-64; other BLAS libraries round differently. Not exercised on Accelerate.

**42. hipo: supernode-blocked row factorisation in the up-looking solver** (`hipo-supernode-row-factorisation`, U)
`factorRow` treats the rows of a supernode as one block and sweeps four shared rows at a time as independent chains.
*Gain:* per-iteration time 0.88 on the largest energy models.
*Tests:* bit-identical.

**43. hipo: row-order panel passes in the dense frontal factorisation** (`hipo-row-order-panels`, U)
`denseFactFH` applies swaps, the copy and the 1x1 scaling in row-order panel passes, and `swapCols` is inlined.
*Gain:* 0.986 on the large energy set.
*Tests:* bit-identical.

**55. hipo: wavefront up-looking factorisation above the subtree cutoff** (`hipo-wavefront-up-looking`, U)
Above the subtree cutoff of patch 13, the up-looking factorisation runs in wavefronts of rows that do not depend on each other, instead of one row at a time.
*Gain:* 0.984 on the large energy set; 0.63 on the largest models (per-iteration time 0.56 on one PyPSA model).
*Tests:* bit-identical in the loop's iterate checks. Netlib is below the cutoff.

**57. hipo: parallel up-looking solves on the wavefront schedule** (`hipo-wavefront-solves`, U)
The forward and backward solves of the up-looking factor run in parallel over the wavefront schedule of patch 55 (a row DAG with pending counters) and reuse their buffers between solves.
*Gain:* 0.969 on the large energy set.
*Tests:* bit-identical in the loop's iterate checks. Netlib is below the cutoff.

**61. hipo: precomputed assembly maps for small fronts** (`hipo-small-front-assembly-maps`, U)
The children of fronts below a size cutoff are assembled through precomputed per-column index maps instead of searching the parent's row list.
*Gain:* 0.993 on the large energy set.
*Tests:* bit-identical in the loop's iterate checks.

**65. hipo: fuse the first forward solve into the up-looking factorisation** (`hipo-fused-forward-solve`, U)
On the parallel path, the up-looking factorisation performs the forward solve of the first right-hand side as it computes each row.
*Gain:* 0.991 on the large energy set, with patches 66 and 67.
*Tests:* bit-identical in the loop's iterate checks.

**66. hipo: thread-local scratch in the dense frontal factorisation** (`hipo-thread-local-front-scratch`, U)
`denseFactFH` keeps its scratch buffers (T, swap pairs, column scales, Schur buffer) thread-local for calls that cannot fork, instead of allocating them per call.
*Gain:* see patch 65.
*Tests:* bit-identical in the loop's iterate checks.

**67. hipo: assembly maps for fronts of every size** (`hipo-assembly-maps-all-fronts`, U)
Extends patch 61 to all fronts, with 64-bit offsets when 32 bits do not fit.
*Gain:* see patch 65.
*Tests:* bit-identical in the loop's iterate checks.

**72. hipo: own exact-order kernels for GEMM, TRSM and packed triangles** (`hipo-own-dense-kernels`, U?)
On Linux x86-64 with AVX-512 and the bundled OpenBLAS on its Haswell path (one BLAS thread), the frontal factorisation calls its own dgemm and trsm kernels. They keep the summation order of OpenBLAS's Haswell kernels, computed with 512-bit lanes, and skip the dead lower triangle of the diagonal square and repeated packing. A bitwise self-test against the linked BLAS runs once at analyse; any failure keeps the BLAS calls. Elsewhere nothing changes.
*Gain:* 0.984 on a wide set of energy models; 0.84 on the two largest models.
*Tests:* bit-identical to the linked OpenBLAS wherever the self-test passes (it gates every arm). Not exercised on macOS or Windows, where the kernels are compiled out.

### Per-iteration IPM work

**14. hipo: cheaper iterative refinement** (`hipo-cheaper-refinement`, U)
Fused residual and backward-error passes, early rejection of a refinement step that does not help, lists of bounded columns, and parallelism above a size threshold.
*Gain:* about 0.97 on the large energy set (0.93 on TIMES).
*Tests:* bit-identical.

**44. hipo: fused residual and omega pass in parallel iterative refinement** (`hipo-fused-residual-omega`, U)
On the parallel refinement path (patch 14), the 6x6 residuals and the backward error omega are computed in one pass over the matrix.
*Gain:* 0.982 on the large energy set (8 of 9 models faster, best 0.959).
*Tests:* bit-identical. Netlib is below the parallel threshold.

**54. hipo: copy-free best iterate and leaner per-iteration passes** (`hipo-copy-free-best-iterate`, U)
The best iterate is kept without copies (settled only when needed), the Newton direction is no longer cleared every iteration, the steps to the boundary of the short-step guard are reused by the correctors, a scan stops early once rows are absorbed, and the serial residual and backward-error passes are fused.
*Gain:* 0.990 on the large energy set.
*Tests:* iterates identical in the loop's checks.

**64. hipo: parallel vector passes on factor-light large models** (`hipo-parallel-vector-passes`, U; constant E)
On models with at least 1e6 nonzeros in A whose factorisation is cheap, the per-iteration vector passes of patch 33 also run in parallel, with at most 3 tasks per pass (`kParallelVecLightTasks`): the passes are short, and every extra worker spins between them.
*Gain:* 0.954 on the large energy set.
*Tests:* hashes identical in the loop's checks. Netlib is below the threshold.

**69. hipo: fewer passes for the residuals and step-to-boundary filters** (`hipo-fewer-residual-passes`, U)
The right-hand side of the 2x2 system is built in the passes that write its inputs, the four step-to-boundary filters share one parallel pass, and the full-step complementarity is computed only when a step is shorter than 1.
*Gain:* 0.992 on the large energy set.
*Tests:* bit-identical in the loop's iterate checks.

### Analyse, ordering and the normal-equations / augmented-system choice

**15. hipo: choose AS or NE by estimated cost; analyse NE alongside AS** (`hipo-as-ne-choice`, U?; thresholds E)
HiPO picks the augmented system (AS) or the normal equations (NE) by estimated cost: the operation count plus a fixed overhead of 3e4 per supernode. AS is chosen when NE would cost more than 1.3× AS (the threshold was 10× on operations alone). NE analyse runs in parallel with AS analyse when nnz(NE) is below 5× the nonzeros of the AS factor; otherwise it runs after AS, as before. NE is skipped when a lower bound on nnz(AAᵀ) exceeds 20× nnz(AS).
*Gain:* the NE skip took the analyse of a 100-node, 12-hourly PyPSA-Eur model from about 90 s (NE METIS 85–98 s, 17 GB peak) to 16 s and 10 GB. Large energy set 0.98.
*Tests:* identical on netlib (the choice does not change). The thresholds are constants; `hipo_system` can force AS or NE.

**16. hipo: memory guard on the NE/AS choice** (`hipo-as-ne-memory-guard`, U)
HiPO uses AS when the NE factor would exceed half the available memory (cgroup limits included) and AS fits, and also when NE would exceed 80 % and AS needs less than NE. When the available memory cannot be read, it assumes 16 GB. The choice is logged.
*Gain:* avoids running out of memory on large models. Speed neutral.
*Tests:* a unit test in `check/TestHipo.cpp` (`test-hipo-memory-guard`).

**17. hipo: border ordering candidate for AS with dense columns of A** (`hipo-border-ordering`, U?)
Adds a METIS ordering with a border for the dense columns of A (more than 200 nonzeros) as one more candidate for AS. It is kept only when the factor will be multifrontal and its flops are more than 1.2× below the best other ordering.
*Gain:* about 0.96–0.98 on the models whose ordering it changes. Neutral elsewhere.
*Tests:* identical on netlib, where it does not trigger.

**18. metis: block-parallel CreateCoarseGraph, bit-identical** (`metis-parallel-coarse-graph`, U)
METIS's coarse-graph construction, which uses no random numbers, runs on a small dedicated thread pool with two-pass block placement, while the random stream stays serial. The orderings are identical for any thread count. Graphs with fewer than 65536 vertices plus edges stay serial. Adds `METIS_OPTION_NTHREADS`.
*Gain:* 0.99 on the large energy set.
*Tests:* bit-identical on the netlib checks, which are below the parallel size. Permutations were also compared at 1, 2 and 8 threads on 7 larger graphs during development.

**19. ipx: cross over from the final iterate when IPX makes no progress from a HiPO iterate** (`ipx-crossover-from-final-iterate`, U)
When IPX is started from a stalled HiPO iterate and makes no progress, it recovers a basis from the final iterate and crosses over, instead of ending without a basis (after which HiGHS ran simplex from scratch). It is controlled by a new IPX parameter, `crossover_on_no_progress`, which only HiPO's hand-off sets; plain IPX solves are unchanged. In this patch it applies under `run_crossover=choose`; patch 25 extends it to `on`.
*Gain:* robustness.
*Tests:* bit-identical on the 72-run netlib check.

**45. hipo analyse: stop the symbolic of an ordering that cannot be chosen** (`hipo-analyse-stop-unchosen-symbolic`, U)
Once one ordering has finished, the symbolic phase of another stops as soon as a lower bound on its flops (from column counts, without relaxation) exceeds 1.2x the finished one: it cannot be chosen. The screened AMD keeps its own recheck ratio (patch 30).
*Gain:* peak memory 0.94–0.97 on the largest energy models; the choice of ordering is unchanged.
*Tests:* bit-identical.

**63. hipo: parallel inner scans of AMD's long lists** (`hipo-parallel-amd-scans`, U; constant E)
Up to two helper threads scan AMD's long element lists in parallel, claiming chunks dynamically. They start only once a graph's long-list work passes 2e9 entries, because spinning helpers take cores from the orderings and analyses running beside AMD. The ordering is bit-identical to serial AMD.
*Gain:* 0.987 on the large energy set; AMD time on the largest graphs falls by about a third.
*Tests:* bit-identical orderings and iterates in the loop's checks. Netlib is below the threshold.

**68. hipo: keep the KKT analyse across the objective-scaled restart** (`hipo-restart-keeps-analyse`, U)
The objective-scaled restart of patch 56 reuses the symbolic analysis of the KKT system, which does not depend on the objective.
*Gain:* 0.94 on the largest models where the restart fires.
*Tests:* iterates identical to patch 56 alone.

### IPM robustness (these change iterates)

**20. hipo: static regularisation of the augmented system with FactorHighs** (`hipo-static-regularisation`, U?)
Static regularisation Rp = 1e-9 (primal block), Rd = 1e-8 (dual block) on the augmented system. Also fixes the sign of the primal-block regularisation that FactorHighs reported back to the refinement.
*Gain:* robustness. On netlib, greenbea on AS goes from Unknown to Optimal.

**21. hipo: stagnation and linear-solver breakdown handling** (`hipo-stagnation-breakdown`, U?; constants E)
HiPO stops on a linear-solver breakdown (backward error above 1e-2 without progress) and, on the normal equations or the up-looking factorisation, retries from the best iterate with 100× regularisation (at most twice). It ranks iterates by summed log-excess over the tolerances, postpones short-step stagnation while the solve still converges, and hands over to IPX from the best iterate after NaN or Inf. Accepting a stagnated iterate as optimal needs checker-level residual and gap tests (in this patch 10× and 500× the user tolerances; patch 28 sets them to 10× residual, 10× dual and 100× gap).
*Gain:* robustness. On netlib it fixes upstream's "Solve error" with `hipo_factor=uplooking` on 25fv47, perold and stair, and saves 31 iterations in total.
*Caveat:* the verdict on cplex1 weakens from Infeasible to "Primal infeasible or unbounded". HiPO finds no unboundedness certificate, counts that as stagnation and hands over to IPX. To look at before offering upstream.

**22. hipo: dual polish after convergence; exact inequality-row duals in postprocess** (`hipo-dual-polish`, U?)
For LPs solved with crossover off, after convergence, one dual-only polish step (factorised with a 1e-3 times smaller x-block regularisation) is kept if it passes the KKT tests and lowers the componentwise dual residual. Postprocessing computes exact inequality-row duals for the solution returned to HiGHS; IPX's starting point keeps the old mapping.
*Gain:* correctness. A 1-hourly PyPSA-DE model now passes an independent dual check with HiPO alone (column dual infeasibility 4.9e-6 → 3.7e-7).
*Tests:* on netlib, solution files change and logs do not.

**23. hipo: at least 2 centrality correctors unless the solves dominate** (`hipo-centrality-correctors`, E)
Use at least 2 multiple-centrality correctors when the factorisation costs at least 0.4× the solves.
*Gain:* 166 fewer iterations on netlib. On energy models the ratio is either below 0.14 or above 0.84, so the 0.4 threshold is not close to any of them.

**24. hipo: narrow-bound column scaling also uses row-implied bounds** (`hipo-narrow-bound-scaling`, E; option `hipo_scaling_implied_bounds`, default `true`)
Columns whose row-implied range is below `feasibility_tol` divided by a scaling constant are scaled like columns with explicitly narrow bounds.
*Gain:* robustness on TIMES models with tiny-capacity clusters. A county-level TIMES Ireland model solves with HiPO alone (wall 0.80). Neutral on the large energy set.
*Caveat:* it does not pay on netlib: +34 iterations, and greenbea on AS goes Unknown (patch 25 brings it back). Hence the option. With the option off the series is identical to the series without this patch.

**25. hipo: hand-off to IPX and crossover from HiPO's iterate** (`hipo-ipx-handoff`, U?)
When HiPO stalls near the optimum it hands over to crossover from its own best point, skipping IPX's IPM when that cannot help. With `run_crossover=on`, presolve drops the same reductions as under `choose` (dual fixing, weakly dominated columns, zero-cost singletons), so the reduced LP matches. The hand-over uses IPX's own start test and a new IPX parameter, `ipm_skip_from_start`. The crossover after IPX makes no progress from a HiPO iterate (patch 19) now also runs under `run_crossover=on`, and logs "Running crossover since IPX made no progress".
*Gain:* robustness, and a much cheaper clean-up where it fires (one TIMES model: crossover clean-up 74.6k → 525 simplex iterations).

**26. hipo: regularisation for absorbed rows, dropped pivots and collapsed steps** (`hipo-absorbed-row-regularisation`, U?/E)
The AS dual-block regularisation is scaled by 0.1 once a row's residual has been absorbed by it. After an inaccurate short step on NE, sub-threshold pivots are dropped instead of perturbed (a new FactorHighs option, `drop_bad_pivots`, default false). On a collapsed step on AS (below 0.01), nearly free columns that block the step get extra regularisation, for at most 2 passes.
*Gain:* county-level TIMES Ireland model 124 → 102 iterations (wall 0.82). Large energy set 0.96. On netlib, +2 iterations.

**27. hipo: dual polish treats interior columns as free; second-stage fallback** (`hipo-dual-polish-free-columns`, U?)
Columns whose Θ⁻¹ is below the primal regularisation are treated as free in the polish. When the first stage removes less than 90 % of the residual, a second factorisation with a larger free-column pivot follows.
*Gain:* the dual check on a 1-hourly PyPSA-DE model passes on all 18 path settings we tried (10 of 18 before).
*Tests:* bit-identical on netlib.

**28. hipo: exit certificate at every optimal exit without crossover** (`hipo-exit-certificate`, U?)
Every HiPO optimal exit without crossover runs a certificate aligned with an independent checker (primal, dual and gap limits). A failing point goes on to crossover. Bounds implied by presolve excuse only the solver's own column dual; the implied bounds are passed through `Highs` to HiPO for this. The acceptance limits of patch 21 change: the gap limit from 500× to 100× the optimality tolerance, a new dual limit of 10× the feasibility tolerance, and the limit for handing a frozen point to IPX from 10× to 50× the gap limit.
*Gain:* correctness. Three models moved from a failing checker verdict to a passing one. Speed neutral (1.00 large, 0.995 largest).
*Tests:* on netlib, one model (shell) returns a different point with the same objective.

**56. hipo: objective-scaled restart after a no-progress hand-off** (`hipo-objective-scaled-restart`, U?; constants E)
HiPO measures |c| after column scaling: the 99.9th percentile over the non-fixed columns, so that a few penalty columns do not count. When a solve on a model whose measure is above 8e6 ends in a no-progress hand-off, HiPO restarts from scratch with the objective scaled by a power of 2 and finishes at a vertex, instead of running IPX's IPM, which diverges from such points.
*Gain:* on the largest models with very large costs, 0.30 (a timeout becomes Optimal); 0.999 on the large energy set.
*Tests:* never fires on netlib, so identical there. Changes iterates only where it fires.

**71. hipo: start the objective-scaled restart at the first primal stall** (`hipo-restart-at-first-stall`, U?; constants E)
With the same cost gate as patch 56, the unscaled run ends at its first primal stall (pinf fallen less than 2x over 15 iterations with a median step below 0.2, from iteration 35, while the relative gap is above 1) instead of crawling to the no-progress stop.
*Gain:* 0.84 on the model where it fires; unchanged elsewhere.
*Tests:* identical where the gate is off, including netlib.

**74. hipo: return column duals consistent with the returned row duals** (`hipo-consistent-column-duals`, U)
HiPO returns column duals c - Aᵀy for the row duals it returns, and the exit certificate checks them.
*Gain:* correctness: dual residual 1.4e-6 to 1.5e-11 on an affected model; speed unchanged.
*Tests:* changes duals in the last bits; same statuses and objectives on the loop's validation set.

**75. hipo: relabel a rejected point as Optimal only within the tolerances** (`hipo-exit-relabel`, U?)
After a HiPO exit-certificate rejection, HiGHS's KKT check relabels Unknown as Optimal only when the violations are within the tolerances (not 100× them, the upstream default) and only on the original LP. Other Unknowns, and the Optimal to Unknown downgrade, are unchanged. This is the one change outside HiPO that alters a HiGHS status rule (`lpKktCheck`, `UnknownRelabel`).
*Gain:* none intended; speed unchanged, iterates identical.
*Tests:* no new unit test yet; same statuses on the loop's validation set, existing tests pass.

### Speculative analyse

**29. hipo: speculative start on AS while NE analyse runs** (`hipo-speculative-as-start`, U; constants E)
When AS analyse finishes first, the IPM starts on AS while NE analyse continues, and restarts on NE only if NE turns out cheaper and the restart is early enough. It speculates only when NE analyse would not add too much memory.
*Gain:* about 0.96 on the models where analyse is on the critical path, 1.00 elsewhere.
*Tests:* identical iterations and solutions on netlib. One log line moves, depending on timing.

**30. hipo analyse: screen AMD with a lower dense-row threshold on large systems** (`hipo-analyse-amd-dense-rows`, U; constants E)
On systems where the near-dense rows' rescan work would reach 1e11, AMD first runs with a lower dense-row threshold as a screen. If the screened ordering's flops are within 4× of the best other ordering, AMD is rerun with its default threshold, so the chosen ordering is always one that default AMD would give.
*Gain:* on the largest energy models, analyse time 0.59 (geomean); on one TZ capacity-expansion model, analyse 891 → 159 s and wall 1559 → 821 s. The gate keeps it off the large energy set (1.00).
*Tests:* netlib is below the threshold.

**31. hipo: speculative ordering start on AS** (`hipo-speculative-ordering`, U)
The IPM starts on the first usable finished AS ordering while other orderings still run, and restarts if a better one finishes.
*Gain:* on the largest energy models, analyse 0.90 and wall 0.98. Memory is up to 16 % higher on one model.
*Tests:* bit-identical. Timing-dependent, so one run per setting covers only one order.

**32. hipo analyse: start NE analyse at once; large orderings on their own threads** (`hipo-analyse-ne-threads`, U)
NE analyse starts at once when it cannot be interrupted, and orderings of large systems get their own threads.
*Gain:* measured with patch 10's tree floor change.
*Tests:* netlib is below the threshold.

### More per-iteration work

**33. hipo: fused and block-parallel per-iteration passes** (`hipo-fused-iteration-passes`, U)
The step, residual, indicator and Θ passes are fused and run in parallel blocks. Products with A, row and column passes and the permuted copies go parallel above 1e6 nonzeros; the elementwise loops above 2e5 nonzeros and enough work per nonzero.
*Gain:* about 0.95–0.99 on the large energy set, depending on the pass.
*Tests:* bit-identical. Netlib is below every parallel gate.

**34. hipo: adaptive iterative-refinement stop** (`hipo-adaptive-refinement-stop`, U?; constants E)
Refinement stops once the backward error is small enough relative to the IPM's current progress (forcing factor 1e-2, tolerance cap 1e-6), instead of running a fixed number of steps.
*Gain:* fewer refinement solves when factorisations are expensive.
*Tests:* 67 of 72 netlib runs are identical, with no change in status or iteration count. On israel (NE, automatic choice) the final gap goes from 7.1e-9 to 2.8e-9.

### IPX, crossover, simplex and presolve

**35. ipx: GuessBasis skips columns visited by failed augmenting-path searches** (`ipx-guessbasis-skip-visited`, U)
Same matching, less search.
*Tests:* bit-identical on both identity checks.

**36. ipx: parallel tableau row product in crossover** (`ipx-parallel-tableau-row`, U)
Crossover's tableau row product is split over the HiGHS scheduler above 1e5 columns or 2e4 row nonzeros. The result is bitwise identical to the serial product.
*Gain:* on large crossover runs.
*Tests:* bit-identical. Netlib is below the threshold.

**38. presolve: parallel, bit-identical scales and hashes in parallel rows/columns detection** (`presolve-parallel-dependent-rows-cols`, U)
The row and column scales and hashes in `detectParallelRowsAndCols` are computed in parallel at 1e6 nonzeros and above, with per-owner writes. Also used by MIP presolve.
*Gain:* 0.975 on the large energy set.
*Tests:* bit-identical. Netlib is below the threshold.

**39. simplex: cheaper clean-up after crossover** (`simplex-crossover-cleanup`, U?; constants E)
After crossover, the clean-up uses primal simplex when the basic solution has no primal infeasibilities, Devex instead of exact initial steepest edge for dual simplex, and no cost perturbation when few dual infeasibilities remain (at most 5 % of the nonbasic columns, summing to at most 1).
*Gain:* on one multi-stage TIMES Europe model, the clean-up tail fell from 1013 to 14 s. Neutral elsewhere (the rule did not fire on 22 other models).
*Tests:* identical on netlib, where crossover always ends optimal and the clean-up never runs. Needs large public models.

**46. ipx: crossover dual pushes over a screened watch set** (`ipx-dual-push-watch-set`, U)
`PushDual` keeps a safe-screened watch set of nonbasic columns. The tableau row, the ratio test and the z update run over the watch set; unwatched entries of z are synced from y at refreshes. The screen drops only columns that cannot block a push, so the pivot sequence is unchanged. It runs on every dual push, with no size threshold.
*Gain:* dual push phase 0.86–0.89 on the largest crossover runs.
*Tests:* same pivot sequence by construction; identical on the netlib crossover check. Because unwatched z is synced in one update instead of per push, z can differ from upstream in the last bits on other models.

**47. basiclu: btran-for-update drops entries with |x| <= 1e-14** (`basiclu-btran-drop-tiny`, U?)
BasicLU's btran-for-update neither propagates nor keeps entries with magnitude at most max(droptol, 1e-14) (R etas, L' starts and the sweep), the rule HFactor applies with `kHighsTiny`. The factorisation and the stored row eta are unchanged.
*Gain:* on the crossover of the largest models.
*Tests:* changes crossover values below 1e-14; same statuses and objectives on the loop's validation set.

**48. presolve: release spare LP and postsolve capacity after LP presolve** (`presolve-release-spare-capacity`, U)
After presolve (LP and MIP), the reduced LP and the postsolve stack are shrunk to fit, and the original LP's spare capacity is released before presolve copies it.
*Gain:* peak RSS 0.93 (geometric mean) on the largest models, up to 3.4 GB less; wall time unchanged.
*Tests:* bit-identical.

**49. presolve: skip singleton column stuffing on unchanged rows** (`presolve-singleton-stuffing-skip`, U)
Column stuffing is skipped on rows that have not changed since a call that found nothing to do. A per-row flag is cleared by every change to the row, its columns, their bounds, costs, integrality or scaling.
*Gain:* about 0.98 on a wide set of energy models; presolve on the largest DLR model 366 s → 185 s.
*Tests:* bit-identical.

**58. ipx: refresh the dual push screen on accumulated push work** (`ipx-dual-push-screen-refresh`, U)
The watch set of patch 46 is refreshed once the push work since the last refresh passes a tenth of the refresh cost (with a floor of 2000 pushes), instead of on a fixed count.
*Gain:* 0.76 on the largest crossover-bound models.
*Tests:* same pivot sequence; identical on the netlib crossover check.

**59. basiclu: ftran-for-update drops entries with |x| <= 1e-14** (`basiclu-ftran-drop-tiny`, U?)
The U solve of ftran-for-update neither propagates nor keeps entries with |x| <= 1e-14, the rule patch 47 applies to btran-for-update. The spike is stored before the drop, so the factor update is unchanged.
*Gain:* 0.71–0.82 on crossover-bound huge models; 0.988 on a wide set.
*Tests:* changes crossover values below 1e-14; same statuses and objectives on the loop's validation set.

**60. basiclu: output-sensitive sparse U solve in ftran-for-update** (`basiclu-sparse-u-solve`, U)
The sparse U solve of ftran-for-update visits touched rows from a max-heap keyed by their last pivot position instead of a depth-first search, and falls back to the search when the solve turns dense. The key array is kept by the factorisation and update, and rebuilt when the factor is compacted.
*Gain:* crossover time 0.60 on a crossover-bound energy model; 1.003 on a wide set.
*Tests:* same results and iteration counts in the loop's crossover replays.

**70. ipx: parallel block scans of the tableau row when pivoting fixed variables out** (`ipx-parallel-fixed-pivot-scans`, U)
`PivotFixedVariablesOutOfBasis` scans the tableau row in parallel blocks; the pivots chosen are the same.
*Gain:* on crossover runs with many fixed basic variables.
*Tests:* same pivots by construction; identical on the netlib crossover check.

### Memory

These reduce peak memory, the fork's second goal after speed.

**50. hipo: contiguous storage for factor columns, swaps and 2x2 pivots** (`hipo-contiguous-factor-storage`, U)
Factor columns of all supernodes live in one buffer with offsets; swaps, 2x2 pivots and the any-swaps flag are stored one entry per column instead of one vector per supernode.
*Gain:* fewer allocations and less fragmentation on the largest models.
*Tests:* bit-identical.

**51. hipo: smaller permuted-matrix cache** (`hipo-smaller-matrix-cache`, U)
The cached permuted KKT matrix (patch 8) keeps only what refactorisation needs. `FHsolver::factorise` gains a `pattern_id` argument (default 0): a caller that identifies the KKT pattern by an id lets the solver skip keeping a copy of the pattern to compare against.
*Gain:* 0.6–3 GB less on the largest models.
*Tests:* bit-identical.

**52. hipo: store the diagonal blocks of the factor packed** (`hipo-packed-diagonal-blocks`, U)
Diagonal blocks of the factor are stored as packed lower triangles.
*Gain:* about 2 GB less on the largest models (with patch 53).
*Tests:* bit-identical.

**53. hipo: sync children before a frontal takes scratch space** (`hipo-sync-children-scratch`, U)
In the parallel tree, all children of a supernode finish before its frontal takes scratch space, so scratch frontals never nest and patch 52 saves memory under tree parallelism too.
*Gain:* needed for patch 52's saving on models with a wide parallel tree.
*Tests:* bit-identical.

**62. hipo: release HiPO's linear solver and KKT before the IPX hand-off** (`hipo-release-solver-before-ipx`, U)
HiPO frees its linear solver and KKT system before handing off to IPX.
*Gain:* peak RSS 7.1 to 6.2 GB on a large energy model.
*Tests:* bit-identical.

### Build

**40. cmake: LTO for static HiPO builds on Linux** (`cmake-lto-static-linux`, F; may be offered upstream later)
Link-time optimisation and `-fno-semantic-interposition` for static HiPO builds on Linux. Upstream leaves LTO off for static libraries because a consumer may link without LTO; the commit message explains this.
*Tests:* build only. Not exercised on macOS.

## Fork-only packaging

These commits follow the patch series, with the docs commits (README, FORK.md, BENCHMARKS.md, NOTICE, CONTRIBUTING, the issue and pull request templates and CITATION.cff). Packaging and CI are never offered upstream. The Windows OpenBLAS fix is for an upstream build bug and is held as a candidate to report.

- **packaging: release as TZ-HiGHS 1.0.0** (`packaging-tz-highs`): Python distributions `tz-highspy` and `tz-highspy-extras`. The import names stay `highspy` and `highspy_extras`, so linopy, PyPSA and other tools work unchanged. Versions are `1.0.0+highs1.16.1`. The extras library reports `1.16.1+tz1.0.0`, so highspy refuses to load upstream extras and the other way round. The fork's METIS has one more option (`METIS_OPTION_NTHREADS` from patch 18, so `METIS_NOPTIONS` is 14), which changes the extras ABI; this commit makes the version check catch it. Never install `tz-highspy` and upstream `highspy` in the same environment: both provide the `highspy` module.
- **ci: prune to the release and test set** (`ci-release-set`): build and test on Linux, macOS and Windows; HiPO, Python, clang-format and sanitizer checks; wheels and static binaries built on `v*` tags and attached to the GitHub Release. The CPack package becomes `TZ-HiGHS`, with archives named `tz-highs-1.0.0-highs1.16.1-<platform>-...`. Wheels are not published to PyPI: the local version label (`+highs1.16.1`) is not allowed there.
- **build: Windows OpenBLAS without AVX-512** (`build-windows-openblas-no-avx512`): on Windows, OpenBLAS is built with `NO_AVX512`, as on Linux. OpenBLAS's CMake build takes `HAVE_AVX512VL` from the build machine's CPU and then compiles its runtime-selected ZEN kernels for AVX-512, so a library built on an AVX-512 runner crashes with an illegal instruction (`0xC000001D`) on AMD Zen 1–3 CPUs. Upstream's `highspy-extras` 1.16.0 Windows wheel has this bug. The top-level `HIPO_PYTHON` setting of `NO_AVX512` does not reach the extras wheel, which builds through `extern/`. The wheel workflow now fails if the Windows or Linux x86-64 extras library contains any AVX-512 instruction (`.github/scripts/check_no_avx512.py`). Cost: Intel AVX-512 CPUs run OpenBLAS's Haswell kernels on Windows instead of its SkylakeX ones; not measured.
- **check: accept the bell5 objective 8966406.49153** (`check-bell5-objective-variant`): bell5 with presolve off reaches Optimal with a zero gap at 8966406.49153 on GCC RelWithDebInfo builds with AddressSanitizer or LeakSanitizer, 1e-12 relative to the known optimum; the test now accepts it next to the existing platform variants.
- **packaging: licence texts in the wheels and archives; TransitionZero as maintainer** (`packaging-licence-texts`): the wheels carry `LICENSE.txt`, `NOTICE`, `THIRD_PARTY_NOTICES.md` and, in `third_party/`, the licence of each bundled third-party library (AMD, CLI11, METIS, pdqsort, RCM, zstr, and OpenBLAS where it is built in); the CPack archives install the same set in `share/doc/HIGHS`. `THIRD_PARTY_NOTICES.md` gains an OpenBLAS section and says which METIS and AMD files the fork changes, and each of those files says so in its header (Apache-2.0 section 4(b)). The OpenBLAS licence is copied to `extern/openblas/LICENSE` and the CLI11 licence to `extern/cli11/LICENSE`. Both packages name TransitionZero as maintainer, with the HiGHS developers kept as authors.
- **repo: project contacts and workflow permissions** (`repo-contacts-permissions`): `SECURITY.md` (GitHub private vulnerability reporting only) and the code of conduct (Contributor Covenant 3.0, reports to conduct@transitionzero.org), both taken from Conductor; every workflow runs with a read-only token unless a job asks for more (only the release job does).

Install:

```bash
pip install "tz-highspy[extras]" --find-links https://github.com/transition-zero/TZ-HiGHS/releases/expanded_assets/v1.0.0
```

## Open items

- Large public models with a reproducible setup (Linux, OpenBLAS) for the paths netlib does not reach: patches 10, 11, 13, 15, 17, 18, 30–33, 36, 38, 39, 41, 42, 44–46, 49, 55–58, 63, 64, 70 and 72 (Linux x86-64 with AVX-512 for 72). Patches 56 and 71 also need a public model with very large costs. This is the check that could overturn the tuned constants, especially the 0.4 corrector threshold (patch 23) and the 1.3 NE/AS ratio (patch 15).
- Unit tests for patches 74–76 (column duals, the relabel rule, `readSolutionFile`).
- The netlib per-commit identity check for patches 54–76.
- Unit tests for patch 3, and a public model that shows a false verdict for patch 5.
- The cplex1 verdict change in patch 21.
- A possible small patch: `printSummary` reporting `getStatus()`, which also reflects the phase-2 status.

## Keeping up with upstream

Upstream releases come into the series through a merge, in a pull request of its own: the series is never rebased, so released versions stay reproducible. Patches that upstream accepts drop out of the series, with their entries here.

The merge of HiGHS 1.16.1 changed these patches:

- **35** now sits on upstream's rewrite of `AugmentingPath`, which follows the published algorithms in place of code adapted from CSparse. The patch is still one check: a column visited by a failed search is a dead end.
- **13, 42, 55, 57 and 65** keep the fork's up-looking row factorisation in the core library. Upstream moved its serial version, adapted from QDLDL (Apache 2.0), to the extras library; the fork's version stays adapted from QDLDL too, and says so in `UpLookingSolver.h` and `THIRD_PARTY_NOTICES.md`. It gains upstream's time-limit check, between rows (serial) or before a worker takes its next task (parallel).
- **18, 63, 36 and 70** gain a fix each (`TZ-Fixes`): their thread count no longer needs a running HiGHS scheduler. An `FHsolver` used on its own crashed in the orderings (18, 63), and `Highs::crossover` run before any solve crashed in crossover (36, 70). Solves through `Highs` are unchanged.
- The QP terms of the patches that rewrote HiPO's residual and objective loops follow upstream's maximisation fix: the Hessian carries the objective sense, so they no longer multiply by it.

The fork's version (`TZ_HIGHS_VERSION`) moves on its own; the `+highsX.Y.Z` label says which HiGHS release it is based on.

Left the series so far:

- **4. presolve: initial sweep's emptyCol adds cost * value to the offset**: upstream made the same fix (HiGHS issue 3545), so the patch was dropped at the rebase.
- **37. basiclu: cached L' closure for btrans within a factorisation**: withdrawn. A later validation run showed it costing one model its optimal solve (time limit reached), so it was reverted.
- **73. hipo: bounded end-game rescue under the exit certificate**: withdrawn. Its cap on the end game (a bounded retry, then Unknown) is a time-budget policy for benchmark runs, not for a release. Without it, a point the exit certificate rejects goes on to crossover as in patch 28.
