# Benchmarks

How much faster TZ-HiGHS solves large LPs than HiGHS, how we measure it, and the full results.

> **These numbers come from the fork's development branch, not yet from a TZ-HiGHS release.**
> The release patch series was checked solve-for-solve against the development branch and runs at about the same speed. Presolve differs a little because the series sits on newer upstream code, so iteration counts differ on some models. We will re-measure on the release tag and replace these tables.

<!-- TODO: re-run the headline set on the v1.0.0 tag and replace the development-branch numbers -->

## Summary

| Model set | Models | Speed-up vs HiGHS 1.15.1 | Solved: TZ-HiGHS / HiGHS | Slower or lost |
|---|---|---|---|---|
| [Open Energy Benchmark](#open-energy-benchmark) LPs | 12 | **11.0x** | 11 / 6 | none |
| [TransitionZero](#transitionzero-models) models | 4 | **8.5x** | 4 / 2 | none |
| [Mittelmann LP benchmark](#mittelmann-lp-benchmark) | 47 | **2.6x** | 37 / 33 | 5 (3 slower, 2 no longer solved) |

Speed-up is the shifted geometric mean of wall time (HiGHS / TZ-HiGHS), with a model that does not solve counted at the time limit. The [method](#method) section explains this and the other choices.

## Method

**What is compared.** TZ-HiGHS against the released HiGHS 1.15.1, both run with the interior point solver HiPO (`solver=hipo`). We compare against a pinned release rather than upstream's moving `latest` branch, so the baseline stays fixed and results stay comparable over time.

**Machine.** Google Cloud `c4d-standard-16` and `c4d-highmem-16` VMs (AMD EPYC 9B45), Linux, one thread per physical core: 8 threads for the energy and TransitionZero models, 4 for the Mittelmann problems. Spot VMs. Energy and TransitionZero models run one solve per VM, and one model (pak-asset-2030) is re-run with HiGHS 1.15.1 on the same VM as an anchor (within 0.5 % of its earlier time). For the Mittelmann problems, HiGHS and TZ-HiGHS run on the same VM.

**Build.** Both solvers are built from source with static HiPO, link-time optimisation and `-fno-semantic-interposition`, so the build flags are the same on both sides.

**Settings.**

- Energy and TransitionZero models: `solver=hipo`, `run_crossover=choose`, `random_seed=0`, other options at their defaults.
- Mittelmann LPs: the protocol from the HiPO paper. Presolve on, tolerances 1e-8, crossover off.

**Time limits.** 2 hours for the Open Energy Benchmark and TransitionZero models, 5000 s for the Mittelmann problems.

**Speed-up.** The shifted geometric mean of wall time with a shift of 10 s, as on the Mittelmann benchmarks: exp(mean(log(t + 10))) − 10 for each solver, then the ratio. A model that does not solve inside the time limit counts at the time limit, so a speed-up involving such a model is a lower bound. We also give the speed-up over the models that both solvers solve.

**Solved.** Optimal, and the solution passes HiGHS's own KKT check against the original model. A run that reports Optimal but fails the check counts as not solved.

**Slower models.** Every model where TZ-HiGHS is more than 10 % slower, or loses a status that HiGHS reaches, is listed. None is left out.

**Bias to be aware of.** The 12 Open Energy Benchmark models, the TransitionZero models and some of the Mittelmann problems are among the models we used while developing TZ-HiGHS. Gains on models we did not tune on may be smaller.

**Measured on.** Open Energy Benchmark and TransitionZero models: development branch on 10 November 2026. Mittelmann: development branch on 9 November 2026.

## Open Energy Benchmark

12 models from 8 frameworks. Times in seconds; time limit 2 hours.

| Model | HiGHS 1.15.1 | TZ-HiGHS | Speed-up | TZ-HiGHS iterations | TZ-HiGHS peak memory (GB) |
|---|---|---|---|---|---|
| pypsa-eur-elec-50-24h | 287 | 20.4 | 14.1x | 69 | 3.0 |
| pypsa-eur-elec-100-12h | 1746 | 144 | 12.1x | 96 | 6.5 |
| DCOPF-Carolinas_6M-997-1h | 26.2 | 4.8 | 5.5x | 75 | 0.4 |
| OEMOF-v4-invest-optimize-all-technologies-with-fossil-share-1-8760ts | 12.9 | 2.4 | 5.4x | 119 | 0.2 |
| zen-garden-eur-PI-28-2ts | 9.7 | 4.5 | 2.2x | 73 | 0.4 |
| genx-10_IEEE_9_bus_DC_OPF-no_uc-9-1h | 12.1 | 6.3 | 1.9x | 18 | 0.9 |
| pypsa-de-elec-10-1h | timeout | 70.2 | > 100x | 75 | 4.8 |
| pypsa-de-elec-trex_vopt-20-3h | fails KKT check | 56.0 | solved | 93 | 4.5 |
| times-ireland-noco2-counties-26-1ts | fails KKT check | 53.3 | solved | 101 | 3.0 |
| times-nz-kea-2-24ts | Unknown | 14.2 | solved | 88 | 1.9 |
| temoa-US_9R_TS-9-12ts | timeout | 3117 | > 2.3x | 201 | 8.6 |
| temoa-US_9R_TS_NZ_trunc_4periods-9-12ts | timeout | timeout | – | – | – |

- Speed-up over all 12: **11.0x** (lower bound: three HiGHS failures and three HiGHS timeouts count at the limit; temoa-US_9R_TS_NZ_trunc_4periods-9-12ts times out on both).
- Over the 6 models both solve: 4.6x.
- Solved: 11 of 12 against 6 of 12. Newly solved: pypsa-de-elec-10-1h, pypsa-de-elec-trex_vopt-20-3h, times-ireland-noco2-counties-26-1ts, times-nz-kea-2-24ts and temoa-US_9R_TS-9-12ts.
- pypsa-de-elec-trex_vopt-20-3h: in an earlier run (27 October 2026, on a different VM), HiGHS 1.15.1 solved it in 807 s and passed the check. In this run its answer failed the KKT check, so it counts as not solved here.
- Peak memory, TZ-HiGHS / HiGHS, on the 6 models both solve: 0.83x (geometric mean; highest zen-garden-eur-PI-28-2ts, 1.31x).

## TransitionZero models

4 national and regional power-system planning models from TransitionZero's work. They are not part of a public benchmark set; we can share them for reproduction. Times in seconds; time limit 2 hours.

| Model | HiGHS 1.15.1 | TZ-HiGHS | Speed-up | TZ-HiGHS iterations | Peak memory, TZ-HiGHS / HiGHS (GB) |
|---|---|---|---|---|---|
| india-5-2030 | 996 | 105 | 9.5x | 117 | 5.6 / 5.0 |
| pak-asset-2030 | 327 | 53.8 | 6.1x | 50 | 7.4 / 5.4 |
| apg-2030-tz-mod | timeout | 541 | > 13x | 92 | 28.2 / – |
| chn-2030-31n | timeout | 943 | > 7.6x | 49 | 40.9 / – |

- Speed-up over all 4: **8.5x** (lower bound: two HiGHS timeouts count at the limit).
- Over the 2 models both solve: 7.6x.
- Solved: 4 of 4 against 2 of 4. apg-2030-tz-mod and chn-2030-31n ran the full 2 hours on HiGHS 1.15.1 without solving.
- Peak memory is about 1.24x higher than HiGHS on the two models both solve. Reducing it is on our list.

## Mittelmann LP benchmark

47 problems from [Hans Mittelmann's LP benchmarks](https://plato.asu.edu/bench.html), run with the HiPO paper protocol. Times in seconds; time limit 5000 s. Both solvers ran on the same VM.

| Problem | HiGHS 1.15.1 | TZ-HiGHS | Speed-up | TZ-HiGHS iterations |
|---|---|---|---|---|
| neos-5251015 | 92.2 | 7.8 | 11.8x | 11 |
| rail02 | 93.2 | 8.5 | 11.0x | 45 |
| neos | 136 | 14.4 | 9.5x | 55 |
| cont11 | 18.3 | 2.9 | 6.3x | 37 |
| ex10 | 45.7 | 7.9 | 5.8x | 12 |
| tpl-tub-ws16 | 229 | 40.9 | 5.6x | 79 |
| neos-3025225 | 59.3 | 12.3 | 4.8x | 21 |
| fhnw-bin1 | 631 | 140 | 4.5x | 24 |
| stormG2_1000 | 288 | 65.2 | 4.4x | 101 |
| shs1023 | 54.3 | 15.3 | 3.5x | 109 |
| rmine15 | 146 | 44.6 | 3.3x | 26 |
| a2864 | 244 | 81.5 | 3.0x | 12 |
| stp3d | 37.1 | 12.8 | 2.9x | 41 |
| pds-100 | 64.0 | 22.2 | 2.9x | 46 |
| support10 | 20.0 | 7.3 | 2.7x | 21 |
| s250r10 | 14.5 | 5.4 | 2.7x | 50 |
| neos3 | 39.9 | 15.0 | 2.7x | 12 |
| thk_63 | 1512 | 621 | 2.4x | 34 |
| woodlands09 | 19.7 | 8.2 | 2.4x | 19 |
| neos-5052403 | 10.4 | 4.9 | 2.1x | 25 |
| cont1 | 7.0 | 3.4 | 2.1x | 19 |
| datt256 | 7.8 | 3.9 | 2.0x | 10 |
| scpm1 | 65.8 | 34.3 | 1.9x | 27 |
| rail4284 | 96.4 | 51.9 | 1.9x | 39 |
| s100 | 20.7 | 11.3 | 1.8x | 43 |
| graph40-40 | 13.2 | 7.8 | 1.7x | 11 |
| set-cover | 382 | 251 | 1.5x | 27 |
| square41 | 16.1 | 12.4 | 1.3x | 29 |
| nug08-3rd | 32.0 | 35.2 | **0.91x (slower)** | 21 |
| Primal2_1000 | 106 | 140 | **0.76x (slower)** | 25 |
| qap15 | 8.8 | 18.8 | **0.47x (slower)** | 92 |
| fome13 | Unknown | 7.6 | solved | 70 |
| savsched1 | Unknown | 19.7 | solved | 30 |
| degme | Unknown | 33.1 | solved | 40 |
| s82 | Unknown | 99.8 | solved | 107 |
| ns1687037 | Solve error | 126 | solved | 117 |
| L1_sixm1000obs | out of memory | 1482 | solved | 140 |
| dlr2 | 4759 | timeout | **not solved** | – |
| psched3-3 | 77.0 | Unknown | **not solved** | – |
| Dual2_5000 | timeout | timeout | – | – |
| bdry2 | timeout | timeout | – | – |
| L1_sixm250obs | out of memory | Unknown | – | – |
| Linf_520c | Unknown | Unknown | – | – |
| dlr1 | Unknown | Unknown | – | – |
| irish-e | Unknown | Unknown | – | – |
| ns1688926 | Solve error | Unknown | – | – |
| stat96v2 | Unknown | Unknown | – | – |

- Speed-up over all 47: **2.6x**.
- Over the 31 both solve: 2.5x.
- Solved: 37 of 47 against 33 of 47. Newly solved: fome13, savsched1, degme, s82, ns1687037 and L1_sixm1000obs.
- Slower: qap15 (2.1x as long), Primal2_1000 (1.3x) and nug08-3rd (1.1x). No longer solved: dlr2 (HiGHS 1.15.1 solves it in 4759 s, just inside the limit) and psched3-3 (TZ-HiGHS returns Unknown).
- The 12 problems of our earlier benchmark subset: 2.6x. The other 35: 2.6x (some of these were also used during development).
- Peak memory, TZ-HiGHS / HiGHS, on the 31 problems both solve: 1.21x (geometric mean; highest support10, 2.19x).
- In an earlier run of the 12-problem subset with a 3000 s limit (27 October 2026), TZ-HiGHS solved dlr1 in 106 s. In this run neither solver solves it.

## Reproducing

All Open Energy Benchmark models can be downloaded from the [Open Energy Benchmark](https://openenergybenchmark.org), and the Mittelmann problems from [plato.asu.edu](https://plato.asu.edu/bench.html). To compare on one model:

```bash
printf 'solver = hipo\nrandom_seed = 0\nthreads = 8\ntime_limit = 7200\n' > hipo.opt
highs --options_file hipo.opt model.mps.gz
```

For the Mittelmann problems, use the HiPO paper protocol:

```bash
printf 'solver = hipo\npresolve = on\nrun_crossover = off\nprimal_feasibility_tolerance = 1e-8\ndual_feasibility_tolerance = 1e-8\nipm_optimality_tolerance = 1e-8\nrandom_seed = 0\nthreads = 4\ntime_limit = 5000\n' > mittelmann.opt
highs --options_file mittelmann.opt problem.mps.gz
```

Run the same commands with HiGHS 1.15.1 and TZ-HiGHS, on the same machine, one solve at a time. Results on other hardware, thread counts or BLAS libraries will differ.

## Credit

The energy models we use come from [Open Energy Benchmark](https://openenergybenchmark.org), an open benchmark of LP and MILP solvers on energy-planning models. It is built by [Open Energy Transition](https://openenergytransition.org) with funding from Breakthrough Energy, and its code is at [open-energy-transition/solver-benchmark](https://github.com/open-energy-transition/solver-benchmark).
