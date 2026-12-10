# Benchmarks

How much faster TZ-HiGHS solves large LPs than HiGHS, how we measure it, and the full results.

## Summary

| Model set | Models | Speed-up vs HiGHS 1.16.0 | Speed-up, models both solve | Solved: TZ-HiGHS / HiGHS | Slower or lost |
|---|---|---|---|---|---|
| [PyPSA-Eur](#pypsa-eur-models) models | 12 | **4.6x** | 6.0x (7 models) | 9 / 8 | 1 lost |
| [Scenario Builder](#scenario-builder-models) models | 8 | **5.9x** | 6.0x (7 models) | 8 / 7 | none |
| [Mittelmann LP benchmark](#mittelmann-lp-benchmark) | 47 | **2.5x** | 2.4x (38 models) | 40 / 38 | 5 slower |

Speed-up is the geometric mean of the per-model speed-ups (HiGHS time / TZ-HiGHS time), with a model that does not solve counted at the time limit, whether it timed out or stopped early without an optimal answer. The speed-up over the models both solvers solve leaves those out. The [method](#method) section explains this and the other choices. The PyPSA-Eur and Scenario Builder models come from separate runs; their sections give the details.

TZ-HiGHS 1.0.0 is built on HiGHS 1.16.0, so on the Mittelmann problems, which ran the 1.0.0 release, the difference between the two columns comes from the fork's patches alone ([FORK.md](FORK.md)). The PyPSA-Eur models ran an earlier development branch, whose upstream base is older than 1.16.0.

We also ran the 27 LPs that [Open Energy Benchmark](#open-energy-benchmarks-hipo-timeouts) lists as HiPO timeouts: TZ-HiGHS solves 18 of them in under 75 minutes.

## Method

**What is compared.** TZ-HiGHS 1.0.0 (tag `v1.0.0`, `9ac0e8a211`) against the released HiGHS 1.16.0 (`f3f113d230`), the upstream release it is built on, except for the PyPSA-Eur models, which ran an earlier development branch (see [their section](#pypsa-eur-models)). Both run with the interior point solver HiPO (`solver=hipo`). We compare against a pinned release rather than upstream's moving `latest` branch, so the baseline stays fixed and results stay comparable over time.

**Machine.** For the Mittelmann problems: Google Cloud C4D VMs (AMD EPYC 9B45), Linux, Spot, one thread per physical core: 4 threads on 8-vCPU VMs (8 threads on a 16-vCPU VM for the largest). Each problem gets a VM sized for its memory, and HiGHS 1.16.0 and TZ-HiGHS solve it one after the other on the same VM. Models that take under about 2.5 minutes are solved twice by each solver and the median is used.

**Build.** Both solvers are built from source with static HiPO, link-time optimisation and `-fno-semantic-interposition`, so the build flags are the same on both sides.

**Settings.** Mittelmann LPs use the protocol from the HiPO paper: presolve on, tolerances 1e-8, crossover off. Time limit 5000 s.

**PyPSA-Eur and Scenario Builder models.** These were measured in separate runs, and the machine, build and settings above do not apply to them. Their sections describe how they were run.

**Speed-up.** The geometric mean of the per-model speed-ups, HiGHS time / TZ-HiGHS time. A run that does not end with a solved model counts at the time limit, whether it timed out or stopped early (Unknown, a wrong answer, an error or out of memory), and a model neither solver solves counts as 1.0x. For a timeout this makes the speed-up a lower bound. For a run that stopped early it overstates the difference: when HiGHS stops early, the speed-up looks larger, and when TZ-HiGHS does, smaller. The tables give every status, so each case can be read off. We also give the speed-up over the models that both solvers solve. This gives a short solve the same weight as a long one. Mittelmann's own pages use the shifted geometric mean of wall time instead (shift 10 s), which gives less weight to solves of a few seconds: on that measure the speed-ups are 4.5x on the PyPSA-Eur models, 5.5x on the Scenario Builder models and 2.2x on the Mittelmann set.

**Solved.** Optimal, and the solution passes HiGHS's own KKT check against the original model. A run that reports Optimal but fails the check counts as not solved.

**Slower models.** Every model where TZ-HiGHS is more than 10 % slower, or loses a status that HiGHS reaches, is listed. None is left out.

**Bias to be aware of.** The 12 Open Energy Benchmark models we developed TZ-HiGHS on are not reported here. Three of the 12 PyPSA-Eur models (Italy, Iberia and Nordic), two of the 8 Scenario Builder models (Pakistan and ASEAN Power Grid), some of the Mittelmann problems, and one of the 27 [Open Energy Benchmark timeouts](#open-energy-benchmarks-hipo-timeouts), were used during development. Gains on models we did not tune on may differ: on the 9 PyPSA-Eur models we did not develop on, the speed-up is 6.6x; on the 6 such Scenario Builder models, 5.8x; on the Mittelmann set, the speed-up is 4.6x on the 12 problems we benchmarked on during development and 2.0x on the other 35.

**Measured on.** Mittelmann problems: 9 December 2026. The PyPSA-Eur and Scenario Builder sections give their own dates.

## PyPSA-Eur models

12 European power-system models built with PyPSA-Eur (electricity only, 2030). Three of them, marked "dev", were in our development set; the other 9 were not used while developing TZ-HiGHS. To reproduce these results, [open an issue](https://github.com/transition-zero/TZ-HiGHS/issues) and we will share the models.

These runs are older than the rest of this page and were set up differently:

- **TZ-HiGHS:** our development branch around 18 to 20 November 2026, not the TZ-HiGHS 1.0.0 release. The Italy and Benelux times come from newer runs of that branch (20 November).
- **HiGHS 1.16.0:** upstream commit `7631ec6`, which is the 1.16.0 release plus two commits that change only CI files.
- **Settings:** the HiPO paper protocol as for the Mittelmann problems (`solver=hipo`, presolve on, `run_crossover=off`, primal, dual and IPM optimality tolerances 1e-8), with 8 threads and a 2-hour time limit.
- **Machines:** cloud VMs, but the two solvers did not run on the same VM for each model.

Times in seconds; time limit 2 hours. A run that did not end with a solved model is counted at 7200 s.

| Model | HiGHS 1.16.0 | TZ-HiGHS | Speed-up |
|---|---|---|---|
| Central & Eastern Europe | wrong answer | 98 | solved |
| GB & Ireland | no answer | 215 | solved |
| Italy (dev) | 2603 | 247 | 10.5x |
| Balkans | 926 | 113 | 8.2x |
| Europe, 75 regions | 3720 | 510 | 7.3x |
| Europe, 50 regions | 1050 | 163 | 6.4x |
| Baltic | 737 | 119 | 6.2x |
| Benelux | 508 | 131 | 3.9x |
| Iberia (dev) | 1214 | 442 | 2.7x |
| Nordic (dev) | 909 | no answer | **not solved** |
| Europe, 90 regions | no answer | no answer | – |
| France | no answer | no answer | – |

- Speed-up over all 12: **4.6x**, with every run that did not solve counted at 7200 s. Counted that way, Central & Eastern Europe contributes 73x, GB & Ireland 33x and Nordic 0.13x.
- Over the 7 models both solve: 6.0x.
- Over the 9 models we did not develop on: 6.6x (6.2x over the 5 of them both solve).
- Solved: 9 of 12 against 8 of 12. Newly solved: Central & Eastern Europe, where HiGHS 1.16.0 returned an answer after 784 s that fails the check, and GB & Ireland.
- **Not solved:** Nordic, which HiGHS 1.16.0 solves in 909 s. TZ-HiGHS's interior point method stalls close to the optimum on this model and returns no answer.
- No model both solve is slower with TZ-HiGHS.

## Open Energy Benchmark's HiPO timeouts

Open Energy Benchmark ran HiGHS 1.12.0 with HiPO on 127 LPs and lists 27 of them as timeouts, 25 at a 24-hour limit and 2 at 1 hour ([`results/benchmark_results.csv`](https://github.com/open-energy-transition/solver-benchmark/blob/main/results/benchmark_results.csv)). We ran those models through the LP screen of our development branch (26 November 2026): 16-core machines, `run_crossover=on`, a 75-minute limit. **TZ-HiGHS solves 18 of the 27 inside 75 minutes.**

| Outcome on our screen | Models | Instances |
|---|---|---|
| Solved by HiPO | 12 | pypsa-de-elec 50-1h; pypsa-de-elec-dfp 50-1h; pypsa-de-elec-trex_copt 10-1h and 50-1h; pypsa-de-elec-trex_copt-dfp 20-1h and 50-3h; pypsa-de-elec-trex_vopt 20-1h; pypsa-de-elec-trex_vopt-dfp 10-1h, 10-3h and 20-1h; pypsa-eur-elec-trex_copt 100-12h; pypsa-eur-elec-trex_copt-dfp 100-12h |
| Solved after HiPO hands off to IPX and crossover | 6 | IESA-Opt-NL 1-1h and 1-3h; TIMES-GEO-global-base 31-20ts; times-etimeseu-europe-elec+heat-multi_stage and -co2-multi_stage 29-64ts; times-ireland-noco2 40-1ts |
| Not solved in 75 minutes | 5 | IESA-Opt-NL 10-3h; pypsa-eur-elec 100-3h; pypsa-de-elec-trex_copt-dfp 50-1h; pypsa-de-elec-trex_vopt-dfp 50-1h; pypsa-de-elec-trex_vopt 50-1h |
| Not run | 4 | SWITCH-China-open-model 32-433ts; genx-elec_co2, genx-elec_trex and genx-elec_trex_co2 15-168h (over 20 million nonzeros, above our screen's size limit) |

- This is not a like-for-like comparison: a different HiGHS version (1.12.0, against 1.16.0 elsewhere on this page), different machines and different settings, and our development branch rather than the TZ-HiGHS 1.0.0 release. It shows that these models, which HiPO in HiGHS 1.12.0 did not finish in 24 hours, solve with TZ-HiGHS in under 75 minutes.
- The hand-off to IPX and crossover is a TZ-HiGHS change (see [FORK.md](FORK.md)), so the 6 models in the second row count as TZ-HiGHS solves, but not as solves by HiPO alone.
- pypsa-de-elec-trex_vopt 50-1h solves with a later development change that is not in TZ-HiGHS 1.0.0, so it is counted as not solved here.
- The 5 unsolved models only show that they did not finish within 75 minutes, not that they never would.
- These 27 are a mix of in-sample and out-of-sample models. One, times-etimeseu-europe-elec+heat-multi_stage 29-64ts, is in our development set. The other 26 are not, but many are other sizes or time resolutions of models that are, such as pypsa-de-elec-trex_vopt 20-1h (20-3h is in the development set) and times-ireland-noco2 40-1ts (26-1ts is).
- Open Energy Benchmark's separate pypsa-de-elec scaling results list 8 more HiPO timeouts; they are not included here.

## Scenario Builder models

8 national and regional power-system models from [Scenario Builder](https://builder.transitionzero.org/), TransitionZero's planning app, solved with HiPO. They are not part of a public benchmark set. To reproduce these results, [open an issue](https://github.com/transition-zero/TZ-HiGHS/issues) and we will share the models.

These numbers come from Scenario Builder's own runs, not from the setup in the [method](#method) section. They compare TZ-HiGHS 1.0.0 with HiGHS 1.16.0, side by side on identical Google Cloud `c4d-standard-16` VMs with 8 threads, using HiPO with every other option at its default and a 4-hour limit. They were run in the week to 10 December 2026. A model with more than one seed was solved once per seed, and its time is the mean over seeds. On every model both solvers finished, they reached the same objective to 10 significant figures. Times in seconds.

| Model | Seeds | HiGHS 1.16.0 | TZ-HiGHS | Speed-up |
|---|---|---|---|---|
| Malaysia, grid regions, 2040 | 2 | 8188 | 111 | 73.8x |
| Pakistan, zonal grid regions, 2030 (R8K)\* | 1 | 5589 | 701 | 8.0x |
| Philippines, national, 2050 | 2 | 88.0 | 15.5 | 5.7x |
| ASEAN Power Grid, grid regions, 2030\* | 1 | timeout (4 h) | 2831 | > 5.0x |
| Vietnam, grid regions, 2030 | 2 | 558 | 170 | 3.3x |
| Philippines, grid regions, 2035 | 2 | 507 | 159 | 3.2x |
| Philippines, grid regions, 2027 | 5 | 594 | 192 | 3.1x |
| Indonesia, national, 2025 | 2 | 40.0 | 14.9 | 2.7x |

- Speed-up over all 8: **5.9x**, the geometric mean of the per-model speed-ups (lower bound: HiGHS 1.16.0 did not finish the ASEAN Power Grid model in 4 hours, so it counts at the limit).
- Over the 7 models both solve: 6.0x.
- Solved: 8 of 8 against 7 of 8.
- \* In sample: these two models were in our development set. Over the other 6: 5.8x.
- No model is slower with TZ-HiGHS. Peak memory was not recorded in these runs.

## Mittelmann LP benchmark

47 problems from [Hans Mittelmann's LP benchmarks](https://plato.asu.edu/bench.html), run with the HiPO paper protocol. Times in seconds; time limit 5000 s. Both solvers ran on the same VM. Two more problems in the set, L2CTA3D and thk_48, need our largest VMs and were not run.

| Problem | HiGHS 1.16.0 | TZ-HiGHS | Speed-up |
|---|---|---|---|
| neos-5251015 | 80.8 | 7.2 | 11.2x |
| tpl-tub-ws16 | 276 | 37.8 | 7.3x |
| neos | 79.2 | 12.3 | 6.4x |
| a2864 | 338 | 53.8 | 6.3x |
| rail02 | 37.8 | 7.1 | 5.3x |
| ex10 | 34.3 | 6.8 | 5.0x |
| Primal2_1000 | 185 | 39.9 | 4.6x |
| neos-3025225 | 55.8 | 13.2 | 4.2x |
| fhnw-bin1 | 472 | 125 | 3.8x |
| support10 | 23.5 | 6.4 | 3.7x |
| cont11 | 9.1 | 2.6 | 3.5x |
| pds-100 | 61.2 | 17.9 | 3.4x |
| neos-5052403 | 15.2 | 4.9 | 3.1x |
| rmine15 | 109 | 36.6 | 3.0x |
| shs1023 | 43.4 | 15.2 | 2.9x |
| ns1687037 | 186 | 69.7 | 2.7x |
| degme | 55.7 | 22.3 | 2.5x |
| neos3 | 34.1 | 13.7 | 2.5x |
| cont1 | 6.2 | 2.5 | 2.5x |
| s82 | 194 | 83.6 | 2.3x |
| thk_63 | 1137 | 524 | 2.2x |
| s250r10 | 12.0 | 5.6 | 2.1x |
| stp3d | 22.0 | 10.5 | 2.1x |
| woodlands09 | 13.8 | 6.8 | 2.0x |
| fome13 | 11.3 | 5.7 | 2.0x |
| graph40-40 | 11.5 | 6.0 | 1.9x |
| s100 | 22.0 | 11.6 | 1.9x |
| rail4284 | 83.4 | 44.5 | 1.9x |
| set-cover | 385 | 216 | 1.8x |
| scpm1 | 58.5 | 32.9 | 1.8x |
| savsched1 | 29.4 | 17.8 | 1.7x |
| nug08-3rd | 34.0 | 24.4 | 1.4x |
| datt256 | 4.5 | 3.6 | 1.2x |
| L1_sixm250obs | 93.9 | 103 | **0.91x (slower)** |
| L1_sixm1000obs | 1111 | 1306 | **0.85x (slower)** |
| stormG2_1000 | 301 | 431 | **0.70x (slower)** |
| square41 | 8.2 | 12.1 | **0.68x (slower)** |
| qap15 | 7.7 | 18.1 | **0.43x (slower)** |
| dlr1 | Unknown | 57.3 | solved |
| ns1688926 | Unknown | 23.7 | solved |
| bdry2 | timeout | timeout | – |
| dlr2 | timeout | timeout | – |
| Dual2_5000 | timeout | timeout | – |
| irish-e | Unknown | Unknown | – |
| Linf_520c | Unknown | Unknown | – |
| psched3-3 | Unknown | Unknown | – |
| stat96v2 | Unknown | Unknown | – |

- Speed-up over all 47: **2.5x** (the 7 problems neither solver solves count as 1.0x).
- Over the 38 both solve: 2.4x.
- Solved: 40 of 47 against 38 of 47. Newly solved: dlr1 and ns1688926. TZ-HiGHS loses no problem that HiGHS 1.16.0 solves.
- Slower: qap15 (2.4x as long), square41 (1.5x), stormG2_1000 (1.4x), L1_sixm1000obs (1.2x) and L1_sixm250obs (1.1x).
- Split by the 12-problem subset we benchmarked on during development: 4.6x on those 12 and 2.0x on the other 35. Part of the gap is dlr1, which HiGHS 1.16.0 does not solve and so counts at the limit; some of the 35 were also used during development, so this is not a clean held-out test.
- Peak memory, TZ-HiGHS / HiGHS, on the 38 problems both solve: 1.19x (geometric mean; highest support10, 1.74x).
- Dual2_5000 was stopped by our runner's watchdog on both solvers, after it ran past the time limit; it counts as a timeout on both.

## Reproducing

The 27 Open Energy Benchmark models can be downloaded from the [Open Energy Benchmark](https://openenergybenchmark.org), and the Mittelmann problems from [plato.asu.edu](https://plato.asu.edu/bench.html). For the PyPSA-Eur and Scenario Builder models, [open an issue](https://github.com/transition-zero/TZ-HiGHS/issues).

The commands below use the `highs` executable. For TZ-HiGHS, it is in the `tz-highs-…` archives attached to each [GitHub Release](https://github.com/transition-zero/TZ-HiGHS/releases) (as upstream HiGHS names them, `-apache` marks a build that includes HiPO and therefore METIS, which is under the Apache 2.0 licence), or build it with CMake and `-DHIPO=ON`. For HiGHS 1.16.0, use the `-apache` archives from its [upstream release](https://github.com/ERGO-Code/HiGHS/releases/tag/v1.16.0); the `-mit` ones leave HiPO out.

For the Scenario Builder models, HiPO with the other options at their defaults:

```bash
printf 'solver = hipo\nthreads = 8\ntime_limit = 14400\n' > hipo.opt
highs --options_file hipo.opt model.mps.gz
```

For the PyPSA-Eur models and the Mittelmann problems, the HiPO paper protocol (for PyPSA-Eur, use `threads = 8` and `time_limit = 7200`):

```bash
printf 'solver = hipo\npresolve = on\nrun_crossover = off\nprimal_feasibility_tolerance = 1e-8\ndual_feasibility_tolerance = 1e-8\nipm_optimality_tolerance = 1e-8\nrandom_seed = 0\nthreads = 4\ntime_limit = 5000\n' > mittelmann.opt
highs --options_file mittelmann.opt problem.mps.gz
```

Run the same commands with HiGHS 1.16.0 and TZ-HiGHS, on the same machine, one solve at a time. Results on other hardware, thread counts or BLAS libraries will differ.

## Credit

The PyPSA-Eur models are built with [PyPSA-Eur](https://github.com/PyPSA/pypsa-eur), the open model of the European power system. The 27 timeout models, and many of the energy models we developed on, come from [Open Energy Benchmark](https://openenergybenchmark.org), an open benchmark of LP and MILP solvers on energy-planning models. It is built by [Open Energy Transition](https://openenergytransition.org) with funding from Breakthrough Energy, and its code is at [open-energy-transition/solver-benchmark](https://github.com/open-energy-transition/solver-benchmark).
