# TZ-HiGHS

An independent fork of [HiGHS](https://github.com/ERGO-Code/HiGHS) with speedups
for large linear programs, developed at [TransitionZero](https://www.transitionzero.org)
on energy system models. It is not an official HiGHS release
and is not endorsed by the HiGHS team.

We are sharing all our changes with the HiGHS team and aim to offer every general
improvement upstream. This fork makes them available to practitioners in the
meantime for testing and makes it possible for us to include them in our
GUI Conductor, which we plan to open source.

- **Based on:** HiGHS 1.16.0, upstream release
  [`v1.16.0`](https://github.com/ERGO-Code/HiGHS/commit/f3f113d230429a8c0014b12ab0dd1a3847e58c55) (11 November 2026)
- **Changes:** one commit per speedup, listed in [FORK.md](FORK.md)
- **Same API:** a drop-in replacement for `highspy`; results should match HiGHS within tolerances

## Install

Wheels for Python 3.11 to 3.15 (including free-threaded 3.14t and 3.15t) on
Linux (x86-64, aarch64), macOS (x86-64, arm64) and Windows (x86-64) are attached
to each [GitHub Release](https://github.com/transition-zero/TZ-HiGHS/releases).
They are not published on PyPI. For other Python versions or platforms, build
from source (below).

```bash
pip uninstall highspy highspy-extras
pip install "tz-highspy[extras]" --find-links https://github.com/transition-zero/TZ-HiGHS/releases/expanded_assets/v1.0.0
```

The `[extras]` part installs `tz-highspy-extras`, which HiPO needs. `tz-highspy`
installs as `import highspy`, so linopy, PyPSA and other tools pick it up
unchanged. Do not install it alongside upstream `highspy`. To go back:

```bash
pip uninstall tz-highspy tz-highspy-extras
pip install "highspy[extras]"
```

### Build from source

You need a C++ compiler, CMake 3.15 or later and Python 3.9 or later. The Python
build compiles HiPO and OpenBLAS, so it takes several minutes.

```bash
git clone https://github.com/transition-zero/TZ-HiGHS.git
cd TZ-HiGHS
pip install .
```

For the C++ library and the `highs` executable, build with CMake and `-DHIPO=ON`
as described in the [HiGHS documentation](https://ergo-code.github.io/HiGHS/).

## Using it

Most of the gains are in the interior point solver HiPO and in crossover:

```python
import highspy

h = highspy.Highs()
h.readModel("model.mps")
h.setOptionValue("solver", "hipo")
h.run()
```

TZ-HiGHS adds one advanced option:

| Option | Default | Effect |
|---|---|---|
| `hipo_scaling_implied_bounds` | `true` | Scale a column whose bound range implied by the rows is below 1e3 times the feasibility tolerance like a column with narrow explicit bounds |

## What's different from HiGHS

| Area | Change |
|---|---|
| HiPO factorisation | Parallel tree and up-looking factorisation, faster dense kernels for fronts, faster triangular solves |
| HiPO algorithm | Augmented system or normal equations chosen by estimated cost, regularisation, stagnation handling, dual polish, an exit certificate at optimal exits |
| IPX and crossover | Handoff from HiPO's iterate, parallel tableau row products, screened dual pushes, sparser basiclu updates |
| Presolve and postsolve | Parallel, bit-identical detection of parallel rows and columns; correctness fixes |
| METIS | Block-parallel coarsening, bit-identical |
| Simplex | Cheaper clean-up after crossover |

Per-patch detail, measured gains and tests are in [FORK.md](FORK.md).

## Benchmarks

With HiPO (8 threads; 4 for the Mittelmann LPs), against HiGHS 1.15.1 (shifted geometric mean of wall time;
a model that does not solve counts at the time limit of 2 hours, or 5000 s for the
Mittelmann LPs):

| Model set | Speed-up | Solved: TZ-HiGHS / HiGHS |
|---|---|---|
| 12 [Open Energy Benchmark](https://openenergybenchmark.org) LPs (8 frameworks) | **11.0x** | 11 / 6 |
| 4 TransitionZero power-system models | **8.5x** | 4 / 2 |
| 47 Mittelmann LPs (HiPO paper protocol) | **2.6x** | 37 / 33 |

Some notable models:

| Model | HiGHS 1.15.1 | TZ-HiGHS |
|---|---|---|
| pypsa-de-elec-10-1h | no solution in 2 hr | 70 s |
| pypsa-eur-elec-50-24h | 287 s | 20 s |
| pypsa-eur-elec-100-12h | 29 min | 2.4 min |
| [TZ APG PyPSA (capacity expansion on)](https://www.transitionzero.org/products/tz-asean-power-grid-model) (apg-2030-tz-mod) | no solution in 2 hr | 9.0 min |

Not everything is faster. On the Mittelmann set, three problems are slower (qap15
takes 2.1x as long, Primal2_1000 1.3x, nug08-3rd 1.1x) and two that HiGHS solves
are no longer solved (dlr2, psched3-3). These numbers are from the
fork's development branch; the release series runs at about the same speed and
will be re-measured on the release tag. Method, every model and the caveats are in
[BENCHMARKS.md](BENCHMARKS.md).

## Reporting issues

Please reproduce with upstream HiGHS first. If upstream has the same problem,
report it to [HiGHS](https://github.com/ERGO-Code/HiGHS/issues). If only TZ-HiGHS
does, [open an issue here](https://github.com/transition-zero/TZ-HiGHS/issues)
with the model (or a public equivalent) and the solver log.

## Licence

MIT, as HiGHS. See [LICENSE.txt](LICENSE.txt) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

HiGHS is developed by the [HiGHS team](https://highs.dev). TZ-HiGHS adds only
the patches listed in [FORK.md](FORK.md); see the upstream repository for HiGHS
itself, its documentation and how to cite it.

## FAQs

> Why is it so fast?

* **Cheaper iterations.** Iteration counts are similar; each one is faster: about 2.6x
  per iteration on the Mittelmann problems both solvers solve, and about 5x on the energy
  models. The gain
  is mostly in HiPO's linear algebra: parallel factorisation, fast kernels for the tiny
  fronts in PyPSA-style models, faster solves and refinement, and a cost-based choice
  between augmented system and normal equations. Most changes are bit-identical.
* **Fewer stalls.** The largest per-model gains come from robustness. On some energy
  models the interior point method can stall before crossover (see Open Energy Benchmark's
  [HiPO study](https://openenergybenchmark.org/blog/hipo_study)). TZ-HiGHS detects
  stagnation early, recovers, and hands its best point to crossover, so some timeouts
  become solves: pypsa-de-elec-10-1h goes from no solution in 2 hours to 70 s.

## Credit

TZ-HiGHS is a small set of patches on top of [HiGHS](https://highs.dev), and all of it rests on
their work. HiGHS was created at the University of Edinburgh by Julian Hall, Ivet Galabova, Qi Huangfu,
Leona Gottwald and Michael Feldmeier, with many contributors. Most of our changes
are in HiPO, the HiGHS interior point solver by Filippo Zanetti and Jacek Gondzio, and in
IPX and basiclu by Lukas Schork. Thank you for building them and releasing them as open
source.

We also build on [METIS](https://github.com/KarypisLab/METIS) (George Karypis, University of
Minnesota), which our fork parallelises, and on AMD (Patrick Amestoy, Timothy Davis and Iain
Duff) for fill-reducing orderings. Benchmark problems come from
[Hans Mittelmann's LP benchmarks](https://plato.asu.edu/bench.html).

The energy models we use come from [Open Energy Benchmark](https://openenergybenchmark.org), an open benchmark of LP and MILP solvers on energy-planning models. It is built by [Open Energy Transition](https://openenergytransition.org) with funding from Breakthrough Energy, and its code is at [open-energy-transition/solver-benchmark](https://github.com/open-energy-transition/solver-benchmark).

TZ-HiGHS was built by Joe O'Connor, Head of AI at TransitionZero, using an AI research
harness: agents proposed and tested changes, and every change kept is one reviewable
commit with its tests and measurements in [FORK.md](FORK.md).
