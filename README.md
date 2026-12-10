# TZ-HiGHS

An independent fork of [HiGHS](https://github.com/ERGO-Code/HiGHS) with speed-ups for large
linear programs, developed at [TransitionZero](https://www.transitionzero.org) on energy
system models. With HiPO, it solves our energy-model benchmarks 4.6x to 5.9x faster than
HiGHS 1.16.0, and Mittelmann's LP benchmark 2.5x faster.

It is not an official HiGHS release and is not endorsed by the HiGHS team. We are sharing
all our changes with the HiGHS team and aim to offer every general improvement upstream. In
the meantime, this fork makes them available to practitioners to test.

| Model set | Speed-up | Speed-up, models both solve | Solved: TZ-HiGHS / HiGHS |
|---|---|---|---|
| 12 PyPSA-Eur models | **4.6x** | 6.0x (7 models) | 9 / 8 |
| 8 [Scenario Builder](https://builder.transitionzero.org/) power-system models (4-hour limit) | **5.9x** | 6.0x (7 models) | 8 / 7 |
| 47 Mittelmann LPs (HiPO paper protocol) | **2.5x** | 2.4x (38 models) | 40 / 38 |

Each figure is the geometric mean of per-model speed-ups against HiGHS 1.16.0, both with
HiPO. A run that does not end with a solved model counts at the time limit. Not every model
is faster; see [Benchmark details](#benchmark-details) and, for the method and every model,
[BENCHMARKS.md](BENCHMARKS.md).

- **Based on:** HiGHS 1.16.0, upstream release
  [`v1.16.0`](https://github.com/ERGO-Code/HiGHS/commit/f3f113d230429a8c0014b12ab0dd1a3847e58c55)
  (11 November 2026)
- **Changes:** one commit per speed-up, listed in [FORK.md](FORK.md)
- **Same API:** a drop-in replacement for `highspy`; results should match HiGHS within
  tolerances

TZ-HiGHS is the solver in TransitionZero's own tools:

- **[Conductor](https://github.com/transition-zero/tz-ps-conductor):** a desktop and web
  app for building and solving power-system models, with versioning and workflows
- **[Scenario Builder](https://builder.transitionzero.org/):** TransitionZero's web app
  for building and running power-system scenarios

## Status

TZ-HiGHS is a research prototype. We plan to maintain it for as long as it remains
significantly faster than upstream HiGHS, but community support is limited. We believe it
is at least as robust as upstream HiGHS, but we encourage you to check this on your own
models.

If you hit a problem, reproduce it with upstream HiGHS first. If upstream has it too,
report it to [HiGHS](https://github.com/ERGO-Code/HiGHS/issues). If only TZ-HiGHS does,
[open an issue here](https://github.com/transition-zero/TZ-HiGHS/issues) with the model
(or a public equivalent) and the solver log. See [CONTRIBUTING.md](CONTRIBUTING.md) for
what we can take on, including how to suggest a speed-up.

## Quick start

Wheels for Python 3.11 to 3.15 (including free-threaded 3.14t and 3.15t) on
Linux (x86-64, aarch64), macOS (x86-64, arm64) and Windows (x86-64) are attached
to each [GitHub Release](https://github.com/transition-zero/TZ-HiGHS/releases).
They are not published on PyPI.

```bash
pip uninstall highspy highspy-extras
pip install "tz-highspy[extras]" --find-links https://github.com/transition-zero/TZ-HiGHS/releases/expanded_assets/v1.0.0
```

The `[extras]` part installs `tz-highspy-extras`, which HiPO needs. `tz-highspy`
installs as `import highspy`, so linopy, PyPSA and other tools pick it up unchanged.
Do not install it alongside upstream `highspy`.

Most of the gains are in the interior point solver HiPO and in crossover:

```python
import highspy

h = highspy.Highs()
h.readModel("model.mps")
h.setOptionValue("solver", "hipo")
h.run()
```

To go back to upstream HiGHS:

```bash
pip uninstall tz-highspy tz-highspy-extras
pip install "highspy[extras]"
```

TZ-HiGHS adds one advanced option:

| Option | Default | Effect |
|---|---|---|
| `hipo_scaling_implied_bounds` | `true` | Treat a column as narrowly bounded for scaling when its rows pin it to a very small range, even if its own bounds are wide. Helps models with tiny-capacity clusters (such as some TIMES models); set it to `false` to scale as upstream HiGHS does |

### Command line

The `highs` executable is in the `tz-highs-…` archives attached to the same
release, for Linux (x86-64, aarch64), macOS (arm64) and Windows (x86-64). As in
upstream HiGHS, `-apache` in the name marks a build that includes HiPO and
therefore METIS, which is under the Apache 2.0 licence.

### Build from source

For other Python versions or platforms, you need a C++ compiler, CMake 3.15 or later and
Python 3.9 or later. The Python build compiles HiPO and OpenBLAS, so it takes several
minutes.

```bash
git clone https://github.com/transition-zero/TZ-HiGHS.git
cd TZ-HiGHS
pip install .
```

For the C++ library and the `highs` executable, build with CMake and `-DHIPO=ON`
as described in the [HiGHS documentation](https://ergo-code.github.io/HiGHS/).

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

## Benchmark details

- **How the runs were made.** The Mittelmann LPs and the Scenario Builder models were run
  on TZ-HiGHS 1.0.0, the Scenario Builder models in Scenario Builder's own runs with a
  4-hour limit. The PyPSA-Eur models come from earlier runs of our development branch.
- **Early stops.** A run that does not solve counts at the time limit even when it stopped
  early, which moves the first column of the table; the second column leaves those models
  out.
- **Models we did not develop on.** Some of the models were used during development. On
  the rest: 6.6x on the 9 PyPSA-Eur models, 5.8x on the 6 Scenario Builder models, and
  2.0x on the Mittelmann LPs (4.6x on those we did develop on).
- **Shifted geometric mean.** With the shifted geometric mean of wall time that
  Mittelmann's pages use, the three speed-ups are 4.5x, 5.5x and 2.2x;
  [BENCHMARKS.md](BENCHMARKS.md#method) explains the difference.

Some notable models:

| Model | HiGHS 1.16.0 | TZ-HiGHS |
|---|---|---|
| PyPSA-Eur, Central & Eastern Europe | wrong answer | 98 s |
| PyPSA-Eur, Europe, 75 regions | 62 min | 8.5 min |
| PyPSA-Eur, Balkans | 15 min | 113 s |
| Malaysia, grid regions, 2040 ([Scenario Builder](https://builder.transitionzero.org/)) | 2.3 hr | 111 s |

Open Energy Benchmark lists 27 of the 127 LPs it ran with HiPO (HiGHS 1.12.0) as
timeouts, most at a 24-hour limit. TZ-HiGHS solves 18 of them in under 75 minutes.
It's a different HiGHS version, machine and settings, so not a like-for-like
comparison, and the 27 are a mix of models we did and did not develop on; the details
are in [BENCHMARKS.md](BENCHMARKS.md#open-energy-benchmarks-hipo-timeouts).

Not everything is faster. TZ-HiGHS gives no answer on the PyPSA-Eur Nordic model, which
HiGHS 1.16.0 solves in 909 s. On the Mittelmann set five problems are slower (qap15
takes 2.4x as long, square41 1.5x, stormG2_1000 1.4x, L1_sixm1000obs 1.2x,
L1_sixm250obs 1.1x). Peak memory is about 1.2x HiGHS's on the Mittelmann problems both
solve.

## FAQs

> Why is it so fast?

* **Cheaper iterations.** Most of the gain is in HiPO's linear algebra: parallel
  factorisation, fast kernels for the tiny fronts in PyPSA-style models, faster solves
  and refinement, and a cost-based choice between augmented system and normal equations.
  Most of these changes leave the iterates unchanged (bit-identical on our netlib
  identity checks; see [FORK.md](FORK.md#how-we-measured)).
* **Fewer stalls.** The largest per-model gains come from robustness. On some energy
  models the interior point method can stall before crossover (see Open Energy Benchmark's
  [HiPO study](https://openenergybenchmark.org/blog/hipo_study)). TZ-HiGHS detects
  stagnation early, recovers, and hands its best point to crossover, so some timeouts
  become solves (see the Open Energy Benchmark timeouts under
  [Benchmark details](#benchmark-details)).

## Licence

MIT, as HiGHS. See [LICENSE.txt](LICENSE.txt) and
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md).

HiGHS is developed by the [HiGHS team](https://highs.dev). TZ-HiGHS adds only
the patches listed in [FORK.md](FORK.md); see the upstream repository for HiGHS
itself, its documentation and how to cite it.

## Credit

TZ-HiGHS is a small set of patches on top of [HiGHS](https://highs.dev), and all of it
rests on their work. HiGHS was created at the University of Edinburgh by Julian Hall,
Ivet Galabova, Qi Huangfu, Leona Gottwald and Michael Feldmeier, with many contributors.
Most of our changes are in HiPO, the HiGHS interior point solver by Filippo Zanetti and
Jacek Gondzio, and in IPX and basiclu by Lukas Schork. Thank you for building them and
releasing them as open source.

We also build on [METIS](https://github.com/KarypisLab/METIS) (George Karypis, University
of Minnesota), which our fork parallelises, and on AMD (Patrick Amestoy, Timothy Davis
and Iain Duff) for fill-reducing orderings. Benchmark problems come from
[Hans Mittelmann's LP benchmarks](https://plato.asu.edu/bench.html).

Many of the energy models we developed on come from
[Open Energy Benchmark](https://openenergybenchmark.org), an open benchmark of LP and MILP
solvers on energy-planning models. It is built by
[Open Energy Transition](https://openenergytransition.org) with funding from Breakthrough
Energy, and its code is at
[open-energy-transition/solver-benchmark](https://github.com/open-energy-transition/solver-benchmark).

TZ-HiGHS was built by Joe O'Connor, Head of AI at TransitionZero, using an AI research
harness: agents proposed and tested changes, and every change kept is one reviewable
commit with its tests and measurements in [FORK.md](FORK.md).
