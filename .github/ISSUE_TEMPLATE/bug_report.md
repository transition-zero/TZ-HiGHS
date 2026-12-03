---
name: Bug report
about: Report a problem that TZ-HiGHS has and upstream HiGHS does not
---

Please reproduce the problem with upstream HiGHS first. If upstream has it too,
report it to [HiGHS](https://github.com/ERGO-Code/HiGHS/issues) instead. See
[CONTRIBUTING.md](https://github.com/transition-zero/TZ-HiGHS/blob/release/series/CONTRIBUTING.md).

**TZ-HiGHS version**
The first line of the log (`Running HiGHS ... (TZ-HiGHS ...)`) or `highspy.Highs().version()`.

**Upstream HiGHS on the same model**
Version, and the status and objective it reports.

**Solver and options**
For example `solver=hipo`, `run_crossover=choose`, thread count, and any other options you set.

**Platform**
Operating system, CPU, Python version, and whether you installed a release wheel or built from source.

**What did you do?**
The model (or a public model that shows the same problem) and the steps to reproduce.

**What did you expect to see?**

**What did you see instead?**
Please attach the full solver log.
