---
name: Speed-up idea
about: Suggest a way to make TZ-HiGHS faster
labels: speedup-idea
---

Speed-ups are merged only through our benchmark harness, which tests each change
on a large set of models before it is kept, so please describe the idea here
rather than opening a pull request. Community support is limited, so we may not
reply to every idea. See
[CONTRIBUTING.md](https://github.com/transition-zero/TZ-HiGHS/blob/release/series/CONTRIBUTING.md).

Changes that would help HiGHS in general are better proposed to
[upstream HiGHS](https://github.com/ERGO-Code/HiGHS/issues).

**What is slow?**
The model type, solver and options, and where the time goes (for example, a log
excerpt showing factorisation, crossover or a stall).

**The idea**
What you would change, and why you expect it to help.

**Public models that show it, if any.**

**Evidence, if you have it.**
Before and after times, hardware and thread counts, and whether results change.
