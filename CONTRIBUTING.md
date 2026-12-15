# Contributing to TZ-HiGHS

TZ-HiGHS is an independent fork of [HiGHS](https://github.com/ERGO-Code/HiGHS),
kept as upstream HiGHS plus a series of patches listed in [FORK.md](FORK.md).
This file covers the fork only. For HiGHS itself, see the
[HiGHS contributing guide](https://github.com/ERGO-Code/HiGHS/blob/master/CONTRIBUTING.md).

## Project status

TZ-HiGHS is a research prototype. We plan to maintain it for as long as it remains
significantly faster than upstream HiGHS, but we don't have the resources to give
issues and pull requests much attention, so community support is limited. We
believe it is at least as robust as upstream HiGHS, but we encourage you to check
this on your own models.

## Code of Conduct

Everyone taking part in this project is expected to follow the
[Code of Conduct](CODE_OF_CONDUCT.md).

## Where to report a problem

Please reproduce the problem with upstream HiGHS first.

- **Upstream has it too:** it is a HiGHS problem. Report it to
  [HiGHS](https://github.com/ERGO-Code/HiGHS/issues), not here.
- **Only TZ-HiGHS has it:** [open an issue here](https://github.com/transition-zero/TZ-HiGHS/issues).

Please do not report TZ-HiGHS problems to the HiGHS team.

A useful issue includes:

- the TZ-HiGHS version (`highspy.Highs().version()` or the first line of the log)
- the model, or a public model that shows the same problem
- the full solver log and the options you set
- your platform, Python version and thread count
- for wrong answers, the objective or status from upstream HiGHS on the same model

## Speed-up ideas

Please raise speed-up ideas as issues, using the
[speed-up idea template](https://github.com/transition-zero/TZ-HiGHS/issues/new?template=speedup_idea.md),
which tags them `speedup-idea`. Speed-ups are merged only through our benchmark
harness, which tests each change on a large set of models before it is kept, so we
do not accept speed-ups as pull requests. Public models that show the idea help most.

## Pull requests

Pull requests are for changes other than speed-ups, such as bug fixes. Please open
an issue first, so we can agree the change.

The fork is rebased onto upstream HiGHS regularly, with one commit per change.
So that a change can be carried through rebases and offered upstream:

- keep each pull request to one change, with a message that says what it does
- add or update tests in `check/`
- follow the existing style (`clang-format`, as in upstream HiGHS)

Changes that would help HiGHS in general are better made upstream. We may port a
general fix here and suggest it to HiGHS as well.

## Licence

TZ-HiGHS is under the MIT licence, like HiGHS. By contributing, you agree that
your contribution is licensed under the same terms. See [LICENSE.txt](LICENSE.txt)
and [NOTICE](NOTICE).
