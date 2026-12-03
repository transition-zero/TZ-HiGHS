# Security policy

## Reporting a vulnerability

Do not open a public issue or a discussion for a security problem. Use GitHub private
vulnerability reporting instead:
[**Report a vulnerability**](https://github.com/transition-zero/TZ-HiGHS/security/advisories/new),
which is also the button on the repository's **Security** tab. The report stays private
between you and the maintainers until we publish an advisory, and we take no report by
email.

Tell us what you found, which version or commit you found it on, and how to reproduce it.
A model file or a short script that shows the problem helps most.

We aim to acknowledge a report in three working days, and to tell you what we plan to do
in ten. We will keep you up to date in that private thread while we work on a fix. We will
credit you in the advisory unless you would rather we did not.

## Supported versions

A fix goes to `release/series`, and only the next release carries it. We publish no fix
for an older release.

## Scope

TZ-HiGHS is a library, a command-line solver and a Python package. It reads model files
(MPS, LP and their gzipped forms), options files and solution files that a user supplies,
and links third-party code (METIS, AMD, OpenBLAS and others, see
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)). Each of those is in scope.

Reports we particularly want:

- A model, options or solution file whose reading writes outside the memory it owns,
  reads memory it should not, or runs code.
- A file or an API call that makes the library write to a path the caller did not give.
- A release wheel or archive that contains something other than what this repository
  builds.
- A vulnerability in a bundled library that TZ-HiGHS is exposed to through the way it
  calls that library.

## What is not a vulnerability

A wrong optimisation result, a solve that does not finish, or memory and time that grow
with the size of a model are bugs, not vulnerabilities. Report them as normal issues, so
we can fix them in the open.

## Problems in upstream HiGHS

TZ-HiGHS is a fork of [HiGHS](https://github.com/ERGO-Code/HiGHS). If the problem is also
in upstream HiGHS, please report it to the HiGHS team as well, following
[their security policy](https://github.com/ERGO-Code/HiGHS/security/policy). We will tell
them about problems we find that affect upstream.
