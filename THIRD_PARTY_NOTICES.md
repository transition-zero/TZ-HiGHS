# Third Party Licenses and Acknowledgements

The majority of the HiGHS source code is available under the [MIT license](https://opensource.org/license/MIT).

Code in the `/extern` directory was originally developed by third-parties and is
licensed under additional licenses.

## amd

The source code in `/extern/amd` is distributed under the [BSD-3 license](https://opensource.org/license/bsd-3-clause)
at `/extern/amd/License.txt`.

It was originally developed by Timothy Davis.

The upstream source code is available at:

 * https://github.com/DrTimothyAldenDavis/SuiteSparse

To avoid compiling this code into HiGHS, use `-DHIPO=OFF` (the default value).

TZ-HiGHS modifies AMD to parallelise its long inner scans: `amd.h` and `amd_2.c`
are changed, and `amd_team.cpp` and `amd_team.h` are added. Each of these files
says so in its header.

## cli

The source code in `/extern/CLI11.hpp` is distributed under a license stated in the source code. Although the license is not named, the text appears to correspond to the [BSD-3 license](https://opensource.org/license/bsd-3-clause).

The upstream source code is available at:

* https://github.com/CLIUtils/CLI11

CLI11 is only used to parse command line input for the HiGHS executable, so does not affect the license status of the HiGHS library or language interfaces to it.

## metis

The source code in `/extern/metis` is distributed under the [Apache 2.0 license](https://opensource.org/license/apache-2-0)
at `/extern/metis/LICENSE.txt`.

It was originally developed by George Karypis.

The upstream source code is available at:

 * https://github.com/KarypisLab/METIS
 * https://github.com/KarypisLab/GKlib

To avoid compiling this code into HiGHS, use `-DHIPO=OFF` (the default value).

TZ-HiGHS modifies METIS to parallelise coarsening: `libmetis/coarsen.c`,
`libmetis/options.c`, `libmetis/proto.h` and `libmetis/struct.h` are changed,
and `libmetis/parallel.cpp` is added. Each of these files says so in its header.

## openblas

OpenBLAS is not in this repository. With `-DBUILD_OPENBLAS=ON` the build
downloads OpenBLAS 0.3.30 from https://github.com/OpenMathLib/OpenBLAS and links
it into the library (BLAS only: LAPACK is not built). The `tz-highspy-extras`
wheels for Linux and Windows and the Linux and Windows CLI archives include it.
It is distributed under the [BSD-3 license](https://opensource.org/license/bsd-3-clause),
copied at `/extern/openblas/LICENSE`.

The upstream source code is available at:

 * https://github.com/OpenMathLib/OpenBLAS

## pdqsort

The source code in `/extern/pdqsort` is distributed under the [zlib license](https://opensource.org/license/zlib)
at `/extern/pdqsort/license.txt`.

It was originally developed by Orson Peters.

The upstream source code is available at:

 * https://github.com/orlp/pdqsort

## rcm

The source code in `/extern/rcm` is distributed under the [MIT license](https://opensource.org/license/MIT)
at `/extern/rcm/LICENSE`.

It was originally developed by Alan George, Joseph Liu, and John Burkardt.

The upstream source code is available at:

 * https://people.sc.fsu.edu/~jburkardt/cpp_src/rcm/rcm.html

To avoid compiling this code into HiGHS, use `-DHIPO=OFF` (the default value).

## zstr

The source code in `/extern/zstr` is distributed under the [MIT license](https://opensource.org/license/MIT)
at `/extern/zstr/LICENSE`.

It was originally developed by Matei David.

The upstream source code is available at:

 * https://github.com/mateidavid/zstr

## Licence texts in the binaries

The wheels and the CLI and library archives carry the full text of each licence
that applies to the code they contain: `LICENSE.txt`, `NOTICE` and this file,
with the third-party licences in `third_party/`. In a wheel they are in
`.dist-info/licenses`; in the archives, in `share/doc/HIGHS`.
