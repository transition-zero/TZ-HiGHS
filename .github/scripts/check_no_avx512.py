#!/usr/bin/env python3
"""Fail if the native libraries in the given wheels contain AVX-512 code.

The tz-highspy-extras wheels must run on any x86-64 CPU with AVX2. OpenBLAS's
DYNAMIC_ARCH CMake build can compile its ZEN kernels with AVX-512 when the
build machine has it, and such a library dies with an illegal instruction on
AMD Zen 1-3 CPUs (see cmake/FindHipoDeps.cmake). This script disassembles
every .dll / .pyd / .so in each wheel and looks for AVX-512 registers, opmask
use and AVX-512-only mnemonics.

Usage: check_no_avx512.py WHEEL_OR_LIBRARY [...]
Exit status: 0 if none found, 1 if any found, 2 on a setup error.
"""

import os
import re
import shutil
import subprocess
import sys
import tempfile
import zipfile

LIB_SUFFIXES = (".dll", ".pyd", ".so")

# Operands: zmm registers, xmm/ymm 16-31 (EVEX-only), opmask registers.
_OPERANDS = r"zmm\d+|[xy]mm(?:1[6-9]|2\d|3[01])|\{%?k[1-7]\}|%?\bk[0-7]\b"
# Mnemonics that exist only in AVX-512 (any operand width).
_MNEMONICS = (
    r"vmovdq[au](?:8|16|32|64)|vpternlog[dq]|vperm[it]2\w+|vpcompress\w|"
    r"vpexpand\w|vcompressp[sd]|vexpandp[sd]|"
    r"v(?:broadcast|extract|insert)[if](?:32x[48]|64x[24])|"
    r"vshuf[if](?:32x4|64x2)|valign[dq]|vpro[lr]v?[dq]|vpsravq|vpsraq|"
    r"vpabsq|vp(?:max|min)[su]q|vpmullq|vpmov(?:s|us)?(?:qb|qw|qd|db|dw|wb)|"
    r"vpmov[bwdq]2m|vpmovm2[bwdq]|vpbroadcastm\w+|vrcp14\w+|vrsqrt14\w+|"
    r"vscalef\w+|vgetexp\w+|vgetmant\w+|vrndscale\w+|vfixupimm\w+|"
    r"vrange\w+|vreduce\w+|vfpclass\w+|vpconflict[dq]|vplzcnt[dq]|"
    r"vpopcnt[bwdq]|vdbpsadbw|vpmultishiftqb|vcvtu\w+|vcvtt?p[sd]2u\w+|"
    r"vcvtt?p[sd]2qq|vcvtqq2\w+|vcvtt?s[sd]2usi|"
    r"k(?:mov|and|andn|or|xor|xnor|not|test|ortest|shift[lr]|unpck|add)[bwdq]\w*"
)
_AVX512 = re.compile(
    r"(?<![\w.])(?:" + _MNEMONICS + r")\b|(?<![\w])(?:" + _OPERANDS + r")"
)


def find_objdump():
    for name in ("llvm-objdump", "objdump"):
        path = shutil.which(name)
        if path:
            return path
    # The LLVM that GitHub's Windows images ship is not always on PATH
    for base in (os.environ.get("ProgramFiles", ""), r"C:\Program Files"):
        path = os.path.join(base, "LLVM", "bin", "llvm-objdump.exe")
        if base and os.path.isfile(path):
            return path
    return None


def scan(objdump, lib):
    """Return (count, examples) of AVX-512 instruction lines in lib."""
    proc = subprocess.run(
        [objdump, "-d", "--no-show-raw-insn", lib],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(f"{objdump} failed on {lib}: {proc.stderr.strip()}")
    count, examples = 0, []
    for line in proc.stdout.splitlines():
        # instruction lines look like "  1800012a0: 	vmovhpd	..."
        head, sep, insn = line.partition(":")
        if not sep or not head.strip() or " " in head.strip():
            continue
        # drop symbol annotations and comments, which can name anything
        insn = re.sub(r"<[^>]*>", "", insn.split("#", 1)[0])
        if _AVX512.search(insn):
            count += 1
            if len(examples) < 5:
                examples.append(line.strip())
    return count, examples


def libraries(path, tmp):
    if not path.endswith(".whl"):
        return [(path, path)]
    out = []
    with zipfile.ZipFile(path) as wheel:
        for name in wheel.namelist():
            if name.lower().endswith(LIB_SUFFIXES) or ".so." in name:
                out.append((f"{os.path.basename(path)}:{name}",
                            wheel.extract(name, tmp)))
    return out


def main(argv):
    if not argv:
        print(__doc__)
        return 2
    objdump = find_objdump()
    if objdump is None:
        print("error: neither llvm-objdump nor objdump found", file=sys.stderr)
        return 2
    print(f"using {objdump}")
    failed, checked = False, 0
    with tempfile.TemporaryDirectory() as tmp:
        for arg in argv:
            libs = libraries(arg, tmp)
            if not libs:
                print(f"error: no native library in {arg}", file=sys.stderr)
                return 2
            for label, lib in libs:
                try:
                    count, examples = scan(objdump, lib)
                except RuntimeError as err:
                    print(f"error: {err}", file=sys.stderr)
                    return 2
                checked += 1
                print(f"{label}: {count} AVX-512 instructions")
                for ex in examples:
                    print(f"    {ex}")
                failed |= count > 0
    if failed:
        print("FAIL: AVX-512 code would crash on CPUs without AVX-512 "
              "(e.g. AMD Zen 1-3)", file=sys.stderr)
        return 1
    print(f"OK: {checked} libraries, no AVX-512")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
