#!/usr/bin/env python3
"""Builds ucl_x360.dll: fetches Xenia Canary at the pinned revision, applies patches/ and builds it
with UCL's entry point. Windows only; see README.md for the tools it needs.

    python cores/x360/build.py [--work <folder>] [--out <folder>] [--prepare-only]
"""

import argparse
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent


def run(*args, cwd=None):
    print("+", *args, flush=True)
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def pins():
    lines = (HERE / "pins.env").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def submodules(tree):
    """Every submodule but those only other systems need."""
    paths = re.findall(r"^\s*path = (.+)$", (tree / ".gitmodules").read_text(encoding="utf-8"), re.M)
    return [p for p in paths if not p.endswith("xbyak_aarch64")]


def prepare(tree):
    """A clean checkout of the pinned revision with the patches on top."""
    pin = pins()
    rev = pin["XENIA_REV"]
    if not (tree / ".git").exists():
        tree.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", cwd=tree)
        run("git", "config", "core.autocrlf", "false", cwd=tree)
        run("git", "remote", "add", "origin", pin["XENIA_URL"], cwd=tree)
    if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"], cwd=tree, stderr=subprocess.DEVNULL).returncode:
        run("git", "fetch", "-q", "--depth", "1", "origin", rev, cwd=tree)
    run("git", "checkout", "-q", "--force", rev, cwd=tree)
    run("git", "submodule", "update", "--init", "--depth", "1", "--jobs", "8", *submodules(tree), cwd=tree)
    for patch in sorted((HERE / "patches").glob("*.patch")):
        run("git", "apply", "--whitespace=nowarn", patch, cwd=tree)
    return rev


def write_version(build, rev):
    """What Xenia's own build script would write."""
    text = (
        "#ifndef GENERATED_VERSION_H_\n#define GENERATED_VERSION_H_\n"
        '#define XE_BUILD_BRANCH "ucl"\n'
        f'#define XE_BUILD_COMMIT "{rev}"\n#define XE_BUILD_COMMIT_SHORT "{rev[:9]}"\n'
        "#define XE_BUILD_DATE __DATE__\n#endif\n"
    )
    build.mkdir(parents=True, exist_ok=True)
    path = build / "version.h"
    if not path.exists() or path.read_text(encoding="utf-8") != text:
        path.write_text(text, encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, default=ROOT / "target" / "cores" / "x360")
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "cores" / "out")
    parser.add_argument("--prepare-only", action="store_true", help="fetch and patch the sources, build nothing")
    args = parser.parse_args()
    tree, build, out = args.work.resolve() / "src", args.work.resolve() / "build", args.out.resolve()

    rev = prepare(tree)
    if args.prepare_only:
        return 0
    if sys.platform != "win32":
        print("ucl_x360.dll can only be built on Windows", file=sys.stderr)
        return 2
    write_version(build, rev)
    configure = [f"-DUCL_CORE_DIR={HERE.as_posix()}"]
    if shutil.which("sccache"):
        configure += ["-DCMAKE_C_COMPILER_LAUNCHER=sccache", "-DCMAKE_CXX_COMPILER_LAUNCHER=sccache"]
    run("cmake", "-S", tree, "-B", build, "-G", "Ninja Multi-Config", *configure)
    run("cmake", "--build", build, "--config", "Release", "--target", "ucl_x360", "--parallel", str(os.cpu_count()))
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build / "bin" / "Windows" / "Release" / "ucl_x360.dll", out)
    shutil.copy2(tree / "LICENSE", out / "ucl_x360.LICENSE.txt")
    print(f"built {out / 'ucl_x360.dll'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
