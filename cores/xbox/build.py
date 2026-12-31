#!/usr/bin/env python3
"""Builds ucl_xbox.dll: fetches hakuX and its libraries at the pinned revisions, applies patches/ and
builds them with mingw-w64 behind UCL's entry point. See README.md for the tools it needs.

    python3 cores/xbox/build.py [--work <folder>] [--out <folder>] [--prepare-only | --host]
"""

import argparse
import os
import shutil
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
# Where each library goes, as CMakeLists.txt expects them.
LIBRARIES = {
    "GLSLANG": "glslang",
    "SPIRV_REFLECT": "spirv_reflect",
    "VMA": "vma",
    "VOLK": "volk",
    "VSH_CPU": "subprojects/nv2a_vsh_cpu",
    "VULKAN": "vulkan",
}


def run(*args, cwd=None, env=None):
    print("+", *args, flush=True)
    subprocess.run([str(a) for a in args], cwd=cwd, check=True, env=env)


def pins():
    lines = (HERE / "pins.env").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def checkout(tree, url, rev, only=()):
    """A clean checkout of the revision; `only`: these folders of it."""
    if not (tree / ".git").exists():
        tree.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", cwd=tree)
        run("git", "config", "core.autocrlf", "false", cwd=tree)
        run("git", "remote", "add", "origin", url, cwd=tree)
    if only:
        run("git", "sparse-checkout", "set", *only, cwd=tree)
    if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"], cwd=tree, stderr=subprocess.DEVNULL).returncode:
        run("git", "fetch", "-q", "--depth", "1", *(["--filter=blob:none"] if only else []), "origin", rev, cwd=tree)
    run("git", "checkout", "-q", "--force", rev, cwd=tree)


def prepare(work):
    pin = pins()
    for name, folder in LIBRARIES.items():
        checkout(work / "deps" / folder, pin[name + "_URL"], pin[name + "_REV"])
    tree = work / "src"
    checkout(tree, pin["HAKUX_URL"], pin["HAKUX_REV"], only=("core", "ps5/src"))
    for patch in sorted((HERE / "patches").glob("*.patch")):
        run("git", "apply", "--whitespace=nowarn", patch, cwd=tree)
    return pin["HAKUX_REV"]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--work", type=Path, default=ROOT / "target" / "cores" / "xbox")
    parser.add_argument("--out", type=Path, default=ROOT / "target" / "cores" / "out")
    parser.add_argument("--prepare-only", action="store_true", help="fetch and patch the sources, build nothing")
    parser.add_argument("--host", action="store_true", help="build test/run.c for this Linux instead, for the tests")
    parser.add_argument("--ps5", action="store_true", help="for Wine on a PlayStation 5, with its pages of 16 KiB")
    args = parser.parse_args()
    work, out = args.work.resolve(), args.out.resolve()

    rev = prepare(work)
    if args.prepare_only:
        return 0
    target = "x86_64-unknown-linux-gnu" if args.host else "x86_64-pc-windows-gnu"
    cargo = dict(os.environ, CARGO_TARGET_DIR=str(work / "cargo"))
    run("cargo", "build", "--release", "--locked", "--target", target, cwd=HERE / "cpu", env=cargo)
    build = work / ("build" + ("-host" if args.host else "") + ("-ps5" if args.ps5 else ""))
    configure = [
        "-DCMAKE_BUILD_TYPE=Release",
        f"-DHAKUX_DIR={(work / 'src' / 'core').as_posix()}",
        f"-DHAKUX_DEPS={(work / 'deps').as_posix()}",
        f"-DHAKUX_REV={rev[:9]}",
        f"-DUCL_XBOX_CPU={(work / 'cargo' / target / 'release' / 'libucl_xbox_cpu.a').as_posix()}",
    ]
    if args.ps5:
        configure.append("-DUCL_XBOX_PS5=ON")
    if not args.host and sys.platform != "win32":
        configure.append(f"-DCMAKE_TOOLCHAIN_FILE={(HERE / 'win' / 'mingw.cmake').as_posix()}")
    run("cmake", "-S", HERE, "-B", build, "-G", "Ninja", *configure)
    targets = ["xbox_run", "kernel_test"] if args.host else ["ucl_xbox", "xbox_run", "kernel_test"]
    run("cmake", "--build", build, "--target", *targets, "--parallel", str(os.cpu_count()))
    if args.host:
        print(f"built {build / 'xbox_run'}")
        return 0
    out.mkdir(parents=True, exist_ok=True)
    shutil.copy2(build / "ucl_xbox.dll", out)
    licences = out / "ucl_xbox.licenses"
    shutil.copytree(work / "src" / "core" / "licenses", licences, dirs_exist_ok=True)
    for name in ("LICENSE", "COPYING"):
        shutil.copy2(work / "src" / "core" / name, licences / f"hakuX.{name}.txt")
    print(f"built {out / 'ucl_xbox.dll'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
