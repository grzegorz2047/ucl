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


# Changed by both Xenia Canary and its netplay branch in the same place. The branch has all of the former.
NETPLAY_OWN = "src/xenia/kernel/xam/xam_net.cc"
# Of third_party, what only builds or tests it.
NOT_IN_THE_DLL = {"binutils", "catch", "clang-format", "cpplint", "renderdoc"}


def run(*args, cwd=None):
    print("+", *args, flush=True)
    subprocess.run([str(a) for a in args], cwd=cwd, check=True)


def git(tree, *args, **kwargs):
    """What git prints."""
    return subprocess.run(["git", *args], cwd=tree, check=True, stdout=subprocess.PIPE, **kwargs).stdout


def pins():
    lines = (HERE / "pins.env").read_text(encoding="utf-8").splitlines()
    return dict(line.split("=", 1) for line in lines if "=" in line and not line.startswith("#"))


def submodules(tree):
    """Every submodule but those only other systems need."""
    paths = re.findall(r"^\s*path = (.+)$", (tree / ".gitmodules").read_text(encoding="utf-8"), re.M)
    return [p for p in paths if not p.endswith(("xbyak_aarch64", "wolfssl"))]


def fetch(tree, url, rev):
    if subprocess.run(["git", "cat-file", "-e", rev + "^{commit}"], cwd=tree, stderr=subprocess.DEVNULL).returncode:
        run("git", "fetch", "-q", "--depth", "1", url, rev, cwd=tree)


def netplay(tree, pin):
    """The commit that has both the pinned revision and the netplay branch."""
    rev, branch, base = pin["XENIA_REV"], pin["NETPLAY_REV"], pin["NETPLAY_BASE"]
    fetch(tree, pin["XENIA_URL"], base)
    fetch(tree, pin["NETPLAY_URL"], branch)
    change = git(tree, "diff", "--binary", "--full-index", base, branch, "--", ".", ":!" + NETPLAY_OWN)
    print("+ the change from", base[:9], "to", branch[:9], flush=True)
    git(tree, "read-tree", rev)
    git(tree, "apply", "--cached", "--3way", "--whitespace=nowarn", input=change, stderr=subprocess.DEVNULL)
    blob = git(tree, "rev-parse", f"{branch}:{NETPLAY_OWN}").decode().strip()
    git(tree, "update-index", "--cacheinfo", f"100644,{blob},{NETPLAY_OWN}")
    whole = git(tree, "write-tree").decode().strip()
    who = ("-c", "user.name=build.py", "-c", "user.email=build.py")
    return git(tree, *who, "commit-tree", whole, "-p", rev, "-m", "Xenia Canary with netplay").decode().strip()


def prepare(tree):
    """A clean checkout of the pinned revisions with the patches on top."""
    pin = pins()
    rev = pin["XENIA_REV"]
    if not (tree / ".git").exists():
        tree.mkdir(parents=True, exist_ok=True)
        run("git", "init", "-q", cwd=tree)
        run("git", "config", "core.autocrlf", "false", cwd=tree)
        run("git", "remote", "add", "origin", pin["XENIA_URL"], cwd=tree)
    fetch(tree, pin["XENIA_URL"], rev)
    run("git", "checkout", "-q", "--force", netplay(tree, pin), cwd=tree)
    run("git", "clean", "-q", "-f", "-d", "src", cwd=tree)  # files that a patch added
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


def licences(tree):
    """Xenia's licence and those of the libraries in it, for the copies of the DLL."""
    files = [tree / "LICENSE"]
    for folder in sorted((tree / "third_party").iterdir()):
        if folder.name not in NOT_IN_THE_DLL:
            files += sorted(
                path
                for path in (*folder.glob("*"), *folder.glob("*/*"))
                if re.match(r"(licen[sc]e|copying|copyright|notice)", path.name, re.I)
                and path.suffix.lower() in ("", ".txt", ".md", ".lib", ".1")
                and path.is_file()
            )
    return "\n".join(
        f"{'=' * 80}\n{path.relative_to(tree).as_posix()}\n{'=' * 80}\n"
        + path.read_text(encoding="utf-8", errors="replace").strip()
        + "\n"
        for path in files
    )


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
    (out / "ucl_x360.LICENSE.txt").write_text(licences(tree), encoding="utf-8")
    print(f"built {out / 'ucl_x360.dll'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
