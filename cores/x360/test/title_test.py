#!/usr/bin/env python3
"""Runs the title of title.s in UCL with ucl_x360.dll and checks what it says.

    python3 title_test.py <ucl.exe> <folder with its default.xex> [<folder for the data, new>]

The core is the one in UCL_CORES_DIR. UCL_TEST_WARP=1 draws without a GPU.
On Linux, `--make` in place of ucl.exe only builds default.xex in the folder (needs
binutils-powerpc-linux-gnu).
"""

import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINES = 10  # that the title says


def make(folder):
    folder.mkdir(parents=True, exist_ok=True)
    thing = folder / "title.o"
    subprocess.run(["powerpc-linux-gnu-as", HERE / "title.s", "-o", thing], check=True)
    link = ["powerpc-linux-gnu-ld", "-e", "0", "-Ttext", "0x81FF0000", "--oformat", "binary"]
    subprocess.run([*link, thing, "-o", folder / "default.xex"], check=True)
    thing.unlink()


def main():
    if sys.argv[1] == "--make":
        make(Path(sys.argv[2]))
        return 0
    ucl, title = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve() / "default.xex"
    data = Path(sys.argv[3] if len(sys.argv) > 3 else "x360-title-test").resolve()
    own = data / "X360-55434C02"
    own.mkdir(parents=True)
    if os.environ.get("UCL_TEST_WARP"):
        (own / "xenia-canary.config.toml").write_text("[D3D12]\nd3d12_adapter = -2\n")
    environment = dict(os.environ, UCL_DATA_ROOT=str(data))
    wrong = []
    try:
        result = subprocess.run([ucl, "run", title], cwd=data, timeout=120, env=environment).returncode
        if result:
            wrong.append(f"it ended with {result}")
    except subprocess.TimeoutExpired:
        wrong.append("it did not end")
    logs = {}
    for name in ("ucl", "xenia"):
        path = own / "logs" / f"{name}.log"
        logs[name] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    said = re.findall(r"\(DbgPrint\) title: (.*)", logs["xenia"])
    if len(said) != LINES:
        wrong.append(f"it said {len(said)} lines, not {LINES}")
    for line in said:
        for got, want in re.findall(r"(\w+)(?: bytes)? \((\w+)\)", line):
            if got != want:
                wrong.append(line)
        over = re.search(r"in (\d+) ms \(over (\d+)\)", line)
        if over and int(over[1]) < int(over[2]):
            wrong.append(line)
    frames = re.search(r"ended with 0 after (\d+) frames", logs["ucl"])
    if not frames or int(frames[1]) != 60:
        wrong.append("UCL did not count its 60 frames")
    print("\n".join(said))
    if wrong:
        print(logs["ucl"])
        print(logs["xenia"][-40000:])
        print("\n".join("WRONG: " + line for line in wrong))
        return 1
    print("all as it should be")
    return 0


if __name__ == "__main__":
    sys.exit(main())
