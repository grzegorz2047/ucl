#!/usr/bin/env python3
"""Runs the title of title.s in the core and checks what it says and shows.

    python3 title_test.py <xbox_run> <folder with its default.xbe> [<folder for the data, new>]

`--ucl <ucl.exe>` in place of xbox_run runs it as a user does, with the core in UCL_CORES_DIR.
On Linux, `--make` only builds default.xbe in the folder (needs binutils).
"""

import os
import re
import struct
import subprocess
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
LINES = 10  # that the title says


def make(folder):
    folder.mkdir(parents=True, exist_ok=True)
    thing = folder / "title.o"
    subprocess.run(["as", "--32", HERE / "title.s", "-o", thing], check=True)
    link = ["ld", "-m", "elf_i386", "-e", "0", "-Ttext", "0x10000", "--oformat", "binary"]
    subprocess.run([*link, thing, "-o", folder / "default.xbe"], check=True)
    thing.unlink()


def pixels(path):
    """The rows of a PNG as native/run/capture.c writes them: RGB, no filter."""
    data, at, packed = path.read_bytes(), 8, b""
    while at < len(data):
        length, kind = struct.unpack_from(">I4s", data, at)
        body = data[at + 8 : at + 8 + length]
        if kind == b"IHDR":
            width, height = struct.unpack_from(">II", body)
        elif kind == b"IDAT":
            packed += body
        at += length + 12
    raw = zlib.decompress(packed)
    row = 1 + width * 3
    return width, height, lambda x, y: tuple(raw[y * row + 1 + x * 3 : y * row + 4 + x * 3])


def expected(x, y):
    return (x >> 2, y >> 1, 0x80 if (x ^ y) & 32 else 0)


def main():
    if sys.argv[1] == "--make":
        make(Path(sys.argv[2]))
        return 0
    ucl = sys.argv[1] == "--ucl"
    args = sys.argv[1 + ucl :]
    program, title = Path(args[0]).resolve(), Path(args[1]).resolve() / "default.xbe"
    data = Path(args[2] if len(args) > 2 else "xbox-title-test").resolve()
    data.mkdir(parents=True)
    if ucl:
        command, own = [program, "run", title], data / "XBOX-55434C01"
    else:
        command, own = [program, title, data / "data", "1000", "1"], data / "data"
    environment = dict(os.environ, UCL_DATA_ROOT=str(data))
    result = subprocess.run(command, cwd=data, timeout=120, env=environment).returncode
    log = (own / "logs" / "hakux.log").read_text(encoding="utf-8", errors="replace")
    said = re.findall(r"hakuX-native-dbg: title: (.*)", log)
    wrong = [f"it ended with {result}"] if result else []
    if len(said) != LINES:
        wrong.append(f"it said {len(said)} lines, not {LINES}")
    for line in said:
        for got, want in re.findall(r"(\w+)(?: bytes)? \((\w+)\)", line):
            if got != want:
                wrong.append(line)
        over = re.search(r"in (\d+) ms \(over (\d+)\)", line)
        if over and int(over[1]) < int(over[2]):
            wrong.append(line)
    saved = own / ("pls" if ucl else "saves") / "Partition1" / "UCLTEST.TXT"
    if not saved.exists() or saved.read_bytes() != b"saved" + 4096 * b"b" + b"aaaaa":
        wrong.append(f"{saved} is not there or not what was saved")
    picture = data / "frames" / "f1.png"
    if ucl:
        said_ucl = (own / "logs" / "ucl.log").read_text(encoding="utf-8", errors="replace")
        frames = re.search(r"ended with 0 after (\d+) frames", said_ucl)
        # A title that draws in memory, without flips, is shown every 100 ms: about 10 times.
        if not frames or int(frames[1]) < 8 or "can't be presented" in log:
            wrong.append("UCL's window did not show the pictures")
        print(said_ucl)
    elif picture.exists():
        width, height, pixel = pixels(picture)
        # The lower half: the title has not reached it with its white bar yet.
        for x, y in ((0, 479), (639, 479), (100, 300), (333, 444), (500, 401)):
            if (width, height) != (640, 480) or max(abs(a - b) for a, b in zip(pixel(x, y), expected(x, y))) > 1:
                wrong.append(f"the picture is {pixel(x, y)} at {x}, {y}, not {expected(x, y)}")
    else:
        wrong.append("there is no picture")
    print("\n".join(said))
    if wrong:
        print(log[-20000:])
        print("\n".join("WRONG: " + line for line in wrong))
        return 1
    print("all as it should be")
    return 0


if __name__ == "__main__":
    sys.exit(main())
