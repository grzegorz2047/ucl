#!/usr/bin/env python3
"""Runs the titles of title.s in UCL with ucl_x360.dll and checks what they say.

    python3 title_test.py <ucl.exe> <folder that --make wrote> [<folder for the data, new>]

The core is the one in UCL_CORES_DIR. UCL_TEST_WARP=1 draws without a GPU.
On Linux, `--make` in place of ucl.exe only builds them in the folder (needs
binutils-powerpc-linux-gnu).
"""

import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
# The folder, title ID, lines that it says and symbols of each.
TITLES = [("plain", "55434C02", 10, []), ("user", "55434C03", 11, ["--defsym", "USER_MODE=1"])]
# The second is also drawn with everything that UCL can do to a picture.
PICTURE = {"user": """[Display]
postprocess_colors = "vibrant"
postprocess_integer_scaling = true
postprocess_scanlines = "subtle"
"""}


def make(folder, symbols):
    folder.mkdir(parents=True, exist_ok=True)
    thing = folder / "title.o"
    subprocess.run(["powerpc-linux-gnu-as", *symbols, HERE / "title.s", "-o", thing], check=True)
    link = ["powerpc-linux-gnu-ld", "-e", "0", "-Ttext", "0x81FF0000", "--oformat", "binary"]
    subprocess.run([*link, thing, "-o", folder / "default.xex"], check=True)
    thing.unlink()


def main():
    if sys.argv[1] == "--make":
        for name, _, _, symbols in TITLES:
            make(Path(sys.argv[2]) / name, symbols)
        return 0
    data = Path(sys.argv[3] if len(sys.argv) > 3 else "x360-title-test").resolve()
    bad = [run(Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve() / name, data, title_id, lines, PICTURE.get(name, ""))
           for name, title_id, lines, _ in TITLES]
    return int(any(bad))


def run(ucl, folder, data, title_id, lines, extra):
    title = folder / "default.xex"
    own = data / f"X360-{title_id}"
    own.mkdir(parents=True)
    if os.environ.get("UCL_TEST_WARP"):
        (own / "xenia-canary.config.toml").write_text("[D3D12]\nd3d12_adapter = -2\n" + extra)
    environment = dict(os.environ, UCL_DATA_ROOT=str(data))
    wrong = []
    process = subprocess.Popen([ucl, "run", title], cwd=data, env=environment, stdout=subprocess.DEVNULL)
    try:
        result = process.wait(timeout=60)
        if result:
            wrong.append(f"it ended with {result}")
    except subprocess.TimeoutExpired:
        wrong.append("it did not end")
        # With the process of the title.
        subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], check=False)
        process.wait()
    logs = {}
    for name in ("ucl", "xenia"):
        path = own / "logs" / f"{name}.log"
        logs[name] = path.read_text(encoding="utf-8", errors="replace") if path.exists() else ""
    said = re.findall(r"\(DbgPrint\) title: (.*)", logs["xenia"])
    if len(said) != lines:
        wrong.append(f"it said {len(said)} lines, not {lines}")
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
        print(logs["ucl"][:20000])
        print(logs["xenia"][:40000])
        print(logs["xenia"][40000:][-10000:])
        print("\n".join("WRONG: " + line for line in wrong))
        return True
    print(f"{title_id}: all as it should be")
    return False


if __name__ == "__main__":
    sys.exit(main())
