# `ucl_xbox.dll`: the core of the first Xbox

hakuX, the native Xbox core of [XPSemu](https://github.com/ZiZc3/XPSemu) (its folder `core`,
GPL-3.0-or-later, with parts of xemu under LGPL-2.1-or-later and GPL-2.0-or-later), at the revision in
`pins.env` with `patches/` applied. It has its own version of the console's kernel, so it needs no
BIOS, no MCPX ROM and no hard disk image. The interface to UCL is [`../ucl_core.h`](../ucl_core.h).
UCL itself builds and runs without it; only titles of the first Xbox need it, as
`cores\ucl_xbox.dll` next to `ucl.exe`.

None of hakuX's source is in this repository: `build.py` fetches it. What is here is UCL's own:

- `cpu/`: the processor. hakuX runs the title's code through FEX, which is for ARM; here it is
  [`crates/x86-jit`](../../crates/x86-jit) behind the same interface.
- `src/`: the entry point, the window, the sound, the log, the handling of faults, and the kernel
  functions that hakuX does not have (`kernel_more.c`).
- `win/`: what hakuX takes for granted from a POSIX system, for Windows. `win/mman.c` maps the
  console's memory in pages of 4 KiB, which needs Windows 10 1803 or later.
- `compat/`: in place of Android's headers.

## Build

With Python 3, CMake 3.24+, Ninja, Rust and mingw-w64's GCC (the variant with posix threads). On
Debian or Ubuntu:

```bash
sudo apt install cmake ninja-build g++-mingw-w64-x86-64-posix libz-mingw-w64-dev
rustup target add x86_64-pc-windows-gnu
python3 cores/xbox/build.py            # → target/cores/out/ucl_xbox.dll
```

On Windows the same command should do with MSYS2's `mingw-w64-x86_64-gcc`, `-cmake`, `-ninja` and
`-zlib` in `PATH`; the workflow `Xbox core` builds it on Linux. Then, on Windows:

```powershell
$env:UCL_CORES_DIR = "$PWD\target\cores\out"
ucl run <disc image or default.xbe>
```

## What runs where

- UCL owns the window; the picture is drawn to it with Vulkan 1.1 or later.
- UCL reads the controllers. A and B, X and Y are where they are on today's controllers, black and
  white are the right and the left bumper.
- The title's data folder has the hard disk in `hdd` (its partition 1 is in the folder for saves,
  which UCL backs up), shader caches in `gpu` and hakuX's log in `logs/hakux.log`.
- `UCL_XBOX_OPTIONS` takes hakuX's own options, separated by spaces: `scale=2` draws at twice the
  size, `avpack=hdtv`, `lang=9`, `pads=3`. They are listed in hakuX's `native/core/options.h`.

What is missing:

- code that a title changes while it runs is only seen when the kernel changed it (loading a section
  of the title); hakuX does not watch it for FEX either;
- 46 of the kernel's 337 functions, nearly all of them for drivers that a title brings along (IRPs,
  device queues): the title ends at the first call to one, and the log names it;
- the console's network: off everywhere through the host (`net=nat`), and on Windows altogether.

## Tests

`test/title.s` is a title of our own, headers included. It checks the processor and the kernel and
draws a picture. On Linux, with any Vulkan driver (`mesa-vulkan-drivers` has one without a GPU):

```bash
python3 cores/xbox/build.py --host
python3 cores/xbox/test/title_test.py --make /tmp/title
python3 cores/xbox/test/title_test.py target/cores/xbox/build-host/xbox_run /tmp/title
target/cores/xbox/build-host/kernel_test   # the functions of src/kernel_more.c, without a title
```

The workflow does the same on Windows with the Windows build. `test/mman_test.c` tests `win/mman.c`
alone.

## Changing the patches

As for [the core of the Xbox 360](../x360/README.md#changing-the-patches);
`python3 cores/xbox/build.py --prepare-only` leaves the patched tree in `target/cores/xbox/src`.
