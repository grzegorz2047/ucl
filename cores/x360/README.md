# `ucl_x360.dll`: the Xbox 360 core

[Xenia Canary](https://github.com/xenia-canary/xenia-canary) (BSD-3-Clause) at the revision in
`pins.env`, with `patches/` applied and the entry point in `src/` in place of its own. The interface
to UCL is [`../ucl_core.h`](../ucl_core.h). UCL itself builds and runs without it; only Xbox 360
titles need it, as `cores\ucl_x360.dll` next to `ucl.exe`.

None of Xenia's source is in this repository, and no key: `build.py` fetches the sources.

## Build

On Windows, from an x64 "Developer PowerShell for VS 2022" (or later), with Python 3, CMake 3.20+,
Ninja, the Windows SDK (`fxc.exe`) and the [Vulkan SDK](https://vulkan.lunarg.com) (`VULKAN_SDK` set):

```powershell
python cores/x360/build.py            # → target\cores\out\ucl_x360.dll
$env:UCL_CORES_DIR = "$PWD\target\cores\out"
ucl run <disc image, content package or default.xex>
```

The first build takes long (Xenia with link-time optimisation).

## What runs where

- UCL owns the window; Xenia draws to a child window in it. F11 or Alt+Enter: full screen.
- UCL reads the controllers. Xenia's keyboard mapping works besides.
- Saves and the player's profile are in the title's data folder (`…\X360-<title ID>\pls`), Xenia's
  settings in `xenia-canary.config.toml` and its log in `logs\xenia.log` there.
- A title that exits to the dashboard closes the window. One that starts another executable stays in
  the same process.

## Changing the patches

`python cores/x360/build.py --prepare-only` leaves the patched tree in `target/cores/x360/src`.
Edit there, then write the difference back:

- one patch per purpose, numbered in the order they apply;
- a patch that comes from another project says so in its first lines (project, URL, licence).
