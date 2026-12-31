# `ucl_x360.dll`: the Xbox 360 core

[Xenia Canary](https://github.com/xenia-canary/xenia-canary) (BSD-3-Clause) at the revision in
`pins.env`, with the network of its [netplay branch](https://github.com/AdrianCassar/xenia-canary)
(BSD-3-Clause), `patches/` applied and the entry point in `src/` in place of its own. The interface
to UCL is [`../ucl_core.h`](../ucl_core.h). UCL itself builds and runs without it; only Xbox 360
titles need it, as `cores\ucl_x360.dll` next to `ucl.exe`.

[`PARITY.md`](PARITY.md) lists the fixes of TrinityX360 and what became of each here.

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
- Each controller gets a player of its own, signed in when it is connected: `Player`, `Player 2` and so on.
  Xenia's menu Profile has more, such as other names.
- Saves and the players' profiles are in the title's data folder (`…\X360-<title ID>\pls`), Xenia's
  settings in `xenia-canary.config.toml` and its log in `logs\xenia.log` there.
- The first time, Xenia shows its disclaimer in a box of its own and waits for an answer: once for each
  Windows user, not for each title.
- A title that exits to the dashboard closes the window. One that starts another executable stays in
  the same process.

## Kinect

A title that needs Kinect gets one player from a camera. `src/kinect` makes a Kinect skeleton and the
sensor's pictures from the pose that UCL receives (`XMP1` over HTTP, as in TrinityX360). With the
camera of this computer, and its LAN address in place of `192.168.1.5`:

```powershell
$env:UCL_KINECT_BIND = '192.168.1.5:8361'     # default: 127.0.0.1:8360; the library's page has 8360
ucl run <title>
# in another window, from a checkout of TrinityX360:
python tools/kinect-phone/server.py --console 192.168.1.5 --console-port 8361
```

Then open <http://localhost:8780>, connect with the key `000000` and start the camera. The receiver
starts when the title first uses Kinect. Anyone on the network can send poses to it while it runs.

If the phone loses you and does not find you again, hold both sticks of a controller: the title gets your last
pose for up to 10 seconds, so that it does not stay in its pause. `avatar_height`, `avatar_weight` (-100 to 100)
and `avatar_female` under `[Kinect]` are the figure of your avatar where a title has one; Xenia shows no avatars.

Where a title shows its colour camera, as Kinect Sports does in its replays, it gets a drawn figure of you.
With `kinect_camera_picture = true` under `[Kinect]` it gets what the camera sees, if the page sends that: only then
does UCL ask for it, and it keeps the last picture in memory only. The title itself may save photos of you.

The code is ported from [TrinityX360](https://github.com/grzegorz2047/TrinityX360) v1.0.10; the files
name their sources and licences.

- Titles that can be played with a controller too get it with `kinect_with_controller = true` under
  `[Kinect]` in the title's `xenia-canary.config.toml`.
- There is no second player. The microphones hear nothing; `kinect_microphone = false` there takes them
  away.

## Titles

`src/titles` has what single titles need from the kernel and Xenia lacks, from the same source, and
the settings that some 300 of them need to look right or to run (`settings.h`). `ucl.log` names those
in use. A setting the user changed in the title's `xenia-canary.config.toml` wins; to go back to
Xenia's default against `settings.h`, put it in `config\<title ID>.config.toml` in the same folder. Xenia reads that file late, so there
`protect_zero` and `render_target_path_d3d12` do nothing; for the latter, `"rtv"` in the first file does.

Dance Central 3 stays on its loading screen until it can decrypt its songs. That takes keys which UCL
neither has nor fetches: put your own into `harmonix-keys.txt` in the title's data folder, as 32
hexadecimal digits each or as a C array (`0x12, 0x34, …`). UCL knows them by their SHA-256 and skips
anything else; `ucl.log` says whether the one that the title needs was there. The file is read when
the title sets its key, so restart the title after a change.

A new title starts in the language of Windows; Console > Open console settings, in the menu of the title's window,
changes it.

Under `[Display]` in the title's `xenia-canary.config.toml`, or in the menu's Display > Post-processing settings,
`postprocess_colors` (`deep_black`, `vibrant`, `neutral`), `postprocess_scanlines` (`subtle`, `medium`) and
`postprocess_integer_scaling` change the picture. Under `[HID]`, `left_stick_deadzone_percentage` and
`right_stick_deadzone_percentage` (0.0 to 1.0), `right_stick_anti_deadzone_percentage`, `right_stick_curve`,
`hair_triggers` and `swap_shoulders_and_triggers` change the controllers. All are off by default.

### Add-ons, updates and discs

UCL installs a title's add-ons and its newest update before it starts, from packages (`LIVE`, `PIRS` or
`CON `, in any folders) in a folder `dlc` or `updates`

- beside the disc image or package, in the unpacked title's folder or beside that one;
- in the title's data folder;
- in `%LOCALAPPDATA%\UCL`, for all titles.

An update has to be for the same edition of the title; `ucl.log` names one that is not. What was
installed stays when the package is taken away: it is in `pls\0000000000000000\<title ID>`.

A title that asks for its next disc gets it by itself when that lies beside the first one (`Disc 1.iso` and
`Disc 2.iso` in one folder, or `Disc 1\default.xex` and `Disc 2\default.xex`), or when `discs.m3u` beside the
first one names it, a path in each line. Names do not matter: the files say which disc they are.

### Patches

Files in the format of [Xenia Canary's patches](https://github.com/xenia-canary/game-patches) work from
`patches` in the title's data folder and, for all titles, from `%LOCALAPPDATA%\UCL\patches`. UCL brings some of
its own (`src/titles/game_patches.h`). To turn single ones on or off by name, put into the title's
`xenia-canary.config.toml`:

```toml
[General]
enabled_patches = "60 FPS (Unlock Framerate); Disable Bloom & Glare"
disabled_patches = ""
```

## System Link and online play

Experimental, and off until you turn it on for a title: Netplay > Settings > Network Modes, in the menu of the
title's window (or `network_mode` under `[Live]` in its `xenia-canary.config.toml`: 0 offline, 1 System Link,
2 online).

- `Systemlink` finds consoles in the same local network, `Xbox Live` plays over the internet. Both need the
  server of Xenia's netplay, `https://openxbl.org/` or another one that you add there; it gets the
  player's name, the IDs below and your address, and online the other players get that too. Nothing is sent to it while
  the mode is `Offline`.
- The accounts are Xenia's own. They have nothing to do with Microsoft's Xbox Live and do not work there.
- `%LOCALAPPDATA%\UCL\x360-players.txt` has the IDs that others know your players by, the same in all titles.
  Two computers must not have the same file. Friends and names are kept for each title by itself.
- `upnp = true` under `[Live]` lets Xenia open the ports in your router; otherwise forward those that
  `logs\xenia.log` names.

## Speed

- Xenia runs on the graphics card Windows calls the fastest. `logs\xenia.log` names it (`DXGI
  adapter`); `d3d12_adapter` under `[D3D12]` chooses another.
- `readback_resolve = "full"` under `[GPU]` is exact and slow, `"fast"` a few frames late. With
  `"none"`, the default, titles still get small pictures (`readback_resolve_small`).
- `draw_resolution_scale_x` and `draw_resolution_scale_y` under `[GPU]` draw in a multiple of the
  title's resolution. `draw_resolution_scale_threshold` keeps passes up to that many pixels wide as they are,
  which often puts right what looks wrong then.
- What shaders write to memory reaches the processor only when they write little, or when it was seen to get
  lost. If a title waits for the graphics card because of that, `readback_memexport_small = 0` and
  `readback_memexport_lost = false` under `[GPU]` turn it off; `readback_memexport = true` always does it.

`test/` tests everything of `src/kinect`, `src/titles` and `src/gpu` that does not need Xenia, on any system;
the first lines of the files say how. `test/title.s` is a title of our own, headers included, that
checks the processor and the kernel and shows a picture; `test/title_test.py` builds it on Linux and
runs it in UCL on Windows, as the workflow `Cores` does.

## On a PlayStation 5

[TrinityXSX](https://github.com/grzegorz2047/TrinityXSX) runs UCL on the console with Wine, with this same library.
It notices the console by its pages of 16 KiB (`patches/0029`) and then watches whole ones for changes, draws with
Vulkan instead of Direct3D 12 unless the settings say otherwise, and writes Xenia's disclaimer to the log instead of
asking. Xenia's memory is a section of its own (`xenia_memory_…`), which TrinityXSX's Wine takes from the console's
large memory.

## Changing the patches

`python cores/x360/build.py --prepare-only` leaves the patched tree in `target/cores/x360/src`.
Edit there, then write the difference back:

- one patch per purpose, numbered in the order they apply;
- a patch that comes from another project says so in its first lines (project, URL, licence).
