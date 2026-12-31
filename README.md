# UCL

UCL is an emulator for Xbox, Xbox one, Xbox Series. It runs x64 game code on the host CPU and translates console GPU programs for Direct3D 11, 12.

## Run a title on your PC

**[Download UCL-Start 0.1.0 (ZIP)](https://github.com/grzegorz2047/ucl/releases/download/ucl-start-v0.1.0/UCL-Start.zip)** · [Preview notes and requirements](https://github.com/grzegorz2047/ucl/releases/tag/ucl-start-v0.1.0) · [SHA-256](https://github.com/grzegorz2047/ucl/releases/download/ucl-start-v0.1.0/UCL-Start.zip.sha256)

Extract the entire ZIP, including the `runtime` folder. UCL-Start includes the [9c9dbf1 build](https://github.com/grzegorz2047/ucl/tree/9c9dbf18ef05a1414c2c8f2d27b6b539a38e8c42) of UCL and downloads missing libraries on first use. The launcher prompts and bundled guide are in Polish.

| Platform | Start the launcher | Check setup without a game |
| --- | --- | --- |
| PS5 via TrinityXSX | use homebrew app | paste game folder to xboxseries folder |
| Windows 10/11 x64 | Double-click `Start-UCL.cmd` | `.\Start-UCL.cmd -Check` in PowerShell |
| Linux x86_64 via Wine | Run `bash ./start-ucl.sh` as a regular user | `bash ./start-ucl.sh --check` |


1. Select the folder containing `MicrosoftGame.config` or its parent if the game is under `Content`.
2. If several GPUs appear, enter the number beside your preferred card. Press Enter to keep the UCL default.
3. Check the `GPU:` line at startup. Rendering requires Shader Model 6.6 and 32- or 64-lane waves. Linux also requires a working Vulkan driver. The setup check verifies startup only.

Use your own unpacked, trusted game files. UCL runs them on your computer. The download contains no games, keys or console SDK files. Linux hardware rendering remains unverified for this preview.

## Xbox 360 and the original Xbox

`ucl run` and the library also take titles of the older consoles: a disc image (`.iso`), an unpacked disc by its folder, `default.xex` or `default.xbe`, and Xbox 360 content packages (GOD, Xbox Live Arcade). Their processors are not a PC's, so an emulator core runs them in a process of its own. A core is a DLL in the folder `cores` next to `ucl.exe`:

| Console | Core | Based on | Needs |
| --- | --- | --- | --- |
| Xbox 360 | `cores\ucl_x360.dll` | [Xenia Canary](https://github.com/xenia-canary/xenia-canary) | Direct3D 12 or Vulkan; a virtual Kinect needs a camera |
| Original Xbox | `cores\ucl_xbox.dll` | hakuX of [XPSemu](https://github.com/ZiZc3/XPSemu) | Vulkan 1.1, Windows 10 1803; no BIOS and no hard disk image |

The cores are not in UCL-Start yet. Build them as [cores/x360](cores/x360/README.md) and [cores/xbox](cores/xbox/README.md) say, or take the artifacts `ucl_x360` and `ucl_xbox` of the workflows [Cores](https://github.com/grzegorz2047/ucl/actions/workflows/cores.yml) and [Xbox core](https://github.com/grzegorz2047/ucl/actions/workflows/core-xbox.yml). So far each core has run small test titles of our own on Windows without a GPU, and earlier builds of both have run one retail title each on one PC with an NVIDIA graphics card. A Kinect title starts, but the virtual Kinect has not been confirmed with a player yet. Neither core has run on PS5.

[Contributing](CONTRIBUTING.md) · [Testing](TESTING.md) · [Security](SECURITY.md) · [License](LICENSE)
