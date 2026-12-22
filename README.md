# UCL

UCL is an emulator for Xbox one, Xbox Series X|S GDK titles. It runs x64 game code on the host CPU and translates console GPU programs for Direct3D 11, 12. Tested in multiple titles.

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

[Contributing](CONTRIBUTING.md) · [Testing](TESTING.md) · [Security](SECURITY.md) · [License](LICENSE)
