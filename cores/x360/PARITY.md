# TrinityX360's fixes in this core

[TrinityX360](https://github.com/grzegorz2047/TrinityX360) v1.0.10 runs Xbox 360 titles on the PS5 with an older
Xenia Canary and 356 fixes of its own, numbered as in its `tools/source-1.0.2/fixes`. This says where each of them is
here, so that nobody has to look twice. Few of them have been tried in the title they were made for: "in UCL" means the
code is there and its tests pass.

## In UCL

| Fixes | What | Where |
|---|---|---|
| 20, 28, 154, 224 | threads whose handles are closed, the first notification, log lines, index pages | patch 0025 (224 also in Xenia) |
| 22 | System Link and online play | patch 0024, Xenia's Netplay menu |
| 26, 114, 114b, 129, 139, 139b, 198 | names in Windows-1252, the keyboard, files closed without the global lock (made and deleted still with it) | patch 0021 (139 and 198 in Xenia) |
| 30, 48, 234, 235 | reading back what shaders export | patch 0019 |
| 35, 59, 91, 133, 142i, 157, 233, 299 | pictures read back without a wait | patch 0007 |
| 51, 52, 89, 101, 148, 148b, 148e, 182, 239 | add-ons, updates and several discs | patches 0004, 0014, 0017, `crates/xbox-formats` |
| 55, 84, 86, 111 | fewer global locks | patch 0008 |
| 57, 64, 99b, 107, 118, 156, 156c, 156d, 156e, 156g, 156i, 156l, 156n, 156q, 156t, 156u, 156v, 156w, 169, 170, 185, 196, 241, 256, 303, 305, 306, 306c, 309 | the virtual Kinect | patches 0002 and 0010, `src/kinect` |
| 71, 151 | a resume just before the suspension | patch 0013 |
| 80, 82, 121, 144, 188, 226, 275 | enumerators, drive sizes, sectors, memory and other answers | patches 0004 and 0014 |
| 90, 90b, 99, 147, 156f, 156j, 156p, 171 | what Kinect titles need from the kernel | patch 0003 |
| 113 | the avatar's figure | patch 0023 |
| 117, 117e, 117k, 162a, 162d, 162f, 168 | drawing in a larger resolution | patch 0022, `OnExecutable` in `src/kinect/camera.cc`, Xenia's `draw_resolution_scale_*` |
| 119, 214 | the phone's camera as the Kinect's | `src/kinect/camera_picture.h`, off by default |
| 132 | the console's language | patch 0026 |
| 141, 141b, 213 | colours, whole-number scaling, scanlines | patch 0028, `src/gpu/picture.h`, off by default |
| 147b, 147c | keys of the title | patch 0016 |
| 155c, 166 | patches and settings for single titles | patches 0005 and 0018 |
| 156b | timers in the title's own memory | patch 0012 |
| 178 | the Kinect's microphones | patch 0015 |
| 191, 219, 222 | XNA titles | patch 0020 |
| 208 | dead zones and curves of the sticks, hair triggers | patch 0028, `src/input/tuning.h` |
| 226d, 230 | the cache drive, `XexLoadImageHeaders` | patches 0009 and 0011 |
| 276 | `HalReturnToFirmware` | patch 0004 |
| 13, 122, 131, 135 | settings for single titles, as far as Xenia has them | `src/titles/settings.h` |

## In Xenia Canary itself

At the revision of `pins.env`: 01, 38, 85, 97, 174, 192, 220, 221, 223, 225, 225b, 225c, 274. Its Direct3D 12 renderer
also has the anti-aliasing of 137 and 137b (FXAA) and the video modes of 140, 140b and 140c, and
it was never wrong where 224b is right for Vulkan.

## Not in UCL

Picture options:

- 145 SMAA; the overscan crop of 141 (`present_safe_area_x` and `_y` do that only for other shapes of window); 146,
  146b, 146c, 146d a limit for the screen alone (`framerate_limit` limits the title).
- 117f, 117g, 150g, 162c, 162h, 163, 197, 217, 304 choose the resolution by themselves and free memory for it. Here
  the user sets it, and 1x is the default.

Speed that was measured on the PS5 only. Whether Direct3D 12 on a PC gains from the same is not known:

- 12, 34, 134, 134b, 134c, 134e, 184, 215, 246, 282, 291, 297, 300: work on other threads (Xenia has its own `async_shader_compilation`).
- 36, 37, 87, 95, 102, 123, 125, 216, 301: memory that is compared instead of watched.
- 103, 104, 105, 120, 268, 269, 270, 271, 292: state that did not change.
- 148c, 150, 150b: reading packages in runs, deleting files later.
- 243, 244, 278, 278b, 278c, 278d, 278e, 278f, 278g, 281, 284, 285: other ways to wait for exports, mostly off there.

What Windows does not need, as the fix is for the PS5, its system or its driver:

- 02, 03, 04, 05, 06, 07, 08, 08b, 10, 11, 29, 31, 32, 67, 83, 116, 117b, 117c, 117d, 117i, 117j, 150c, 150d, 150e,
  150f, 153, 165, 172, 173b, 173c, 180, 180b, 186, 190, 200, 210, 211, 218, 227, 242, 263, 272.
- 250, 252, 254, 254b, 254c, 254e, 254f, 254h, 255: games on a network drive, which Windows has itself.

TrinityX360's own program, its library, menus, web page and phone page, in whose place UCL has its own:

- 09, 21, 23, 25, 27, 33, 41, 42, 43, 46, 50, 56, 60, 63, 66, 72, 98, 106, 109, 112, 112b, 112c, 112d, 112e, 112f, 115, 115b, 115c,
  115d, 115e, 143, 148f, 148h, 149, 149b, 149c, 149d, 152, 159, 181, 194, 194b, 196b, 199, 204, 204b, 205, 206, 207, 212, 228,
  231, 231b, 232, 240, 292b, 292c, 307, 308.

Measurements and logs for finding faults:

- 24, 39, 45, 47, 49, 54, 58, 61, 62, 65, 69, 73, 74, 75, 76, 77, 78, 79, 81, 88, 93, 93b, 93c, 93d, 93e, 93f, 93g, 93h,
  93i, 96, 108, 110, 117h, 126, 128, 130, 146e, 148d, 148g, 148i, 148j, 148k, 156h, 156k, 156m, 156o, 156r, 156s, 167,
  173, 277, 290, 295.
