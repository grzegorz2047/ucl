// Changes to single titles' code that UCL brings along, in the format of Xenia's own patches
// (https://github.com/xenia-canary/game-patches). Each names the executable it is for by its hash.
//
// From TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360), assets/patches, those that are
// its own (MIT).
#ifndef UCL_TITLES_GAME_PATCHES_H_
#define UCL_TITLES_GAME_PATCHES_H_

#include <string_view>

namespace ucl {
namespace titles {

inline constexpr std::string_view kGamePatches[] = {
    // Fable III. All off: they are a choice of the player.
    R"toml(title_name = "Fable III"
title_id = "4D5308D6" # MS-2262
hash = "15A2B07FFF0A2754" # default.xex
[[patch]]
name = "60 FPS (Unlock Framerate)"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x822d8e1c
    value = 0x39000001
[[patch.be32]]
    address = 0x82d4a224
    value = 0x39600001
[[patch]]
name = "Disable MSAA (Eliminate 2xMSAA & EDRAM Predicated Tiling)"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x82270e04
    value = 0x39600000
[[patch]]
name = "576p Performance Resolution (1024x576 3D Scene, 720p UI)"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x82270dd8
    value = 0x39400400
[[patch.be32]]
    address = 0x82270ddc
    value = 0x39600240
[[patch.be32]]
    address = 0x82270de0
    value = 0x91410060
[[patch.be32]]
    address = 0x82270de4
    value = 0x91610064
[[patch.be32]]
    address = 0x82270de8
    value = 0x4800001c
[[patch]]
name = "544p Ultra Performance Resolution (960x544 3D Scene, 720p UI)"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x82270dd8
    value = 0x394003c0
[[patch.be32]]
    address = 0x82270ddc
    value = 0x39600220
[[patch.be32]]
    address = 0x82270de0
    value = 0x91410060
[[patch.be32]]
    address = 0x82270de4
    value = 0x91610064
[[patch.be32]]
    address = 0x82270de8
    value = 0x4800001c
[[patch]]
name = "Disable Motion Blur & Radial Blur"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x82c84a40
    value = 0x4e800020
[[patch.be32]]
    address = 0x82c5e4b0
    value = 0x38600000
[[patch.be32]]
    address = 0x82c5e4b4
    value = 0x4e800020
[[patch.be32]]
    address = 0x82c838d4
    value = 0x7e2b8b78
[[patch]]
name = "Disable Depth of Field (DOF)"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x82c8541c
    value = 0x3b800000
[[patch.be32]]
    address = 0x82c8389c
    value = 0x7e2a8b78
[[patch]]
name = "Disable Bloom & Glare"
author = "PS5X360"
is_enabled = false
[[patch.be32]]
    address = 0x82c8575c
    value = 0x39200000
[[patch.be32]]
    address = 0x82c85764
    value = 0x39000000
)toml",
    // Grand Theft Auto IV. Draw distance, off: they cost speed. Only one can be on.
    R"toml(title_name = "Grand Theft Auto IV" # Four, 4
title_id = "545407F2" # TT-2034
hash = "4CBE7EEB2455A159" # default.xex
[[patch]]
name = "Draw Distance +25%"
author = "PS5X360Reloaded"
is_enabled = false
[[patch.be32]]
    address = 0x82a2bda4
    value = 0x3fa00000 # 1.25f
[[patch]]
name = "Draw Distance +50%"
author = "PS5X360Reloaded"
is_enabled = false
[[patch.be32]]
    address = 0x82a2bda4
    value = 0x3fc00000 # 1.5f
)toml",
    // Grand Theft Auto V. The audio thread waited for ever in the prologue, as the mixer kept an old copy
    // of a stream's state.
    R"toml(title_name = "Grand Theft Auto V"
title_id = "545408A7" # TT-2055
hash = "C290B43AEEFA5166" # default.xex (Disc 1 and Disc 2 boot the same executable)
[[patch]]
name = "Audio freeze fix (prologue)"
author = "PS5X360"
is_enabled = true
[[patch.be32]]
    address = 0x83140458
    value = 0x60000000
)toml",
    // Harry Potter for Kinect. Five lessons waited for a spoken spell for ever; now they go on after
    // a while, as the others do.
    R"toml(title_name = "Harry Potter for Kinect"
title_id = "57520826"
hash = "BA2E557F754ED9C1" # default.xex (USA, Europe)
[[patch]]
name = "Spoken spells time out without a microphone"
author = "PS5X360"
is_enabled = true
[[patch.be32]]
    address = 0x82390224
    value = 0x60000000
[[patch.be32]]
    address = 0x82390230
    value = 0x60000000
)toml",
};

// Whether `list`, names with semicolons between them, has `name`.
inline bool Named(std::string_view list, std::string_view name) {
  while (!list.empty()) {
    const size_t end = list.find(';');
    std::string_view one = list.substr(0, end);
    list = end == list.npos ? std::string_view() : list.substr(end + 1);
    const size_t first = one.find_first_not_of(' ');
    if (first != one.npos) {
      one = one.substr(first, one.find_last_not_of(' ') + 1 - first);
      if (one == name) {
        return true;
      }
    }
  }
  return false;
}

}  // namespace titles
}  // namespace ucl

#endif  // UCL_TITLES_GAME_PATCHES_H_
