// Settings of Xenia that single titles need to show the right picture or to run at all. Xenia finds
// none of them out by itself. settings.cc gives them to Xenia; what the user sets wins.
//
// Ported from TrinityX360 v1.0.10 (https://github.com/grzegorz2047/TrinityX360): the parts of
// assets/presets.txt and of the table in src/launcher.cpp that mean something outside the PS5 (GPL-3.0,
// the older entries MIT, Copyright (c) 2026 Xbox360PS5 contributors).
// Most entries there were made from the reports of https://github.com/xenia-canary/game-compatibility;
// (#n) is the report. Few of them were tried on Windows.
#ifndef UCL_TITLES_SETTINGS_H
#define UCL_TITLES_SETTINGS_H

#include <algorithm>
#include <cstdint>
#include <iterator>

namespace ucl {
namespace titles {

enum : uint32_t {
  // The title reads back pictures the GPU drew. Fast: up to a few frames late. Full: exact, slower.
  kReadbackFast = 1 << 0,
  kReadbackFull = 1 << 1,
  // The title reads back what its shaders write to memory.
  kReadbackMemexport = 1 << 2,
  // Blending and depth done as on the console, in shaders. Slower.
  kAccurateTargets = 1 << 3,
  // Characters go missing without it.
  kClearPages = 1 << 4,
  // The title reads or writes address 0.
  kZeroPage = 1 << 5,
  // An optimisation of the recompiler breaks the title.
  kNoPromotion = 1 << 6,
  // What is drawn before its shader is ready stays wrong, so the title waits instead.
  kWaitForShaders = 1 << 7,
  // The title draws from memory it has released.
  kReleasedMemory = 1 << 8,
  // How the question "was this visible?" is answered.
  kOcclusionFake = 1 << 9,
  kOcclusionFastAlt = 1 << 10,
  kOcclusionStrict = 1 << 11,
  // The title waits for ever for a microphone that hears nothing, and does without one.
  kNoMicrophone = 1 << 12,
  // Only in a larger resolution than the title's: lines beside 2D elements, and passes that must stay
  // as they are.
  kHalfPixelHost = 1 << 13,
  kNativePasses = 1 << 14,
  kNativeShadows = 1 << 15,
};

struct Setting {
  uint32_t flag;
  const char* name;   // Xenia's
  const char* value;  // as in Xenia's settings file, strings without quotes
};

inline constexpr Setting kSettings[] = {
    {kReadbackFast, "readback_resolve", "fast"},
    {kReadbackFull, "readback_resolve", "full"},
    {kReadbackMemexport, "readback_memexport", "true"},
    {kAccurateTargets, "render_target_path_d3d12", "rov"},
    {kAccurateTargets, "render_target_path_vulkan", "fsi"},
    {kClearPages, "clear_memory_page_state", "true"},
    {kZeroPage, "protect_zero", "false"},
    {kNoPromotion, "disable_context_promotion", "true"},
    {kWaitForShaders, "async_shader_compilation", "false"},
    {kReleasedMemory, "gpu_allow_invalid_upload_range", "true"},
    {kOcclusionFake, "occlusion_query", "fake"},
    {kOcclusionFastAlt, "occlusion_query", "fast-alt"},
    {kOcclusionStrict, "occlusion_query", "strict"},
    {kNoMicrophone, "kinect_microphone", "false"},
    {kHalfPixelHost, "resolution_scale_half_pixel_host", "true"},
    // Of Red Dead Redemption, the only title with it.
    {kNativePasses, "draw_resolution_scale_native_passes",
     "800x1 40x4 80x4 80x1 120x4 160x4 160x1 200x4"},
    // The width of the largest shadow maps. In a larger resolution they left the characters dark.
    {kNativeShadows, "draw_resolution_scale_threshold", "1040"},
};

struct TitleSettings {
  uint32_t title_id;
  uint32_t flags;
};

// By title ID.
// clang-format off
inline constexpr TitleSettings kTitleSettings[] = {
    {0x415607D2, kReadbackFast},  // Quake 4 (#857)
    {0x415607D7, kReadbackFast},  // Quake 4 (Germany) (#858)
    {0x415607E1, kReadbackFast},  // Call of Duty 3 (#27)
    {0x415607E2, kReadbackFast},  // Spider-Man 3 (#203)
    {0x415607EF, kAccurateTargets},  // Singularity (#453)
    {0x41560801, kReadbackFast},  // Hot Wheels: Beat That! (#266)
    {0x41560817, kNoPromotion | kReadbackFast | kReadbackMemexport},  // Call of Duty: Modern Warfare 2
    {0x4156081D, kReadbackFull},  // Madagascar Escape 2 Africa (#775)
    {0x4156081F, kReadbackFast},  // James Bond 007 Blood Stone (#587)
    {0x41560834, kReadbackFull},  // Transformers Revenge Of The Fallen (#610)
    {0x41560845, kReadbackFast},  // Blur (#549)
    {0x41560855, kReadbackFast | kZeroPage},  // Call of Duty: Black Ops (#98)
    {0x41560857, kReadbackFast},  // Bakugan Battle Brawlers (#320)
    {0x415608B2, kAccurateTargets},  // Spider Man: Edge Of Time (#664)
    {0x415608B5, kAccurateTargets | kReadbackFull},  // The Amazing Spider-Man (#662)
    {0x415608BE, kReadbackFast},  // Cabela's Survival: Shadows of Katmai (#1215)
    {0x415608CB, kNoPromotion | kReadbackFast | kReadbackMemexport},  // Call of Duty: Modern Warfare 3
    {0x415608D2, kReadbackFast},  // NASCAR The Game: Inside Line (#302)
    {0x415608E1, kAccurateTargets},  // The Walking Dead: Survival Instinct (#487)
    {0x415608FA, kReadbackFast},  // Cabela's African Adventures (#557)
    {0x41560905, kAccurateTargets},  // The Amazing Spider-Man 2 (#661)
    {0x41560914, kReadbackFast},  // Call of Duty: Advanced Warfare (#322)
    {0x424107D6, kAccurateTargets},  // Gundam: Operation Troy (#53)
    {0x425307D1, kReadbackFast},  // Elder Scrolls IV: Oblivion (#1112)
    {0x425307D5, kReadbackFull},  // Fallout 3 (#839)
    {0x425307D9, kAccurateTargets | kReadbackFast},  // Brink (#1154)
    {0x425307E0, kReadbackFast},  // Fallout: New Vegas (#850)
    {0x425307E6, kReadbackFast},  // Elder Scrolls V: Skyrim (#1100)
    {0x425307EC, kClearPages | kReadbackFast},  // RAGE (#163)
    {0x425307F1, kAccurateTargets},  // DOOM 3 BFG Edition (#8)
    {0x425307F5, kReadbackFast},  // Wolfenstein: The New Order (#824)
    {0x425607E5, kReadbackFull},  // Toy Story 3 (#781)
    {0x425607E7, kAccurateTargets},  // Split/Second (#192)
    {0x425607FE, kReadbackFull},  // Cars 2 (#178)
    {0x434307D2, kAccurateTargets | kReadbackFull},  // Dead Rising (#755)
    {0x434307D4, kReadbackFast},  // Resident Evil 5 (#337)
    {0x4343081C, kAccurateTargets | kZeroPage},  // Resident Evil 4 (#237)
    {0x4343081D, kReadbackFast},  // Resident Evil: ORC (Operation Raccoon City) (#638)
    {0x4343081E, kClearPages},  // Devil May Cry HD Collection (#146)
    {0x434D07D2, kReadbackFast},  // LMA Manager 2007 (#914)
    {0x434D07FF, kReadbackFast},  // Race Driver: GRID (#373)
    {0x434D080D, kReadbackFast},  // Fuel (#825)
    {0x434D0819, kReadbackFull},  // DiRT 2 (#326)
    {0x434D083D, kReadbackFull},  // DiRT 3 (#382)
    {0x434D0842, kAccurateTargets},  // F1 2011 (#1067)
    {0x434D0844, kReadbackFull},  // GRID 2 (#374)
    {0x434D084F, kAccurateTargets | kReadbackFull},  // F1 2013 (#1069)
    {0x434D0852, kAccurateTargets | kReadbackFull},  // F1 2014 (#1070)
    {0x443607D9, kZeroPage},  // Minecraft Story Mode (#199)
    {0x445007EA, kWaitForShaders},  // Onechanbara: Bikini Samurai Squad (vorteX) (#620)
    {0x445407D9, kWaitForShaders},  // Crash Time 4 (#831)
    {0x454107D6, kReadbackFast},  // Tiger Woods PGA Tour06 (#649)
    {0x454107D7, kReadbackFast},  // FIFA 06: Road to FIFA World Cup (#127)
    {0x454107D9, kReadbackFast},  // Need for Speed Most Wanted (2005) (#28)
    {0x454107E6, kReadbackFast},  // 2006 FIFA World Cup (#260)
    {0x454107ED, kWaitForShaders},  // Superman Returns (#119)
    {0x454107EE, kReadbackFull},  // Def Jam Icon (#956)
    {0x454107F2, kClearPages},  // NCAA March Madness 07 (#317)
    {0x454107F8, kReadbackFast},  // Army of Two (#543)
    {0x4541080F, kReadbackFull},  // The Orange Box (#235)
    {0x4541081D, kWaitForShaders},  // Madden NFL 08 (#284)
    {0x4541081F, kAccurateTargets | kReadbackFull},  // FIFA 08 (#261)
    {0x45410820, kReadbackFull},  // NHL 08 (#291)
    {0x45410821, kAccurateTargets | kReadbackFast},  // Tiger Woods PGA Tour 08 (#81)
    {0x45410829, kReadbackFast},  // Rock Band (#1031)
    {0x45410830, kReadbackFull},  // Left 4 Dead: Game of the Year Edition
    {0x4541083F, kReadbackFast},  // UEFA Euro 2008 (#262)
    {0x45410845, kReadbackFast},  // NASCAR 09 (#439)
    {0x45410852, kReadbackFast},  // The Lord of the Rings: Conquest (#1091)
    {0x4541085B, kNoPromotion | kReadbackFull},  // FIFA 09 (#281)
    {0x45410870, kReadbackFast},  // Tiger Woods PGA Tour 09 (#360)
    {0x45410872, kReadbackFull},  // NHL 09 (#292)
    {0x4541088F, kReadbackFast},  // The Saboteur (#423)
    {0x45410891, kNoPromotion | kZeroPage},  // EA SPORTS Grand Slam Tennis 2 (#1012)
    {0x454108A8, kAccurateTargets | kReadbackFull},  // Battlefield: Bad Company 2 (#369)
    {0x454108B4, kReadbackFast},  // Need for Speed Shift (#573)
    {0x454108BA, kReadbackFull},  // NHL 10 (#293)
    {0x454108BC, kNoPromotion | kReadbackFull},  // FIFA 10 (#280)
    {0x454108C0, kClearPages},  // Dragon Age: Origins (#89)
    {0x454108C1, kNoPromotion},  // NBA LIVE 10 (#287)
    {0x454108C5, kReadbackFast},  // Brutal Legend (#186)
    {0x454108C6, kReadbackFast},  // Madden NFL 10 (#289)
    {0x454108CE, kAccurateTargets},  // Mass Effect 2 (#265)
    {0x454108D4, kOcclusionFastAlt | kReadbackFast | kReleasedMemory},  // Left 4 Dead 2 (#179)
    {0x454108D9, kAccurateTargets},  // G.I Joe: The Rise of Cobra (#1025)
    {0x454108E2, kReadbackFast},  // The Sims 3
    {0x454108E4, kNoPromotion | kReadbackFast},  // 2010 FIFA World Cup South Africa (#434)
    {0x454108F3, kNoPromotion | kReadbackFast},  // FIFA 11 (#285)
    {0x454108F7, kAccurateTargets},  // Medal of Honor (#367)
    {0x454108FC, kReadbackFast},  // EA SPORTS - MMA (#821)
    {0x454108FD, kReadbackFull},  // NHL 11 (#295)
    {0x454108FE, kNoPromotion | kReadbackFast},  // Madden NFL 11 (#294)
    {0x4541090B, kReadbackFast},  // Dragon Age II
    {0x45410912, kReadbackFull},  // Portal 2 (#141)
    {0x45410915, kReadbackFast},  // Fight Night Champion (#209)
    {0x45410934, kAccurateTargets | kReadbackFast},  // Shift 2: Unleashed (#593)
    {0x45410937, kReadbackFull},  // Madden NFL 12 (#558)
    {0x4541093E, kAccurateTargets},  // Kingdoms of Amalur Reckoning (#1036)
    {0x45410950, kReadbackMemexport},  // Battlefield 3
    {0x4541095D, kAccurateTargets},  // Mass Effect 3 (#498)
    {0x45410961, kReadbackFull},  // Need For Speed Most Wanted (2012) (#1054)
    {0x45410962, kReadbackFull},  // The Sims 3: Pets (#135)
    {0x45410964, kNoPromotion | kReadbackFull},  // NHL 12 (#351)
    {0x45410967, kNoPromotion | kReadbackFast},  // FIFA 12 (#346)
    {0x4541096D, kReadbackFast | kZeroPage},  // SSXTM (#386)
    {0x4541096E, kReadbackFast},  // Fuse (#853)
    {0x4541097B, kNoPromotion | kReadbackFull},  // FIFA Street (#436)
    {0x4541098B, kReadbackFast},  // Madden NFL 13 (#1225)
    {0x4541098E, kReadbackFast},  // Crysis 3 (#748)
    {0x45410998, kNoPromotion | kReadbackFast},  // FIFA 13 (#347)
    {0x4541099B, kReadbackFull},  // NHL 13 (#1188)
    {0x454109A9, kClearPages},  // Tiger Woods PGA Tour 14: Masters Historic Edition (#364)
    {0x454109BE, kNoPromotion | kReadbackFast},  // NHL 14 (#779)
    {0x454109C1, kReadbackFast},  // Madden NFL 25 (#1226)
    {0x454109C3, kNoPromotion | kReadbackFast | kZeroPage},  // FIFA 14 (#348)
    {0x454109D4, kNoPromotion | kReadbackFast},  // 2014 FIFA World Cup Brazil (#435)
    {0x454109D9, kReadbackFast},  // Madden NFL 15 (#1227)
    {0x454109DB, kNoPromotion | kReadbackFast},  // FIFA 15 (#403)
    {0x454109DC, kReadbackFull},  // NHL 15 (#1189)
    {0x454109EB, kReadbackFast},  // Madden NFL 16 (#1228)
    {0x454109EC, kNoPromotion | kReadbackFull},  // NHL: Legacy Edition (#187)
    {0x454109EE, kNoPromotion | kReadbackFast},  // FIFA 16 (#404)
    {0x454109F2, kReadbackFast},  // Madden NFL 17 (#1229)
    {0x454109F4, kNoPromotion | kReadbackFast},  // FIFA 17 (#405)
    {0x454109F8, kNoPromotion | kReadbackFast},  // FIFA 18 (#153)
    {0x454109F9, kNoPromotion | kReadbackFast},  // FIFA 19 (#148)
    {0x455607DB, kAccurateTargets},  // Test Drive: Ferrari Racing Legends (#1143)
    {0x464507D6, kAccurateTargets},  // Divinity II The Dragon Knight Saga (#47)
    {0x464507DD, kReadbackFast},  // Bound by Flame (#568)
    {0x464F07DA, kReadbackFast},  // Backbreaker (#394)
    {0x464F07E8, kAccurateTargets},  // Sniper Elite V2 (#861)
    {0x464F07F2, kZeroPage},  // Blackwater (#682)
    {0x464F0803, kAccurateTargets},  // Sniper Elite 3: Ultimate Edition (#484)
    {0x465307DA, kReadbackFull},  // Armored Core: For Answer (#1042)
    {0x465307E4, kAccurateTargets | kReadbackFast},  // Dark Souls II (#1135)
    {0x474907D1, kZeroPage},  // Bass Pro Shops - The Strike (#271)
    {0x494707EE, kReadbackFast},  // The Chronicles Of Riddick Assault On Dark Athena (#1046)
    {0x4A3007D1, kReadbackFast},  // PES 2017 (#462)
    {0x4A3007D3, kReadbackFast},  // PES 2018 (#463)
    {0x4B4D07D1, kZeroPage},  // Sacred 2: Fallen Angel (#868)
    {0x4B4D07E6, kAccurateTargets},  // Risen 2: Dark Waters (#488)
    {0x4B4D07F6, kAccurateTargets | kReadbackFast | kZeroPage},  // Saints Row IV (#757)
    {0x4B4D07FD, kReadbackFast},  // Risen 3: Titan Lords (#309)
    {0x4B4E07D1, kReadbackFast | kWaitForShaders},  // Rumble Roses XX (#648)
    {0x4B4E07E6, kReadbackFast},  // PES 2008: Pro Evolution Soccer (#269)
    {0x4B4E07F0, kReadbackFast},  // PES 2009 (#443)
    {0x4B4E0801, kReadbackFast},  // PES 2010 (#444)
    {0x4B4E081D, kReadbackFast},  // PES 2011 (#445)
    {0x4B4E081F, kAccurateTargets},  // NeverDead (#486)
    {0x4B4E0820, kReadbackFast},  // Def Jam: Rapstar (#957)
    {0x4B4E0837, kReadbackFast},  // PES 2012 (#446)
    {0x4B4E0838, kReadbackFast},  // Blades of Time (#603)
    {0x4B4E0840, kReadbackFast},  // Metal Gear Solid HD Collection (#205)
    {0x4B4E084C, kReadbackFast},  // Pro Evolution Soccer 2013
    {0x4B4E0856, kReadbackFast},  // PES 2014 (#448)
    {0x4B4E085C, kReadbackFast},  // Metal Gear Solid V: Ground Zeroes (#531)
    {0x4B4E085F, kReadbackFast},  // PES 2015 (#460)
    {0x4B4E0861, kReadbackFast},  // PES 2016 (#461)
    {0x4B4F07FE, kReadbackFast},  // Fist of the North Star: Ken's Rage (#634)
    {0x4B5907EA, kReadbackFast},  // Tropico 5 (#452)
    {0x4C4107D4, kAccurateTargets},  // Fracture (#542)
    {0x4C4107D6, kReadbackFull},  // Thrillville: OTR (#995)
    {0x4C4107F2, kAccurateTargets | kReadbackFast},  // Star Wars: The Force Unleashed II (#574)
    {0x4C4107F3, kReadbackFast},  // LEGO Star Wars III - The Clone Wars (#236)
    {0x4C5307D8, kReadbackFast},  // Superstars V8 NC (#1230)
    {0x4C5307EB, kReadbackFast},  // WRC 2 (#835)
    {0x4C5307F1, kReadbackFast},  // SBK Generations (#1234)
    {0x4C5307F3, kReadbackFast},  // WRC 3: FIA World Rally Championship (#833)
    {0x4D5307DB, kClearPages},  // N3: Ninety-Nine Nights (#611)
    {0x4D5307DC, kReadbackFull | kZeroPage},  // Crackdown (#102)
    {0x4D5307DF, kAccurateTargets | kClearPages},  // Blue Dragon (#6)
    {0x4D5307E6, kAccurateTargets | kReadbackFast},  // Halo 3 (#214)
    {0x4D5307F1, kClearPages | kReadbackFast},  // Fable 2 (#74)
    {0x4D5307FA, kZeroPage},  // Lost Odyssey (#4)
    {0x4D530805, kReadbackFast},  // Alan Wake (#538)
    {0x4D53084D, kReadbackFull},  // Forza Motorsport 3 (#409)
    {0x4D53085B, kReadbackFast | kWaitForShaders},  // Halo Reach (#981)
    {0x4D530877, kAccurateTargets | kReadbackFull},  // Halo 3: ODST (#215)
    {0x4D5308C9, kReadbackFast},  // Kinect Sports
    {0x4D5308D6, kOcclusionFake},  // Fable III
    {0x4D53090F, kNoMicrophone},  // Nike+ Kinect Training
    {0x4D530910, kReadbackFast},  // Forza Motorsport 4 (#75)
    {0x4D530919, kNoPromotion | kReadbackFast},  // Halo 4 (#216)
    {0x4D5309B1, kReadbackFull},  // Halo: Combat Evolved Anniversary (#552)
    {0x4D5309C9, kReadbackFast},  // Forza Horizon
    {0x4D530A26, kReadbackFast},  // Gears of War: Judgment (#45)
    {0x4D530AA4, kReadbackFull},  // Forza Horizon 2 (#111)
    {0x4E4D07D3, kClearPages},  // Ridge Racer 6 (#156)
    {0x4E4D07E0, kReadbackFast},  // Soulcalibur IV (#467)
    {0x4E4D07E4, kClearPages | kReadbackFast},  // Eternal Sonata (#433)
    {0x4E4D07EA, kReadbackFast},  // !(THE IDOLM@STER Live For You!) (#54)
    {0x4E4D0801, kReadbackFast},  // Inversion (#220)
    {0x4E4D083A, kReadbackFast},  // Dark Souls (#597)
    {0x4E4D083D, kReadbackFull},  // Soulcalibur V (#469)
    {0x4E4D0859, kNativeShadows | kReadbackFast},  // Tekken Tag Tournament 2 (#749)
    {0x4F4807D1, kReadbackFast},  // NASCAR '15 (#560)
    {0x4F5807D1, kAccurateTargets},  // PDC World Championship Darts (#1237)
    {0x513107D4, kReadbackFast},  // MXGP (#155)
    {0x513107D8, kReadbackFull},  // Ride (#1202)
    {0x524C07D9, kWaitForShaders},  // Crash Time 3 (#832)
    {0x534307D3, kReadbackFast},  // Conflict: Denied Ops (#1064)
    {0x534307E2, kReadbackFast},  // Bionicle Heroes (#572)
    {0x534307E7, kReadbackFull},  // Just Cause 2 (#989)
    {0x534307EC, kAccurateTargets | kZeroPage},  // Tomb Raider: Underworld (#418)
    {0x534307F6, kWaitForShaders},  // Batman: Arkham Asylum (#304)
    {0x534307F8, kReadbackFast},  // Kane & Lynch 2: Dog Days (#385)
    {0x534507D4, kReadbackFast},  // Chromehounds (#693)
    {0x534507F2, kReadbackFast},  // Iron Man (#766)
    {0x53450812, kAccurateTargets | kClearPages},  // Sonic Unleashed (#130)
    {0x53450814, kReadbackFast},  // Virtua Tennis 2009 (#1130)
    {0x5345082A, kAccurateTargets},  // Aliens vs Predator (#660)
    {0x53450841, kReadbackFast},  // Vanquish (#855)
    {0x5345084C, kAccurateTargets},  // Virtual-On Force (#227)
    {0x5345084D, kZeroPage},  // SONIC FREE RIDERS (#972)
    {0x5345085D, kAccurateTargets},  // Sonic & All-Stars Racing Transformed (#82)
    {0x5345085E, kReadbackFast},  // Alien: Isolation (#263)
    {0x535107D4, kZeroPage},  // Project Sylpheed (#928)
    {0x535107E8, kReadbackFast},  // NIER (#58)
    {0x53510803, kAccurateTargets},  // Thief (#791)
    {0x53510804, kReadbackFast},  // Hitman: Absolution (#389)
    {0x53510811, kReadbackFast},  // Sleeping Dogs (#758)
    {0x5351081E, kAccurateTargets},  // Murdered: Soul Suspect (#580)
    {0x53510823, kReadbackFast},  // Rise of the Tomb Raider (#174)
    {0x544307D1, kClearPages | kZeroPage},  // DEAD OR ALIVE 4 (#207)
    {0x544307D2, kClearPages},  // Dead or Alive Xtreme Beach Volleyball 2 (#619)
    {0x545107D1, kZeroPage},  // Saints Row (#20)
    {0x545107EA, kReadbackFull},  // Disney Pixar Cars (#1235)
    {0x545107FC, kZeroPage},  // Saints Row 2 (#242)
    {0x5451082C, kAccurateTargets},  // Warhammer 40,000: Space Marine (#247)
    {0x54510848, kReadbackFast},  // Cars Race O Rama (#224)
    {0x5451085F, kReadbackFast},  // Red Faction Armageddon (#631)
    {0x5451086D, kAccurateTargets | kReadbackFast | kZeroPage},  // Saints Row: The Third (#161)
    {0x5451087B, kReadbackFast},  // MX vs ATV Alive (#596)
    {0x545108B4, kReadbackFast},  // WWE 13 (#51)
    {0x545407D8, kReadbackFast},  // Bioshock (#65)
    {0x545407DD, kReadbackFast},  // The Bureau: XCOM Declassified (#565)
    {0x545407E2, kReadbackFast},  // NBA 2K6 (#532)
    {0x545407E5, kZeroPage},  // Civilization Revolution (#569)
    {0x545407E6, kReadbackFull},  // Mafia II (#151)
    {0x545407EF, kReadbackFast},  // NBA 2K7 (#939)
    {0x545407F2, kHalfPixelHost},  // Grand Theft Auto IV
    {0x545407F8, kReadbackFast},  // Midnight Club: Los Angeles (#145)
    {0x54540809, kReadbackFast},  // NHL 2K8 (#109)
    {0x5454081A, kWaitForShaders},  // Bully Scholarship Edition (#19)
    {0x5454082B, kNativePasses},  // Red Dead Redemption
    {0x5454086B, kReadbackFast},  // Max Payne 3 (#42)
    {0x5454087C, kAccurateTargets | kReadbackFast},  // Borderlands 2 (#646)
    {0x545408B2, kReadbackFast},  // WWE 2K14 (#32)
    {0x555307DC, kReadbackFull},  // Far Cry: Instincts Predator (#406)
    {0x555307EA, kAccurateTargets},  // Brothers in Arms: HH (#525)
    {0x55530801, kClearPages},  // Beowulf (#598)
    {0x55530804, kReadbackFull},  // Dark Messiah: Might and Magic Elements (#222)
    {0x5553080B, kAccurateTargets | kReadbackFast},  // Tom Clancys Splinter Cell: Conviction (#196)
    {0x55530833, kAccurateTargets},  // Tom Clancy's Ghost Recon: Future Soldier (#466)
    {0x5553083C, kClearPages | kReadbackFast},  // James Camerons Avatar: The Game (#1134)
    {0x5553083E, kOcclusionStrict},  // Prince of Persia: The Forgotten Sands
    {0x5553088C, kReadbackFast},  // Far Cry 3 (#785)
    {0x555308B6, kClearPages | kReadbackFast},  // Tom Clancy's Splinter Cell: Blacklist (#103)
    {0x555308C2, kReadbackFull},  // Assassin's Creed IV: Black Flag (#966)
    {0x555308CA, kReadbackFast},  // Far Cry 4 (#254)
    {0x555308CE, kReadbackFull},  // Assassin's Creed Rogue (#964)
    {0x555308CF, kReadbackFast},  // Far Cry 3: Blood Dragon (Disc) (#787)
    {0x573607DD, kReadbackFast},  // WRC 4: FIA World Rally Championship (#834)
    {0x573607E2, kAccurateTargets},  // WRC 5 (#150)
    {0x575207E6, kReadbackFast},  // LEGO Harry Potter Years 1-4 (#1022)
    {0x57520802, kWaitForShaders},  // Batman: Arkham City (#761)
    {0x57520817, kReadbackFast},  // LEGO Batman 2 DC Super Heroes (#1040)
    {0x57520824, kReadbackFast},  // The Witcher 2: Assassins of Kings - Enhanced Edition (#1161)
    {0x57520828, kReadbackFast | kWaitForShaders},  // Batman: Arkham Origins (#762)
    {0x5752082C, kReadbackFast},  // Shadow of Mordor (#299)
    {0x57520835, kReadbackFast},  // LEGO Marvel Super Heroes (#1166)
    {0x57520841, kReadbackFast},  // The LEGO Movie Video Game (#974)
    {0x5752084F, kReadbackFast},  // LEGO Marvel Avengers (#1141)
    {0x584107E5, kReadbackFast},  // RoboBlitz (#440)
    {0x58410866, kReadbackFast},  // Chessmaster Live (#679)
    {0x584108F6, kReadbackFast},  // Shadow Complex (#1181)
    {0x58410957, kZeroPage},  // Call of Duty Classic (#490)
    {0x5841095A, kReadbackFast},  // Trials HD (#253)
    {0x58410960, kReadbackFast},  // Portal: Still Alive (#142)
    {0x5841097E, kAccurateTargets},  // Battlefield 1943 (#1098)
    {0x584109B4, kReadbackFast},  // Panzer General: Allied Assault (#725)
    {0x584109D8, kReadbackFast},  // NBA 2K10: Draft Combine (#1122)
    {0x584109E2, kClearPages},  // Earthworm Jim HD (#545)
    {0x58410A59, kAccurateTargets},  // Lara Croft and the Guardian of Light (#417)
    {0x58410AAD, kReadbackFast},  // Trials Evolution (#37)
    {0x58410AFA, kReadbackFast},  // Beyond Good & Evil HD (#813)
    {0x58410B39, kReadbackFast},  // Backbreaker Vengeance (#395)
    {0x58410B3A, kReadbackFull},  // I Am Alive
    {0x58410B42, kReadbackFast | kZeroPage},  // Battle: Los Angeles (#788)
    {0x58410B52, kAccurateTargets | kNoPromotion},  // Warhammer 40,000: Kill Team (#341)
    {0x584111E8, kZeroPage},  // State of Decay
    {0x58411233, kReadbackFast},  // Alan Wake's American Nightmare (#353)
    {0x5841123F, kReadbackFast},  // Rayman 3 HD (#652)
    {0x5841124B, kReadbackFast},  // The Expendables 2 Videogame (#430)
    {0x5841125A, kReadbackFast},  // Counter-Strike: GO (#212)
    {0x58411293, kReadbackFast},  // Narco Terror (#343)
    {0x584113BC, kReadbackFast},  // Magrunner: Dark Pulse (#355)
    {0x584113BF, kReadbackFast},  // Far Cry 3: Blood Dragon (XBLA) (#786)
    {0x584113C5, kReadbackFast},  // (#865)
    {0x58411401, kReadbackFull},  // Trials Fusion (#1038)
    {0x5841141A, kAccurateTargets},  // Contrast (#797)
    {0x5841145E, kReadbackFast},  // Max: The Curse of Brotherhood (#918)
    {0x5A4507DA, kReadbackFast},  // Two Worlds II (#252)
    {0xDEADBEEF, kAccurateTargets},  // Justice League Arcade (#1117)
};
// clang-format on

// The flags of a title, 0 for one that needs nothing.
inline uint32_t SettingsOf(uint32_t title_id) {
  const auto* found = std::lower_bound(
      std::begin(kTitleSettings), std::end(kTitleSettings), title_id,
      [](const TitleSettings& row, uint32_t id) { return row.title_id < id; });
  return found != std::end(kTitleSettings) && found->title_id == title_id ? found->flags : 0;
}

}  // namespace titles
}  // namespace ucl

#endif
