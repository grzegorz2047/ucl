// Tests of the virtual Kinect's plain C++ (../src/kinect, all but the .cc files). From cores/x360:
//   g++ -std=c++20 -Wall -Wextra -Werror -Isrc test/kinect_test.cc -o kinect_test && ./kinect_test
// The PowerPC code in here is written for these tests; none of it is from a title.
#include <cstdio>
#include <initializer_list>
#include <map>

#include "kinect/body.h"
#include "kinect/camera_picture.h"
#include "kinect/code.h"
#include "kinect/microphone.h"
#include "kinect/picture.h"
#include "kinect/player.h"
#include "kinect/skeleton.h"
#include "kinect/stand_in.h"

using namespace ucl::kinect;
using std::chrono::milliseconds;

namespace {

int g_failed = 0, g_checks = 0;
#define CHECK(what)                                               \
  do {                                                            \
    ++g_checks;                                                   \
    if (!(what)) {                                                \
      ++g_failed;                                                 \
      std::printf("%s:%d: failed: %s\n", __FILE__, __LINE__, #what); \
    }                                                             \
  } while (0)

bool Near(float a, float b, float by = 0.01f) { return std::fabs(a - b) <= by; }

const Clock::time_point kStart = Clock::time_point{} + std::chrono::hours(1);

// An adult who stands with the arms down, as large as `size` says.
Frame Standing(float size = 1) {
  Frame frame;
  const auto set = [&](size_t n, float x, float y, float z) {
    frame.joints[n] = {x * size, y * size, z * size, 1};
  };
  set(0, 0, 0, 0);
  set(1, 0, 0.25f, 0);
  set(2, 0, 0.52f, 0);
  set(3, 0, 0.72f, 0);
  for (int side = 0; side < 2; ++side) {
    const float x = side ? 1.0f : -1.0f;
    const size_t* arm = kArms[side];
    set(arm[0], x * 0.18f, 0.48f, 0);
    set(arm[1], x * 0.18f, 0.18f, 0);
    set(arm[2], x * 0.18f, -0.08f, 0);
    set(arm[3], x * 0.18f, -0.16f, 0);
    const size_t hip = side ? kRightHip : kLeftHip;
    set(hip, x * 0.1f, -0.02f, 0);
    set(hip + 1, x * 0.1f, -0.42f, 0);
    set(hip + 2, x * 0.1f, -0.82f, 0);
    set(hip + 3, x * 0.1f, -0.87f, 0.1f);
  }
  frame.tracked = true;
  frame.sequence = 1;
  frame.session = 1;
  frame.received = kStart;
  return frame;
}

uint32_t Load(const uint8_t* at) {
  return uint32_t(at[0]) << 24 | uint32_t(at[1]) << 16 | uint32_t(at[2]) << 8 |
         at[3];
}
float LoadFloat(const uint8_t* at) { return std::bit_cast<float>(Load(at)); }

// --- The body ---

void BodyIsAnAdult() {
  // The phone's child of 60 % gets an adult's arms.
  Body body;
  const Frame out = body.Update(Standing(0.65f), kStart);
  CHECK(Near(Distance(out.joints[0], out.joints[2]), kTorso));
  for (const auto& arm : kArms) {
    for (int bone = 0; bone < 3; ++bone) {
      CHECK(Near(Distance(out.joints[arm[bone]], out.joints[arm[bone + 1]]),
                 kAdultArm[bone]));
    }
  }

  // Short arms on a full body reach at least 90 % of an adult's.
  Frame short_arms = Standing();
  for (const auto& arm : kArms) {
    for (int n = 1; n < 4; ++n) {
      Joint& joint = short_arms.joints[arm[n]];
      joint.y = 0.48f + (joint.y - 0.48f) * 0.6f;
    }
  }
  Body other;
  const Frame longer = other.Update(short_arms, kStart);
  CHECK(Near(Distance(longer.joints[4], longer.joints[7]), 0.9f * 0.64f));
}

void BodyKeepsItsPlace() {
  // A lasting error of the distance goes; a step does not.
  Body body;
  Frame far = Standing();
  for (Joint& joint : far.joints) {
    joint.z -= 1;
  }
  CHECK(Near(body.Update(far, kStart).joints[0].z, 0));

  Frame step = far;
  for (Joint& joint : step.joints) {
    joint.z += 0.3f;
  }
  step.sequence = 2;
  step.received = kStart + milliseconds(66);
  CHECK(Near(body.Update(step, kStart + milliseconds(132)).joints[0].z, 0.3f));

  // "Recenter" on the phone is taken at once.
  Frame recentred = Standing();
  recentred.sequence = 3;
  recentred.received = kStart + milliseconds(132);
  CHECK(Near(body.Update(recentred, recentred.received).joints[0].z, 0));
}

void PosesAreEased() {
  Body body;
  body.Update(Standing(), kStart);
  Frame moved = Standing();
  moved.sequence = 2;
  moved.received = kStart + milliseconds(100);
  for (Joint& joint : moved.joints) {
    joint.x += 0.2f;
  }
  const auto x = [&](int ms) {
    return body.Update(moved, kStart + milliseconds(ms)).joints[0].x;
  };
  CHECK(Near(x(100), 0));
  CHECK(Near(x(150), 0.1f));
  CHECK(Near(x(200), 0.2f));
  CHECK(Near(x(300), 0.2f));

  // One that arrives on the way goes on from there.
  Frame next = moved;
  next.sequence = 3;
  next.received = kStart + milliseconds(300);
  for (Joint& joint : next.joints) {
    joint.x += 0.2f;
  }
  body.Update(next, next.received);
  const Frame half = body.Update(next, kStart + milliseconds(400));
  Frame last = next;
  last.sequence = 4;
  last.received = kStart + milliseconds(400);
  CHECK(Near(body.Update(last, last.received).joints[0].x, half.joints[0].x));

  Frame gone = last;
  gone.tracked = false;
  CHECK(!body.Update(gone, kStart + milliseconds(500)).tracked);
}

void ForearmDoesNotFlip() {
  ForearmSides sides;
  Frame pose = Standing();
  const auto point = [&pose](float z) {  // the left forearm, at the camera or away
    pose.joints[5] = {-0.18f, 0.3f, 0, 1};
    pose.joints[6] = {-0.18f, 0.5f, z, 1};
    pose.joints[7] = {-0.18f, 0.55f, z * 1.3f, 1};
  };
  point(0.17f);
  sides.Apply(pose);
  CHECK(Near(pose.joints[6].z, 0.17f));
  for (int n = 0; n < 6; ++n) {
    point(-0.17f);
    sides.Apply(pose);
    CHECK(Near(pose.joints[6].z, 0.17f));
  }
  for (int n = 0; n < 4; ++n) {
    point(-0.17f);
    sides.Apply(pose);
  }
  CHECK(Near(pose.joints[6].z, -0.17f));

  // A jump for one pose is not seen at all.
  ForearmSides other;
  for (float z : {0.17f, -0.17f, 0.17f}) {
    point(z);
    other.Apply(pose);
    CHECK(Near(pose.joints[6].z, 0.17f));
  }
}

void ArmBehindGoesInFront() {
  ArmsInFront front;
  Frame pose = Standing();
  pose.joints[5] = {-0.18f, 0.45f, -0.2f, 1};
  pose.joints[6] = {-0.18f, 0.45f, -0.4f, 1};
  pose.joints[7] = {-0.18f, 0.45f, -0.5f, 1};
  front.Apply(pose);
  CHECK(Near(pose.joints[7].z, 0.5f));
  // The arm that hangs stays.
  CHECK(Near(pose.joints[11].z, 0));
}

// --- The skeleton ---

void SkeletonFrame() {
  std::vector<uint8_t> bytes(kSkeletonFrameBytes + 1, 0xCD);
  Frame pose = Standing();
  pose.joints[7].confidence = 0.3f;
  pose.joints[11].confidence = 0;
  WriteSkeletonFrame(bytes.data(), pose, 7, 0x100000002ull, 5, {0, 1});
  const uint8_t* frame = bytes.data();
  CHECK(bytes.back() == 0xCD);
  CHECK(Load(frame) == 1 && Load(frame + 4) == 2 && Load(frame + 8) == 7);
  CHECK(LoadFloat(frame + 0x14) == 1 && LoadFloat(frame + 0x1C) == 0.8f);
  const uint8_t* body = frame + 0x30;
  CHECK(Load(body) == 2 && Load(body + 4) == 5);
  CHECK(Load(body + 8) == 0 && Load(body + 12) == 1);
  // The head, 0.72 m over the hips.
  const uint8_t* head = body + 0x20 + 3 * 16;
  CHECK(Near(LoadFloat(head + 4), 0.82f) && Near(LoadFloat(head + 8), 2.5f));
  CHECK(LoadFloat(head + 12) == 1);
  // The player's right side has negative x.
  CHECK(LoadFloat(body + 0x20 + 8 * 16) < 0);
  CHECK(Load(body + 0x160 + 3 * 4) == 2);
  CHECK(Load(body + 0x160 + 7 * 4) == 1);
  CHECK(Load(body + 0x160 + 11 * 4) == 0);
  CHECK(LoadFloat(body + 0x20 + 11 * 16 + 12) == 0);
  for (int n = 1; n < 6; ++n) {
    CHECK(Load(body + n * 0x1C0) == 0);
    CHECK(Load(body + n * 0x1C0 + 8) == kNoEnrollment);
    CHECK(Load(body + n * 0x1C0 + 12) == kNoUser);
  }

  WriteSkeletonFrame(bytes.data(), pose, 8, 0, 5, {});
  CHECK(Load(body) == 2 && Load(body + 8) == kNoEnrollment);
  WriteSkeletonFrame(bytes.data(), pose, 9, 0, 0, {0, 1});
  CHECK(Load(body) == 0 && Load(body + 12) == kNoUser);
}

void TrackingIds() {
  TrackingId ids;
  Frame here = Standing(), gone = Standing();
  gone.tracked = false;
  CHECK(ids.Update(gone, kStart) == 0);
  CHECK(ids.Update(here, kStart) == 1);
  CHECK(ids.Update(gone, kStart + milliseconds(100)) == 0);
  CHECK(ids.Update(here, kStart + milliseconds(1900)) == 1);
  CHECK(ids.Update(gone, kStart + milliseconds(2000)) == 0);
  CHECK(ids.Update(here, kStart + milliseconds(4100)) == 2);
  here.session = 2;
  CHECK(ids.Update(here, kStart + milliseconds(4200)) == 3);
}

// --- The pictures ---

void SticksBringTheBodyBack() {
  StandIn stand_in;
  TrackingId ids;
  Frame here = Standing(), gone;
  here.session = 5;
  auto now = kStart;
  const auto step = [&](const Frame& body, bool pressed, int ms) {
    now += milliseconds(ms);
    Frame out = stand_in.Apply(body, pressed, now);
    CHECK(out.stand_in == (out.tracked && !body.tracked));
    return out;
  };
  CHECK(ids.Update(step(here, true, 0), now) == 1);
  // Not at once, and not for a short press.
  CHECK(!step(gone, true, 2500).tracked && !stand_in.Lost(now));
  CHECK(!step(gone, false, 1000).tracked && stand_in.Lost(now));
  CHECK(!step(gone, true, 100).tracked && !step(gone, true, 400).tracked);
  Frame back = step(gone, true, 200);
  CHECK(ids.Update(back, now) == 1 && back.received == now && !stand_in.Lost(now));
  CHECK(back.joints[kHead].y == here.joints[kHead].y);
  // The phone's body takes over, also as another session, and keeps the name after a short gap.
  here.session = 9;
  back = step(here, true, 100);
  CHECK(!back.stand_in && ids.Update(back, now) == 1);
  CHECK(!ids.Update(step(gone, false, 100), now) && ids.Update(step(here, false, 500), now) == 1);
  here.session = 10;
  CHECK(ids.Update(step(here, false, 100), now) == 2);
  // Until it is let go, or for ten seconds and then not before it is pressed again.
  CHECK(!step(gone, true, 4000).tracked && step(gone, true, 600).tracked);
  CHECK(!step(gone, false, 100).tracked && !step(gone, true, 100).tracked);
  CHECK(step(gone, true, 600).tracked && step(gone, true, 9900).tracked);
  CHECK(!step(gone, true, 100).tracked && !step(gone, true, 5000).tracked);
  CHECK(!step(gone, false, 100).tracked && !step(gone, true, 100).tracked);
  CHECK(step(gone, true, 600).tracked);
  // Without a body before, one that stands.
  StandIn first;
  CHECK(!first.Apply(gone, true, kStart).tracked);
  const Frame made = first.Apply(gone, true, kStart + milliseconds(600));
  CHECK(made.tracked && made.joints[kHead].y > 0.6f && made.session);
}

void DepthPicture() {
  std::vector<uint16_t> depth;
  DrawDepth(Standing(), depth);
  CHECK(depth.size() == kPixels);
  // The chest: 2.5 m less its radius of 0.19 m, 250 to the metre.
  const Point chest = SensorSpace(Standing().joints[kSpine]);
  const int y = int(240 - 525 * chest.y / chest.z);
  const uint16_t middle = depth[size_t(y) * kWidth + 320];
  CHECK(middle > 570 && middle < 585);
  CHECK(depth[0] == kNoDepth);
  // The library mirrors depth against the skeleton: a hand to the player's right is on the right.
  Frame right = Standing();
  for (int n = 1; n < 4; ++n) {
    right.joints[kArms[1][n]] = {0.18f + 0.2f * n, 0.48f, 0, 1};
  }
  DrawDepth(right, depth);
  int left_count = 0, right_count = 0;
  for (size_t at = 0; at < kPixels; ++at) {
    if (depth[at] != kNoDepth) {
      ++(at % kWidth < 320 ? left_count : right_count);
    }
  }
  CHECK(right_count > left_count);

  std::vector<uint8_t> packed(kPackedDepthBytes + 1, 0xCD);
  PackDepth(depth, packed.data());
  CHECK(packed.back() == 0xCD);
  bool same = true;
  for (size_t at = 0; at < kPixels; ++at) {
    uint32_t value = 0;
    for (size_t bit = at * 11; bit < at * 11 + 11; ++bit) {
      value = value << 1 | (packed[bit / 8] >> (7 - bit % 8) & 1);
    }
    same &= value == depth[at];
  }
  CHECK(same);

  std::vector<uint8_t> words(kDepthBytes + 1, 0xCD);
  WordDepth(depth, words.data());
  CHECK(words.back() == 0xCD && words[0] == 0 && words[1] == 0);

  Frame gone = Standing();
  gone.tracked = false;
  DrawDepth(gone, depth);
  CHECK(std::count(depth.begin(), depth.end(), kNoDepth) == long(kPixels));
}

void ColorPicture() {
  std::vector<uint8_t> figure;
  DrawFigure(Standing(), figure);
  const Point head = SensorSpace(Standing().joints[kHead]);
  const size_t at =
      size_t(240 - 571.26f * head.y / head.z) * kWidth + 320;
  CHECK(figure[at] == kTorsoShade && figure[0] == kBackground);
  CHECK(std::count(figure.begin(), figure.end(), kLeftShade) > 100);
  CHECK(std::count(figure.begin(), figure.end(), kRightShade) > 100);

  std::vector<uint8_t> mosaic(kMosaicBytes + 1, 0xCD);
  MosaicFigure(figure, mosaic.data());
  const uint8_t* back = kShades[kBackground];
  CHECK(mosaic.back() == 0xCD);
  CHECK(mosaic[0] == back[1] && mosaic[1] == back[0]);
  CHECK(mosaic[kWidth] == back[2] && mosaic[kWidth + 1] == back[1]);

  std::vector<uint8_t> uyvy(kUyvyBytes + 1, 0xCD);
  UyvyFigure(figure, uyvy.data());
  CHECK(uyvy.back() == 0xCD);
  CHECK(uyvy[1] == uyvy[3] && uyvy[1] > 38 && uyvy[1] < 50);
  CHECK(uyvy[0] > 128 && uyvy[2] < 128);  // bluish
}

// Limbs out of the picture must not write outside it.
void PicturesStayInside() {
  Frame odd = Standing();
  odd.joints[7] = {50, 50, 50, 1};
  odd.joints[11] = {-50, -50, -50, 1};
  odd.joints[3] = {0, 1e9f, 0, 1};
  std::vector<uint16_t> depth;
  std::vector<uint8_t> figure;
  DrawDepth(odd, depth);
  DrawFigure(odd, figure);
  CHECK(depth.size() == kPixels && figure.size() == kPixels);
}

// --- The title's code ---

struct Program {
  static constexpr uint32_t kBase = 0x82000000;
  std::vector<uint8_t> bytes = std::vector<uint8_t>(0x4000);

  void Put(uint32_t address, std::initializer_list<uint32_t> words) {
    for (uint32_t word : words) {
      Store32(&bytes[address - kBase], word);
      address += 4;
    }
  }
  operator Code() const { return {bytes.data(), bytes.size(), kBase}; }
};
uint32_t Bl(uint32_t from, uint32_t to) {
  return 0x48000001 | ((to - from) & 0x03FFFFFC);
}
uint32_t B(uint32_t from, uint32_t to) { return Bl(from, to) & ~1u; }

void Instructions() {
  CHECK(BranchTarget(0x82000100, Bl(0x82000100, 0x82000000), true) ==
        0x82000000);
  CHECK(BranchTarget(0x82000100, B(0x82000100, 0x82001000), false) ==
        0x82001000);
  CHECK(!BranchTarget(0x82000100, B(0x82000100, 0x82001000), true));
  CHECK(Reads(0x38640001, 4) && Writes(0x38640001, 3));   // addi r3,r4,1
  CHECK(!Reads(0x38800001, 4) && Writes(0x38800001, 4));  // li r4,1
  CHECK(Reads(0x90830000, 4) && !Writes(0x90830000, 4));  // stw r4,0(r3)
  CHECK(Reads(0x7C9F2378, 4) && Writes(0x7C9F2378, 31));  // mr r31,r4
  CHECK(!Reads(0x7D8802A6, 12) && Writes(0x7D8802A6, 12));  // mflr r12
}

void SkeletonFunction() {
  const std::initializer_list<uint32_t> function = {
      kMflrR12,
      0x2B031F40,  // cmplwi cr6,r3,8000
      0x1D6BD8F0,  // mulli r11,r11,-10000
      0x6063048F,  // ori r3,r3,0x48F
      0x38A00AB0,  // li r5,0xAB0
      kBlr};
  Program program;
  program.Put(0x82001000, function);
  CHECK(FindSkeletonGetNextFrame(program) == std::vector{0x82001000u});
  program.Put(0x82002000, function);
  CHECK(FindSkeletonGetNextFrame(program).size() == 2);
  // The marks in two functions are none.
  Program split;
  split.Put(0x82001000, {kMflrR12, 0x2B031F40, 0x1D6BD8F0, kMflrR12, 0x6063048F,
                         0x38A00AB0, kBlr});
  CHECK(FindSkeletonGetNextFrame(split).empty());
  CHECK(FindSkeletonGetNextFrame({}).empty());
}

Program WithIdentityCallback(uint32_t refresh_first) {
  Program program;
  // Messages 0x2C00B to 0x2C00F; the table at 82000200, the cases from 82001100.
  program.Put(0x82001000, {
                              kMflrR12,
                              0x3D63FFFD,  // addis r11,r3,-3
                              0x396B3FF5,  // addi r11,r11,0x3FF5
                              0x2B0B0004,  // cmplwi cr6,r11,4
                              0x41990100,  // bgt cr6
                              0x3D808200,  // lis r12,0x8200
                              0x398C0200,  // addi r12,r12,0x200
                              0x7C0C58AE,  // lbzx r0,r12,r11
                              0x5400103A,  // slwi r0,r0,2
                              0x3D808200,  // lis r12,0x8200
                              0x398C1100,  // addi r12,r12,0x1100
                              0x7D8C0214,  // add r12,r12,r0
                              0x7D8903A6,  // mtctr r12
                              0x4E800420,  // bctr
                          });
  program.Put(0x82000200, {0x00000000});
  program.Put(0x82000204, {0x02000000});
  program.Put(0x82001108, {Bl(0x82001108, 0x82001200), B(0x8200110C, 0x82001104)});
  program.Put(0x82001200, {kMflrR12, refresh_first, 0x38800000, kBlr});
  return program;
}

void IdentityCallbacks() {
  const uint32_t mr_r31_r3 = 0x7C7F1B78, mr_r31_r4 = 0x7C9F2378;
  CHECK(CheckIdentityCallback(WithIdentityCallback(mr_r31_r3), 0x82001000).ok);
  CHECK(!CheckIdentityCallback(WithIdentityCallback(mr_r31_r4), 0x82001000).ok);
  CHECK(!CheckIdentityCallback(WithIdentityCallback(mr_r31_r3), 0x82001004).ok);
  CHECK(!CheckIdentityCallback(WithIdentityCallback(mr_r31_r3), 0x90000000).ok);
  CHECK(!CheckIdentityCallback({}, 0x82001000).ok);
  // A helper that saves registers does not count as a use of the buffer.
  Program program = WithIdentityCallback(Bl(0x82001204, 0x82001300));
  program.Put(0x82001300, {0xFBC1FFF0, 0xFBE1FFF8, kBlr});  // std r30, r31
  CHECK(CheckIdentityCallback(program, 0x82001000).ok);
  program.Put(0x82001208, {mr_r31_r4});
  CHECK(!CheckIdentityCallback(program, 0x82001000).ok);
}

void HandReaches() {
  Program program;
  const auto put = [&program](uint32_t at) {
    program.Put(at, {
                        0x3D608200,  // lis r11,0x8200
                        0xC01E2710,  // lfs f0,0x2710(r30)
                        0x394B0300,  // addi r10,r11,0x300
                        0xC1AB0000,  // lfs f13,0(r11)
                        0xC1AA0000,  // lfs f13,0(r10)
                        0xC18A0004,  // lfs f12,4(r10)
                        0xC16A0008,  // lfs f11,8(r10)
                    });
  };
  put(0x82001000);
  program.Put(0x82000300, {std::bit_cast<uint32_t>(0.35f),
                           std::bit_cast<uint32_t>(-0.6f),
                           std::bit_cast<uint32_t>(0.6f)});
  const HandReach reach = FindHandReach(program);
  CHECK(reach.site == 0x82001000 && reach.r11 == 0xFFFFFFFF82000000ull);
  CHECK(reach.reach == 0.35f && reach.direction == 0.6f);
  put(0x82002000);
  CHECK(!FindHandReach(program).site);
  CHECK(!FindHandReach(Program{}).site);
}

void IdentityFunctionsFound() {
  Program program;
  const auto identify = [&program](uint32_t at, uint32_t size) {
    program.Put(at, {
                        kMflrR12,
                        0x6063048F,         // ori r3,r3,0x48F
                        0x60630057,         // ori r3,r3,0x57
                        0x1D6B0000 | size,  // mulli r11,r11,size
                        0x2B040000,         // cmplwi cr6,r4,0
                        0x38600001,         // li r3,1
                        Bl(at + 24, 0x82003000), kBlr,
                    });
  };
  identify(0x82001000, 0x160);
  program.Put(0x82002000, {
                              kMflrR12,
                              0x2B030008,  // cmplwi cr6,r3,8
                              0x60630057,  // ori r3,r3,0x57
                              0x396000FE,  // li r11,0xFE
                              0x3D604000,  // lis r11,0x4000
                              0x616B0001,  // ori r11,r11,1
                              0x60630005,  // ori r3,r3,5
                              kBlr,
                          });
  IdentityFunctions found = FindIdentityFunctions(program);
  CHECK(found.identify == 0x82001000 && found.enrollment == 0x82002000);
  CHECK(found.newer);
  identify(0x82001000, 0x150);
  CHECK(!FindIdentityFunctions(program).newer);
  identify(0x82001800, 0x150);
  CHECK(!FindIdentityFunctions(program).identify);
}

void SpeechCalls() {
  std::map<uint32_t, uint32_t> memory;
  const auto read = [&memory](uint32_t address, uint32_t* word) {
    const auto at = memory.find(address);
    if (at == memory.end()) {
      return false;
    }
    *word = at->second;
    return true;
  };
  const auto put = [&memory](uint32_t at, std::initializer_list<uint32_t> words) {
    for (uint32_t word : words) {
      memory[at] = word;
      at += 4;
    }
  };
  for (uint32_t at = 0x1000; at < 0x3000; at += 4) {
    memory[at] = 0x60000000;  // nop
  }
  CHECK(SpeechCallAt(0x1100, read) == SpeechCall::kNone);
  put(0x1100 - 12, {0x7C7F1B79, 0x40800010, 0x48000101,  // mr. bge bl
                    0x546B07BC, 0x216B0000, 0x7D6B5910, 0x7D7F1838});
  CHECK(SpeechCallAt(0x1100, read) == SpeechCall::kStart);
  put(0x1200 - 16, {0x2F030102, 0x409A0010, 0x60000000, 0x48000101,
                    0x546B07BD, 0x41820010});
  CHECK(SpeechCallAt(0x1200, read) == SpeechCall::kRead);
  // Through the library's wrapper: the return address is in the caller's frame.
  put(0x2000, {0x2100});
  put(0x2100 - 8, {0x1200});
  CHECK(FindSpeechCall(0x1400, 0x2000, read) == SpeechCall::kRead);
  CHECK(FindSpeechCall(0x1400, 0x2200, read) == SpeechCall::kNone);
  CHECK(FindSpeechCall(0x9000, 0x9000, read) == SpeechCall::kNone);
}

// --- The player ---

void PlayerIsTheProfile() {
  Player player;
  const Frame pose = Standing();
  CHECK(player.Now(pose, 1, kStart).user == kNoUser);
  CHECK(player.Deliver(pose, 1, 0b0110, kStart).user == 1);
  CHECK(player.Now(pose, 0b0110, kStart + milliseconds(100)).user == 1);
  // They keep their slot, and are gone when the title reads no frames.
  CHECK(player.Deliver(pose, 1, 0b0111, kStart).user == 1);
  CHECK(player.Now(pose, 0b0111, kStart + milliseconds(501)).user == kNoUser);
  CHECK(player.Deliver(pose, 1, 0b0001, kStart).user == 0);
  CHECK(player.Deliver(pose, 1, 0, kStart).enrollment == kNoEnrollment);
  CHECK(player.Deliver(pose, 0, 1, kStart).user == kNoUser);
  CHECK(player.Now(pose, 1, kStart).user == kNoUser);
}

void IdentityRequests() {
  Player player;
  player.Deliver(Standing(), 3, 1, kStart);
  CHECK(player.Identify(3, false, 0x82001000, 0) == kInvalidArgument);
  CHECK(player.Identify(4, true, 0x82001000, 0) == kBodyNotTracked);
  CHECK(player.Identify(3, true, 0, 0) == kInvalidArgument);
  CHECK(player.Identify(3, true, 0x82001000, 9) == kPending);
  CHECK(player.Identify(3, true, 0x82001000, 9) == kPending);  // once
  for (int n = 0; n < 14; ++n) {
    CHECK(player.TakeDue().empty());
  }
  const auto due = player.TakeDue();
  CHECK(due.size() == 1 && due[0].tracking_id == 3 && due[0].context == 9);
  CHECK(player.TakeDue().empty());
  CHECK(player.Unidentified(3, kStart + std::chrono::minutes(1)));
  player.SetIdentified(3);
  CHECK(!player.Unidentified(3, kStart));
  // The next body gets the player after 1.5 s.
  CHECK(player.Unidentified(4, kStart));
  CHECK(player.Unidentified(4, kStart + milliseconds(1400)));
  CHECK(!player.Unidentified(4, kStart + milliseconds(1500)));

  // A title that never asks.
  Player quiet;
  CHECK(quiet.Unidentified(1, kStart));
  CHECK(quiet.Unidentified(1, kStart + std::chrono::seconds(19)));
  CHECK(!quiet.Unidentified(1, kStart + std::chrono::seconds(20)));
  CHECK(!quiet.Unidentified(0, kStart));
}

void IdentityMessages() {
  uint8_t message[kIdentityMessageBytes];
  WriteIdentityMessage(message, true, false, 5, {0, 2});
  CHECK(Load(message) == 1 && Load(message + 4) == 5);
  CHECK(Load(message + 12) == 0 && Load(message + 16) == 1);
  WriteIdentityMessage(message, true, true, 5, {});
  CHECK(Load(message + 8) == 5);
  CHECK(Load(message + 20) == kNoEnrollment && Load(message + 24) == 0);
  WriteIdentityMessage(message, false, true, 5, {0, 2});
  CHECK(Load(message) == 0 && Load(message + 24) == 0);
}

void Hands() {
  Frame pose = Standing();
  CHECK(ReachOf(pose, 0).reach == 0 && ReachOf(pose, 0).cursor_y == 1.125f);
  CHECK(Resting(pose, 0) && Resting(pose, 1));
  // The right arm at the screen.
  pose.joints[9] = {0.18f, 0.48f, 0.3f, 1};
  pose.joints[10] = {0.18f, 0.48f, 0.56f, 1};
  pose.joints[11] = {0.18f, 0.48f, 0.64f, 1};
  const Hand hand = ReachOf(pose, 1);
  CHECK(Near(hand.reach, 0.64f) && Near(hand.direction.z, -1));
  CHECK(Near(hand.cursor_x, -0.225f) && Near(hand.cursor_y, 0));
  CHECK(!Resting(pose, 1));
  pose.joints[11].confidence = 0.4f;
  CHECK(ReachOf(pose, 1).reach == 0);
}

// A title's memory of which only what was written to can be used.
struct SoundMemory {
  std::map<uint32_t, uint8_t> bytes;
  void Add(uint32_t address, uint32_t size) {
    for (uint32_t n = 0; n < size; ++n) {
      bytes[address + n] = 0xCC;
    }
  }
  void Write(uint32_t address, uint32_t word) {
    for (int n = 0; n < 4; ++n) {
      bytes[address + n] = uint8_t(word >> (24 - 8 * n));
    }
  }
  bool Read(uint32_t address, uint32_t* word) {
    if (!Writable(address, 4)) {
      return false;
    }
    *word = 0;
    for (int n = 0; n < 4; ++n) {
      *word = *word << 8 | bytes[address + n];
    }
    return true;
  }
  bool Writable(uint32_t address, uint32_t size) {
    for (uint32_t n = 0; n < size; ++n) {
      if (!bytes.count(address + n)) {
        return false;
      }
    }
    return address && size;
  }
  void Clear(uint32_t address, uint32_t size) {
    for (uint32_t n = 0; n < size; ++n) {
      bytes[address + n] = 0;
    }
  }
  void Write16(uint32_t address, uint16_t value) {
    bytes[address] = uint8_t(value >> 8);
    bytes[address + 1] = uint8_t(value);
  }
};

void Microphones() {
  constexpr uint32_t kAt = 0x1000;
  SoundMemory memory;
  memory.Add(kAt, 0x70);
  memory.Write(kAt, 0x68);
  for (uint32_t n = 0; n < 5; ++n) {
    const uint32_t size = n ? 0x400 : 0x200;
    memory.Write(kAt + 4 + 4 * n, 0x2000 + n * 0x1000);
    memory.Write(kAt + 0x18 + 4 * n, size);
    memory.Add(0x2000 + n * 0x1000, size + 1);
  }
  CHECK(ValidRequest(memory, kAt));
  CHECK(!ValidRequest(memory, 0));
  FillWithSilence(memory, kAt, 0xFFFD);
  uint32_t word = 0;
  CHECK(memory.Read(kAt + 0x40, &word) && word == 0xFFFDCCCC);
  CHECK(memory.Read(kAt + 0x44, &word) && word == 0);
  CHECK(memory.Read(kAt + 0x48, &word) && word == 0);
  CHECK(memory.Read(kAt + 0x4C, &word) && word == 0xCCCCCCCC);
  CHECK(memory.bytes[0x2000] == 0 && memory.bytes[0x21FF] == 0);
  CHECK(memory.bytes[0x2200] == 0xCC);
  CHECK(memory.bytes[0x63FF] == 0 && memory.bytes[0x6400] == 0xCC);
  // Nothing is written for a request that is no longer right.
  memory.Write(kAt + 0x18, 0x202);
  FillWithSilence(memory, kAt, 1);
  CHECK(memory.Read(kAt + 0x40, &word) && word == 0xFFFDCCCC);
  memory.Write(kAt + 0x18, 0x200);
  memory.Write(kAt, 0x64);
  CHECK(!ValidRequest(memory, kAt));

  // Each block has the number of the one before plus 3. As the library counts, they start anew where
  // the 16 bits do.
  int blocks = 0;
  for (uint32_t tic = 0x10000; tic < 0x20000; ++tic) {
    if (BlockEnds(tic)) {
      CHECK(BlockSequence(tic) == uint16_t(3 * blocks - 3));
      ++blocks;
    }
  }
  CHECK(blocks == 21846);
  CHECK(TicAt(TicStart(1000)) == 1000 && TicAt(TicStart(1000) - 1) == 999);
  CHECK(TicAt(1000000000) == 187);

  SoundRequests requests;
  CHECK(!requests.Take(3));
  for (uint32_t n = 0; n < 8; ++n) {
    CHECK(requests.Add({n, n + 100}));
  }
  CHECK(!requests.Add({8, 108}));
  CHECK(!requests.Take(4) && !requests.Take(5));
  const auto first = requests.Take(6);
  CHECK(first && first->request == 0 && first->event == 100);
  const auto second = requests.Take(9);
  CHECK(second && second->request == 1);
  requests.Clear();
  CHECK(!requests.Take(12));
}

}  // namespace

void CameraPicture() {
  // Left half red, right half blue; the lower half darker.
  constexpr int kW = 160, kH = 120;
  std::vector<uint8_t> rgb(kW * kH * 3), scaled, mosaic(kMosaicBytes), uyvy(kUyvyBytes);
  for (int y = 0; y < kH; ++y) {
    for (int x = 0; x < kW; ++x) {
      rgb[(y * kW + x) * 3 + (x < kW / 2 ? 0 : 2)] = y < kH / 2 ? 200 : 100;
    }
  }
  ScalePicture(rgb.data(), kW, kH, scaled);
  CHECK(scaled.size() == kPixels * 3);
  const auto at = [&](int x, int y, int channel) { return scaled[(size_t(y) * kWidth + x) * 3 + channel]; };
  CHECK(at(0, 0, 0) == 200 && at(0, 0, 1) == 0 && at(0, 0, 2) == 0);
  CHECK(at(639, 479, 0) == 0 && at(639, 479, 2) == 100);
  CHECK(at(319, 10, 0) + at(320, 10, 0) == 200 && at(319, 10, 0) > at(320, 10, 0));
  CHECK(at(10, 239, 0) == 163 && at(10, 240, 0) == 138);  // 5 to 3, rounded
  MosaicPicture(scaled, mosaic.data());
  // G R / B G
  CHECK(mosaic[0] == 0 && mosaic[1] == 200 && mosaic[640] == 0 && mosaic[641] == 0);
  CHECK(mosaic[600] == 0 && mosaic[601] == 0 && mosaic[640 + 600] == 200);
  UyvyPicture(scaled, uyvy.data());
  CHECK(uyvy[0] == 94 && uyvy[1] == 60 && uyvy[2] == 228 && uyvy[3] == 60);
  // One of its own size and one of a single pixel stay as they are.
  std::vector<uint8_t> whole(kPixels * 3);
  for (size_t n = 0; n < whole.size(); ++n) {
    whole[n] = uint8_t(n * 7);
  }
  ScalePicture(whole.data(), kWidth, kHeight, scaled);
  CHECK(scaled == whole);
  const uint8_t one[3] = {1, 2, 255};
  ScalePicture(one, 1, 1, scaled);
  CHECK(scaled[0] == 1 && scaled[1] == 2 && scaled[2] == 255 && scaled.back() == 255);
}

int main() {
  BodyIsAnAdult();
  BodyKeepsItsPlace();
  PosesAreEased();
  ForearmDoesNotFlip();
  ArmBehindGoesInFront();
  SkeletonFrame();
  TrackingIds();
  SticksBringTheBodyBack();
  DepthPicture();
  ColorPicture();
  CameraPicture();
  PicturesStayInside();
  Instructions();
  SkeletonFunction();
  IdentityCallbacks();
  HandReaches();
  IdentityFunctionsFound();
  SpeechCalls();
  PlayerIsTheProfile();
  IdentityRequests();
  IdentityMessages();
  Hands();
  Microphones();
  std::printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed != 0;
}
