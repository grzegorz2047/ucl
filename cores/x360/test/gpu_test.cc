// Tests of ../src/gpu. From cores/x360:
//   g++ -std=c++20 -Wall -Wextra -Werror -Isrc test/gpu_test.cc -o gpu_test && ./gpu_test
#include <cstdio>

#include "gpu/export_loss.h"
#include "gpu/picture.h"
#include "gpu/resolution_scale.h"
#include "gpu/resolve_copies.h"

using ucl::gpu::ExportLoss;
using ucl::gpu::ResolveCopies;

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

constexpr uint32_t kNone = UINT32_MAX;
constexpr uint32_t kMiB = 1024 * 1024;

// A title with `passes` resolves of one picture in every frame and a GPU `behind` frames behind, one
// submission a frame. Returns how late the copies were at most after the first frames.
uint64_t Play(uint32_t passes, uint64_t behind, uint32_t size) {
  ResolveCopies copies;
  struct {
    uint64_t frame = 0;
    uint32_t pass = 0;
  } holds[ResolveCopies::kMaxCopies];
  uint64_t latest = 0;
  for (uint64_t frame = 1; frame < 400; ++frame) {
    const uint64_t completed = frame > behind ? frame - behind : 0;
    for (uint32_t pass = 1; pass <= passes; ++pass) {
      const auto choice = copies.Choose(frame, frame, completed, size, kNone);
      CHECK(choice.write < ResolveCopies::kMaxCopies);
      CHECK(choice.read != int32_t(choice.write));
      if (choice.read >= 0) {
        CHECK(holds[choice.read].pass == pass);
        CHECK(holds[choice.read].frame && holds[choice.read].frame <= completed);
        if (frame > 20) {
          latest = std::max(latest, frame - holds[choice.read].frame);
        }
      } else if (frame > 20) {
        latest = UINT64_MAX;
      }
      holds[choice.write] = {frame, pass};
    }
  }
  return latest;
}

void Late() {
  // The newest finished copy, whatever the number of passes that fit.
  for (uint32_t passes : {1u, 2u, 3u, 8u}) {
    for (uint64_t behind : {1u, 2u, 3u}) {
      CHECK(Play(passes, behind, kMiB) == behind);
    }
  }
  // A picture so big that only four copies are kept.
  CHECK(Play(1, 3, 32 * kMiB) == 3);
  // Without finished copies there is nothing to give, and it goes on.
  CHECK(Play(1, 1000, kMiB) == UINT64_MAX);
  // More passes than copies: never another pass's.
  Play(40, 2, kMiB);
}

void Steady() {
  ResolveCopies every, half, seldom;
  bool every_steady = false, half_steady = false, seldom_steady = false;
  for (uint64_t frame = 1; frame < 5000; ++frame) {
    every_steady = every.Choose(frame, frame, frame - 1, kMiB, kNone).steady;
    CHECK(every_steady == (frame > 261) || (frame > 250 && frame < 270));
    if (frame % 2) {
      half_steady = half.Choose(frame, frame, frame - 1, kMiB, kNone).steady;
    }
    if (frame % 60 == 0) {
      const auto choice = seldom.Choose(frame, frame, frame - 1, kMiB, kNone);
      seldom_steady |= choice.steady;
      CHECK(choice.read < 0);  // the one of 60 frames ago is another picture
    }
  }
  CHECK(every_steady && half_steady && !seldom_steady);
  // One drawn in many frames, then after a long time.
  CHECK(!every.Choose(9000, 9000, 8999, kMiB, kNone).steady);
}

void Busy() {
  ResolveCopies copies;
  const uint32_t first = copies.Choose(1, 1, 0, kMiB, kNone).write;
  for (uint64_t frame = 2; frame < 100; ++frame) {
    const auto choice = copies.Choose(frame, frame, frame - 1, kMiB, first);
    CHECK(choice.write != first && choice.read != int32_t(first));
  }
  // A forgotten copy is not given.
  ResolveCopies other;
  other.Forget(other.Choose(1, 1, 0, kMiB, kNone).write);
  CHECK(other.Choose(2, 2, 1, kMiB, kNone).read < 0);
}

void Exports() {
  ExportLoss loss;
  loss.Resize(256);
  CHECK(!loss.Uploaded(0, 255));
  loss.Exported(10, 12, 7, false);
  CHECK(!loss.ReadBackNeeded(10, 12, 7));
  CHECK(!loss.Uploaded(0, 9) && !loss.Uploaded(13, 255));
  // The shader is known by it wherever it writes, others only there.
  CHECK(loss.Uploaded(12, 20) == 1);
  CHECK(loss.ReadBackNeeded(100, 101, 7) && !loss.ReadBackNeeded(100, 101, 8));
  CHECK(loss.ReadBackNeeded(5, 12, 8) && !loss.ReadBackNeeded(10, 11, 8));
  CHECK(!loss.Uploaded(12, 12) && loss.Uploaded(10, 11) == 2);
  // What was read back is not lost.
  loss.Exported(30, 31, 9, false);
  loss.Exported(30, 31, 9, true);
  CHECK(!loss.Uploaded(30, 31) && !loss.ReadBackNeeded(30, 31, 9));
  // Pages past the end, and more shaders than are kept.
  loss.Exported(250, 300, 10, false);
  CHECK(loss.Uploaded(250, UINT32_MAX) == 6);
  for (uint64_t shader = 100; shader < 200; ++shader) {
    loss.Exported(40, 40, shader, false);
    CHECK(loss.Uploaded(40, 40) == 1);
  }
  CHECK(loss.ReadBackNeeded(50, 50, 7) && loss.ReadBackNeeded(50, 50, 129));
  CHECK(!loss.ReadBackNeeded(50, 50, 130) && loss.ReadBackNeeded(40, 40, 130));
}

void ResolutionScale() {
  using namespace ucl::gpu;
  const auto sizes = ParsePassSizes("800x1 40x4  x4 80 80x3 80x4x1 1a0x1 99999999999x1 1280x2");
  CHECK(sizes.size() == 3);
  CHECK(HasPassSize(sizes, 800, 1) && HasPassSize(sizes, 40, 4) && HasPassSize(sizes, 1280, 2));
  CHECK(!HasPassSize(sizes, 800, 4) && !HasPassSize(sizes, 80, 1) && !HasPassSize({}, 800, 1));
  CHECK(ParsePassSizes("").empty() && ParsePassSizes(" ").empty());
  // What is left of the half pixel is half a pixel of the larger picture.
  for (uint32_t scale = 1; scale <= 4; scale *= 2) {
    CHECK((0.5f - HalfPixelReduction(scale)) * float(scale) == 0.5f);
  }
}

void Picture() {
  using namespace ucl::gpu;
  CHECK(IndexOf(kColourNames, "vibrant") == 2 && IndexOf(kColourNames, "") == 0);
  CHECK(IndexOf(kScanlineNames, "medium") == 2 && IndexOf(kScanlineNames, "deep_black") == 0);
  const auto is = [](const Rectangle& r, int32_t x, int32_t y, uint32_t w, uint32_t h) {
    return r.x == x && r.y == y && r.width == w && r.height == h;
  };
  CHECK(is(WholeNumberRectangle(1280, 720, 16, 9, 3840, 2160), 0, 0, 3840, 2160));
  CHECK(is(WholeNumberRectangle(1280, 720, 16, 9, 1920, 1080), 320, 180, 1280, 720));
  CHECK(is(WholeNumberRectangle(640, 480, 16, 9, 3840, 2160), 640, 360, 2560, 1440));
  CHECK(is(WholeNumberRectangle(640, 480, 4, 3, 1920, 1080), 320, 60, 1280, 960));
  CHECK(is(WholeNumberRectangle(640, 480, 0, 0, 640, 480), 0, 0, 640, 480));
  // None keeps the shape, or fits.
  CHECK(!WholeNumberRectangle(640, 480, 16, 9, 1920, 1080).width);
  CHECK(!WholeNumberRectangle(1280, 720, 16, 9, 1279, 2000).width);
  CHECK(!WholeNumberRectangle(0, 720, 16, 9, 1920, 1080).width);

  const auto lines = [](const Scanlines& s, uint32_t period, uint32_t dark) {
    return s.period == period && s.dark == dark && s.strength > 0;
  };
  CHECK(lines(ScanlinesOf(1, 2160, 720, true), 3, 2) && lines(ScanlinesOf(2, 1440, 720, true), 2, 1));
  CHECK(lines(ScanlinesOf(1, 2160, 720, false), 4, 2) && lines(ScanlinesOf(1, 1080, 720, false), 2, 1));
  CHECK(lines(ScanlinesOf(1, 720, 720, true), 2, 1));
  CHECK(ScanlinesOf(0, 2160, 720, true).strength == 0 && ScanlinesOf(1, 0, 720, true).strength == 0);
}

}  // namespace

int main() {
  Picture();
  Exports();
  ResolutionScale();
  Late();
  Steady();
  Busy();
  std::printf("%d checks, %d failed\n", g_checks, g_failed);
  return g_failed != 0;
}
