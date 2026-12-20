# Third-party sources

## BCPack

The BCPack decoder in `crates/ucl/src/hle/bcpack/decoder.rs` was ported on 2026-11-23
from `victory-formats/src/bcpack.rs` in [VIctory](https://github.com/Marvisak/VIctory)
under GPL-3.0.

`scripts/gen_bcpack_tables.py` generates `tables.rs` from the same project's
`victory-formats/bcpack-tables.bin`. The BC7 dictionary layout follows
[VIctory PR #658](https://github.com/Marvisak/VIctory/pull/658).

## Tiling tables

`scripts/gen_tiling.py` reads AMD addrlib's [gfx10SwizzlePattern.h](https://gitlab.freedesktop.org/mesa/mesa/-/raw/main/src/amd/addrlib/src/gfx10/gfx10SwizzlePattern.h)
from Mesa (MIT).

## Shader reference material

The shader implementation and tests were cross-checked against the hardware
observations in [AnyPS5](https://github.com/boykopovar/AnyPS5) (GPL-2.0),
`docs/dev/debt/shader.md` and reports 21970, 22724, 22750, 24781, 25723, 25799,
25877 and 25964. These are references only.
