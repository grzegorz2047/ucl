//! `xg_xs.dll` – the console's texture layout library: where the mips and texels of a texture
//! go in the title's own memory (game B imports `XGCreateTextureComputer`). UCL answers from
//! its own GFX10 model (`gpu::tiling::Chain`, checked on retail textures) in the console's
//! structures; `tests/xg_oracle.rs` compares the answers with the console's own library
//! (`UCL_SAMPLE_XG`).
//!
//! * `XGCreateTextureComputer(D3D12_RESOURCE_DESC*, computer**)`: 2D textures, arrays and
//!   cubes with one sample. `Layout` 1 = linear, 0x100–0x11F = swizzle mode `Layout & 0x1F`,
//!   0 / 2 = the library's choice (`optimal_mode`).
//! * The computer (no QueryInterface): AddRef, Release, GetResourceLayout(XG_RESOURCE_LAYOUT*),
//!   GetResourceSizeBytes, GetResourceBaseAlignmentBytes, GetMipLevelOffsetBytes(plane, mip),
//!   GetTexelElementOffsetBytes(plane, mip, x, y, slice, sample, bit*), GetTexelCoordinate,
//!   CopyIntoSubresource(dst, plane, subresource, src, row pitch, slice pitch),
//!   CopyFromSubresource(dst, plane, subresource, src, row pitch, slice pitch) – a newer library
//!   has a 32-bit argument before `src` (`copy_args`) –, then 2 more.
//! * XG_RESOURCE_LAYOUT (0x1B40): size @0, alignment @8, mips @0x10, planes @0x14, planes
//!   from 0x18, 0x6C8 bytes each (usage @0, size @8, slice size @0x10, alignment @0x20, bytes
//!   per element @0x28, first mip in the tail @0x2C, mips in the tail @0x30, then 15 mips of
//!   0x70 from 0x38: size @0, offset @8, slice size @0x10, pitch in pixels @0x18 / bytes
//!   @0x1C, alignment @0x20, padded width / height / depth @0x24 / 0x28 / 0x2C, width /
//!   height in elements @0x30 / 0x34 and pixels @0x38 / 0x3C, depth @0x40, samples @0x44,
//!   swizzle mode @0x48, 1 @0x60, in the tail @0x64), dimension @0x1B38. Levels in the mip
//!   tail are reported as 256-byte tiles at their offset inside the tail block.

#![allow(non_snake_case)]

use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::OnceLock;

/// Set automatically when a title imports Xbox One's `d3d12_x.dll` or `xg_x.dll`.
/// Remains `false` for all Xbox Series X|S (`d3d12_xs.dll` / `xg_xs.dll`) titles so their
/// RDNA2 / GFX10 layouts are completely unaffected.
static XBOX_ONE_MODE: AtomicBool = AtomicBool::new(false);

pub fn set_xbox_one_mode(on: bool) {
    if on && !XBOX_ONE_MODE.swap(true, Ordering::Release) {
        crate::xlog_info!("xg: Xbox One mode active (GCN 1D_THIN texture layout; XSX GFX10 paths isolated)");
    }
}

#[inline]
pub fn is_xbox_one_mode() -> bool {
    XBOX_ONE_MODE.load(Ordering::Acquire)
}

use crate::gpu::tiling::{Chain, Layout};
use crate::util::{HRESULT, S_OK};

const E_NOTIMPL: HRESULT = 0x8000_4001u32 as i32;
const E_POINTER: HRESULT = 0x8000_4003u32 as i32;
const E_INVALIDARG: HRESULT = 0x8007_0057u32 as i32;
const E_FAIL: HRESULT = 0x8000_4005u32 as i32;

pub const LAYOUT_BYTES: usize = 0x1B40;
const PLANE: usize = 0x18;
const MIP: usize = 0x38;
const MIP_BYTES: usize = 0x70;
const PLANE_BYTES: usize = MIP + 15 * MIP_BYTES;
const MAX_MIPS: usize = 15;

pub fn exports() -> Vec<(&'static str, usize)> {
    crate::hle_exports![
        XGCreateTextureComputer,
        XGSuggestSwizzleMode
    ]
}

/// Exports for Xbox One (`xg_x.dll`), isolated from Xbox Series X|S (`xg_xs.dll`).
pub fn exports_xb1() -> Vec<(&'static str, usize)> {
    vec![
        ("XGCreateTextureComputer", XGCreateTextureComputerXb1 as usize),
        ("XGComputeOptimalTileMode", XGComputeOptimalTileMode as usize),
        ("XGComputeOptimalDepthStencilTileModes", XGComputeOptimalDepthStencilTileModes as usize),
        ("XGCreateTexture1DComputer", XGCreateTexture1DComputer as usize),
        ("XGComputeTexture1DLayout", XGComputeTexture1DLayout as usize),
        ("XGCreateTexture2DComputer", XGCreateTexture2DComputer as usize),
        ("XGComputeTexture2DLayout", XGComputeTexture2DLayout as usize),
        ("XGCreateTexture3DComputer", XGCreateTexture3DComputer as usize),
        ("XGComputeTexture3DLayout", XGComputeTexture3DLayout as usize),
    ]
}

/// The swizzle mode the console's library picks for a 2D texture with `Layout` 0 / 2: 64KB_D
/// for `Layout` 2, depth 64KB_Z_X, render targets 64KB_R_X, otherwise 4KB_S – or for UAVs
/// 4KB_S_X up to 64 KB of texels, else 64KB_R_X.
pub fn optimal_mode(layout: u32, flags: u32, bits_per_pixel: u64, width: u64, height: u32) -> u32 {
    let (rt, depth, uav) = (flags & 1 != 0, flags & 2 != 0, flags & 4 != 0);
    if depth {
        24
    } else if layout == 2 {
        10
    } else if rt {
        27
    } else if !uav {
        5
    } else if bits_per_pixel * width * height as u64 <= 0x8_0000 {
        21
    } else {
        27
    }
}

/// One tiled surface of a texture (color, depth or stencil) as the console lays it out.
pub struct Surface {
    pub chain: Chain,
    pub mode: u32,
    pub bpe: u32,
    /// pixels per element side (4 for BCn)
    pub side: u32,
    pub width: u32,
    pub height: u32,
    pub array: u32,
    /// depth slices of a 3D texture, 0: a 2D one
    pub depth: u32,
    pub first_tail: usize,
}

/// What a plane of a texture holds.
pub enum PlaneKind {
    Surface(Surface),
    /// compression metadata (CMASK of a render target, HTILE of a depth buffer): only its size
    Meta { bytes: u64, align: u64 },
    /// a plane the library leaves empty (the texels of a BCn render target, the depth of a
    /// depth buffer in a color format)
    Blank,
}

/// A plane of a texture: its usage code in XG_RESOURCE_LAYOUT (1 color, 2 CMASK, 4 HTILE,
/// 5 / 6 depth / stencil, 7 / 8 depth / stencil of a depth buffer) and offset in the resource.
pub struct Plane {
    pub usage: u32,
    pub offset: u64,
    pub kind: PlaneKind,
}

/// A 2D texture as the console lays it out: its planes, and the one the texels are in.
pub struct Texture {
    pub planes: Vec<Plane>,
    pub main: usize,
    pub mips: u32,
    /// a depth buffer in a color format: the library reports a size of 0
    pub empty: bool,
    /// D3D12_RESOURCE_DIMENSION
    dimension: u32,
    /// DXGI_FORMAT from the console resource description
    pub format: u32,
}

/// (log2 bytes per element, pixels per element side) of a DXGI format; None for the 96-bit
/// and packed 4:2:2 ones (not tiled) and unknown formats. The console's own 116 / 117
/// (R10G10B10_7E3_A2_FLOAT / _6E4_A2_FLOAT) are 32 bits a pixel, like R10G10B10A2.
pub fn element(f: u32) -> Option<(u32, u32)> {
    Some(match f {
        1..=4 => (4, 1),
        9..=22 => (3, 1),
        23..=47 | 67 | 87..=93 | 116 | 117 => (2, 1),
        48..=59 | 85 | 86 | 115 => (1, 1),
        60..=65 => (0, 1),
        70..=72 | 79..=81 => (3, 4),
        73..=78 | 82..=84 | 94..=99 => (4, 4),
        _ => return None,
    })
}

/// 256-byte tile size in elements (log2 bytes per element → (w, h))
fn micro(e: u32) -> (usize, usize) {
    (1 << [4, 4, 3, 3, 2][e as usize], 1 << [4, 3, 3, 2, 2][e as usize])
}

impl Texture {
    pub(crate) fn dimension(&self) -> u32 { self.dimension }

    /// From a D3D12_RESOURCE_DESC (0x38 bytes) as the console's.
    pub fn new(d: &[u8; 0x38]) -> Result<Texture, HRESULT> {
        Self::with_pipes(d, crate::gpu::texture::console_pipes())
    }

    /// `new` for a given pipe / packer configuration (only the XOR modes depend on it).
    pub fn with_pipes(d: &[u8; 0x38], pipes: crate::gpu::tiling::PipeConfig) -> Result<Texture, HRESULT> {
        Self::with_pipes_and_mode(d, pipes, is_xbox_one_mode())
    }

    fn with_pipes_and_mode(
        d: &[u8; 0x38], pipes: crate::gpu::tiling::PipeConfig, xb1: bool,
    ) -> Result<Texture, HRESULT> {
        let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
        let w16 = |o: usize| u16::from_le_bytes(d[o..o + 2].try_into().unwrap()) as u32;
        let (dim, width, height, array, mips, format, samples, layout, flags) =
            (u(0), u64::from_le_bytes(d[0x10..0x18].try_into().unwrap()), u(0x18), w16(0x1C), w16(0x1E), u(0x20), u(0x24), u(0x2C), u(0x30));
        // buffers and MSAA are not modelled
        if dim == 4 && samples <= 1 {
            return Self::volume(width, height, array, mips, format, layout, flags, pipes);
        }
        if !matches!(dim, 2 | 3) || samples > 1 {
            return Err(E_NOTIMPL);
        }
        let line = dim == 2;
        if line && (height != 1 || flags & 3 != 0 || !matches!(layout, 0 | 1 | 0x100 | 0x11B)) {
            return Err(E_INVALIDARG);
        }
        if width == 0 || width > 16384 || height == 0 || height > 16384 || array == 0 {
            return Err(E_INVALIDARG);
        }
        // depth + stencil formats: a 4-byte depth plane and a 1-byte stencil plane
        // depth + stencil formats: a 4-byte depth plane (the console's D16_UNORM_S8_UINT family,
        // 118 – 120: a 2-byte one) and a 1-byte stencil plane
        // (its R16_UNORM_X8_TYPELESS view format, 119, the library lays out as a plain 2-byte
        // colour format – and as the depth + stencil pair for a depth buffer)
        let d16s8 = matches!(format, 118 | 120) || (format == 119 && flags & 3 == 2 && mips == 1);
        let planar = matches!(format, 19..=22 | 44..=47) || d16s8;
        let (e, side) = if d16s8 || format == 119 { (1, 1) } else if planar { (2, 1) } else { element(format).ok_or(E_INVALIDARG)? };
        let mode = match layout {
            1 => 0,
            0 if line => 0, // a 1D texture is linear
            0x108 if xb1 => 0, // Xbox One XG_TILE_MODE_LINEAR
            0x109 | 0x10D if xb1 => crate::gpu::tiling::MODE_GCN_1D_THIN, // Xbox One XG_TILE_MODE_1D_THIN
            0x100..=0x11F => layout & 0x1F,
            // Xbox One sampled 2D textures with Layout=UNKNOWN use GCN 1D_THIN (8×8 Morton)
            0 if xb1 && (flags & 3 == 0) => crate::gpu::tiling::MODE_GCN_1D_THIN,
            // the choice goes by the whole format's size (D32_S8X24: 64 bits a pixel)
            0 | 2 => optimal_mode(layout, flags, if matches!(format, 19..=22) { 64 } else { (8u64 << e) / (side * side) as u64 }, width, height),
            _ => return Err(E_INVALIDARG),
        };
        let full = 32 - (width as u32).max(height).leading_zeros();
        let mips = if mips == 0 { full } else { mips };
        if mips as usize > MAX_MIPS {
            return Err(E_INVALIDARG);
        }
        let surface = |e: u32, side: u32| Surface::new(mode, e, side, width as u32, height, array, mips, pipes);
        let (rt, ds) = (flags & 1 != 0, flags & 2 != 0);
        if planar && layout == 2 && format != 119 {
            return Err(E_INVALIDARG); // a stencil format with the 64KB_D choice
        }
        // a depth buffer (one level: it gets an HTILE) is in the Z modes; in a color format it
        // is left empty. Render target + depth flags: a render target in a Z mode, unless the
        // format has a stencil
        let depth_buffer = ds && mips == 1 && (planar || !rt);
        if depth_buffer && mode != 24 {
            return Err(E_INVALIDARG);
        }
        let depth_format = planar || matches!(format, 39 | 40 | 53 | 55);
        // the texels of a BCn render target / depth buffer of one level are left out too
        let blank = (depth_buffer && !depth_format) || ((rt || ds) && side > 1 && mips == 1);
        // and then the resource is empty – except a render target's CMASK
        let empty = blank && ds;
        // the stencil view format of D16S8 (120): its depth plane takes no room, but in a
        // one-level depth buffer
        let stencil_only = format == 120 && !depth_buffer;
        let main = if blank || stencil_only { PlaneKind::Blank } else { PlaneKind::Surface(surface(e, side)?) };
        let stencil = if planar { Some(surface(0, 1)?) } else { None };
        // metadata planes, per slice: CMASK 1 byte per 128 pixels, HTILE per 16, of the size
        // padded to 1024 × 1024
        let meta = |div: u64| (width.div_ceil(1024) * 1024) * (height.div_ceil(1024) * 1024) as u64 / div * array as u64;
        let mut planes: Vec<(u32, PlaneKind)> = Vec::new();
        // Xbox One xg_x.dll swaps depth/HTILE usages vs XSX xg_xs.dll (ERA/XB1: 7=HTILE, 4=DEPTH, 8=STENCIL).
        let (main_usage, stencil_usage) = if ds {
            if xb1 { (4, 8) } else { (7, 8) }
        } else if planar {
            (5, 6)
        } else {
            (1, 0)
        };
        if depth_buffer {
            planes.push((if xb1 { 7 } else { 4 }, PlaneKind::Meta { bytes: meta(16), align: 0x1_0000 }));
        }
        let main_at = planes.len();
        planes.push((if ds && !planar && !depth_buffer { 1 } else { main_usage }, main));
        if let Some(s) = stencil {
            planes.push((stencil_usage, PlaneKind::Surface(s)));
        }
        // a render target of one level gets a CMASK (not with the 64KB_D choice or the _T modes)
        if rt && !depth_buffer && !planar && !empty && mips == 1 && layout != 2 && !(0x110..=0x113).contains(&layout) {
            planes.push((2, PlaneKind::Meta { bytes: meta(128), align: 0x2000 }));
        }
        let mut offset = 0u64;
        let planes = planes
            .into_iter()
            .map(|(usage, kind)| {
                let (bytes, align) = match &kind {
                    PlaneKind::Surface(s) => (s.size(), s.alignment()),
                    PlaneKind::Meta { bytes, align } => (*bytes, *align),
                    PlaneKind::Blank => (0, 0),
                };
                // an empty plane is at 0 and takes no room
                let at = if matches!(kind, PlaneKind::Blank) { 0 } else { offset.div_ceil(align) * align };
                offset = offset.max(at + bytes);
                Plane { usage, offset: at, kind }
            })
            .collect();
        Ok(Texture { planes, main: main_at, mips, empty, dimension: dim, format })
    }

    /// A 3D texture: one plane of texels, 4KB_S unless the layout names a mode or it is a UAV
    /// (game B's newer library: 4KB_S for UAVs too, in 2D as well).
    #[allow(clippy::too_many_arguments)]
    fn volume(width: u64, height: u32, depth: u32, mips: u32, format: u32, layout: u32, flags: u32, pipes: crate::gpu::tiling::PipeConfig) -> Result<Texture, HRESULT> {
        if width == 0 || width > 2048 || height == 0 || height > 2048 || depth == 0 || depth > 2048 {
            return Err(E_INVALIDARG);
        }
        // render targets / depth: their planes are not modelled
        if flags & 3 != 0 {
            return Err(E_NOTIMPL);
        }
        let (e, side) = element(format).ok_or(E_INVALIDARG)?;
        let mode = match layout {
            1 => 0,
            0x100..=0x11F => layout & 0x1F,
            // UAVs: the 2D choice, by the texels of all the depth slices
            0 if flags & 4 != 0 => optimal_mode(0, flags, (8u64 << e) / (side * side) as u64 * depth as u64, width, height),
            0 => 5,
            2 => return Err(E_NOTIMPL),
            _ => return Err(E_INVALIDARG),
        };
        let full = 32 - (width as u32).max(height).max(depth).leading_zeros();
        let mips = if mips == 0 { full } else { mips };
        if mips as usize > MAX_MIPS {
            return Err(E_INVALIDARG);
        }
        let l = Layout::new_3d(mode, e, pipes).ok_or(E_INVALIDARG)?;
        let chain = Chain::new_3d(l, width as u32, height, depth, side, mips);
        let first_tail = chain.levels.iter().position(|m| m.tail.is_some()).unwrap_or(chain.levels.len());
        let s = Surface { chain, mode, bpe: 1 << e, side, width: width as u32, height, array: 1, depth, first_tail };
        Ok(Texture { planes: vec![Plane { usage: 1, offset: 0, kind: PlaneKind::Surface(s) }], main: 0, mips, empty: false, dimension: 4, format })
    }

    pub fn size(&self) -> u64 {
        if self.empty {
            return 0;
        }
        self.planes.iter().map(|p| p.offset + p.bytes()).max().unwrap_or(0)
    }

    pub fn alignment(&self) -> u64 {
        self.planes.iter().map(|p| p.align()).max().unwrap_or(0x100)
    }

    /// the surface of plane `plane` and where it starts (None: metadata or no such plane)
    pub fn plane_surface(&self, plane: u32) -> Option<(&Surface, u64)> {
        let p = self.planes.get(plane as usize)?;
        match &p.kind {
            PlaneKind::Surface(s) => Some((s, p.offset)),
            PlaneKind::Meta { .. } | PlaneKind::Blank => None,
        }
    }

    /// the surface the texels are in (None: the library leaves them out)
    pub fn texels(&self) -> Option<&Surface> {
        self.plane_surface(self.main as u32).map(|(s, _)| s)
    }

    /// byte offset of level `i` of the texels from the start of the resource's first slice
    pub fn mip_offset(&self, i: usize) -> u64 {
        self.plane_surface(self.main as u32).map_or(0, |(s, at)| at + s.mip_offset(i))
    }

    /// `(byte_offset, byte_len)` ranges in title memory for every slice/layer of mip level `mip`.
    /// For 2D/array/cube textures (`depth == 0`), returns one range per array slice; for 3D volumes
    /// (`depth > 0`), per-mip ranges are not modelled and this returns empty.
    pub fn mip_byte_ranges(&self, mip: usize) -> Vec<(u64, u64)> {
        let Some((s, at)) = self.plane_surface(self.main as u32) else {
            return Vec::new();
        };
        if s.depth > 0 || mip >= s.chain.levels.len() {
            return Vec::new();
        }
        let (pw, ph) = s.padded(mip);
        let slice_len = (pw * ph) as u64 * s.bpe as u64;
        let off = s.mip_offset(mip);
        (0..s.array as usize)
            .map(|slice| (at + slice as u64 * s.chain.slice_bytes as u64 + off, slice_len))
            .collect()
    }

    /// byte offset of element (x, y) of level `i` in slice `slice` of the texels
    pub fn element_offset(&self, i: usize, x: usize, y: usize, slice: usize) -> u64 {
        self.plane_surface(self.main as u32).map_or(0, |(s, at)| at + s.element_offset(i, x, y, slice))
    }

    /// XG_RESOURCE_LAYOUT
    pub fn write(&self, b: &mut [u8; LAYOUT_BYTES]) {
        b.fill(0);
        let q = |b: &mut [u8; LAYOUT_BYTES], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let w = |b: &mut [u8; LAYOUT_BYTES], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        q(b, 0, self.size());
        q(b, 8, self.alignment());
        w(b, 0x10, self.mips);
        w(b, 0x14, self.planes.len() as u32);
        w(b, 0x1B38, self.dimension);
        for (k, p) in self.planes.iter().enumerate() {
            let pb = PLANE + k * PLANE_BYTES;
            w(b, pb, p.usage);
            q(b, pb + 0x18, p.offset);
            match &p.kind {
                PlaneKind::Surface(s) => s.write_plane(b, pb),
                PlaneKind::Blank => {}
                PlaneKind::Meta { bytes, align } => {
                    q(b, pb + 8, *bytes);
                    q(b, pb + 0x20, *align);
                    q(b, pb + MIP, *bytes);
                    w(b, pb + MIP + 0x20, *align as u32);
                }
            }
        }
    }
}

impl Plane {
    fn bytes(&self) -> u64 {
        match &self.kind {
            PlaneKind::Surface(s) => s.size(),
            PlaneKind::Meta { bytes, .. } => *bytes,
            PlaneKind::Blank => 0,
        }
    }

    fn align(&self) -> u64 {
        match &self.kind {
            PlaneKind::Surface(s) => s.alignment(),
            PlaneKind::Meta { align, .. } => *align,
            PlaneKind::Blank => 0,
        }
    }
}

impl Surface {
    /// `width` × `height` pixels, `array` slices, `mips` levels of `1 << e`-byte elements in
    /// swizzle mode `mode`.
    #[allow(clippy::too_many_arguments)]
    fn new(mode: u32, e: u32, side: u32, width: u32, height: u32, array: u32, mips: u32, pipes: crate::gpu::tiling::PipeConfig) -> Result<Surface, HRESULT> {
        // the modes the console's library takes for a 2D texture (VAR 28 / 31: not modelled)
        let bc = side > 1;
        match mode {
            0 | 1 | 2 | 5 | 6 | 9 | 10 | 17 | 18 | 21 | 22 | 25 | 26 | 27 | crate::gpu::tiling::MODE_GCN_1D_THIN => {}
            24 if e <= 3 && !bc => {}
            28 | 31 => return Err(E_NOTIMPL),
            _ => return Err(E_INVALIDARG),
        }
        let l = Layout::new(mode, e, pipes).ok_or(E_INVALIDARG)?;
        let chain = Chain::new(l, width, height, side, mips);
        let first_tail = chain.levels.iter().position(|m| m.tail.is_some()).unwrap_or(chain.levels.len());
        Ok(Surface { chain, mode, bpe: 1 << e, side, width, height, array, depth: 0, first_tail })
    }

    pub fn size(&self) -> u64 {
        let slices = if self.depth > 0 { self.chain.layers() } else { self.array as usize };
        (self.chain.slice_bytes * slices) as u64
    }

    /// depth slices of level `i` (an array's slices) and the same padded to whole blocks
    fn slices(&self, i: usize) -> (u32, u32) {
        if self.depth == 0 {
            return (self.array, self.array);
        }
        let d = (self.depth >> i).max(1);
        if self.mode == 0 {
            return (d, self.depth); // (what the library writes for every linear level)
        }
        if self.chain.layout.block_d == 1 && self.chain.levels.len() > 1 {
            return (d, 1); // thin with mips: the library's sizes are per slice
        }
        // what a level is padded from halves rounding up, as its width and height do
        (d, self.depth.div_ceil(1 << i).next_multiple_of(self.chain.layout.block_d as u32))
    }

    pub fn alignment(&self) -> u64 {
        if self.mode == crate::gpu::tiling::MODE_GCN_1D_THIN {
            (self.chain.layout.block_bytes as u64).max(0x100)
        } else {
            self.chain.layout.block_bytes as u64
        }
    }

    /// (padded width, padded height) in elements of level `i`
    fn padded(&self, i: usize) -> (usize, usize) {
        let l = &self.chain.layout;
        if i < self.first_tail {
            let h = (self.height.div_ceil(self.side) as usize).div_ceil(1 << i);
            (self.chain.levels[i].pitch, h.div_ceil(l.block_h) * l.block_h)
        } else {
            let (mw, mh) = micro(l.elem_log2);
            let k = i - self.first_tail;
            (((l.block_w / 2) >> k).max(mw), (l.block_h >> k).max(mh))
        }
    }

    /// byte offset of level `i` from the start of a slice
    pub fn mip_offset(&self, i: usize) -> u64 {
        let m = &self.chain.levels[i];
        m.tail.unwrap_or(m.offset) as u64
    }

    /// byte offset of element (x, y) of level `i` in slice `slice`; the slice is z of the 2D
    /// patterns (the XOR modes take pipe bits from it)
    pub fn element_offset(&self, i: usize, x: usize, y: usize, slice: usize) -> u64 {
        let m = &self.chain.levels[i];
        if self.chain.layout.block_d > 1 {
            return self.chain.element_at_z(m, x, y, slice) as u64;
        }
        (slice * self.chain.slice_bytes + m.offset + self.chain.layout.offset_z(x + m.origin.0, y + m.origin.1, slice, m.pitch)) as u64
    }

    /// this surface's plane of XG_RESOURCE_LAYOUT (its header at `pb`)
    fn write_plane(&self, b: &mut [u8; LAYOUT_BYTES], pb: usize) {
        let q = |b: &mut [u8; LAYOUT_BYTES], o: usize, v: u64| b[o..o + 8].copy_from_slice(&v.to_le_bytes());
        let w = |b: &mut [u8; LAYOUT_BYTES], o: usize, v: u32| b[o..o + 4].copy_from_slice(&v.to_le_bytes());
        let mips = self.chain.levels.len();
        q(b, pb + 8, self.size());
        q(b, pb + 0x10, self.chain.slice_bytes as u64);
        q(b, pb + 0x20, self.alignment());
        w(b, pb + 0x28, self.bpe);
        w(b, pb + 0x2C, self.first_tail as u32);
        w(b, pb + 0x30, (mips - self.first_tail) as u32);
        for i in 0..mips {
            let m = &self.chain.levels[i];
            let r = pb + MIP + i * MIP_BYTES;
            let tail = i >= self.first_tail;
            let (pw, ph) = self.padded(i);
            let bytes = (pw * ph) as u64 * self.bpe as u64;
            let (slices, padded_slices) = self.slices(i);
            q(b, r, if self.depth > 0 { bytes * padded_slices as u64 } else { bytes });
            q(b, r + 8, self.mip_offset(i));
            q(b, r + 0x10, bytes);
            w(b, r + 0x18, pw as u32 * self.side);
            w(b, r + 0x1C, pw as u32 * self.bpe);
            w(b, r + 0x20, if tail { 0x100 } else { self.alignment() as u32 });
            w(b, r + 0x24, pw as u32);
            w(b, r + 0x28, ph as u32);
            w(b, r + 0x2C, padded_slices);
            w(b, r + 0x30, m.width as u32);
            w(b, r + 0x34, m.height as u32);
            w(b, r + 0x38, (self.width >> i).max(1));
            w(b, r + 0x3C, (self.height >> i).max(1));
            w(b, r + 0x40, slices);
            w(b, r + 0x44, 1);
            // the tail is in 256-byte tiles of the same kind (S 1, D 2, R 3; Z keeps its mode)
            w(b, r + 0x48, if tail && !self.mode.is_multiple_of(4) { self.mode % 4 } else { self.mode });
            if !tail && (24..=27).contains(&self.mode) {
                w(b, r + 0x50, 0x8000);
                w(b, r + 0x58, 0x8000);
            }
            w(b, r + 0x60, self.chain.layout.block_d as u32);
            // a volume's tail levels: what the library writes at +8, +0x28, +0x2C and +0x68 is not
            // modelled (their texels are: `element_offset`)
            w(b, r + 0x64, tail as u32);
        }
    }
}

// ---------------------------------------------------------------------------------------
// the computer
// ---------------------------------------------------------------------------------------

#[repr(C)]
struct Computer {
    vtbl: *const usize,
    refs: AtomicU32,
    tex: Texture,
}

fn vtbl() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        let mut v = vec![
            add_ref as usize,
            release as usize,
            get_resource_layout as usize,
            get_size as usize,
            get_alignment as usize,
            get_mip_offset as usize,
            get_texel_offset as usize,
            not_implemented as usize,
            copy_into as usize,
            copy_from as usize,
            get_resource_tiling as usize,
        ];
        for i in v.len()..12 {
            let (stub, _) = crate::stubs::make_stub_info("xg_xs.dll", &format!("XGTextureAddressComputer::#{i}"), E_NOTIMPL as u32 as u64);
            v.push(stub);
        }
        Box::leak(v.into_boxed_slice())
    })
}

fn vtbl_xb1() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        let mut v = vec![
            add_ref as usize,
            release as usize,
            get_resource_layout_xb1 as usize,
            get_size as usize,
            get_alignment as usize,
            get_mip_offset as usize,
            get_texel_offset as usize,
            not_implemented as usize,
            copy_into as usize,
            copy_from as usize,
            get_resource_tiling as usize,
        ];
        for i in v.len()..12 {
            let (stub, _) = crate::stubs::make_stub_info("xg_x.dll", &format!("XGTextureAddressComputer::#{i}"), E_NOTIMPL as u32 as u64);
            v.push(stub);
        }
        Box::leak(v.into_boxed_slice())
    })
}

fn vtbl_era() -> &'static [usize] {
    static V: OnceLock<&'static [usize]> = OnceLock::new();
    V.get_or_init(|| {
        let mut v = vec![
            add_ref as usize,
            release as usize,
            get_resource_layout_era as usize,
            get_size as usize,
            get_alignment as usize,
            get_mip_offset as usize,
            get_texel_offset as usize,
            not_implemented as usize,
            copy_into as usize,
            copy_from as usize,
            get_resource_tiling as usize,
        ];
        for i in v.len()..12 {
            let (stub, _) = crate::stubs::make_stub_info("xg_x.dll", &format!("XGTextureAddressComputerEra::#{i}"), E_NOTIMPL as u32 as u64);
            v.push(stub);
        }
        Box::leak(v.into_boxed_slice())
    })
}

/// Xbox One 2014 ERA (`xg_x.dll` `XGCreateTexture2DComputer` / `XGComputeTexture2DLayout`)
/// `XG_RESOURCE_LAYOUT`:
/// 0x18 header + 3 planes * 0x460 (0x28 plane header + 15 mips * 0x48) + 8 = 0xD40 bytes.
/// Smaller than GDK XB1 (0x1740) and XSX (0x1B40), so writing `0x1740` or `0x1B40` overflows
/// the caller's stack frame.
const ERA_LAYOUT_BYTES: usize = 0xD40;
const ERA_MAX_PLANES: usize = 3;
const ERA_PLANE_BYTES: usize = 0x460;
const ERA_MIP_OFFSET: usize = 0x28;
const ERA_MIP_BYTES: usize = 0x48;

/// Set when a 10-arg `XGComputeOptimalDepthStencilTileModes` call identifies the newer
/// Xbox One `xg_x.dll` layout (`0x1740` bytes, plane stride `0x5C8`). Until then the
/// plane stride in the calling module's code decides, see `layout_detect`.
static XG_XB1_LAYOUT: AtomicBool = AtomicBool::new(false);

unsafe fn write_xg_x_layout(t: &Texture, out: *mut u8) {
    match layout_detect::layout_for_caller(XG_XB1_LAYOUT.load(Ordering::Acquire)) {
        layout_detect::XgLayout::Xb1 => write_xb1_layout(t, out),
        layout_detect::XgLayout::Era => write_era_layout(t, out),
    }
}

unsafe fn write_era_layout(t: &Texture, out: *mut u8) {
    let b = std::slice::from_raw_parts_mut(out, ERA_LAYOUT_BYTES);
    b.fill(0);
    let w32 = |buf: &mut [u8], o: usize, v: u32| buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let w64 = |buf: &mut [u8], o: usize, v: u64| buf[o..o + 8].copy_from_slice(&v.to_le_bytes());

    w64(b, 0x00, t.size());
    w64(b, 0x08, t.alignment());
    w32(b, 0x10, t.mips);
    w32(b, 0x14, t.planes.len().min(ERA_MAX_PLANES) as u32);
    for (pi, pl) in t.planes.iter().take(ERA_MAX_PLANES).enumerate() {
        let po = XB1_PLANE_OFFSET + pi * ERA_PLANE_BYTES;
        w32(b, po, pl.usage);
        w64(b, po + 0x10, pl.offset);
        match &pl.kind {
            PlaneKind::Surface(s) => {
                w64(b, po + 0x08, s.size());
                w64(b, po + 0x18, s.alignment());
                w32(b, po + 0x20, s.bpe);
                for (mi, lvl) in s.chain.levels.iter().take(MAX_MIPS).enumerate() {
                    let mo = po + ERA_MIP_OFFSET + mi * ERA_MIP_BYTES;
                    let (pw, ph) = s.padded(mi);
                    let slice_bytes = (pw * ph) as u64 * s.bpe as u64;
                    let mip_size = slice_bytes * (s.array.max(1) as u64);
                    let mip_off = pl.offset + s.mip_offset(mi);
                    w64(b, mo + 0x00, mip_size);
                    w64(b, mo + 0x08, mip_off);
                    w64(b, mo + 0x10, slice_bytes);
                    w32(b, mo + 0x18, pw as u32 * s.side);
                    w32(b, mo + 0x1C, pw as u32 * s.bpe);
                    w32(b, mo + 0x20, s.alignment().min(u32::MAX as u64) as u32);
                    w32(b, mo + 0x24, pw as u32);
                    w32(b, mo + 0x28, ph as u32);
                    w32(b, mo + 0x2C, s.array.max(1));
                    w32(b, mo + 0x30, lvl.width as u32);
                    w32(b, mo + 0x34, lvl.height as u32);
                    w32(b, mo + 0x38, s.array.max(1));
                    w32(b, mo + 0x3C, 1);
                    w32(b, mo + 0x40, s.mode);
                }
            }
            PlaneKind::Meta { bytes, align } => {
                w64(b, po + 0x08, *bytes);
                w64(b, po + 0x18, *align);
                if pl.usage == 7 {
                    if let Some(s) = t.texels() {
                        let (pw, ph) = s.padded(0);
                        w32(b, po + 0x4C, pw as u32);
                        w32(b, po + 0x50, ph as u32);
                    }
                }
            }
            PlaneKind::Blank => {}
        }
    }
    w32(b, ERA_LAYOUT_BYTES - 8, t.dimension);
}

unsafe extern "system" fn get_resource_layout_era(p: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    write_xg_x_layout(tex(p), out);
    S_OK
}

/// Xbox One (`xg_x.dll`) `XG_RESOURCE_LAYOUT`:
/// 0x18 header + 4 planes * 0x5C8 (0x28 plane header + 15 mips * 0x60) + 8 = 0x1740 bytes.
/// `Plane[0].MipLayout[m].OffsetBytes` is at `0x48 + m * 0x60`.
const XB1_LAYOUT_BYTES: usize = 0x1740;
const XB1_PLANE_OFFSET: usize = 0x18;
const XB1_PLANE_BYTES: usize = 0x5C8;
const XB1_MIP_OFFSET: usize = 0x28;
const XB1_MIP_BYTES: usize = 0x60;

unsafe fn write_xb1_layout(t: &Texture, out: *mut u8) {
    let b = std::slice::from_raw_parts_mut(out, XB1_LAYOUT_BYTES);
    b.fill(0);
    let w32 = |buf: &mut [u8], o: usize, v: u32| buf[o..o + 4].copy_from_slice(&v.to_le_bytes());
    let w64 = |buf: &mut [u8], o: usize, v: u64| buf[o..o + 8].copy_from_slice(&v.to_le_bytes());

    w64(b, 0x00, t.size());
    w64(b, 0x08, t.alignment());
    w32(b, 0x10, t.mips);
    w32(b, 0x14, t.planes.len().min(4) as u32);

    for (pi, pl) in t.planes.iter().take(4).enumerate() {
        let po = XB1_PLANE_OFFSET + pi * XB1_PLANE_BYTES;
        w32(b, po, pl.usage);
        w64(b, po + 0x10, pl.offset);
        match &pl.kind {
            PlaneKind::Surface(s) => {
                w64(b, po + 0x08, s.size());
                w64(b, po + 0x18, s.alignment());
                w32(b, po + 0x20, s.bpe);
                for (mi, lvl) in s.chain.levels.iter().take(MAX_MIPS).enumerate() {
                    let mo = po + XB1_MIP_OFFSET + mi * XB1_MIP_BYTES;
                    let (pw, ph) = s.padded(mi);
                    let slice_bytes = (pw * ph) as u64 * s.bpe as u64;
                    let mip_size = slice_bytes * (s.array.max(1) as u64);
                    let mip_off = pl.offset + s.mip_offset(mi);
                    w64(b, mo + 0x00, mip_size);
                    w64(b, mo + 0x08, mip_off);
                    w64(b, mo + 0x10, slice_bytes);
                    w32(b, mo + 0x18, pw as u32 * s.side);
                    w32(b, mo + 0x1C, pw as u32 * s.bpe);
                    w32(b, mo + 0x20, s.alignment().min(u32::MAX as u64) as u32);
                    w32(b, mo + 0x24, pw as u32);
                    w32(b, mo + 0x28, ph as u32);
                    w32(b, mo + 0x2C, s.array.max(1));
                    w32(b, mo + 0x30, lvl.width as u32);
                    w32(b, mo + 0x34, lvl.height as u32);
                    w32(b, mo + 0x38, s.array.max(1));
                    w32(b, mo + 0x3C, 1);
                    w32(b, mo + 0x40, s.mode);
                }
            }
            PlaneKind::Meta { bytes, align } => {
                w64(b, po + 0x08, *bytes);
                w64(b, po + 0x18, *align);
                if pl.usage == 7 {
                    if let Some(s) = t.texels() {
                        let (pw, ph) = s.padded(0);
                        w32(b, po + 0x4C, pw as u32);
                        w32(b, po + 0x50, ph as u32);
                    }
                }
            }
            PlaneKind::Blank => {}
        }
    }
    w32(b, XB1_LAYOUT_BYTES - 8, t.dimension);
}

unsafe extern "system" fn get_resource_layout_xb1(p: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    write_xb1_layout(tex(p), out);
    S_OK
}

unsafe fn tex<'a>(p: *mut c_void) -> &'a Texture {
    &(*(p as *const Computer)).tex
}

/// `HRESULT XGCreateTextureComputer(const D3D12_RESOURCE_DESC*, XGTextureAddressComputer**)`
/// `HRESULT XGSuggestSwizzleMode(const D3D12_RESOURCE_DESC*, UINT, D3D12_TEXTURE_LAYOUT* out)`
/// (a newer library's; a retail game passes 0 and its desc's own layout field as `out`): the explicit
/// layout (0x100 | mode) the library takes for `Layout` 0. The choice itself is checked against
/// the console's library (`optimal_mode`), this function is not – none at hand exports it.
pub unsafe extern "system" fn XGSuggestSwizzleMode(desc: *const u8, _what: u32, out: *mut u32) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    let mut d: [u8; 0x38] = (desc as *const [u8; 0x38]).read_unaligned();
    d[0x2C..0x30].fill(0);
    if d[0] == 2 {
        *out = 0x100; // a 1D texture: linear
        return S_OK;
    }
    let r = Texture::new(&d).and_then(|t| t.texels().map(|s| s.mode).ok_or(E_NOTIMPL));
    let mode = match r {
        Ok(m) => m,
        // not modelled (MSAA, 3D render targets): the usual choice by use
        Err(_) => {
            let u = |o: usize| u32::from_le_bytes(d[o..o + 4].try_into().unwrap());
            let bits = element(u(0x20)).map_or(32, |(e, _)| 8u64 << e);
            optimal_mode(0, u(0x30), bits, u64::from_le_bytes(d[0x10..0x18].try_into().unwrap()), u(0x18))
        }
    };
    *out = 0x100 | mode;
    S_OK
}

pub unsafe extern "system" fn XGCreateTextureComputer(desc: *const u8, out: *mut *mut c_void) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    match Texture::new(&*(desc as *const [u8; 0x38])) {
        Ok(tex) => {
            *out = Box::into_raw(Box::new(Computer { vtbl: vtbl().as_ptr(), refs: AtomicU32::new(1), tex })) as *mut c_void;
            S_OK
        }
        Err(hr) => {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                let d = &*(desc as *const [u8; 0x38]);
                crate::xlog_warn!("XGCreateTextureComputer {hr:#x}: {:x?}", &d[..0x34]);
            }
            hr
        }
    }
}

/// Xbox One (`xg_x.dll`): `HRESULT XGCreateTextureComputer(const D3D12_RESOURCE_DESC*, XGTextureAddressComputer**)`.
/// Uses the Xbox One 0x1740-byte `XG_RESOURCE_LAYOUT` vtable (`vtbl_xb1`).
pub unsafe extern "system" fn XGCreateTextureComputerXb1(desc: *const u8, out: *mut *mut c_void) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    let d = &*(desc as *const [u8; 0x38]);
    match Texture::new(d) {
        Ok(tex) => {
            *out = Box::into_raw(Box::new(Computer { vtbl: vtbl_xb1().as_ptr(), refs: AtomicU32::new(1), tex })) as *mut c_void;
            S_OK
        }
        Err(hr) => {
            static N: AtomicU32 = AtomicU32::new(0);
            if N.fetch_add(1, Ordering::Relaxed) < 8 {
                crate::xlog_warn!("xg_x: XGCreateTextureComputer {hr:#x}: {:x?}", &d[..0x34]);
            }
            hr
        }
    }
}

/// Xbox One (`xg_x.dll`): `XG_TILE_MODE XGComputeOptimalTileMode(dim, fmt, w, h, depth, samples, bind_flags, ...)`.
/// Returns `XG_TILE_MODE_LINEAR` (8) for 1D/linear, `XG_TILE_MODE_2D_THIN_DEPTH` (0) for depth,
/// or `XG_TILE_MODE_1D_THIN` (13) for standard 2D textures.
pub unsafe extern "system" fn XGComputeOptimalTileMode(
    dim: u32,
    _format: u32,
    _width: u32,
    _height: u32,
    _depth_or_array: u32,
    _sample_count: u32,
    bind_flags: u32,
    _misc_flags: u32,
) -> u32 {
    if dim <= 2 {
        8 // XG_TILE_MODE_LINEAR
    } else if bind_flags & 0x40 != 0 {
        0 // XG_TILE_MODE_2D_THIN_DEPTH
    } else {
        13 // XG_TILE_MODE_2D_THIN
    }
}

fn is_writable_tile_mode_ptr(addr: usize) -> bool {
    use windows_sys::Win32::System::Memory::{
        VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_COMMIT, PAGE_EXECUTE_READWRITE,
        PAGE_EXECUTE_WRITECOPY, PAGE_GUARD, PAGE_READWRITE, PAGE_WRITECOPY,
    };
    if addr < 0x10000 || (addr & 3) != 0 {
        return false;
    }
    let mut mbi = std::mem::MaybeUninit::<MEMORY_BASIC_INFORMATION>::uninit();
    let got = unsafe {
        VirtualQuery(addr as *const c_void, mbi.as_mut_ptr(), std::mem::size_of::<MEMORY_BASIC_INFORMATION>())
    };
    if got == 0 {
        return false;
    }
    let mbi = unsafe { mbi.assume_init() };
    let writable = matches!(
        mbi.Protect & 0xFF,
        PAGE_READWRITE | PAGE_WRITECOPY | PAGE_EXECUTE_READWRITE | PAGE_EXECUTE_WRITECOPY
    );
    let end = (mbi.BaseAddress as usize).saturating_add(mbi.RegionSize);
    mbi.State == MEM_COMMIT && (mbi.Protect & PAGE_GUARD) == 0 && writable && addr.saturating_add(4) <= end
}

/// Xbox One (`xg_x.dll`): supports both the 8-arg signature
/// `(format, w, h, array, samples, flags, out_depth, out_stencil)` and the newer 10-arg
/// signature with two extra `u32` arguments before `(out_depth, out_stencil)`.
pub unsafe extern "system" fn XGComputeOptimalDepthStencilTileModes(
    _format: u32,
    _width: u32,
    _height: u32,
    _array_size: u32,
    _sample_count: u32,
    _flags: u32,
    arg7: usize,
    arg8: usize,
    arg9: usize,
    arg10: usize,
) -> HRESULT {
    let pair = |a: usize, b: usize| -> Option<(usize, usize)> {
        let a_ok = is_writable_tile_mode_ptr(a);
        let b_ok = is_writable_tile_mode_ptr(b);
        ((a_ok || a == 0) && (b_ok || b == 0) && (a_ok || b_ok)).then_some((a, b))
    };
    let (p_depth, p_stencil) = if let Some(p) = pair(arg7, arg8) {
        p
    } else if let Some(p) = pair(arg9, arg10) {
        XG_XB1_LAYOUT.store(true, Ordering::Release);
        p
    } else {
        (0, 0)
    };
    if is_writable_tile_mode_ptr(p_depth) {
        *(p_depth as *mut u32) = 0; // XG_TILE_MODE_2D_THIN_DEPTH
    }
    if is_writable_tile_mode_ptr(p_stencil) {
        *(p_stencil as *mut u32) = 0;
    }
    S_OK
}

unsafe fn texture_from_xg_tex2d_desc(desc: *const u8) -> Result<Texture, HRESULT> {
    let raw = std::slice::from_raw_parts(desc, 0x3C);
    let u = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let width = u(0x00).max(1) as u64;
    let height = u(0x04).max(1);
    let mips = u(0x08) as u16;
    let array = u(0x0C).max(1) as u16;
    let format = u(0x10);
    let samples = u(0x14).max(1);
    let bind_flags = u(0x20);
    let tile_mode = u(0x34);

    // Texture::new only models samples == 1; scale width for MSAA ESRAM sizing queries.
    let eff_width = (width * samples as u64).min(16384);

    let mut d12 = [0u8; 0x38];
    d12[0x00..0x04].copy_from_slice(&3u32.to_le_bytes()); // TEXTURE2D
    d12[0x10..0x18].copy_from_slice(&eff_width.to_le_bytes());
    d12[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
    d12[0x1C..0x1E].copy_from_slice(&array.to_le_bytes());
    d12[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
    d12[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    d12[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    let layout: u32 = if tile_mode == 8 { 1 } else { 0 };
    d12[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
    let mut flags: u32 = 0;
    if bind_flags & 0x20 != 0 {
        flags |= 1; // ALLOW_RENDER_TARGET
    }
    if bind_flags & 0x40 != 0 {
        flags |= 2; // ALLOW_DEPTH_STENCIL
    }
    if bind_flags & 0x80 != 0 {
        flags |= 4; // ALLOW_UNORDERED_ACCESS
    }
    d12[0x30..0x34].copy_from_slice(&flags.to_le_bytes());

    let mut tex = Texture::new(&d12).map_err(|hr| {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!(
                "XG Texture2D layout {hr:#x}: {width}x{height} mips={mips} array={array} fmt={format} samples={samples} bind={bind_flags:#x} tile={tile_mode}"
            );
        }
        hr
    })?;
    // MSAA color render targets also carry an FMASK plane (usage 3) after CMASK (usage 2).
    if samples > 1 && (bind_flags & 0x20) != 0 && (bind_flags & 0x40) == 0 && !tex.planes.iter().any(|p| p.usage == 3) {
        let fmask_bpe: u64 = if samples > 4 { 4 } else { 1 };
        let fmask_align: u64 = 0x2000;
        let fmask_bytes = (width.div_ceil(64) * 64)
            * (height.div_ceil(64) as u64 * 64)
            * fmask_bpe
            * (array as u64);
        let fmask_bytes = fmask_bytes.max(0x1000);
        let end = tex.planes.iter().map(|p| p.offset + p.bytes()).max().unwrap_or(0);
        let offset = end.div_ceil(fmask_align) * fmask_align;
        tex.planes.push(Plane {
            usage: 3,
            offset,
            kind: PlaneKind::Meta { bytes: fmask_bytes, align: fmask_align },
        });
    }
    Ok(tex)
}

unsafe fn texture_from_xg_tex1d_desc(desc: *const u8) -> Result<Texture, HRESULT> {
    let raw = std::slice::from_raw_parts(desc, 0x30);
    let u = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let width = u(0x00).max(1) as u64;
    let mips = u(0x04) as u16;
    let array = u(0x08).max(1) as u16;
    let format = u(0x0C);
    let bind_flags = u(0x14);
    let tile_mode = u(0x28);

    let mut d12 = [0u8; 0x38];
    d12[0x00..0x04].copy_from_slice(&2u32.to_le_bytes()); // TEXTURE1D
    d12[0x10..0x18].copy_from_slice(&width.to_le_bytes());
    d12[0x18..0x1C].copy_from_slice(&1u32.to_le_bytes());
    d12[0x1C..0x1E].copy_from_slice(&array.to_le_bytes());
    d12[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
    d12[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    d12[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    let layout: u32 = if tile_mode == 8 { 1 } else { 0 };
    d12[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
    // 1D textures in Texture::new only model UAV/SRV (not RT/DS flags).
    let flags: u32 = if bind_flags & 0x80 != 0 { 4 } else { 0 };
    d12[0x30..0x34].copy_from_slice(&flags.to_le_bytes());

    Texture::new(&d12).map_err(|hr| {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!(
                "XG Texture1D layout {hr:#x}: width={width} mips={mips} array={array} fmt={format} bind={bind_flags:#x} tile={tile_mode}"
            );
        }
        hr
    })
}

unsafe fn texture_from_xg_tex3d_desc(desc: *const u8) -> Result<Texture, HRESULT> {
    let raw = std::slice::from_raw_parts(desc, 0x34);
    let u = |o: usize| u32::from_le_bytes(raw[o..o + 4].try_into().unwrap());
    let width = u(0x00).max(1) as u64;
    let height = u(0x04).max(1);
    let depth = u(0x08).max(1) as u16;
    let mips = u(0x0C) as u16;
    let format = u(0x10);
    let bind_flags = u(0x18);
    let tile_mode = u(0x2C);

    let mut d12 = [0u8; 0x38];
    d12[0x00..0x04].copy_from_slice(&4u32.to_le_bytes()); // TEXTURE3D
    d12[0x10..0x18].copy_from_slice(&width.to_le_bytes());
    d12[0x18..0x1C].copy_from_slice(&height.to_le_bytes());
    d12[0x1C..0x1E].copy_from_slice(&depth.to_le_bytes());
    d12[0x1E..0x20].copy_from_slice(&mips.to_le_bytes());
    d12[0x20..0x24].copy_from_slice(&format.to_le_bytes());
    d12[0x24..0x28].copy_from_slice(&1u32.to_le_bytes());
    let layout: u32 = if tile_mode == 8 { 1 } else { 0 };
    d12[0x2C..0x30].copy_from_slice(&layout.to_le_bytes());
    // 3D volumes in Texture::volume only model UAV/SRV (not RT/DS flags).
    let flags: u32 = if bind_flags & 0x80 != 0 { 4 } else { 0 };
    d12[0x30..0x34].copy_from_slice(&flags.to_le_bytes());

    Texture::new(&d12).map_err(|hr| {
        static N: AtomicU32 = AtomicU32::new(0);
        if N.fetch_add(1, Ordering::Relaxed) < 8 {
            crate::xlog_warn!(
                "XG Texture3D layout {hr:#x}: {width}x{height}x{depth} mips={mips} fmt={format} bind={bind_flags:#x} tile={tile_mode}"
            );
        }
        hr
    })
}

/// Xbox One (`xg_x.dll`): `HRESULT XGCreateTexture1DComputer(const XG_TEXTURE1D_DESC*, XGTextureAddressComputer**)`.
pub unsafe extern "system" fn XGCreateTexture1DComputer(desc: *const u8, out: *mut *mut c_void) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    match texture_from_xg_tex1d_desc(desc) {
        Ok(tex) => {
            *out = Box::into_raw(Box::new(Computer { vtbl: vtbl_era().as_ptr(), refs: AtomicU32::new(1), tex })) as *mut c_void;
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Xbox One (`xg_x.dll`): `HRESULT XGComputeTexture1DLayout(const XG_TEXTURE1D_DESC*, XG_RESOURCE_LAYOUT*)`.
pub unsafe extern "system" fn XGComputeTexture1DLayout(desc: *const u8, out: *mut u8) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    match texture_from_xg_tex1d_desc(desc) {
        Ok(tex) => {
            write_xg_x_layout(&tex, out);
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Xbox One (`xg_x.dll`): `HRESULT XGCreateTexture3DComputer(const XG_TEXTURE3D_DESC*, XGTextureAddressComputer**)`.
pub unsafe extern "system" fn XGCreateTexture3DComputer(desc: *const u8, out: *mut *mut c_void) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    match texture_from_xg_tex3d_desc(desc) {
        Ok(tex) => {
            *out = Box::into_raw(Box::new(Computer { vtbl: vtbl_era().as_ptr(), refs: AtomicU32::new(1), tex })) as *mut c_void;
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Xbox One (`xg_x.dll`): `HRESULT XGComputeTexture3DLayout(const XG_TEXTURE3D_DESC*, XG_RESOURCE_LAYOUT*)`.
pub unsafe extern "system" fn XGComputeTexture3DLayout(desc: *const u8, out: *mut u8) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    match texture_from_xg_tex3d_desc(desc) {
        Ok(tex) => {
            write_xg_x_layout(&tex, out);
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Xbox One (`xg_x.dll`): `HRESULT XGCreateTexture2DComputer(const XG_TEXTURE2D_DESC*, XGTextureAddressComputer**)`.
/// Translates `XG_TEXTURE2D_DESC` to a `D3D12_RESOURCE_DESC` and reuses `Texture::new` with the
/// 0xD40-byte ERA `XG_RESOURCE_LAYOUT` vtable (`vtbl_era`).
pub unsafe extern "system" fn XGCreateTexture2DComputer(desc: *const u8, out: *mut *mut c_void) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    *out = std::ptr::null_mut();
    match texture_from_xg_tex2d_desc(desc) {
        Ok(tex) => {
            *out = Box::into_raw(Box::new(Computer { vtbl: vtbl_era().as_ptr(), refs: AtomicU32::new(1), tex })) as *mut c_void;
            S_OK
        }
        Err(hr) => hr,
    }
}

/// Xbox One (`xg_x.dll`): `HRESULT XGComputeTexture2DLayout(const XG_TEXTURE2D_DESC*, XG_RESOURCE_LAYOUT*)`.
/// Computes the 0xD40-byte ERA `XG_RESOURCE_LAYOUT` directly without allocating a computer object.
pub unsafe extern "system" fn XGComputeTexture2DLayout(desc: *const u8, out: *mut u8) -> HRESULT {
    if desc.is_null() || out.is_null() {
        return E_POINTER;
    }
    match texture_from_xg_tex2d_desc(desc) {
        Ok(tex) => {
            write_xg_x_layout(&tex, out);
            S_OK
        }
        Err(hr) => hr,
    }
}

unsafe extern "system" fn add_ref(p: *mut c_void) -> u32 {
    (*(p as *const Computer)).refs.fetch_add(1, Ordering::Relaxed) + 1
}

unsafe extern "system" fn release(p: *mut c_void) -> u32 {
    let n = (*(p as *const Computer)).refs.fetch_sub(1, Ordering::AcqRel) - 1;
    if n == 0 {
        drop(Box::from_raw(p as *mut Computer));
    }
    n
}

unsafe extern "system" fn get_resource_layout(p: *mut c_void, out: *mut u8) -> HRESULT {
    if out.is_null() {
        return E_POINTER;
    }
    tex(p).write(&mut *(out as *mut [u8; LAYOUT_BYTES]));
    S_OK
}

unsafe extern "system" fn get_size(p: *mut c_void) -> u64 {
    tex(p).size()
}

unsafe extern "system" fn get_alignment(p: *mut c_void) -> u64 {
    tex(p).alignment()
}

unsafe extern "system" fn get_mip_offset(p: *mut c_void, plane: u32, mip: u32) -> u64 {
    match tex(p).plane_surface(plane) {
        Some((s, at)) if (mip as usize) < s.chain.levels.len() => at + s.mip_offset(mip as usize),
        _ => 0,
    }
}

unsafe extern "system" fn get_texel_offset(p: *mut c_void, plane: u32, mip: u32, x: u64, y: u32, slice: u32, _sample: u32, bit: *mut u32) -> u64 {
    if !bit.is_null() {
        *bit = 0;
    }
    match tex(p).plane_surface(plane) {
        Some((s, at)) if (mip as usize) < s.chain.levels.len() && slice < s.slices(mip as usize).0 => at + s.element_offset(mip as usize, x as usize, y as usize, slice as usize),
        _ => 0,
    }
}

unsafe extern "system" fn not_implemented(_p: *mut c_void) -> HRESULT {
    E_NOTIMPL
}

/// #10 GetResourceTiling(&tiles, &packed mip info, &tile shape, &count, first subresource,
/// tilings) – D3D12's, for the texture's 64 KiB tiles (as the console's library answers: other
/// swizzle modes E_FAIL; the mip tail is tile 0 of a slice; `count` comes back as the standard
/// – not packed – subresources among the asked ones, written at their index from `first`, the
/// packed ones left as they were). Volumes: not modelled (E_NOTIMPL).
unsafe extern "system" fn get_resource_tiling(p: *mut c_void, tiles: *mut u32, packed: *mut [u32; 3], shape: *mut [u32; 3], count: *mut u32, first: u32, out: *mut [u32; 3]) -> HRESULT {
    let Some(s) = tex(p).texels() else { return E_FAIL };
    if s.depth > 0 {
        return E_NOTIMPL;
    }
    let l = &s.chain.layout;
    if l.block_bytes != TILE_BYTES {
        return E_FAIL;
    }
    let tile = TILE_BYTES as u64;
    let mips = s.chain.levels.len();
    let std_mips = s.first_tail.min(mips);
    if !tiles.is_null() {
        *tiles = s.size().div_ceil(tile) as u32;
    }
    if !packed.is_null() {
        let n_packed = (mips - std_mips) as u32;
        let tail_tiles = if n_packed > 0 { 1 } else { 0 };
        *packed = [std_mips as u32 | n_packed << 8, tail_tiles, 0];
    }
    if !shape.is_null() {
        *shape = [(l.block_w as u32) * s.side, (l.block_h as u32) * s.side, l.block_d as u32];
    }
    if !count.is_null() {
        let asked = *count as usize;
        let subs = mips * s.array as usize;
        let mut written = 0u32;
        for k in 0..asked {
            let sub = first as usize + k;
            if sub >= subs {
                break;
            }
            let (i, slice) = (sub % mips, sub / mips);
            if i >= std_mips {
                continue;
            }
            written += 1;
            if !out.is_null() {
                let (pw, ph) = s.padded(i);
                let start = (slice as u64 * s.chain.slice_bytes as u64 + s.mip_offset(i)) / tile;
                *out.add(k) = [pw.div_ceil(l.block_w) as u32, ph.div_ceil(l.block_h) as u32 | 1 << 16, start as u32];
            }
        }
        *count = written;
    }
    S_OK
}

/// bytes of a tiled resource's tile
const TILE_BYTES: usize = 0x1_0000;

/// (surface, its offset, level, slice) of a subresource (mip + slice × mips) of a plane
fn subresource(t: &Texture, plane: u32, sub: u32) -> Option<(&Surface, u64, usize, usize)> {
    let (s, at) = t.plane_surface(plane)?;
    let mips = s.chain.levels.len();
    let (i, k) = (sub as usize % mips, sub as usize / mips);
    (k < s.array as usize).then_some((s, at, i, k))
}

/// The arguments after `subresource` of CopyIntoSubresource / CopyFromSubresource: (pointer, row
/// pitch, slice pitch). The library game C and game B ship takes (pointer, row pitch, slice
/// pitch); a newer one (a retail game's) has a 32-bit argument before the pointer – passed as 0,
/// stored as a dword, so the slot's upper half is whatever the stack held. Read the older way,
/// that call gave the low half of a pointer as the row pitch and the copy wrote rows gigabytes
/// past the destination. Told apart per call: a small value there with a readable pointer after
/// it is the newer form.
unsafe fn copy_args(a4: usize, a5: usize, a6: usize, a7: usize) -> (*const u8, u32, u32) {
    // (address space, not readable memory: the title's pages are committed on first use)
    let in_use = |a: usize| {
        use windows_sys::Win32::System::Memory::{VirtualQuery, MEMORY_BASIC_INFORMATION, MEM_FREE};
        let mut m: MEMORY_BASIC_INFORMATION = std::mem::zeroed();
        a >= 0x1_0000 && VirtualQuery(a as *const c_void, &mut m, std::mem::size_of_val(&m)) != 0 && m.State != MEM_FREE
    };
    let newer = a4 as u32 <= 0xFFFF && in_use(a5);
    // (a retail game calls both forms)
    static SEEN: AtomicU32 = AtomicU32::new(0);
    let bit = 1 << newer as u32;
    if SEEN.fetch_or(bit, Ordering::Relaxed) & bit == 0 {
        crate::xlog_info!("xg: CopyInto/FromSubresource called in the {} form", if newer { "newer 7-argument" } else { "6-argument" });
    }
    if newer {
        if a4 as u32 != 0 {
            static EXTRA: std::sync::Once = std::sync::Once::new();
            EXTRA.call_once(|| crate::xlog_warn!("xg: CopyInto/FromSubresource with {:#x} in its added argument (meaning unknown, ignored)", a4 as u32));
        }
        (a5 as *const u8, a6 as u32, a7 as u32)
    } else {
        (a4 as *const u8, a5 as u32, a6 as u32)
    }
}

/// rows of `src` (`row_pitch` apart) → the level's place in `dst` (the whole resource)
unsafe extern "system" fn copy_into(p: *mut c_void, dst: *mut u8, plane: u32, sub: u32, a4: usize, a5: usize, a6: usize, a7: usize) -> HRESULT {
    let (src, row_pitch, slice_pitch) = copy_args(a4, a5, a6, a7);
    let Some((t, at, i, k)) = subresource(tex(p), plane, sub).filter(|_| !dst.is_null() && !src.is_null()) else { return E_INVALIDARG };
    let m = t.chain.levels[i];
    let row = m.width * t.bpe as usize;
    if t.depth > 0 {
        let mut linear = vec![0u8; row * m.height * m.depth];
        for (n, to) in linear.chunks_exact_mut(row).enumerate() {
            let from = n / m.height * slice_pitch as usize + n % m.height * row_pitch as usize;
            to.copy_from_slice(std::slice::from_raw_parts(src.add(from), row));
        }
        t.chain.tile_volume(std::slice::from_raw_parts_mut(dst.add(at as usize), t.size() as usize), i, &linear);
        return S_OK;
    }
    let mut linear = vec![0u8; row * m.height];
    for y in 0..m.height {
        linear[y * row..(y + 1) * row].copy_from_slice(std::slice::from_raw_parts(src.add(y * row_pitch as usize), row));
    }
    let slice = std::slice::from_raw_parts_mut(dst.add(at as usize + k * t.chain.slice_bytes), t.chain.slice_bytes);
    t.chain.tile_level(slice, i, k, &linear);
    S_OK
}

/// the level's place in `src` (the whole resource) → rows of `dst` (`row_pitch` apart)
unsafe extern "system" fn copy_from(p: *mut c_void, dst: *mut u8, plane: u32, sub: u32, a4: usize, a5: usize, a6: usize, a7: usize) -> HRESULT {
    let (src, row_pitch, slice_pitch) = copy_args(a4, a5, a6, a7);
    let Some((t, at, i, k)) = subresource(tex(p), plane, sub).filter(|_| !dst.is_null() && !src.is_null()) else { return E_INVALIDARG };
    let m = t.chain.levels[i];
    let row = m.width * t.bpe as usize;
    if t.depth > 0 {
        let linear = t.chain.detile_volume(std::slice::from_raw_parts(src.add(at as usize), t.size() as usize), i);
        for (n, from) in linear.chunks_exact(row).enumerate() {
            let to = n / m.height * slice_pitch as usize + n % m.height * row_pitch as usize;
            std::ptr::copy_nonoverlapping(from.as_ptr(), dst.add(to), row);
        }
        return S_OK;
    }
    let slice = std::slice::from_raw_parts(src.add(at as usize + k * t.chain.slice_bytes), t.chain.slice_bytes);
    let linear = t.chain.detile_level(slice, i, k);
    for y in 0..m.height {
        std::ptr::copy_nonoverlapping(linear[y * row..].as_ptr(), dst.add(y * row_pitch as usize), row);
    }
    S_OK
}

mod layout_detect;

#[cfg(test)]
mod tests;
