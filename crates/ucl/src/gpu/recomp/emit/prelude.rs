//! Windowed memory accessors, `linked_form`, split-wave64/barrier policy flags, and HLSL preludes.

use super::*;

/// Placeholder where the memory window accessors go (after the `mem` declarations).
pub(super) const MEM_ACCESSORS_HERE: &str = "//UCL_MEM_ACCESSORS\n";

/// `Options::rodata`: the program's constant data as an array of the shader, and the dword
/// loads of `s_load` and FLAT / GLOBAL instructions that read it – a code address
/// (`s_getpc_b64` plus the compiler's offset: `CODE_ADDRESS_HI` with several memory windows,
/// the program's offset with one) inside one of the blocks gives the block's dword, any other
/// address the memory's. Nothing without data.
pub(super) fn rodata_loader(rodata: &[(u32, Vec<u32>)], windows: bool, per_access: bool) -> String {
    let total: usize = rodata.iter().map(|b| b.1.len()).sum();
    if total == 0 {
        return String::new();
    }
    let words: Vec<String> = rodata.iter().flat_map(|b| b.1.iter()).map(|w| format!("0x{w:08X}u")).collect();
    let mut s = format!("static const uint ucl_rodata[{total}] = {{ {} }};\nuint ucl_gload(uint a) {{\n", words.join(", "));
    let w0 = if windows { format!("ucl_w == {:#X}u - ucl_uma_base && ", super::super::CODE_ADDRESS_HI) } else { String::new() };
    let mut first = 0usize;
    let mut inside = Vec::new();
    for (at, block) in rodata.iter().filter(|b| !b.1.is_empty()) {
        let _ = writeln!(s, "    [branch] if ({w0}a - {at}u < {}u) {{ return ucl_rodata[{first}u + ((a - {at}u) >> 2)]; }}", 4 * block.len());
        inside.push(format!("a - {at}u < {}u", 4 * block.len()));
        first += block.len();
    }
    s.push_str("    return mem.Load(a);\n}\n");
    // several dwords from `a` (`s_load_dwordx2` and up): one look at the address for all of them
    let inside = format!("{w0}({})", inside.join(" || "));
    let _ = writeln!(s, "uint2 ucl_gload2(uint a) {{ [branch] if ({inside}) {{ return uint2(ucl_gload(a), ucl_gload(a + 4u)); }} return mem.Load2(a); }}");
    let _ = writeln!(s, "uint4 ucl_gload4(uint a) {{ [branch] if ({inside}) {{ return uint4(ucl_gload(a), ucl_gload(a + 4u), ucl_gload(a + 8u), ucl_gload(a + 12u)); }} return mem.Load4(a); }}");
    if per_access {
        s.push_str("uint ucl_gload_c(uint a) {\n");
        let mut first_c = 0usize;
        for (at, block) in rodata.iter().filter(|b| !b.1.is_empty()) {
            let _ = writeln!(s, "    [branch] if ({w0}a - {at}u < {}u) {{ return ucl_rodata[{first_c}u + ((a - {at}u) >> 2)]; }}", 4 * block.len());
            first_c += block.len();
        }
        s.push_str("    return ucl_mcLoad(a);\n}\n");
        let _ = writeln!(s, "uint2 ucl_gload2_c(uint a) {{ [branch] if ({inside}) {{ return uint2(ucl_gload_c(a), ucl_gload_c(a + 4u)); }} return ucl_mcLoad2(a); }}");
        let _ = writeln!(s, "uint4 ucl_gload4_c(uint a) {{ [branch] if ({inside}) {{ return uint4(ucl_gload_c(a), ucl_gload_c(a + 4u), ucl_gload_c(a + 8u), ucl_gload_c(a + 12u)); }} return ucl_mcLoad4(a); }}");
    }
    s
}

/// Four dwords at four addresses (scalar buffer loads with their bounds checks); with several
/// windows `mem_accessors` defines it, with one switch for all four.
pub(super) const LOADX4_ONE_WINDOW: &str = "uint4 ucl_loadx4(uint4 a) { return uint4(mem.Load(a.x), mem.Load(a.y), mem.Load(a.z), mem.Load(a.w)); }\n";

/// Several memory windows: every `mem.Method(` of the program (and of the preludes) becomes
/// an accessor `ucl_mMethod(` that switches on `ucl_w` between `mem` and `mem1`.., whose
/// definitions replace the placeholder.
/// `heap`: Some(storage class) – the accessors take window k from the descriptor heap
/// (`Options::heap_windows`) instead of switching over the root UAVs.
/// `per_access`: emit both plain (L1-cached) `ucl_m*` and `globallycoherent` `ucl_mc*` heap
/// accessors (`UCL_PER_ACCESS_COHERENT=1`, only when `heap` is `Some`).
pub(super) fn windowed(h: &str, windows: u32, heap: Option<&str>, per_access: bool) -> String {
    let mut out = String::with_capacity(h.len() + 8192);
    let mut rest = h;
    while let Some(i) = rest.find("mem.") {
        let before_ok = rest[..i].chars().next_back().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        let tail = &rest[i + 4..];
        let name_len = tail.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(tail.len());
        if before_ok && tail[name_len..].starts_with('(') {
            out.push_str(&rest[..i]);
            out.push_str("ucl_m");
            out.push_str(&tail[..name_len]);
            rest = &tail[name_len..];
        } else {
            out.push_str(&rest[..i + 4]);
            rest = tail;
        }
    }
    out.push_str(rest);
    let accessors = if per_access && heap.is_some() {
        mem_accessors_per_access(windows)
    } else {
        mem_accessors(windows, heap)
    };
    out.replacen(MEM_ACCESSORS_HERE, &accessors, 1)
}

/// Rewrite memory calls inside one coherent instruction's emitted HLSL slice so only that
/// instruction uses `globallycoherent` descriptor-heap accessors (`ucl_mc*`, `ucl_cloadx4`,
/// `ld_raw_c`, `ucl_gload*_c`), leaving all other instructions on plain L1-cached views.
pub(super) fn rewrite_coherent_mem_calls(slice: &str) -> String {
    let mut out = String::with_capacity(slice.len() + 64);
    let mut rest = slice;
    while let Some(i) = rest.find("mem.") {
        let before_ok = rest[..i].chars().next_back().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
        let tail = &rest[i + 4..];
        let name_len = tail.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(tail.len());
        if before_ok && tail[name_len..].starts_with('(') {
            out.push_str(&rest[..i]);
            out.push_str("ucl_mc");
            out.push_str(&tail[..name_len]);
            rest = &tail[name_len..];
        } else {
            out.push_str(&rest[..i + 4]);
            rest = tail;
        }
    }
    out.push_str(rest);
    let replace_call = |src: &str, from: &str, to: &str| -> String {
        let mut res = String::with_capacity(src.len() + 16);
        let mut r = src;
        while let Some(i) = r.find(from) {
            let before_ok = r[..i].chars().next_back().is_none_or(|c| !(c.is_ascii_alphanumeric() || c == '_'));
            if before_ok {
                res.push_str(&r[..i]);
                res.push_str(to);
            } else {
                res.push_str(&r[..i + from.len()]);
            }
            r = &r[i + from.len()..];
        }
        res.push_str(r);
        res
    };
    let out = replace_call(&out, "ucl_loadx4(", "ucl_cloadx4(");
    let out = replace_call(&out, "ld_raw(", "ld_raw_c(");
    let out = replace_call(&out, "ucl_gload(", "ucl_gload_c(");
    let out = replace_call(&out, "ucl_gload2(", "ucl_gload2_c(");
    replace_call(&out, "ucl_gload4(", "ucl_gload4_c(")
}

/// Intel can combine atomics at equal byte offsets across different nonuniform
/// descriptors. Give each window its own atomic with a constant descriptor.
fn heap_atomic_body(windows: u32, coherent: &str, name: &str, args: &str, def: &str) -> String {
    let outside = def.replace("break;", "return;");
    if crate::gpu::dxil::kernel::intel_workarounds_enabled() {
        let mut body = String::new();
        for w in 0..windows {
            let slot = super::super::MEM_HEAP_BASE + w;
            let _ = write!(body, "[branch] if (ucl_w == {w}u) {{ {coherent}RWByteAddressBuffer m = ResourceDescriptorHeap[{slot}u]; m.{name}({args}); return; }} ");
        }
        body.push_str(&outside);
        return body;
    }
    format!("[branch] if (ucl_w >= {windows}u) {{ {outside} }} UCL_MW; m.{name}({args});")
}

/// Heap-window memory accessors for `UCL_PER_ACCESS_COHERENT=1`: plain (L1-cached) `ucl_mLoad*` /
/// `ucl_mStore*` / `ucl_loadx4` alongside `globallycoherent` `ucl_mcLoad*` / `ucl_mcStore*` /
/// `ucl_cloadx4` / `ld_raw_c`. All atomics (both `ucl_mInterlocked*` used by `st_part` and
/// `ucl_mcInterlocked*`) use `globallycoherent`.
pub(super) fn mem_accessors_per_access(windows: u32) -> String {
    let mut s = String::new();
    let buf = |coherent: &str, nul: u32| format!(
        "{{ bool ucl_o = ucl_w >= {windows}u; {coherent}RWByteAddressBuffer m = ResourceDescriptorHeap[NonUniformResourceIndex(select(ucl_o, {nul}u, {}u + ucl_w))]; ",
        super::super::MEM_HEAP_BASE
    );
    let _ = writeln!(s, "#define UCL_MW globallycoherent RWByteAddressBuffer m = ResourceDescriptorHeap[NonUniformResourceIndex({}u + ucl_w)]", super::super::MEM_HEAP_BASE);
    let _ = writeln!(s, "uint4 ucl_loadx4(uint4 a) {}return uint4(m.Load(a.x), m.Load(a.y), m.Load(a.z), m.Load(a.w)); }}", buf("", super::super::MEM_NULL_LOAD));
    let _ = writeln!(s, "uint4 ucl_cloadx4(uint4 a) {}return uint4(m.Load(a.x), m.Load(a.y), m.Load(a.z), m.Load(a.w)); }}", buf("globallycoherent ", super::super::MEM_NULL_LOAD));
    for (ret, name, params, args, def) in mem_methods() {
        if name.starts_with("Load") || name.starts_with("Store") {
            let nul = if name.starts_with("Store") { super::super::MEM_NULL_STORE } else { super::super::MEM_NULL_LOAD };
            let call = if name.starts_with("Store") {
                format!("m.{name}(a, {});", &args[3..])
            } else {
                format!("return m.{name}(a);")
            };
            let _ = writeln!(s, "{ret} ucl_m{name}({params}) {}{}}}", buf("", nul), call);
            let _ = writeln!(s, "{ret} ucl_mc{name}({params}) {}{}}}", buf("globallycoherent ", nul), call);
        } else {
            let body = heap_atomic_body(windows, "globallycoherent ", &name, args, def);
            let _ = writeln!(s, "{ret} ucl_m{name}({params}) {{ {body} }}");
            let _ = writeln!(s, "{ret} ucl_mc{name}({params}) {{ {body} }}");
        }
    }
    s.push_str("uint4 ld_raw_c(uint a) { uint b = a & ~3u; uint s = (a & 3u) * 8u; uint4 w = ucl_mcLoad4(b); uint w4 = ucl_mcLoad(b + 16u); uint4 n = uint4(w.yzw, w4); return select((s == 0u).xxxx, w, (w >> s) | (n << ((32u - s) & 31u))); }\n");
    s
}

/// The `mem` methods (and overloads) the translator emits: result, name, parameters, arguments,
/// and what an access outside the windows does (the switch's `default`; its `break` leaves
/// the accessor).
fn mem_methods() -> Vec<(&'static str, String, &'static str, &'static str, &'static str)> {
    let mut sigs: Vec<(&str, String, &str, &str, &str)> = vec![
        ("uint", "Load".into(), "uint a", "a", "return 0u;"),
        ("uint2", "Load2".into(), "uint a", "a", "return uint2(0u, 0u);"),
        ("uint3", "Load3".into(), "uint a", "a", "return uint3(0u, 0u, 0u);"),
        ("uint4", "Load4".into(), "uint a", "a", "return uint4(0u, 0u, 0u, 0u);"),
        ("void", "Store".into(), "uint a, uint v", "a, v", "break;"),
        ("void", "Store2".into(), "uint a, uint2 v", "a, v", "break;"),
        ("void", "Store3".into(), "uint a, uint3 v", "a, v", "break;"),
        ("void", "Store4".into(), "uint a, uint4 v", "a, v", "break;"),
        ("void", "InterlockedCompareExchange".into(), "uint a, uint c, uint v, out uint o", "a, c, v, o", "o = 0u; break;"),
        ("void", "InterlockedCompareExchange64".into(), "uint a, uint64_t c, uint64_t v, out uint64_t o", "a, c, v, o", "o = (uint64_t)0; break;"),
    ];
    for op in ["Add", "And", "Or", "Xor", "Exchange", "Min", "Max"] {
        sigs.push(("void", format!("Interlocked{op}"), "uint a, uint v, out uint o", "a, v, o", "o = 0u; break;"));
        if op != "Exchange" {
            sigs.push(("void", format!("Interlocked{op}"), "uint a, uint v", "a, v", "break;"));
        }
        sigs.push(("void", format!("Interlocked{op}64"), "uint a, uint64_t v, out uint64_t o", "a, v, o", "o = (uint64_t)0; break;"));
        if op == "Min" || op == "Max" {
            sigs.push(("void", format!("Interlocked{op}"), "uint a, int v, out int o", "a, v, o", "o = 0; break;"));
            sigs.push(("void", format!("Interlocked{op}64"), "uint a, int64_t v, out int64_t o", "a, v, o", "o = (int64_t)0; break;"));
        }
    }
    sigs
}

/// The body of an accessor: the switch on the window `w` (`ucl_loadx4`).
fn loadx4_switch(windows: u32, w: &str) -> String {
    let mut s = format!("[branch] switch ({w}) {{ ");
    s.push_str("case 0u: return uint4(mem.Load(a.x), mem.Load(a.y), mem.Load(a.z), mem.Load(a.w)); ");
    for k in 1..windows {
        let _ = write!(s, "case {k}u: return uint4(mem{k}.Load(a.x), mem{k}.Load(a.y), mem{k}.Load(a.z), mem{k}.Load(a.w)); ");
    }
    s.push_str("default: return uint4(0u, 0u, 0u, 0u); }");
    s
}

/// The body of an accessor: the switch on the window `w` (a `mem` method, `def` outside the windows).
fn method_switch(windows: u32, w: &str, ret: &str, name: &str, args: &str, def: &str) -> String {
    let mut s = format!("[branch] switch ({w}) {{ ");
    if ret == "void" {
        let _ = write!(s, "case 0u: mem.{name}({args}); break; ");
        for k in 1..windows {
            let _ = write!(s, "case {k}u: mem{k}.{name}({args}); break; ");
        }
    } else {
        let _ = write!(s, "case 0u: return mem.{name}({args}); ");
        for k in 1..windows {
            let _ = write!(s, "case {k}u: return mem{k}.{name}({args}); ");
        }
    }
    let _ = write!(s, "default: {def} }}");
    s
}

/// The accessor functions: one per `mem` method (and overload) the translator emits.
/// Only explicit windows `0..windows` touch GPU buffers; any out-of-range `ucl_w` hits
/// `default` (reads return 0, stores/atomics are dropped and zero their `out` parameter) so
/// out-of-UMA pointers can never wrap onto live memory windows.
/// `heap`: Some(storage class) – window k is taken from the descriptor heap
/// (`Options::heap_windows`) and the same rule is one comparison before the access.
pub(super) fn mem_accessors(windows: u32, heap: Option<&str>) -> String {
    let mut s = String::new();
    if let Some(coherent) = heap {
        // Redirect ordinary out-of-window loads/stores to null raw UAVs without a divergent
        // branch. Atomics keep the guard because their out parameter must be set to zero.
        let buf = |nul: u32| format!(
            "{{ bool ucl_o = ucl_w >= {windows}u; {coherent}RWByteAddressBuffer m = ResourceDescriptorHeap[NonUniformResourceIndex(select(ucl_o, {nul}u, {}u + ucl_w))]; ",
            super::super::MEM_HEAP_BASE
        );
        let _ = writeln!(s, "#define UCL_MW {coherent}RWByteAddressBuffer m = ResourceDescriptorHeap[NonUniformResourceIndex({}u + ucl_w)]", super::super::MEM_HEAP_BASE);
        let _ = writeln!(s, "uint4 ucl_loadx4(uint4 a) {}return uint4(m.Load(a.x), m.Load(a.y), m.Load(a.z), m.Load(a.w)); }}", buf(super::super::MEM_NULL_LOAD));
        for (ret, name, params, args, def) in mem_methods() {
            if name.starts_with("Load") || name.starts_with("Store") {
                let nul = if name.starts_with("Store") { super::super::MEM_NULL_STORE } else { super::super::MEM_NULL_LOAD };
                let call = if name.starts_with("Store") {
                    format!("m.{name}(a, {});", &args[3..])
                } else {
                    format!("return m.{name}(a);")
                };
                let _ = writeln!(s, "{ret} ucl_m{name}({params}) {}{}}}", buf(nul), call);
            } else {
                let body = heap_atomic_body(windows, coherent, &name, args, def);
                let _ = writeln!(s, "{ret} ucl_m{name}({params}) {{ {body} }}");
            }
        }
        return s;
    }
    let _ = writeln!(s, "uint4 ucl_loadx4(uint4 a) {{ {} }}", loadx4_switch(windows, "ucl_w"));
    for (ret, name, params, args, def) in mem_methods() {
        let _ = writeln!(s, "{ret} ucl_m{name}({params}) {{ {} }}", method_switch(windows, "ucl_w", ret, &name, args, def));
    }
    s
}

/// A translated program with several memory windows as two libraries for DXC's linker: the
/// program, whose accessors are only declared, and the accessors. DXC inlines a function when
/// it compiles the program, before it optimises: a switch per access, and its time grows with
/// the square of them. The linker inlines the declared ones afterwards. None: no windows, or
/// fewer than `min_accesses` places that use them (DXC is fast enough then).
pub(in crate::gpu::recomp) fn linked_form(hlsl: &str, min_accesses: usize) -> Option<(String, String)> {
    let (windows, inline) = (2..=4).map(|w| (w, mem_accessors(w, None))).find(|(_, a)| hlsl.contains(a.as_str()))?;
    let (head, rest) = hlsl.split_once(inline.as_str())?;
    if rest.matches("ucl_m").count() + rest.matches("ucl_loadx4(").count() < min_accesses || rest.matches("[numthreads(").count() != 1 {
        return None;
    }
    let mut declared = String::from("uint4 ucl_l_loadx4(uint w, uint4 a);\nuint4 ucl_loadx4(uint4 a) { return ucl_l_loadx4(ucl_w, a); }\n");
    let mut library: String = head.lines().filter(|l| l.contains("RWByteAddressBuffer mem")).map(|l| format!("{l}\n")).collect();
    let _ = writeln!(library, "export uint4 ucl_l_loadx4(uint w, uint4 a) {{ {} }}", loadx4_switch(windows, "w"));
    for (ret, name, params, args, def) in mem_methods() {
        let r = if ret == "void" { "" } else { "return " };
        let _ = writeln!(declared, "{ret} ucl_l_{name}(uint w, {params});\n{ret} ucl_m{name}({params}) {{ {r}ucl_l_{name}(ucl_w, {args}); }}");
        let _ = writeln!(library, "export {ret} ucl_l_{name}(uint w, {params}) {{ {} }}", method_switch(windows, "w", ret, &name, args, def));
    }
    let program = format!("{head}{declared}{}", rest.replacen("[numthreads(", "[shader(\"compute\")]\n[numthreads(", 1));
    Some((program, library))
}

/// Per-lane private memory of scratch_* (static = thread-private in HLSL; 4 KB per lane).
pub(super) const PRELUDE_SCRATCH: &str = r#"
static uint ucl_scratch[1024];
uint scr_ld(uint a) { uint b = (a >> 2) & 1023u; uint s = (a & 3u) * 8u; uint lo = ucl_scratch[b]; uint hi = ucl_scratch[(b + 1u) & 1023u]; return select(s == 0u, lo, (lo >> s) | (hi << ((32u - s) & 31u))); }
void scr_st(uint a, uint v, uint n) {
    uint b = (a >> 2) & 1023u; uint s = (a & 3u) * 8u; uint m = select(n >= 4u, 0xFFFFFFFFu, (1u << ((8u * n) & 31u)) - 1u);
    ucl_scratch[b] = (ucl_scratch[b] & ~(m << s)) | ((v & m) << s);
    if (s != 0u && s + 8u * n > 32u) { uint b2 = (b + 1u) & 1023u; ucl_scratch[b2] = (ucl_scratch[b2] & ~(m >> (32u - s))) | ((v & m) >> (32u - s)); }
}
"#;

pub(super) const PRELUDE_MEM: &str = r#"
uint4 ld_raw(uint a) {
    // one Load4 + one Load (with several memory windows each is a switch) and no branch
    uint b = a & ~3u; uint s = (a & 3u) * 8u;
    uint4 w = mem.Load4(b); uint w4 = mem.Load(b + 16u);
    uint4 n = uint4(w.yzw, w4);
    return select((s == 0u).xxxx, w, (w >> s) | (n << ((32u - s) & 31u)));
}
// format helpers: no loops, no branches (inlined at every buffer access; `?:` and `if`
// on scalars become control flow in HLSL 2021, which DXC is slow to clean up)
uint pick4(uint4 v, uint i) {
    return select(i == 0u, v.x, select(i == 1u, v.y, select(i == 2u, v.z, v.w)));
}
void or_at4(inout uint4 r, uint i, uint v) {
    r.x |= select(i == 0u, v, 0u); r.y |= select(i == 1u, v, 0u);
    r.z |= select(i == 2u, v, 0u); r.w |= select(i == 3u, v, 0u);
}
uint bits_at(uint4 r, uint off, uint w) {
    uint i = off >> 5; uint s = off & 31u;
    uint lo = pick4(r, i); uint hi = select(i < 3u, pick4(r, min(i + 1u, 3u)), 0u);
    uint v = select(s == 0u, lo, (lo >> s) | (hi << ((32u - s) & 31u)));
    return select(w >= 32u, v, v & ((1u << (w & 31u)) - 1u));
}
float uf_small(uint v, uint mb) {
    uint e = v >> mb; uint m = v & ((1u << mb) - 1u); float fm = (float)m / (float)(1u << mb);
    float special = select(m != 0u, asfloat(0x7FC00000u), asfloat(0x7F800000u));
    return select(e == 31u, special, select(e == 0u, fm * exp2(-14.0f), exp2((float)e - 15.0f) * (1.0f + fm)));
}
uint fmt_bytes(uint info) { return (((info >> 8) & 63u) + ((info >> 14) & 63u) + ((info >> 20) & 63u) + ((info >> 26) & 63u)) / 8u; }
uint fmt_comp(uint4 r, uint info, uint c) {
    uint n = info & 7u; uint ty = (info >> 3) & 7u;
    bool isint = or(ty == 4u, ty == 5u);
    uint off = select(c > 0u, (info >> 8) & 63u, 0u) + select(c > 1u, (info >> 14) & 63u, 0u) + select(c > 2u, (info >> 20) & 63u, 0u);
    uint w = (info >> ((8u + 6u * c) & 31u)) & 63u;
    uint v = bits_at(r, off, w);
    uint sh = (32u - w) & 31u;
    int sv = select(w >= 32u, (int)v, ((int)(v << sh)) >> sh);
    float maxu = select(w >= 32u, 4294967295.0f, (float)((1u << (w & 31u)) - 1u));
    float maxs = select(w >= 32u, 2147483647.0f, (float)((1u << ((w - 1u) & 31u)) - 1u));
    float fv = (float)v; float fsv = (float)sv;
    // exact endpoints (the hardware conversion is exact; DXC divides approximately)
    uint f_un = asuint(select(v == 0u, 0.0f, select(fv >= maxu, 1.0f, fv / maxu)));
    uint f_sn = asuint(select(sv == 0, 0.0f, select(fsv >= maxs, 1.0f, max(fsv / maxs, -1.0f))));
    uint flt = select(w == 32u, v, select(w == 16u, asuint(f16tof32(v)), asuint(uf_small(v, select(w == 11u, 6u, 5u)))));
    uint res = select(ty == 0u, f_un, select(ty == 1u, f_sn, select(ty == 2u, asuint(fv), select(ty == 3u, asuint(fsv), select(ty == 4u, v, select(ty == 5u, (uint)sv, flt))))));
    return select(c >= n, select(c == 3u, select(isint, 1u, 0x3F800000u), 0u), res);
}
// image_bvh(64)_intersect_ray: type = node & 7, at = low 32 bits of base + (node & ~7) * 8.
// box32 (5) / box16 (4): 4 child ids + boxes (expanded by `grow` ULPs) → hit children (closest first when sorting),
// misses 0xFFFFFFFF; triangle (0..3): mode 1 = (t numerator, denominator, i, j numerators),
// mode 0 = (t numerator, denominator, triangle_id + type, hit_status), miss t = inf;
// NaN in origin/dir/inv/tmax or Inf in origin inactivates the ray;
// instance / AABB nodes are left to the shader (all 0xFFFFFFFF).
float bvh_grow_hi(float x, uint g) {
    uint u = asuint(x);
    uint mag = u & 0x7FFFFFFFu;
    if (g == 0u || mag >= 0x7F800000u) return x;
    bool neg = (u & 0x80000000u) != 0u && mag != 0u;
    uint res = neg ? (mag > g ? (0x80000000u | (mag - g)) : (g - mag)) : min(mag + g, 0x7F800000u);
    return asfloat(res);
}
float bvh_grow_lo(float x, uint g) {
    return g == 0u ? x : -bvh_grow_hi(-x, g);
}
uint4 bvh_intersect(uint type, uint at, float tmax, float3 o, float3 d, float3 inv, bool sort, uint grow, bool tri_ret) {
    bool bad_ray = any(isnan(o)) || any(isinf(o)) || any(isnan(d)) || any(isnan(inv)) || isnan(tmax);
    if (bad_ray) {
        return type <= 3u ? uint4(0x7F800000u, asuint(1.0f), 0u, 0u) : uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
    }
    if (type == 4u || type == 5u) {
        uint4 child = mem.Load4(at);
        float tn[4]; uint id[4];
        float3 ninf = asfloat(0xFF800000u), pinf = asfloat(0x7F800000u);
        [unroll] for (uint k = 0u; k < 4u; k++) {
            float3 mn, mx;
            if (type == 5u) { mn = asfloat(mem.Load3(at + 16u + 24u * k)); mx = asfloat(mem.Load3(at + 28u + 24u * k)); }
            else { uint3 h = mem.Load3(at + 16u + 12u * k); mn = float3(f16tof32(h.x), f16tof32(h.x >> 16), f16tof32(h.y)); mx = float3(f16tof32(h.y >> 16), f16tof32(h.z), f16tof32(h.z >> 16)); }
            bool valid = and(and(child[k] != 0xFFFFFFFFu, child[k] != 0u), all(mn <= mx));
            float3 gmn = float3(bvh_grow_lo(mn.x, grow), bvh_grow_lo(mn.y, grow), bvh_grow_lo(mn.z, grow));
            float3 gmx = float3(bvh_grow_hi(mx.x, grow), bvh_grow_hi(mx.y, grow), bvh_grow_hi(mx.z, grow));
            float3 t1 = (gmn - o) * inv, t2 = (gmx - o) * inv;
            bool3 in_slab = and(o >= gmn, o <= gmx);
            bool3 deg = or(or(isinf(inv), inv == 0.0f), or(isnan(t1), isnan(t2)));
            float3 lo = select(deg, select(in_slab, ninf, pinf), min(t1, t2));
            float3 hi = select(deg, select(in_slab, pinf, ninf), max(t1, t2));
            float a = max(max(lo.x, lo.y), lo.z);
            float b = min(min(hi.x, hi.y), hi.z);
            bool hit = and(and(valid, a <= b), and(b >= 0.0f, a <= tmax));
            tn[k] = hit ? max(a, 0.0f) : asfloat(0x7F800000u);
            id[k] = hit ? child[k] : 0xFFFFFFFFu;
        }
        if (sort) {
            // sorting network for 4: (0,1) (2,3) (0,2) (1,3) (1,2)
            uint2 pairs[5] = { uint2(0, 1), uint2(2, 3), uint2(0, 2), uint2(1, 3), uint2(1, 2) };
            [unroll] for (uint p = 0u; p < 5u; p++) {
                uint i = pairs[p].x, j = pairs[p].y;
                if (tn[j] < tn[i]) { float ft = tn[i]; tn[i] = tn[j]; tn[j] = ft; uint ui = id[i]; id[i] = id[j]; id[j] = ui; }
            }
        }
        return uint4(id[0], id[1], id[2], id[3]);
    }
    if (type <= 3u) {
        // GPURT gfx10 node: up to four triangles across 5 vertices: 0=(0,1,2), 1=(1,3,2), 2=(2,3,4), 3=(2,4,0)
        uint o0 = type == 0u ? 0u : (type == 1u ? 12u : 24u);
        uint o1 = type == 0u ? 12u : (type == 3u ? 48u : 36u);
        uint o2 = type <= 1u ? 24u : (type == 2u ? 48u : 0u);
        float3 v0 = asfloat(mem.Load3(at + o0)), v1 = asfloat(mem.Load3(at + o1)), v2 = asfloat(mem.Load3(at + o2));
        float3 e1 = v1 - v0, e2 = v2 - v0, p = cross(d, e2);
        float det = dot(e1, p);
        float3 sv = o - v0, q = cross(sv, e1);
        float i = dot(sv, p), j = dot(d, q), t = dot(e2, q);
        // inside when i, j, 1 - i - j >= 0 relative to det (either winding); avoid det * det underflow/overflow
        bool hit = det > 0.0f ? (i >= 0.0f && j >= 0.0f && i + j <= det) : (det < 0.0f && i <= 0.0f && j <= 0.0f && i + j >= det);
        // barycentrics back to the original vertex order: triangle id @60, per triangle I / J source
        uint4 bc = asuint(float4(det - i - j, i, j, 0.0f));
        uint tw = mem.Load(at + 60u);
        uint tid = tw >> (8u * type);
        uint w2 = tri_ret ? pick4(bc, tid & 3u) : (tw + type);
        uint w3 = tri_ret ? pick4(bc, (tid >> 2) & 3u) : 1u;
        return hit ? uint4(asuint(t), asuint(det), w2, w3) : uint4(0x7F800000u, asuint(1.0f), 0u, 0u);
    }
    return uint4(0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu);
}
uint img_cls(uint fmt) { uint ty = select(fmt <= 77u, (FMT_INFO[min(fmt, 77u)] >> 3) & 7u, 6u); return select(ty == 4u, 1u, select(ty == 5u, 2u, 0u)); }
void put_bits(inout uint4 r, uint off, uint w, uint v) {
    uint m = w >= 32u ? 0xFFFFFFFFu : ((1u << w) - 1u); v &= m;
    uint i = off >> 5; uint s = off & 31u;
    or_at4(r, i, v << s);
    if (s != 0u && s + w > 32u && i < 3u) or_at4(r, i + 1u, v >> (32u - s));
}
uint f16_rtz(float f) { uint h = f32tof16(f) & 0xFFFFu; return h - (uint)and(and(!isnan(f), (h & 0x7FFFu) != 0u), abs(f16tof32(h)) > abs(f)); }
uint fmt_encode(uint x, uint info, uint c) {
    uint ty = (info >> 3) & 7u; uint w = (info >> (8u + 6u * c)) & 63u; float f = asfloat(x);
    float maxu = w >= 32u ? 4294967295.0f : (float)((1u << w) - 1u);
    float maxs = w >= 32u ? 2147483647.0f : (float)((1u << (w - 1u)) - 1u);
    if (ty == 0u) return (uint)round(saturate(f) * maxu);
    // SNORM to nearest even, but a 2-bit component (+-1 / 0) rounds a half away from zero
    // (RDNA2: 0.5 stores 1, -0.5 stores -1). Its magnitude is at most 1, so compare it with 0.5 directly:
    // floor(abs(sn) + 0.5f) would store 1 for 0.49999997 (the f32 sum rounds to 1.0)
    if (ty == 1u) { float sn = (isnan(f) ? 0.0f : clamp(f, -1.0f, 1.0f)) * maxs; return (uint)(int)(w == 2u ? (abs(sn) >= 0.5f ? (sn < 0.0f ? -1.0f : 1.0f) : 0.0f) : round(sn)); }
    if (ty == 2u) return (uint)f;
    if (ty == 3u) return (uint)(int)f;
    if (ty == 4u) return w >= 32u ? x : min(x, (1u << w) - 1u);
    if (ty == 5u) {
        if (w >= 32u) return x;
        int hi = (int)((1u << (w - 1u)) - 1u);
        return (uint)clamp((int)x, -hi - 1, hi);
    }
    if (w == 32u) return x;
    if (w == 16u) return f16_rtz(f);
    if (isnan(f)) return w == 11u ? 0x7E0u : 0x3F0u;
    if (f <= 0.0f) return 0u;
    uint h = f16_rtz(f);
    return w == 11u ? ((h >> 4) & 0x7FFu) : ((h >> 5) & 0x3FFu);
}
uint4 fmt_pack(uint4 v, uint info) {
    uint4 r = uint4(0u, 0u, 0u, 0u); uint n = info & 7u; uint off = 0u;
    [unroll] for (uint c = 0u; c < 4u; c++) { if (c < n) { uint w = (info >> (8u + 6u * c)) & 63u; put_bits(r, off, w, fmt_encode(v[c], info, c)); off += w; } }
    return r;
}
void st_part(uint b, uint m, uint v) { mem.InterlockedAnd(b, ~m); mem.InterlockedOr(b, v & m); }
void st_bytes(uint a, uint4 r, uint n) {
    uint s = (a & 3u) * 8u; uint b = a & ~3u;
    if (s == 0u && (n & 3u) == 0u) { [unroll] for (uint k = 0u; k < 4u; k++) if (k * 4u < n) mem.Store(b + 4u * k, r[k]); return; }
    uint m = n >= 4u ? 0xFFFFFFFFu : ((1u << (8u * n)) - 1u);
    st_part(b, m << s, r.x << s);
    if (s != 0u && s + 8u * n > 32u) st_part(b + 4u, m >> (32u - s), r.x >> (32u - s));
}
// code / (2^w - 1) as f16, rounded once to nearest (RDNA2's D16 of UNORM / SNORM data): the
// binary expansion repeats the w-bit code, so p (its first 32 bits) decides the rounding, and a
// tie cannot happen. f32tof16 of the decoded f32 rounds twice, the second time toward zero.
uint norm16_rep(uint y, uint w) {
    uint d = (1u << w) - 1u;
    if (y == 0u) return 0u;
    if (y >= d) return 0x3C00u;
    uint p = (uint)(((uint64_t)y << 32) / (uint64_t)d);
    uint lz = 31u - firstbithigh(p);
    int e = 14 - (int)lz;
    if (e >= 1) { uint b = (p << lz) >> 20; return ((uint)(e - 1) << 10) + (b >> 1) + (b & 1u); }
    return (p >> 8) + ((p >> 7) & 1u);
}
// a D16 format load's non-integer channel x (decoded f32 bits) of DST_SEL sel
uint d16_fmt(uint x, uint sel, uint info) {
    uint ty = (info >> 3) & 7u;
    uint w = (info >> (8u + 6u * ((sel - 4u) & 3u))) & 63u;
    if (ty > 1u || sel < 4u || w < 2u || w > 16u) return f16_rtz(asfloat(x));
    float f = asfloat(x);
    if (ty == 0u) return norm16_rep((uint)round(saturate(f) * (float)((1u << w) - 1u)), w);
    uint h = norm16_rep((uint)round(min(abs(f), 1.0f) * (float)((1u << (w - 1u)) - 1u)), w - 1u);
    return h | select(f < 0.0f, 0x8000u, 0u);
}
uint dst_sel(uint4 c, uint sel, bool isint) { return select(sel == 0u, 0u, select(sel == 1u, select(isint, 1u, 0x3F800000u), pick4(c, (sel - 4u) & 3u))); }
"#;

/// Split wave64: whether the halves of a hardware group of `threads` meet through bounded
/// arrival counters (`UCL_X_SPIN 1`) rather than a group barrier. Several console waves per
/// group (more than 64 threads) always use the counters: a group barrier would wait for the
/// other console waves too, whose control flow may differ. A group of one console wave meets at
/// a group barrier: its two halves are the whole group and take the same branches (on exchanged,
/// wave-uniform state), so both reach every exchange, and the barrier costs a fraction of the
/// counters (#1244). `UCL_WAVE64_SPIN` (`env`) set to anything but `0` forces the counters there
/// too: a desynchronised pair then gives wrong output instead of hanging the dispatch.
pub(in crate::gpu::recomp) fn x64_spin_for(threads: u32, env: Option<&str>) -> bool {
    threads > 64 || env.is_some_and(|v| !v.trim().is_empty() && v.trim() != "0")
}

/// Split wave64: how the LDS instruction `name` (lower case) keeps the console wave's order of
/// LDS accesses across its halves (`ucl_x_lw`): (the bits after which it meets the other half
/// first, the bits it sets). A load waits for the other half's earlier writes, a store for its
/// earlier reads (on the console every lane reads before any lane of a later instruction
/// writes), an atomic (and the `src2` forms, which read LDS too) for both; the cross-lane DS
/// forms touch no LDS. A store does not wait for the other half's earlier stores.
pub(crate) fn x64_lds_order(name: &str) -> (u32, u32) {
    if matches!(name, "ds_swizzle_b32" | "ds_bpermute_b32" | "ds_permute_b32" | "ds_nop") || !name.starts_with("ds_") {
        (0, 0)
    } else if name.starts_with("ds_read") {
        (LDS_WROTE, LDS_READ)
    } else if name.starts_with("ds_write") && !name.contains("src2") {
        (LDS_READ, LDS_WROTE)
    } else {
        (LDS_WROTE | LDS_READ, LDS_WROTE | LDS_READ)
    }
}

/// Whether the program writes LDS (`x64_lds_order`): without that its split wave64 form
/// needs no meet for the order of its LDS accesses.
pub(crate) fn writes_lds(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| d.enc.name == "ENC_DS" && x64_lds_order(&d.inst.name.to_ascii_lowercase()).1 & LDS_WROTE != 0)
}

/// Whether the split wave64 form keeps the console wave's order of LDS accesses
/// (`x64_lds_order`, both translators); `UCL_X_LDS_ORDER=0` leaves it out (the translated
/// cache's identity tells the two apart).
pub(crate) fn lds_order_wanted() -> bool {
    lds_order_for(std::env::var("UCL_X_LDS_ORDER").ok().as_deref())
}

/// `lds_order_wanted` for the value `env` of `UCL_X_LDS_ORDER`: on unless it is `0`.
pub(in crate::gpu::recomp) fn lds_order_for(env: Option<&str>) -> bool {
    env.map_or(true, |v| v.trim() != "0")
}

/// A console wave64 as two hardware wave32 halves of one thread group (docs/wave64-on-wave32.md):
/// per-lane code is unchanged, and the halves meet ("exchange") wherever a value has to be
/// the whole wave's – masks, lane reads, coherent scalar loads – so both hold the same SGPRs
/// and take the same branches. Follows `PRELUDE` (`lane_id`, `ucl_half`); the emitter
/// defines `UCL_X_SLOT` (words per exchange), `UCL_X_SPIN` and the storage `UCL_XS(i)` /
/// `UCL_XC(i)` before it.
pub(super) const PRELUDE_X64: &str = r#"
// console wave in the group; exchanges so far (the same in both halves); lanes of the other
// half (0: it does not exist – nothing to exchange with)
static uint ucl_cw = 0u;
static uint ucl_xk = 0u;
static uint ucl_xn = 0u;
static const uint UCL_X_FAIL = 0x80000000u;
// the other half did not arrive in time (a desynchronised pair): the generated program
// returns after the exchange instead of consuming a placeholder value
static bool ucl_x_dead = false;
// LDS written (1) and read (2) since the halves last met: the next LDS read meets first after a
// write, the next write after a read, so each sees the console wave's LDS as its in-order wave
// does (`x64_lds_order`)
static uint ucl_x_lw = 0u;
// The console thread (index in the group) this hardware thread stands for. The threads of a
// group are interchangeable, but the console forms its waves from consecutive thread
// indices and the PC GPU need not (NVIDIA does not for 3-D groups such as 8 x 8 x 4): each
// hardware wave takes the next 32 console threads as it arrives (a partial wave the last
// ones), and the program sees those threads' ids. Also zeroes the arrival counters.
uint ucl_x_thread(uint gi) {
    if (gi == 0u) UCL_XW = 0u;
    if (gi < 2u * UCL_X_WAVES) UCL_XC(gi) = 0u;
    GroupMemoryBarrierWithGroupSync();
    uint n = WaveActiveCountBits(true);
    uint base = UCL_X_THREADS & ~31u;
    if (WaveIsFirstLane() && n == 32u) InterlockedAdd(UCL_XW, 32u, base);
    return WaveReadLaneFirst(base) + WavePrefixCountBits(true);
}
// a slot per (console wave, half, parity of the exchange): the other half can be at most one
// exchange ahead, so it never overwrites the slot being read
uint ucl_x_at(uint half, uint k) { return ((ucl_cw * 2u + half) * 2u + (k & 1u)) * UCL_X_SLOT; }
void ucl_x_put(uint i, uint v) { UCL_XS(ucl_x_at(ucl_half, ucl_xk) + i) = v; }
uint ucl_x_get(uint i) { return UCL_XS(ucl_x_at(ucl_half ^ 1u, ucl_xk - 1u) + i); }
// meet the other half after `ucl_x_put`: true = its words are readable (`ucl_x_get`)
bool ucl_x_meet() {
    uint k = ucl_xk;
    ucl_xk = k + 1u;
    ucl_x_lw = 0u;
    if (ucl_xn == 0u) return false;
#if UCL_X_SPIN
    // several console waves per group: a group barrier would wait for the other console
    // waves too, whose control flow may differ – the pair meets through arrival counters
    // instead. Every lane fences its slot store; the wave's lane count (a wave operation:
    // all its lanes got here) goes into this half's counter in one atomic, and one lane
    // waits for the other half's count (one atomic per poll), the others for its verdict.
    if (ucl_x_dead) return false;
    GroupMemoryBarrier();
    uint lanes = WaveActiveCountBits(true);
    uint ok = 1u;
    if (WaveIsFirstLane()) {
        uint own = ucl_cw * 2u + ucl_half;
        uint other = ucl_cw * 2u + (ucl_half ^ 1u);
        uint o;
        InterlockedAdd(UCL_XC(own), lanes, o);
        uint need = (k + 1u) * ucl_xn;
        if (((o | (o + lanes) | need) & UCL_X_FAIL) != 0u) {
            ok = 0u;
        } else {
            [loop] for (uint n = 0u; ; n++) {
                uint c;
                InterlockedAdd(UCL_XC(other), 0u, c);
                if ((c & UCL_X_FAIL) != 0u) { ok = 0u; break; }
                if (c >= need) break;
                if (n >= (1u << 20)) {
                    uint actual;
                    InterlockedCompareExchange(UCL_XC(other), c, c | UCL_X_FAIL, actual);
                    if (actual == c || (actual & UCL_X_FAIL) != 0u) { ok = 0u; break; }
                    if (actual >= need) break;
                }
            }
        }
    }
    if (WaveReadLaneFirst(ok) == 0u) { ucl_x_dead = true; return false; }
    GroupMemoryBarrier();
#else
    // one console wave per group: its two halves are the whole group and reach every
    // exchange together
    GroupMemoryBarrierWithGroupSync();
#endif
    return true;
}
uint2 ucl_x_ballot(bool b) {
    uint m = WaveActiveBallot(b).x;
    ucl_x_put(0u, m);
    uint o = ucl_x_meet() ? ucl_x_get(0u) : 0u;
    return ucl_half != 0u ? uint2(o, m) : uint2(m, o);
}
// v_readlane / v_readfirstlane: the same lane index in both halves; the owner half's value
uint ucl_x_rla_uniform(uint v, uint l) {
    uint m = WaveReadLaneAt(v, l & 31u);
    ucl_x_put(0u, m);
    uint o = ucl_x_meet() ? ucl_x_get(0u) : 0u;
    return (l >> 5) == ucl_half ? m : o;
}
// ds_bpermute: any lane of the wave
uint ucl_x_rla_any(uint v, uint l) {
    ucl_x_put(WaveGetLaneIndex(), v);
    uint o = ucl_x_meet() ? ucl_x_get(l & 31u) : 0u;
    uint m = WaveReadLaneAt(v, l & 31u);
    return (l >> 5) == ucl_half ? m : o;
}
// a mask only ever read lane by lane (v_cndmask, carry-ins; `x64_masks`): each half's own
// word, the other half's 0 – no exchange
uint2 ucl_x_ballot_local(bool b) {
    uint m = WaveActiveBallot(b).x;
    return ucl_half != 0u ? uint2(0u, m) : uint2(m, 0u);
}
// DPP16, DPP8, ds_swizzle, v_permlane(x)16: the ISA keeps the source in the reader's half
uint ucl_x_rla_half(uint v, uint l) { return WaveReadLaneAt(v, l & 31u); }
"#;

/// Whether a multi-warp Compute / Mesh `s_barrier` gets the early-exit-safe barrier
/// (`UCL_SAFE_BARRIER=0`: the plain group barrier, in both translators).
pub(crate) fn safe_barrier_wanted() -> bool {
    std::env::var("UCL_SAFE_BARRIER").map_or(true, |v| v.trim() != "0")
}

#[cfg(test)]
std::thread_local! {
    static TEST_PER_ACCESS_COHERENT: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_COHERENT_IMAGES: std::cell::Cell<Option<CoherentImagesMode>> = const { std::cell::Cell::new(None) };
    static TEST_NATIVE_16BIT_STORE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_BYTE_STORE_CHECK: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_UNIFORM_MEM_HANDLES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_WAVE_UNIFORM_HANDLES: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_X64_UNIFORM_BARRIER_SYNC: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_X64_PARTNER_PRESENT_VERIFIED: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_X64_COMPUTE_LINEARIZE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_TWO_PASS_MESH_PRECLEAR_NAN: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_X64_LDS_MASK_DEMAND: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_X64_GLOBAL_WAITCNT_ORDER: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_X64_PURE_LANE_W32: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
    static TEST_DIRECT_MESH: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Parses an opt-out environment switch: defaults ON (`true`) when unset, disabled only
/// when explicitly set to `"0"`, `"false"`, or `"off"` (trimmed, ASCII case-insensitive).
pub(crate) fn parse_opt_out_flag(raw: Option<&str>) -> bool {
    match raw.map(str::trim) {
        Some(v) => v != "0" && !v.eq_ignore_ascii_case("false") && !v.eq_ignore_ascii_case("off"),
        None => true,
    }
}

pub(crate) use crate::hle::thread_priority::parse_opt_in_env as parse_opt_in_flag;

/// Cached host result of `D3D12_FEATURE_D3D12_OPTIONS4::Native16BitShaderOpsSupported`:
/// `-1` = unprobed, `0` = unsupported, `1` = supported.
static NATIVE_16BIT_OPS: std::sync::atomic::AtomicI8 = std::sync::atomic::AtomicI8::new(-1);

/// Record whether the active D3D12 device supports SM 6.2 native 16-bit shader ops.
pub(crate) fn set_native_16bit_ops_supported(supported: bool) {
    NATIVE_16BIT_OPS.store(if supported { 1 } else { 0 }, std::sync::atomic::Ordering::Release);
}

/// Whether the active D3D12 device has reported `Native16BitShaderOpsSupported`.
pub(crate) fn native_16bit_ops_supported() -> bool {
    NATIVE_16BIT_OPS.load(std::sync::atomic::Ordering::Acquire) == 1
}

#[cfg(test)]
pub(crate) struct TestNative16BitStoreGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestNative16BitStoreGuard {
    fn drop(&mut self) {
        TEST_NATIVE_16BIT_STORE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_native_16bit_store_for_test(on: bool) -> TestNative16BitStoreGuard {
    let prev = TEST_NATIVE_16BIT_STORE.with(|c| c.replace(Some(on)));
    TestNative16BitStoreGuard { prev }
}

#[cfg(test)]
pub(crate) fn native_16bit_store_test_override() -> Option<bool> {
    TEST_NATIVE_16BIT_STORE.with(|c| c.get())
}

/// Whether 2-byte-aligned 16-bit buffer/global stores emit SM 6.2 `rawBufferStore.i16`
/// instead of `InterlockedAnd`+`InterlockedOr` RMW pairs. Default on (`UCL_NATIVE_16BIT_STORE=0`/`false`/`off`
/// disables) and gated on the host device reporting `Native16BitShaderOpsSupported`.
pub(crate) fn native_16bit_store_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_NATIVE_16BIT_STORE.with(|c| c.get()) {
        return v;
    }
    parse_opt_out_flag(std::env::var("UCL_NATIVE_16BIT_STORE").ok().as_deref())
        && native_16bit_ops_supported()
}

#[cfg(test)]
pub(crate) struct TestByteStoreCheckGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestByteStoreCheckGuard {
    fn drop(&mut self) {
        TEST_BYTE_STORE_CHECK.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_byte_store_check_for_test(on: bool) -> TestByteStoreCheckGuard {
    let prev = TEST_BYTE_STORE_CHECK.with(|c| c.replace(Some(on)));
    TestByteStoreCheckGuard { prev }
}

#[cfg(test)]
pub(crate) fn byte_store_check_test_override() -> Option<bool> {
    TEST_BYTE_STORE_CHECK.with(|c| c.get())
}

/// Whether `st_part` / `st_part_on` sub-dword stores load the dword first and skip
/// `InterlockedAnd` / `InterlockedOr` when bits need not be cleared / set. Opt-in
/// (`UCL_BYTE_STORE_CHECK=1`, default off).
pub(crate) fn byte_store_check_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_BYTE_STORE_CHECK.with(|c| c.get()) {
        return v;
    }
    parse_opt_in_flag(std::env::var("UCL_BYTE_STORE_CHECK").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestUniformMemHandlesGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestUniformMemHandlesGuard {
    fn drop(&mut self) {
        TEST_UNIFORM_MEM_HANDLES.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_uniform_mem_handles_for_test(on: bool) -> TestUniformMemHandlesGuard {
    let prev = TEST_UNIFORM_MEM_HANDLES.with(|c| c.replace(Some(on)));
    TestUniformMemHandlesGuard { prev }
}

#[cfg(test)]
pub(crate) fn uniform_mem_handles_test_override() -> Option<bool> {
    TEST_UNIFORM_MEM_HANDLES.with(|c| c.get())
}

/// Whether compute DXIL marks provably wave-uniform memory-window heap handles (SMEM scalar loads
/// and compile-time-constant window slots) as uniform (`nonuniform = false`) and shares one
/// block-local handle across the `AND`+`OR` pair of `st_part`. Default on
/// (`UCL_UNIFORM_MEM_HANDLES=0`/`false`/`off` disables).
pub(crate) fn uniform_mem_handles_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_UNIFORM_MEM_HANDLES.with(|c| c.get()) {
        return v;
    }
    parse_opt_out_flag(std::env::var("UCL_UNIFORM_MEM_HANDLES").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestWaveUniformHandlesGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestWaveUniformHandlesGuard {
    fn drop(&mut self) {
        TEST_WAVE_UNIFORM_HANDLES.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_wave_uniform_handles_for_test(on: bool) -> TestWaveUniformHandlesGuard {
    let prev = TEST_WAVE_UNIFORM_HANDLES.with(|c| c.replace(Some(on)));
    TestWaveUniformHandlesGuard { prev }
}

#[cfg(test)]
pub(crate) fn wave_uniform_handles_test_override() -> Option<bool> {
    TEST_WAVE_UNIFORM_HANDLES.with(|c| c.get())
}

/// Whether VGPR-indexed MUBUF/FLAT heap memory handles emit dynamic
/// `WaveActiveAllEqual` + `WaveReadLaneFirst` uniform handle hoisting when
/// `UCL_UNIFORM_MEM_HANDLES` is enabled. Opt-in (`UCL_WAVE_UNIFORM_HANDLES=1`/`true`/`on`
/// enables; default off).
pub(crate) fn wave_uniform_handles_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_WAVE_UNIFORM_HANDLES.with(|c| c.get()) {
        return v;
    }
    parse_opt_in_flag(std::env::var("UCL_WAVE_UNIFORM_HANDLES").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestX64UniformBarrierSyncGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64UniformBarrierSyncGuard {
    fn drop(&mut self) {
        TEST_X64_UNIFORM_BARRIER_SYNC.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_x64_uniform_barrier_sync_for_test(on: bool) -> TestX64UniformBarrierSyncGuard {
    let prev = TEST_X64_UNIFORM_BARRIER_SYNC.with(|c| c.replace(Some(on)));
    TestX64UniformBarrierSyncGuard { prev }
}

#[cfg(test)]
pub(crate) fn x64_uniform_barrier_sync_test_override() -> Option<bool> {
    TEST_X64_UNIFORM_BARRIER_SYNC.with(|c| c.get())
}

/// Whether wave64-split compute shaders whose RDNA2 CFG proves all `S_BARRIER`s
/// workgroup-uniform emit `GROUP_SYNC` instead of `safe_barrier_sync` arrival counters.
/// Opt-in (`UCL_X64_UNIFORM_BARRIER_SYNC=1`/`true`/`on` enables; default off).
pub(crate) fn x64_uniform_barrier_sync_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_UNIFORM_BARRIER_SYNC.with(|c| c.get()) {
        return v;
    }
    parse_opt_in_flag(std::env::var("UCL_X64_UNIFORM_BARRIER_SYNC").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestX64PartnerPresentVerifiedGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64PartnerPresentVerifiedGuard {
    fn drop(&mut self) {
        TEST_X64_PARTNER_PRESENT_VERIFIED.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_x64_partner_present_verified_for_test(on: bool) -> TestX64PartnerPresentVerifiedGuard {
    let prev = TEST_X64_PARTNER_PRESENT_VERIFIED.with(|c| c.replace(Some(on)));
    TestX64PartnerPresentVerifiedGuard { prev }
}

#[cfg(test)]
pub(crate) fn x64_partner_present_verified_test_override() -> Option<bool> {
    TEST_X64_PARTNER_PRESENT_VERIFIED.with(|c| c.get())
}

/// Whether split-wave64 compute and two-pass mesh shaders proven sync-uniform (or
/// Condensation-DAG linearizable for two-pass mesh) use `Partner::Present` (`GROUP_SYNC`)
/// instead of `Partner::Spin` + `safe_barrier_sync`. Default on
/// (`UCL_X64_PARTNER_PRESENT_VERIFIED=0`/`false`/`off` disables).
pub(crate) fn x64_partner_present_verified_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_PARTNER_PRESENT_VERIFIED.with(|c| c.get()) {
        return v;
    }
    parse_opt_out_flag(std::env::var("UCL_X64_PARTNER_PRESENT_VERIFIED").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestX64ComputeLinearizeGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64ComputeLinearizeGuard {
    fn drop(&mut self) {
        TEST_X64_COMPUTE_LINEARIZE.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_x64_compute_linearize_for_test(on: bool) -> TestX64ComputeLinearizeGuard {
    let prev = TEST_X64_COMPUTE_LINEARIZE.with(|c| c.replace(Some(on)));
    TestX64ComputeLinearizeGuard { prev }
}

#[cfg(test)]
pub(crate) fn x64_compute_linearize_test_override() -> Option<bool> {
    TEST_X64_COMPUTE_LINEARIZE.with(|c| c.get())
}

/// Whether non-compact split-wave64 direct compute shaders that fail workgroup-uniform
/// `Partner::Present` verification fall back to Condensation-DAG lockstep linearization
/// (`Partner::Present` + `GROUP_SYNC`, `UCL_X64_COMPUTE_LINEARIZE=1`/`true`/`on`).
/// Opt-in (default off).
pub(crate) fn x64_compute_linearize_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_COMPUTE_LINEARIZE.with(|c| c.get()) {
        return v;
    }
    parse_opt_in_flag(std::env::var("UCL_X64_COMPUTE_LINEARIZE").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestTwoPassMeshPreclearNanGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestTwoPassMeshPreclearNanGuard {
    fn drop(&mut self) {
        TEST_TWO_PASS_MESH_PRECLEAR_NAN.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_two_pass_mesh_preclear_nan_for_test(on: bool) -> TestTwoPassMeshPreclearNanGuard {
    let prev = TEST_TWO_PASS_MESH_PRECLEAR_NAN.with(|c| c.replace(Some(on)));
    TestTwoPassMeshPreclearNanGuard { prev }
}

#[cfg(test)]
pub(crate) fn two_pass_mesh_preclear_nan_test_override() -> Option<bool> {
    TEST_TWO_PASS_MESH_PRECLEAR_NAN.with(|c| c.get())
}

/// Whether two-pass `Entry::Mesh` compute shaders preclear unexported vertex `pos.x` slots with
/// quiet NaN (`0x7FC0_0000`) and zero the record `(nv, np)` header on `spin_exchange` /
/// `safe_barrier_sync` timeout (`mesh_dead`). Default on
/// (`UCL_TWO_PASS_MESH_PRECLEAR_NAN=0`/`false`/`off` disables).
pub(crate) fn two_pass_mesh_preclear_nan_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_TWO_PASS_MESH_PRECLEAR_NAN.with(|c| c.get()) {
        return v;
    }
    parse_opt_out_flag(std::env::var("UCL_TWO_PASS_MESH_PRECLEAR_NAN").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestX64LdsMaskDemandGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64LdsMaskDemandGuard {
    fn drop(&mut self) {
        TEST_X64_LDS_MASK_DEMAND.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_x64_lds_mask_demand_for_test(on: bool) -> TestX64LdsMaskDemandGuard {
    let prev = TEST_X64_LDS_MASK_DEMAND.with(|c| c.replace(Some(on)));
    TestX64LdsMaskDemandGuard { prev }
}

#[cfg(test)]
pub(crate) fn x64_lds_mask_demand_test_override() -> Option<bool> {
    TEST_X64_LDS_MASK_DEMAND.with(|c| c.get())
}

/// Whether split-wave64 direct compute/mesh DXIL enables demand-only `mask_exchange` on LDS
/// shaders (with 3-word compare batching when guest LDS + scratch fits within 32 KiB TGSM),
/// precise `ENC_SOPK`/`DS_*` liveness, and LDS WAW ordering. Default on
/// (`UCL_X64_LDS_MASK_DEMAND=0`/`false`/`off` disables).
///
/// Cross-half global `s_waitcnt*` ordering (`UCL_X64_GLOBAL_WAITCNT_ORDER`) defaults OFF and is
/// opt-in via `UCL_X64_GLOBAL_WAITCNT_ORDER=1`.
pub(crate) fn x64_lds_mask_demand_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_LDS_MASK_DEMAND.with(|c| c.get()) {
        return v;
    }
    parse_opt_out_flag(std::env::var("UCL_X64_LDS_MASK_DEMAND").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestX64GlobalWaitcntOrderGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64GlobalWaitcntOrderGuard {
    fn drop(&mut self) {
        TEST_X64_GLOBAL_WAITCNT_ORDER.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_x64_global_waitcnt_order_for_test(on: bool) -> TestX64GlobalWaitcntOrderGuard {
    let prev = TEST_X64_GLOBAL_WAITCNT_ORDER.with(|c| c.replace(Some(on)));
    TestX64GlobalWaitcntOrderGuard { prev }
}

#[cfg(test)]
pub(crate) fn x64_global_waitcnt_order_test_override() -> Option<bool> {
    TEST_X64_GLOBAL_WAITCNT_ORDER.with(|c| c.get())
}

/// Resolve `UCL_X64_GLOBAL_WAITCNT_ORDER` (opt-in via `"1"`; defaults OFF regardless of
/// `UCL_X64_LDS_MASK_DEMAND`).
pub(crate) fn parse_x64_global_waitcnt_order(raw: Option<&str>, _lds_mask_demand: bool) -> bool {
    match raw {
        Some(v) => v.trim() == "1",
        None => false,
    }
}

/// Whether split-wave64 direct compute/mesh DXIL tracks global stores/atomics in `VAR_XLW` and
/// emits `barrier(UAV_FENCE_GLOBAL) + meet_only()` on zero-count `s_waitcnt*` instructions for
/// cross-half `store -> s_waitcnt -> load` ordering. Opt-in (`UCL_X64_GLOBAL_WAITCNT_ORDER=1`;
/// default off).
pub(crate) fn x64_global_waitcnt_order_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_GLOBAL_WAITCNT_ORDER.with(|c| c.get()) {
        return v;
    }
    let raw = std::env::var("UCL_X64_GLOBAL_WAITCNT_ORDER").ok();
    parse_x64_global_waitcnt_order(raw.as_deref(), x64_lds_mask_demand_wanted())
}

#[cfg(test)]
pub(crate) struct TestX64PureLaneW32Guard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestX64PureLaneW32Guard {
    fn drop(&mut self) {
        TEST_X64_PURE_LANE_W32.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_x64_pure_lane_w32_for_test(on: bool) -> TestX64PureLaneW32Guard {
    let prev = TEST_X64_PURE_LANE_W32.with(|c| c.replace(Some(on)));
    TestX64PureLaneW32Guard { prev }
}

#[cfg(test)]
pub(crate) fn x64_pure_lane_w32_test_override() -> Option<bool> {
    TEST_X64_PURE_LANE_W32.with(|c| c.get())
}

/// Whether provably pure-per-lane split-wave64 direct compute shaders run as independent
/// hardware wave32s (`Partner::Missing`, 0 TGSM/barriers/spin-exchange atomics, direct
/// `SV_GroupThreadID`). Opt-in (`UCL_X64_PURE_LANE_W32=1`, off-path byte-identical).
pub(crate) fn x64_pure_lane_w32_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_X64_PURE_LANE_W32.with(|c| c.get()) {
        return v;
    }
    std::env::var("UCL_X64_PURE_LANE_W32").is_ok_and(|v| v.trim() == "1")
}

#[cfg(test)]
pub(crate) struct TestDirectMeshGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestDirectMeshGuard {
    fn drop(&mut self) {
        TEST_DIRECT_MESH.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_direct_mesh_for_test(on: bool) -> TestDirectMeshGuard {
    let prev = TEST_DIRECT_MESH.with(|c| c.replace(Some(on)));
    TestDirectMeshGuard { prev }
}

/// Whether qualifying NGG mesh shaders compile to a single native `ms_6_6` pipeline instead
/// of the 2-pass compute + record-buffer passthrough path (`UCL_DIRECT_MESH=1`).
/// Opt-in (`1`/`true`/`on` enables; default off).
pub(crate) fn direct_mesh_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_DIRECT_MESH.with(|c| c.get()) {
        return v;
    }
    parse_opt_in_flag(std::env::var("UCL_DIRECT_MESH").ok().as_deref())
}

#[cfg(test)]
pub(crate) struct TestPerAccessCoherentGuard {
    prev: Option<bool>,
}

#[cfg(test)]
impl Drop for TestPerAccessCoherentGuard {
    fn drop(&mut self) {
        TEST_PER_ACCESS_COHERENT.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_per_access_coherent_for_test(on: bool) -> TestPerAccessCoherentGuard {
    let prev = TEST_PER_ACCESS_COHERENT.with(|c| c.replace(Some(on)));
    TestPerAccessCoherentGuard { prev }
}

#[cfg(test)]
pub(crate) fn per_access_coherent_test_override() -> Option<bool> {
    TEST_PER_ACCESS_COHERENT.with(|c| c.get())
}

/// Whether compute shaders using `heap_windows` without cache-invalidation instructions annotate
/// `globallycoherent` per-access (only on GLC/DLC/SLC and atomic instructions) instead of flipping
/// the entire shader's flat memory windows coherent. Default on (`UCL_PER_ACCESS_COHERENT=0`
/// restores whole-program coherence).
pub(crate) fn per_access_coherent_wanted() -> bool {
    #[cfg(test)]
    if let Some(v) = TEST_PER_ACCESS_COHERENT.with(|c| c.get()) {
        return v;
    }
    std::env::var("UCL_PER_ACCESS_COHERENT").map_or(true, |v| v.trim() != "0")
}

/// Policy for `UCL_COHERENT_IMAGES`:
/// - `Off` (`0` / unset): default; non-coherent SRVs for image loads and no global image fences.
/// - `All` (`1` / `all`): global invalidation + all GLC/DLC image ops & image atomics coherent.
/// - `Sync` (`sync`): selective per-shader coherence for non-graphics shaders that perform
///   global UAV sync, image atomics, or image store + GLC/DLC image load, leaving all VS/PS and
///   read-only CS untouched so L1 texture caching and ~90-95% of warm caches stay intact.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) enum CoherentImagesMode {
    Off,
    All,
    Sync,
}

pub(crate) fn parse_coherent_images_mode(raw: Option<&str>) -> CoherentImagesMode {
    match raw.map(str::trim) {
        Some(v) if v == "1" || v.eq_ignore_ascii_case("all") => CoherentImagesMode::All,
        Some(v) if v.eq_ignore_ascii_case("sync") => CoherentImagesMode::Sync,
        _ => CoherentImagesMode::Off,
    }
}

#[cfg(test)]
pub(crate) struct TestCoherentImagesGuard {
    prev: Option<CoherentImagesMode>,
}

#[cfg(test)]
impl Drop for TestCoherentImagesGuard {
    fn drop(&mut self) {
        TEST_COHERENT_IMAGES.with(|c| c.set(self.prev));
    }
}

#[cfg(test)]
pub(crate) fn set_coherent_images_mode_for_test(mode: CoherentImagesMode) -> TestCoherentImagesGuard {
    let prev = TEST_COHERENT_IMAGES.with(|c| c.replace(Some(mode)));
    TestCoherentImagesGuard { prev }
}

#[cfg(test)]
pub(crate) fn set_coherent_images_for_test(on: bool) -> TestCoherentImagesGuard {
    set_coherent_images_mode_for_test(if on {
        CoherentImagesMode::All
    } else {
        CoherentImagesMode::Off
    })
}

#[cfg(test)]
pub(crate) fn coherent_images_test_override() -> Option<CoherentImagesMode> {
    TEST_COHERENT_IMAGES.with(|c| c.get())
}

/// Active `UCL_COHERENT_IMAGES` mode (`0`/unset -> `Off`, `1`/`all` -> `All`, `sync` -> `Sync`).
pub(crate) fn coherent_images_mode() -> CoherentImagesMode {
    #[cfg(test)]
    if let Some(v) = TEST_COHERENT_IMAGES.with(|c| c.get()) {
        return v;
    }
    parse_coherent_images_mode(std::env::var("UCL_COHERENT_IMAGES").ok().as_deref())
}

/// True when a program combines vector/image stores with cross-workgroup synchronization
/// (atomics or cache invalidations). Used under `UCL_COHERENT_IMAGES=1`/`all`/`sync` so
/// `s_waitcnt_vscnt 0` flushes stores to device memory and image stores in cross-group passes are
/// marked `globallycoherent` (matching RDNA2 write-through GL0/GL1 to GL2).
pub(crate) fn has_global_uav_sync(insts: &[Decoded]) -> bool {
    let mut has_store = false;
    let mut has_sync = false;
    for d in insts {
        let name = d.inst.name;
        if name.starts_with("IMAGE_STORE")
            || name.starts_with("BUFFER_STORE")
            || name.starts_with("GLOBAL_STORE")
            || name.starts_with("FLAT_STORE")
        {
            has_store = true;
        }
        if name.starts_with("IMAGE_ATOMIC_")
            || name.starts_with("BUFFER_ATOMIC_")
            || name.starts_with("GLOBAL_ATOMIC_")
            || name.starts_with("FLAT_ATOMIC_")
            || matches!(name, "BUFFER_GL0_INV" | "BUFFER_GL1_INV" | "S_GL1_INV" | "S_DCACHE_INV")
        {
            has_sync = true;
        }
        if has_store && has_sync {
            return true;
        }
    }
    false
}

/// True when a program executes any `IMAGE_ATOMIC_*` instruction.
pub(crate) fn has_image_atomic(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| d.inst.name.starts_with("IMAGE_ATOMIC_"))
}

/// True when a program executes any `IMAGE_STORE*` instruction.
pub(crate) fn has_image_store(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| d.inst.name.starts_with("IMAGE_STORE"))
}

/// True when a program executes an `IMAGE_LOAD*` instruction with `GLC=1` or `DLC=1`.
pub(crate) fn has_glc_or_dlc_image_load(insts: &[Decoded]) -> bool {
    insts.iter().any(|d| {
        d.inst.name.starts_with("IMAGE_LOAD")
            && (rdna2::field_value(d.enc, &d.words, "GLC") == Some(1)
                || rdna2::field_value(d.enc, &d.words, "DLC") == Some(1))
    })
}

/// Selective `UCL_COHERENT_IMAGES=sync` predicate for non-graphics shaders:
/// enables coherent UAV routing and global memory fences only when the shader has
/// `has_global_uav_sync`, `has_image_atomic`, or `has_image_store && has_glc_or_dlc_image_load`.
pub(crate) fn needs_selective_coherent_images(insts: &[Decoded]) -> bool {
    has_global_uav_sync(insts)
        || has_image_atomic(insts)
        || (has_image_store(insts) && has_glc_or_dlc_image_load(insts))
}

/// Effective per-shader `coherent_images` flag for the active `UCL_COHERENT_IMAGES` mode.
pub(crate) fn coherent_images_for_insts(insts: &[Decoded], gfx: bool) -> bool {
    match coherent_images_mode() {
        CoherentImagesMode::Off => false,
        CoherentImagesMode::All => true,
        CoherentImagesMode::Sync => !gfx && needs_selective_coherent_images(insts),
    }
}

/// Scan raw RDNA2 microcode slices (skipping counted rodata via `xbox::split_segments`) using
/// the exact same predicate as [`needs_selective_coherent_images`].
pub(crate) fn code_slices_need_selective_coherent_images(codes: &[&[u8]]) -> bool {
    let mut has_store = false;
    let mut has_sync = false;
    let mut has_img_store = false;
    let mut has_glc_img_load = false;
    for &code in codes {
        for seg in crate::gpu::xbox::split_segments(code) {
            if seg.counted_data {
                continue;
            }
            let bytes = &code[seg.offset..seg.offset + seg.len];
            let mut off = 0usize;
            while off + 4 <= bytes.len() {
                match rdna2::decode(&bytes[off..], off as u64) {
                    Ok(d) => {
                        let name = d.inst.name;
                        if name.starts_with("IMAGE_ATOMIC_") {
                            return true;
                        }
                        if name.starts_with("IMAGE_STORE") {
                            has_img_store = true;
                            has_store = true;
                        } else if name.starts_with("BUFFER_STORE")
                            || name.starts_with("GLOBAL_STORE")
                            || name.starts_with("FLAT_STORE")
                        {
                            has_store = true;
                        }
                        if name.starts_with("BUFFER_ATOMIC_")
                            || name.starts_with("GLOBAL_ATOMIC_")
                            || name.starts_with("FLAT_ATOMIC_")
                            || matches!(
                                name,
                                "BUFFER_GL0_INV" | "BUFFER_GL1_INV" | "S_GL1_INV" | "S_DCACHE_INV"
                            )
                        {
                            has_sync = true;
                        }
                        if name.starts_with("IMAGE_LOAD")
                            && (rdna2::field_value(d.enc, &d.words, "GLC") == Some(1)
                                || rdna2::field_value(d.enc, &d.words, "DLC") == Some(1))
                        {
                            has_glc_img_load = true;
                        }
                        if (has_store && has_sync) || (has_img_store && has_glc_img_load) {
                            return true;
                        }
                        off += d.len.max(4);
                    }
                    Err(_) => off += 4,
                }
            }
        }
    }
    false
}

pub(crate) fn code_needs_selective_coherent_images(code: &[u8]) -> bool {
    code_slices_need_selective_coherent_images(&[code])
}

/// Early-exit-safe, bounded workgroup barrier for multi-warp Compute / Mesh `s_barrier`.
///
/// On RDNA2, `S_ENDPGM` decrements the CU's active wave count so remaining waves executing
/// `S_BARRIER` never wait for already-exited waves. On PC D3D12/NVIDIA, `GroupMemoryBarrierWithGroupSync()`
/// compiles to `bar.sync 0`, which waits for every warp in the CTA forever if any warp exits early
/// (`s_endpgm`), exhausts `ucl_budget` (`LOOP_GUARD`), or diverges after a split-wave64 desync.
///
/// All barrier state lives in a single 32-bit TGSM word `UCL_BAR_STATE`:
/// `(gen: 16 bits [31:16], alive: 8 bits [15:8], arrived: 8 bits [7:0])` (D3D12 workgroups have
/// `<= 1024` threads = `<= 32` Wave32 waves, strictly `<= 255` waves for the 8-bit `alive` and
/// `arrived` fields). Every arrival, early exit, and timeout withdrawal (`alive - 1` and
/// `arrived - 1` simultaneously) executes via a single-word atomic CAS (`<= 256` retries) so no
/// polling wave can ever observe a decremented `alive` with a timed-out wave's stale arrival still
/// counted. `UCL_BAR_ALIVE` is kept zero-initialized as the companion 2-word storage slot and
/// per-group TGSM timeout diagnostic counter.
///
/// **Timeout-CAS-exhaustion (`>= 256` retries) fail-closed contract:** with `<= 32` hardware waves
/// in a D3D12 workgroup, every failed CAS strictly requires another wave to make progress, so 256
/// retries exceeds maximum contention on valid hardware. If all 256 timeout-withdrawal CAS retries
/// still fail and the final observed `_tcur >> 16` differs from `_gen`, the barrier legitimately
/// advanced and the wave succeeds (`_ok = 1`, keeping `ucl_bar_alive = true`). If all 256 retries
/// fail while `(_tcur >> 16) == _gen`, the wave intentionally fails closed without mutating
/// `UCL_BAR_STATE` (`_ok = 0`, increments `UCL_BAR_ALIVE` diag, clears `ucl_bar_alive = false` so
/// `ucl_s_barrier_exit()` will not issue a standalone `alive - 1` while this wave's arrival may
/// still be counted); surviving waves then fall back to their bounded poll timeout rather than
/// corrupting `arrived >= alive` into a premature barrier release or risking a TDR hang. On
/// arrival-CAS exhaustion, this wave never incremented `arrived`, so it withdraws only `alive` via
/// `ucl_s_barrier_dec_alive()`.
pub(super) const PRELUDE_SAFE_BARRIER: &str = r#"
static bool ucl_bar_alive = true;
void ucl_s_barrier_init(uint gi) {
    if (gi == 0u) { UCL_BAR_ALIVE = 0u; UCL_BAR_STATE = 0u; }
    GroupMemoryBarrierWithGroupSync();
    if (WaveIsFirstLane()) { uint _o; InterlockedAdd(UCL_BAR_STATE, 1u << 8, _o); }
    GroupMemoryBarrierWithGroupSync();
}
void ucl_s_barrier_dec_alive() {
    uint _cur;
    InterlockedAdd(UCL_BAR_STATE, 0u, _cur);
    [loop] for (uint _t = 0u; _t < 256u; _t++) {
        uint _gen = _cur >> 16;
        uint _alive = (_cur >> 8) & 0xFFu;
        uint _arr = _cur & 0xFFu;
        uint _new_alive = _alive != 0u ? (_alive - 1u) : 0u;
        bool _adv = (_new_alive == 0u || _arr >= _new_alive);
        uint _next_gen = (_gen + 1u) & 0xFFFFu;
        uint _desired = _adv ? ((_next_gen << 16) | (_new_alive << 8)) : ((_gen << 16) | (_new_alive << 8) | _arr);
        uint _orig;
        InterlockedCompareExchange(UCL_BAR_STATE, _cur, _desired, _orig);
        if (_orig == _cur) break;
        _cur = _orig;
    }
}
void ucl_s_barrier_exit() {
    if (ucl_bar_alive) {
        GroupMemoryBarrier();
        ucl_bar_alive = false;
        uint _act = WaveActiveCountBits(true);
        if (WaveIsFirstLane() && _act != 0u) {
            ucl_s_barrier_dec_alive();
        }
    }
}
void ucl_s_barrier() {
    if (!ucl_bar_alive) { GroupMemoryBarrier(); return; }
    GroupMemoryBarrier();
    uint _lanes = WaveActiveCountBits(true);
    uint _ok = 1u;
    if (WaveIsFirstLane() && _lanes != 0u) {
        uint _cur;
        InterlockedAdd(UCL_BAR_STATE, 0u, _cur);
        bool _arrived_ok = false;
        bool _completed = false;
        uint _gen = 0u;
        [loop] for (uint _at = 0u; _at < 256u; _at++) {
            _gen = _cur >> 16;
            uint _alive = (_cur >> 8) & 0xFFu;
            uint _arr = _cur & 0xFFu;
            uint _new_arr = _arr + 1u;
            bool _adv = (_alive == 0u || _new_arr >= _alive);
            uint _next_gen = (_gen + 1u) & 0xFFFFu;
            uint _desired = _adv ? ((_next_gen << 16) | (_alive << 8)) : ((_gen << 16) | (_alive << 8) | _new_arr);
            uint _orig;
            InterlockedCompareExchange(UCL_BAR_STATE, _cur, _desired, _orig);
            if (_orig == _cur) { _arrived_ok = true; _completed = _adv; break; }
            _cur = _orig;
        }
        if (!_arrived_ok) {
            _ok = 0u;
            uint _diag_a;
            InterlockedAdd(UCL_BAR_ALIVE, 1u, _diag_a);
            ucl_s_barrier_dec_alive();
        } else if (!_completed) {
            [loop] for (uint _n = 0u; ; ) {
                uint _s;
                InterlockedAdd(UCL_BAR_STATE, 0u, _s);
                if ((_s >> 16) != _gen) break;
                uint _delay = min(4u + (_n >> 6), 32u);
                uint _acc = _s ^ _n;
                [loop] for (uint _bi = 0u; _bi < _delay; _bi++) {
                    _acc = _acc * 1664525u + 1013904223u;
                }
                _n = _n + 1u + (_acc == 0xA5A55A5Au ? 1u : 0u);
                if (_n >= (1u << 22)) {
                    uint _tcur = _s;
                    bool _raced_ok = false;
                    [loop] for (uint _tt = 0u; _tt < 256u; _tt++) {
                        if ((_tcur >> 16) != _gen) { _raced_ok = true; break; }
                        uint _talive = (_tcur >> 8) & 0xFFu;
                        uint _tarr = _tcur & 0xFFu;
                        uint _tnew_alive = _talive != 0u ? (_talive - 1u) : 0u;
                        uint _trem_arr = _tarr != 0u ? (_tarr - 1u) : 0u;
                        bool _tadv = (_tnew_alive == 0u || _trem_arr >= _tnew_alive);
                        uint _tnext_gen = (_gen + 1u) & 0xFFFFu;
                        uint _tdesired = _tadv ? ((_tnext_gen << 16) | (_tnew_alive << 8)) : ((_gen << 16) | (_tnew_alive << 8) | _trem_arr);
                        uint _torig;
                        InterlockedCompareExchange(UCL_BAR_STATE, _tcur, _tdesired, _torig);
                        if (_torig == _tcur) break;
                        _tcur = _torig;
                    }
                    if (!_raced_ok && (_tcur >> 16) != _gen) _raced_ok = true;
                    if (!_raced_ok) {
                        _ok = 0u;
                        uint _diag_t;
                        InterlockedAdd(UCL_BAR_ALIVE, 1u, _diag_t);
                    }
                    break;
                }
            }
        }
    }
    if (WaveReadLaneFirst(_ok) == 0u) ucl_bar_alive = false;
    GroupMemoryBarrier();
}
"#;

/// Whole-wave reductions of graphics programs (`graphics_reductions`). The console combines
/// the lanes through DPP and permlane steps that pass partial results through lanes that were
/// never launched (`s_or_saveexec -1` runs them); here those lanes do not exist and the steps
/// read 0 from them, so a wave that is not full lost the words of live lanes. The lanes of each
/// half of a 64-lane hardware wave is a wave32 console wave of its own; a wave64 program reduces
/// the launched hardware wave once. A helper lane is in no wave operation and gets the result of
/// a live lane of its quad (every quad has one).
pub(super) const PRELUDE_REDUCE: &str = r#"
uint ucl_red_share(uint r) {
#ifdef UCL_PIXEL
    uint hw = WaveGetLaneIndex();
    uint nib = (WaveActiveBallot(true)[hw >> 5] >> (hw & 28u)) & 15u;
    uint q0 = QuadReadLaneAt(r, 0u), q1 = QuadReadLaneAt(r, 1u), q2 = QuadReadLaneAt(r, 2u), q3 = QuadReadLaneAt(r, 3u);
    uint k = firstbitlow(nib);
    r = (k & 2u) != 0u ? ((k & 1u) != 0u ? q3 : q2) : ((k & 1u) != 0u ? q1 : q0);
#endif
    return r;
}
uint ucl_red_or(uint x) {
    uint a = WaveActiveBitOr(select(ucl_half == 0u, x, 0u)), b = WaveActiveBitOr(select(ucl_half == 0u, 0u, x));
    return ucl_red_share(select(ucl_half == 0u, a, b));
}
uint ucl_red_max(uint x) {
    uint a = WaveActiveMax(select(ucl_half == 0u, x, 0u)), b = WaveActiveMax(select(ucl_half == 0u, 0u, x));
    return ucl_red_share(select(ucl_half == 0u, a, b));
}
uint ucl_red_and(uint x) {
    uint a = WaveActiveBitAnd(select(ucl_half == 0u, x, 0xFFFFFFFFu)), b = WaveActiveBitAnd(select(ucl_half == 0u, 0xFFFFFFFFu, x));
    return ucl_red_share(select(ucl_half == 0u, a, b));
}
uint ucl_red_min(uint x) {
    uint a = WaveActiveMin(select(ucl_half == 0u, x, 0xFFFFFFFFu)), b = WaveActiveMin(select(ucl_half == 0u, 0xFFFFFFFFu, x));
    return ucl_red_share(select(ucl_half == 0u, a, b));
}
uint ucl_red64_or(uint x) { return ucl_red_share(WaveActiveBitOr(x)); }
uint ucl_red64_max(uint x) { return ucl_red_share(WaveActiveMax(x)); }
uint ucl_red64_and(uint x) { return ucl_red_share(WaveActiveBitAnd(x)); }
uint ucl_red64_min(uint x) { return ucl_red_share(WaveActiveMin(x)); }
"#;

/// Pixel shaders: masks hold the helper lanes (#105). After `s_wqm` the helper pixels of a
/// quad a primitive's edge splits are in EXEC and the console's `v_cmp*` / carries set their
/// bits like any other lane's; wave ops leave helper lanes out before SM 6.7 (their ballot bits
/// are 0), quad ops do not. The entry EXEC stays `ballot(true)` – the live lanes, without the
/// helper lanes, as on the console, which returns to it after `s_wqm` (with the helper lanes
/// in it they never stop: `[WaveOpsIncludeHelperLanes]` hung the device that way).
pub(super) const PRELUDE_PIXEL: &str = r#"
// every lane gets its quad's four bits through quad reads (they see helper lanes); ballot p
// collects bit p of them from the live lanes, and any live lane of a quad (every quad has one)
// answers for its member p. Only ballots and quad reads: a helper lane gets the wave's result
// of a ballot, not of every wave op (WaveActiveBitOr gives it another value on an RTX 5070 Ti),
// and each lane holds its own copy of EXEC – a helper lane's must be right as well.
// (bit p of q: the quad's member p). In a loop the translator gives q from quad reads of the
// compare's vector operands, not of its result (`quad_bits`: AMD's compiler crashed on those,
// #134); elsewhere ballot_px quad-reads the result.
uint2 ballot_px_quad(uint q) {
    uint2 w0 = WaveActiveBallot(((q >> 0u) & 1u) != 0u).xy;
    w0 |= w0 >> 1; w0 |= w0 >> 2;
    uint2 w1 = WaveActiveBallot(((q >> 1u) & 1u) != 0u).xy;
    w1 |= w1 >> 1; w1 |= w1 >> 2;
    uint2 w2 = WaveActiveBallot(((q >> 2u) & 1u) != 0u).xy;
    w2 |= w2 >> 1; w2 |= w2 >> 2;
    uint2 w3 = WaveActiveBallot(((q >> 3u) & 1u) != 0u).xy;
    w3 |= w3 >> 1; w3 |= w3 >> 2;
    uint2 m = ((w0 & 0x11111111u) << 0u) | ((w1 & 0x11111111u) << 1u)
            | ((w2 & 0x11111111u) << 2u) | ((w3 & 0x11111111u) << 3u);
    return uint2(select(and(ucl_w32, ucl_half != 0u), m.y, m.x), select(ucl_w32, 0u, m.y));
}
uint2 ballot_px(bool b) {
    uint own = (uint)b << (WaveGetLaneIndex() & 3u);
    return ballot_px_quad(own | QuadReadAcrossX(own) | QuadReadAcrossY(own) | QuadReadAcrossDiagonal(own));
}
// a mask only ever read lane by lane (v_cndmask, carry-ins; `x64_masks`): the wave's ballot
// with the reading lane's own bit, which a helper lane has too
uint2 ballot_px_local(bool b) {
    uint hw = WaveGetLaneIndex();
    uint4 w = WaveActiveBallot(b);
    uint own = (uint)b << (hw & 31u);
    uint2 m = uint2(w.x | select(hw < 32u, own, 0u), w.y | select(and(hw >= 32u, hw < 64u), own, 0u));
    return uint2(select(and(ucl_w32, ucl_half != 0u), m.y, m.x), select(ucl_w32, 0u, m.y));
}
"#;

/// How `Em::loop_guard` starts a loop's own pass count (and how `finish` knows of them).
pub(super) const LOOP_CAP_INIT: &str = " = ucl_cap;";

pub(super) const PRELUDE: &str = r#"
static uint lane_id;
// loop iterations a lane may run (`LOOP_GUARD`): far above what a working program needs
static uint ucl_budget = 1u << 16;
// the high half of a 32 x 32-bit product, from 16-bit parts: DXC turns
// `(uint)(((uint64_t)a * b) >> 32) != 0` (the console's integer division code) into
// umul.with.overflow, which DXIL does not allow (validation fails)
uint mul_hi_u32(uint a, uint b) {
    uint al = a & 0xFFFFu, ah = a >> 16, bl = b & 0xFFFFu, bh = b >> 16;
    uint lh = al * bh, hl = ah * bl;
    uint mid = ((al * bl) >> 16) + (lh & 0xFFFFu) + (hl & 0xFFFFu);
    return ah * bh + (lh >> 16) + (hl >> 16) + (mid >> 16);
}
// wave32 program in a 64-lane hardware wave: each half is its own wave (ucl_half = 0 / 1)
static bool ucl_w32 = false;
static uint ucl_half = 0u;
bool lanebit(uint lo, uint hi) { return ((select(lane_id < 32u, lo, hi) >> (lane_id & 31u)) & 1u) != 0u; }
uint2 ballot(bool b) {
    uint4 m = WaveActiveBallot(b);
    return uint2(select(and(ucl_w32, ucl_half != 0u), m.y, m.x), select(ucl_w32, 0u, m.y));
}
uint rla(uint v, uint l) {
#ifdef UCL_PIXEL
    // A lane of the reader's own quad through a quad read: those see helper lanes (wave reads
    // do not before SM 6.7), and the console's derivatives (DPP quad_perm, ds_swizzle) read the
    // helper pixels of a quad a primitive's edge splits.
    uint q0 = QuadReadLaneAt(v, 0u), q1 = QuadReadLaneAt(v, 1u), q2 = QuadReadLaneAt(v, 2u), q3 = QuadReadLaneAt(v, 3u);
    uint q = select((l & 2u) != 0u, select((l & 1u) != 0u, q3, q2), select((l & 1u) != 0u, q1, q0));
    // A helper lane of another quad: after s_wqm the console's v_readfirstlane often picks
    // one (the first lane of EXEC on a primitive's edge), and a wave read of it is undefined
    // here (0 in practice: every other quad of the wave got the wrong value, e.g. a shader's
    // draw type, and took the wrong branch). Its own quad sees it through a quad read; the
    // reader takes that from a live lane of the same quad.
    uint h = l + 32u * ucl_half;
    uint4 ucl_lv = WaveActiveBallot(true);
    uint hw = h >> 5;
    uint lv_w = select(hw < 2u, select(hw == 0u, ucl_lv.x, ucl_lv.y), select(hw == 2u, ucl_lv.z, ucl_lv.w));
    uint nib = (lv_w >> (h & 28u)) & 15u;
    // A whole-wave operation can request an unlaunched quad, e.g. the other row of a partial
    // wave. When the partner quad has no live lanes, read from the first live quad in the
    // partner's aligned power-of-two block, or fall back to the reading lane's
    // own value `v` if that entire block is empty. `UCL_PS_ABSENT_LANE_ZERO` restores 0u for
    // side-by-side comparisons.
    bool live = ((nib >> (h & 3u)) & 1u) != 0u;
#ifdef UCL_PS_ABSENT_LANE_ZERO
    uint src = select(nib != 0u, (h & ~3u) + (uint)firstbitlow(nib), WaveGetLaneIndex());
    uint w = WaveReadLaneAt(v, select(live, h, src));
    uint r0 = WaveReadLaneAt(q0, src), r1 = WaveReadLaneAt(q1, src), r2 = WaveReadLaneAt(q2, src), r3 = WaveReadLaneAt(q3, src);
    uint r = select((l & 2u) != 0u, select((l & 1u) != 0u, r3, r2), select((l & 1u) != 0u, r1, r0));
    w = select(nib != 0u, select(live, w, r), 0u);
#else
    uint d = (l ^ lane_id) & ~3u;
    uint fbh = select(d != 0u, (uint)firstbithigh(d), 2u);
    uint s = 1u << fbh;
    uint base = l & ~(s - 1u);
    uint block_mask = select(s >= 32u, 0xFFFFFFFFu, ((1u << (s & 31u)) - 1u) << (base & 31u));
    uint m = lv_w & block_mask;
    uint fb_src = (h & ~31u) + (uint)firstbitlow(m);
    uint src = select(nib != 0u, (h & ~3u) + (uint)firstbitlow(nib), select(m != 0u, fb_src, WaveGetLaneIndex()));
    uint w = WaveReadLaneAt(v, select(live, h, src));
    uint r0 = WaveReadLaneAt(q0, src), r1 = WaveReadLaneAt(q1, src), r2 = WaveReadLaneAt(q2, src), r3 = WaveReadLaneAt(q3, src);
    uint r = select((l & 2u) != 0u, select((l & 1u) != 0u, r3, r2), select((l & 1u) != 0u, r1, r0));
    w = select(or(nib != 0u, m != 0u), select(live, w, r), v);
#endif
    return select((l >> 2) == (lane_id >> 2), q, w);
#else
    return WaveReadLaneAt(v, l + 32u * ucl_half);
#endif
}
#ifdef UCL_PIXEL
// Uniform lane read (`v_readlane`, `v_readfirstlane`) in pixel shaders: when the requested lane's
// quad has no live lanes, read the last live lane strictly below `l` (or the first live lane in
// the wave if none is below) so every lane receives the exact same scalar value.
uint rla_uniform(uint v, uint l) {
#ifdef UCL_PS_ABSENT_LANE_ZERO
    return rla(v, l);
#else
    uint q0 = QuadReadLaneAt(v, 0u), q1 = QuadReadLaneAt(v, 1u), q2 = QuadReadLaneAt(v, 2u), q3 = QuadReadLaneAt(v, 3u);
    uint q = select((l & 2u) != 0u, select((l & 1u) != 0u, q3, q2), select((l & 1u) != 0u, q1, q0));
    uint h = l + 32u * ucl_half;
    uint4 ucl_lv = WaveActiveBallot(true);
    uint hw = h >> 5;
    uint lv_w = select(hw < 2u, select(hw == 0u, ucl_lv.x, ucl_lv.y), select(hw == 2u, ucl_lv.z, ucl_lv.w));
    uint nib = (lv_w >> (h & 28u)) & 15u;
    bool live = ((nib >> (h & 3u)) & 1u) != 0u;
    uint lo = select(and(ucl_w32, ucl_half != 0u), ucl_lv.y, ucl_lv.x);
    uint hi = select(ucl_w32, 0u, ucl_lv.y);
    uint l31 = l & 31u;
    bool in_hi = l >= 32u;
    uint sub_mask = (1u << l31) - 1u;
    uint lo_below = lo & select(in_hi, 0xFFFFFFFFu, sub_mask);
    uint hi_below = hi & select(in_hi, sub_mask, 0u);
    uint first_any = select(lo != 0u, (uint)firstbitlow(lo), 32u + (uint)firstbitlow(hi));
    uint last_below = select(hi_below != 0u, 32u + (uint)firstbithigh(hi_below), select(lo_below != 0u, (uint)firstbithigh(lo_below), first_any));
    uint fb_hw = last_below + 32u * ucl_half;
    uint src = select(nib != 0u, (h & ~3u) + (uint)firstbitlow(nib), fb_hw);
    uint w = WaveReadLaneAt(v, select(live, h, src));
    uint r0 = WaveReadLaneAt(q0, src), r1 = WaveReadLaneAt(q1, src), r2 = WaveReadLaneAt(q2, src), r3 = WaveReadLaneAt(q3, src);
    uint r = select((l & 2u) != 0u, select((l & 1u) != 0u, r3, r2), select((l & 1u) != 0u, r1, r0));
    w = select(and(nib != 0u, !live), r, w);
    return select((l >> 2) == (lane_id >> 2), q, w);
#endif
}
#endif
bool lanebit_at(uint lo, uint hi, uint l) { return ((select(l < 32u, lo, hi) >> (l & 31u)) & 1u) != 0u; }
uint sdwa_sel(uint x, uint sel, bool sext) {
    if (sel >= 6u) return x;
    uint sh = sel < 4u ? 8u * sel : 16u * (sel - 4u); uint w = sel < 4u ? 8u : 16u;
    uint v = (x >> sh) & ((1u << w) - 1u);
    return sext ? (uint)(((int)(v << (32u - w))) >> (32u - w)) : v;
}
uint sdwa_dst(uint r, uint old, uint sel, uint unused) {
    if (sel >= 6u) return r;
    uint sh = sel < 4u ? 8u * sel : 16u * (sel - 4u); uint w = sel < 4u ? 8u : 16u;
    uint m = ((1u << w) - 1u) << sh; uint v = (r << sh) & m;
    if (unused == 2u) return (old & ~m) | v;
    if (unused == 1u) { uint top = sh + w; bool s = ((r >> (w - 1u)) & 1u) != 0u; return v | ((s && top < 32u) ? (0xFFFFFFFFu << top) : 0u); }
    return v;
}
float cube_id(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return z < 0.0f ? 5.0f : 4.0f; if (abs(y) >= abs(x)) return y < 0.0f ? 3.0f : 2.0f; return x < 0.0f ? 1.0f : 0.0f; }
float cube_sc(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return z < 0.0f ? -x : x; if (abs(y) >= abs(x)) return x; return x < 0.0f ? z : -z; }
float cube_tc(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return -y; if (abs(y) >= abs(x)) return y < 0.0f ? -z : z; return -y; }
float cube_ma(float x, float y, float z) { if (abs(z) >= abs(x) && abs(z) >= abs(y)) return 2.0f * z; if (abs(y) >= abs(x)) return 2.0f * y; return 2.0f * x; }
// AMD cube coordinates (sc/|2ma| + 1.5, tc/|2ma| + 1.5, face) back to a direction
float3 cube_dir(float s, float t, float face) {
    float u = (s - 1.5f) * 2.0f; float v = (t - 1.5f) * 2.0f; uint f = ((uint)round(face)) % 8u;
    if (f == 0u) return float3(1.0f, -v, -u);
    if (f == 1u) return float3(-1.0f, -v, u);
    if (f == 2u) return float3(u, 1.0f, v);
    if (f == 3u) return float3(u, -1.0f, -v);
    if (f == 4u) return float3(u, -v, 1.0f);
    return float3(-u, -v, -1.0f);
}
// the cube of a cube array the face coordinate (face + 8 · slice) is in
float cube_slice(float face) { return (float)(((uint)round(face)) / 8u); }
uint first_lane(uint lo, uint hi) { return select(lo != 0u, firstbitlow(lo), select(hi != 0u, 32u + firstbitlow(hi), 0u)); }
// The lane a v_readfirstlane reads. In a pixel shader EXEC holds helper lanes (s_wqm) and its
// first lane is often one, on a primitive's edge. A helper lane's registers cannot be read once
// a loop has run a wave op: AMD's RDNA2 driver (RX 6700 XT) gives 0 for everything a helper
// lane holds after a WaveReadLaneAt inside a loop, quad reads included. A loop whose state the
// console's compiler carries in a vector (v_mov v, s … v_readfirstlane s, v) then read 0 back
// each time round and ran to the loop budget: a retail volumetric light pass took seconds a draw
// and the GPU was reset. So the first live lane of EXEC is read if EXEC has one. The value
// is the same there: the console's compiler reads the first lane of values that are equal in
// every lane, or of any lane it then removes from EXEC (a waterfall loop).
// "Is a lane left" of a lane mask in a pixel shader, over the live lanes. AMD's RDNA2 driver
// (RX 6700 XT) also stops keeping a helper lane's registers at a loop's back edge when the
// shader has another loop before it: from the second pass on, everything a helper lane holds
// reads as 0. A loop that goes on as long as lanes are left in a mask (s_andn2 mask, mask, EXEC;
// s_cbranch_scc1) then kept a helper lane's bit, whose "done" condition comes from registers
// that no longer change, and ran to the loop budget (a retail volumetric light pass took seconds
// a draw and the GPU was reset). The helper lanes leave with the live ones.
uint mask_live(uint m) {
#ifdef UCL_PIXEL
    m &= ballot(true).x;
#endif
    return m;
}
uint first_lane_live(uint lo, uint hi) {
#ifdef UCL_PIXEL
    uint2 lv = ballot(true);
    if (((lo & lv.x) | (hi & lv.y)) != 0u) { lo &= lv.x; hi &= lv.y; }
#endif
    return first_lane(lo, hi);
}
uint lanemask_lt_lo() { return lane_id >= 32u ? 0xFFFFFFFFu : (lane_id == 0u ? 0u : (0xFFFFFFFFu >> (32u - lane_id))); }
uint lanemask_lt_hi() { return lane_id <= 32u ? 0u : (0xFFFFFFFFu >> (64u - lane_id)); }
uint wqm(uint m) { uint q = m | (m >> 1); q = q | (q >> 2); q &= 0x11111111u; return q * 15u; }
float mul_legacy(float a, float b) { return select(or(a == 0.0f, b == 0.0f), 0.0f, a * b); }
// v_mullit_f32 as RDNA2 runs it: -MAX_FLOAT when c is not above +0 (or NaN) or b is -MAX_FLOAT, -inf or NaN; else a * b with 0 * anything = +0
float mullit(float a, float b, float c) { uint ub = asuint(b); bool m = (asuint(c) - 1u) >= 0x7F800000u || ub == 0xFF7FFFFFu || ub == 0xFF800000u || (ub & 0x7FFFFFFFu) > 0x7F800000u; return select(m, asfloat(0xFF7FFFFFu), mul_legacy(a, b)); }
uint absd8(uint a, uint b, uint k) { uint x = (a >> k) & 0xFFu; uint y = (b >> k) & 0xFFu; return max(x, y) - min(x, y); }
uint absd16(uint a, uint b, uint k) { uint x = (a >> k) & 0xFFFFu; uint y = (b >> k) & 0xFFFFu; return max(x, y) - min(x, y); }
uint sad_u8(uint a, uint b) { return absd8(a, b, 0u) + absd8(a, b, 8u) + absd8(a, b, 16u) + absd8(a, b, 24u); }
uint msad_u8(uint a, uint b) { return select((b & 0xFFu) != 0u, absd8(a, b, 0u), 0u) + select(((b >> 8) & 0xFFu) != 0u, absd8(a, b, 8u), 0u) + select(((b >> 16) & 0xFFu) != 0u, absd8(a, b, 16u), 0u) + select((b >> 24) != 0u, absd8(a, b, 24u), 0u); }
uint pk_sad_u16(uint d0, uint d1, uint acc, bool sat) { uint s0 = (acc & 0xFFFFu) + d0; uint s1 = (acc >> 16) + d1; return select(sat, min(s0, 0xFFFFu), s0 & 0xFFFFu) | (select(sat, min(s1, 0xFFFFu), s1 & 0xFFFFu) << 16); }
uint lerp8(uint a, uint b, uint c, uint k) { return ((((a >> k) & 0xFFu) + ((b >> k) & 0xFFu) + ((c >> k) & 1u)) >> 1) << k; }
uint lerp_u8(uint a, uint b, uint c) { return lerp8(a, b, c, 0u) | lerp8(a, b, c, 8u) | lerp8(a, b, c, 16u) | lerp8(a, b, c, 24u); }
uint sat_u32(uint64_t r) { return select(r > (uint64_t)0xFFFFFFFFu, 0xFFFFFFFFu, (uint)r); }
uint sat_i32(int64_t r) { return select(r > (int64_t)0x7FFFFFFF, 0x7FFFFFFFu, select(r < -(int64_t)0x80000000u, 0x80000000u, (uint)r)); }
float div_fixup(float q, float d, float n) { return select(or(or(isnan(d), isnan(n)), or(d == 0.0f, or(isinf(d), isinf(n)))), n / d, q); }
float fma_legacy(float a, float b, float c) { return (a == 0.0f || b == 0.0f) ? c : mad(a, b, c); }
float mad_nf(float a, float b, float c) { precise float p = a * b; precise float r = p + c; return r; }
// DXC fast math may erase -0 in an f16 product. Restore its sign from the operand bits only if the rounded result is zero.
uint f16_mul_zero_sign(uint r, uint a, uint b, uint flip) {
    return (r & 0x7FFFu) == 0u ? ((a ^ b ^ flip) & 0x8000u) : r;
}
// IEEE-754 binary32 -> binary16 under RDNA2 MODE[3:2]: 0 = RNE, 1 = +inf, 2 = -inf, 3 = RTZ.
uint f32_to_f16_rm(float f, uint rm) {
    uint x = asuint(f);
    uint sign = (x >> 16) & 0x8000u;
    uint ax = x & 0x7FFFFFFFu;
    if (ax >= 0x7F800000u) return sign | select(ax == 0x7F800000u, 0x7C00u, 0x7E00u | ((ax >> 13) & 0x01FFu));
    if (ax == 0u) return sign;
    bool away = or(rm == 0u, or(and(rm == 1u, sign == 0u), and(rm == 2u, sign != 0u)));
    if (ax >= 0x47800000u) return sign | select(away, 0x7C00u, 0x7BFFu);
    if (ax < 0x33800000u) {
        bool inc = select(rm == 0u, ax > 0x33000000u, or(and(rm == 1u, sign == 0u), and(rm == 2u, sign != 0u)));
        return sign | (uint)inc;
    }
    uint h, rem, half_bit;
    if (ax >= 0x38800000u) {
        h = (((ax >> 23) - 112u) << 10) | ((ax >> 13) & 0x3FFu);
        rem = ax & 0x1FFFu;
        half_bit = 0x1000u;
    } else {
        uint sh = 126u - (ax >> 23);
        uint sig = 0x00800000u | (ax & 0x007FFFFFu);
        h = sig >> sh;
        half_bit = 1u << (sh - 1u);
        rem = sig & ((1u << sh) - 1u);
    }
    bool rne_inc = or(rem > half_bit, and(rem == half_bit, (h & 1u) != 0u));
    bool dir_inc = and(rem != 0u, or(and(rm == 1u, sign == 0u), and(rm == 2u, sign != 0u)));
    bool inc = select(rm == 0u, rne_inc, dir_inc);
    return sign | (h + (uint)inc);
}
float mad_nf_f16(float a, float b, float c, uint rm) { precise float p = a * b; float p16 = f16tof32(f32_to_f16_rm(p, rm)); precise float r = p16 + c; return r; }
float med3f(float a, float b, float c) { return max(min(a, b), min(max(a, b), c)); }
uint med3u(uint a, uint b, uint c) { return max(min(a, b), min(max(a, b), c)); }
int med3i(int a, int b, int c) { return max(min(a, b), min(max(a, b), c)); }
// x - floor(x) below 1.0 (RDNA: a NaN stays NaN and ±inf gives NaN – min() would return the
// clamp for both: HLSL min returns its non-NaN operand)
float fract_f(float x) { float r = x - floor(x); return select(r >= 1.0f, asfloat(0x3F7FFFFFu), r); }
uint cvt_u32(float f) { return select(or(isnan(f), f <= 0.0f), 0u, select(f >= 4294967296.0f, 0xFFFFFFFFu, (uint)f)); }
int cvt_i32(float f) { return select(isnan(f), 0, select(f <= -2147483648.0f, (int)0x80000000u, select(f >= 2147483648.0f, 0x7FFFFFFF, (int)f))); }
int i24(uint v) { return ((int)(v << 8)) >> 8; }
uint bfe_u(uint v, uint o, uint w) { o &= 31u; w &= 31u; return select(w == 0u, 0u, (v >> o) & (0xFFFFFFFFu >> ((32u - w) & 31u))); }
int bfe_i(uint v, uint o, uint w) { o &= 31u; w &= 31u; uint s = (32u - w) & 31u; return select(w == 0u, 0, ((int)(((uint)(((int)v) >> o)) << s)) >> s); }
uint sbfe_u(uint v, uint c) { uint o = c & 31u; uint w = (c >> 16) & 0x7Fu; return select(w == 0u, 0u, select(w >= 32u, v >> o, (v >> o) & (0xFFFFFFFFu >> ((32u - w) & 31u)))); }
int sbfe_i(uint v, uint c) { uint o = c & 31u; uint w = (c >> 16) & 0x7Fu; uint s = (32u - w) & 31u; return select(w == 0u, 0, select(w >= 32u, ((int)v) >> o, ((int)(((uint)(((int)v) >> o)) << s)) >> s)); }
uint ffbh_i(uint v) { uint x = select((int)v < 0, ~v, v); return select(x == 0u, 0xFFFFFFFFu, 31u - firstbithigh(x)); }
uint alignbit(uint s0, uint s1, uint s) { s &= 31u; return select(s == 0u, s1, (s1 >> s) | (s0 << ((32u - s) & 31u))); }
uint perm_b32(uint s0, uint s1, uint sel) {
    uint r = 0u;
    [unroll] for (uint i = 0u; i < 4u; i++) {
        uint k = (sel >> (8u * i)) & 0xFFu; uint b;
        if (k >= 13u) b = 0xFFu; else if (k == 12u) b = 0u;
        else if (k >= 8u) { uint s = (k == 8u) ? (s1 >> 15) : ((k == 9u) ? (s1 >> 31) : ((k == 10u) ? (s0 >> 15) : (s0 >> 31))); b = (s & 1u) != 0u ? 0xFFu : 0u; }
        else b = ((k < 4u) ? (s1 >> (8u * k)) : (s0 >> (8u * (k - 4u)))) & 0xFFu;
        r |= b << (8u * i);
    }
    return r;
}
// Exact binary16 → unorm16/snorm16 (round-to-nearest-even, NaN → 0, ±Inf/≥1 → ±scale, subnormals exact).
// Avoids fp32 double-rounding (e.g. 0x3801 * 65535 = 32799.4995 → 32799, not 32800) and DXIL clamp(NaN).
uint cvt_norm_f16(uint h, uint scale) {
    if ((h & 0x7FFFu) > 0x7C00u) return 0u;
    uint exp = (h >> 10) & 0x1Fu;
    uint frac = h & 0x3FFu;
    if (exp >= 15u) return scale;
    uint m = exp == 0u ? frac : (1024u | frac);
    uint s = exp == 0u ? 24u : (25u - exp);
    uint prod = m * scale;
    uint q = prod >> s;
    uint rem = prod & ((1u << s) - 1u);
    uint half_bit = 1u << (s - 1u);
    return q + (uint)(rem > half_bit || (rem == half_bit && (q & 1u) != 0u));
}
uint cvt_norm_u16_f16(uint h) {
    if ((h & 0x8000u) != 0u) return 0u;
    return cvt_norm_f16(h, 65535u);
}
uint cvt_norm_i16_f16(uint h) {
    uint r = cvt_norm_f16(h, 32767u);
    return ((h & 0x8000u) != 0u ? (uint)(-(int)r) : r) & 0xFFFFu;
}
uint cvt_norm_i16_f32(float f) {
    return (uint)(int)round((isnan(f) ? 0.0f : clamp(f, -1.0f, 1.0f)) * 32767.0f) & 0xFFFFu;
}
// HLSL frexp()'s mantissa is unsigned; the ISA's keeps the input's sign (as frexp_mant_d)
float frexp_mant(float x) { float e; return (isinf(x) || isnan(x)) ? x : asfloat(asuint(frexp(x, e)) | (asuint(x) & 0x80000000u)); }
int frexp_exp(float x) { float e; frexp(x, e); return (isinf(x) || isnan(x)) ? 0 : (int)e; }
int frexp_exp_f32(uint bits, float legacy_src, uint denorm) {
    // 0: initial MODE unknown, 1: flush input, 2: preserve input.
    if (denorm == 0u) return frexp_exp(legacy_src);
    uint exp = (bits >> 23u) & 0xFFu;
    if (exp == 0xFFu) return 0;
    if (exp != 0u) return (int)exp - 126;
    uint fraction = bits & 0x7FFFFFu;
    if (fraction == 0u || denorm == 1u) return 0;
    return (int)firstbithigh(fraction) - 148;
}
// Exact f32 x * 2^n on the IEEE-754 bits: handles |n| >= 127, ±0, ±inf, NaN, and subnormals
// without exp2() overflow/underflow or FTZ flushing.
float ldexp_f(float x, int n) {
    uint u = asuint(x);
    uint sign = u & 0x80000000u;
    uint exp = (u >> 23) & 0xFFu;
    uint mant = u & 0x7FFFFFu;
    if (exp == 0xFFu || (exp == 0u && mant == 0u)) return x;
    int e = (int)exp;
    if (exp == 0u) {
        uint top = firstbithigh(mant);
        mant = (mant << (23u - top)) & 0x7FFFFFu;
        e = (int)top - 22;
    }
    int eo = e + clamp(n, -500, 500);
    if (eo >= 255) return asfloat(sign | 0x7F800000u);
    if (eo >= 1) return asfloat(sign | ((uint)eo << 23) | mant);
    uint sh = (uint)(1 - eo);
    if (sh > 24u) return asfloat(sign);
    uint sig = 0x00800000u | mant;
    uint q = sig >> sh;
    uint half_bit = 1u << (sh - 1u);
    uint rem = sig & ((1u << sh) - 1u);
    bool inc = rem > half_bit || (rem == half_bit && (q & 1u) != 0u);
    return asfloat(sign | (q + (uint)inc));
}
// f64 frexp pair: input = mant * 2^exp with |mant| in [0.5, 1); denormals are normalized.
// 0/±inf/NaN: mant = input, exp = 0 (per the ISA and the amdgcn frexp intrinsics).
// Bit-exact by construction – HLSL frexp() only takes float and would narrow the input.
double frexp_mant_d(double x) {
    uint l, h; asuint(x, l, h);
    uint e = (h >> 20) & 0x7FFu;
    uint m = h & 0xFFFFFu;
    if (e == 0x7FFu || (e == 0u && (m | l) == 0u)) return x;
    uint s = h & 0x80000000u;
    if (e != 0u) return asdouble(l, s | m | 0x3FE00000u);
    uint top = m != 0u ? 32u + firstbithigh(m) : firstbithigh(l);
    uint64_t f = ((uint64_t)m << 32) | (uint64_t)l;
    uint64_t ff = (f << (52u - top)) & 0x000FFFFFFFFFFFFFull;
    return asdouble((uint)ff, s | 0x3FE00000u | (uint)(ff >> 32));
}
int frexp_exp_d(double x) {
    uint l, h; asuint(x, l, h);
    uint e = (h >> 20) & 0x7FFu;
    uint m = h & 0xFFFFFu;
    if (e == 0x7FFu || (e == 0u && (m | l) == 0u)) return 0;
    if (e != 0u) return (int)e - 1022;
    uint top = m != 0u ? 32u + firstbithigh(m) : firstbithigh(l);
    return (int)top - 1073;
}
// f64 classes from the bits. DXC narrows isinf and isnan of a double to f32, so 1e300 tested as inf.
bool isnan_d(double x) { uint l, h; asuint(x, l, h); h &= 0x7FFFFFFFu; return h > 0x7FF00000u || (h == 0x7FF00000u && l != 0u); }
bool isinf_d(double x) { uint l, h; asuint(x, l, h); return (h & 0x7FFFFFFFu) == 0x7FF00000u && l == 0u; }
// f64 rounding on the bits. An int64_t cast breaks at |x| >= 2^63, on inf and NaN, and on the
// sign of zero. |x| >= 2^52, inf and NaN are already integral, and |x| < 1 gives a zero of x's sign.
double trunc_d(double x) {
    uint l, h; asuint(x, l, h);
    uint e = (h >> 20) & 0x7FFu;
    if (e >= 1075u) return x;
    if (e < 1023u) return asdouble(0u, h & 0x80000000u);
    uint64_t bits = (((uint64_t)h << 32) | (uint64_t)l) & ~((1ull << (1075u - e)) - 1ull);
    return asdouble((uint)bits, (uint)(bits >> 32));
}
// t ± 1 only happens where |x| < 2^52, so it is exact. floor(−0) = −0 and ceil(−0.5) = −0.
double floor_d(double x) { double t = trunc_d(x); return t > x ? t - 1.0 : t; }
// no f64 negation here: -floor_d(-x) gave -0.0 for 1.5625 on an AMD driver
double ceil_d(double x) { double t = trunc_d(x); return t < x ? t + 1.0 : t; }
// x · 2^n for any n, rounded once. 2^n is built from bits in at most three steps whose
// intermediate results stay normal, as in musl's scalbn. exp2() works in f32 and ends at 2^±127.
// The steps are `precise` because DXC otherwise folds them into one product that over- or underflows.
double ldexp_d(double x, int n) {
    if (isnan_d(x) || isinf_d(x) || x == 0.0) return x;
    precise double r = x;
    n = clamp(n, -2200, 2200);
    if (n > 1023) {
        r *= asdouble(0u, 0x7FE00000u); n -= 1023;
        if (n > 1023) { r *= asdouble(0u, 0x7FE00000u); n = min(n - 1023, 1023); }
    } else if (n < -1022) {
        // 2^-1022 · 2^53, so only the last step can round into a denormal
        r *= asdouble(0u, 0x03600000u); n += 969;
        if (n < -1022) { r *= asdouble(0u, 0x03600000u); n = max(n + 969, -1022); }
    }
    r *= asdouble(0u, (uint)(n + 1023) << 20);
    return r;
}
// HLSL has no f64 sqrt, its sqrt works in f32. x is scaled by 2^-2k into [0.5, 2), its f32 root
// is refined by two Newton steps in f64, the second with an exact fma residual, and the result
// is scaled back by 2^k. Denormals and values outside the f32 range work too. The result is
// within 1 ulp of the correctly rounded root, and exact on 98.6 % of 64 000 random inputs.
// ±0, +inf and NaN return x, and x < 0 gives NaN.
double sqrt_d(double x) {
    if (isnan_d(x) || x == 0.0 || (isinf_d(x) && x > 0.0)) return x;
    if (x < 0.0) return asdouble(0u, 0x7FF80000u);
    int k = frexp_exp_d(x) >> 1;
    precise double s = ldexp_d(x, -2 * k);
    precise double y = (double)sqrt((float)s);
    y = y + (s - y * y) / (y + y);
    y = y + fma(-y, y, s) / (y + y);
    return ldexp_d(y, k);
}
// 1/x. DXC marks a plain divide fast (no NaN, no infinities), and a driver may then give 0 for
// 1/NaN (RADV: v_rsq_f64 of a negative number was 0, not NaN). NaN, ±0 and ±inf are taken here.
// The rest divides the mantissa (x scaled into [0.5, 1)), `precise`, and scales back with
// ldexp_d, so a result below 2^-1022 is a denormal and not flushed to 0 (RADV: 1/DBL_MAX was 0).
double rcp_d(double x) {
    uint l, h; asuint(x, l, h);
    if (isnan_d(x)) return x;
    if (x == 0.0) return asdouble(0u, (h & 0x80000000u) | 0x7FF00000u);
    if (isinf_d(x)) return asdouble(0u, h & 0x80000000u);
    int e = frexp_exp_d(x);
    precise double r = 1.0 / ldexp_d(x, -e);
    return ldexp_d(r, -e);
}
// ±inf gives NaN, and NaN gives x
double fract_d(double x) {
    if (isnan_d(x)) return x;
    if (isinf_d(x)) return asdouble(0u, 0x7FF80000u);
    // a zero result is +0, as x - floor(x) gives in IEEE. With the inline constant 0, an AMD
    // driver ran 0.0 - floor_d(0.0) as a negation and gave -0.
    double f = x - floor_d(x);
    return f == 0.0 ? asdouble(0u, 0u) : min(f, asdouble(0xFFFFFFFFu, 0x3FEFFFFFu));
}
double round_ne_d(double x) {
    uint l, h; asuint(x, l, h);
    uint sign = h & 0x80000000u;
    uint e = (h >> 20) & 0x7FFu;
    uint64_t mag = ((uint64_t)(h & 0x7FFFFFFFu) << 32) | (uint64_t)l;
    if (e == 0x7FFu || e >= 1075u) return x;
    if (e < 1022u) return asdouble(0u, sign);
    if (e == 1022u) {
        bool above_half = (mag & 0x000FFFFFFFFFFFFFull) != 0ull;
        return above_half ? asdouble(0u, sign | 0x3FF00000u) : asdouble(0u, sign);
    }
    uint shift = 1075u - e;
    uint64_t mask = (1ull << shift) - 1ull;
    uint64_t half = 1ull << (shift - 1u);
    uint64_t fraction = mag & mask;
    uint64_t whole = mag & ~mask;
    if (fraction > half || (fraction == half && ((whole >> shift) & 1ull) != 0ull)) whole += 1ull << shift;
    return asdouble((uint)whole, sign | (uint)(whole >> 32));
}
uint dot4_u8(uint a, uint b, uint c) { uint r = c; [unroll] for (uint i = 0u; i < 32u; i += 8u) r += ((a >> i) & 0xFFu) * ((b >> i) & 0xFFu); return r; }
uint dot4_i8(uint a, uint b, uint c) { int r = (int)c; [unroll] for (uint i = 0u; i < 32u; i += 8u) r += (((int)(a << (24u - i))) >> 24) * (((int)(b << (24u - i))) >> 24); return (uint)r; }
uint dot8_u4(uint a, uint b, uint c) { uint r = c; [unroll] for (uint i = 0u; i < 32u; i += 4u) r += ((a >> i) & 0xFu) * ((b >> i) & 0xFu); return r; }
uint dot8_i4(uint a, uint b, uint c) { int r = (int)c; [unroll] for (uint i = 0u; i < 32u; i += 4u) r += (((int)(a << (28u - i))) >> 28) * (((int)(b << (28u - i))) >> 28); return (uint)r; }
uint fclass16(uint h) {
    uint e = (h >> 10) & 0x1Fu; uint m = h & 0x3FFu; bool n = (h & 0x8000u) != 0u;
    if (e == 0x1Fu) return m != 0u ? (((m & 0x200u) != 0u) ? 1u : 0u) : (n ? 2u : 9u);
    if (e == 0u) return m == 0u ? (n ? 5u : 6u) : (n ? 4u : 7u);
    return n ? 3u : 8u;
}
uint fclass(float f) {
    uint u = asuint(f); uint e = (u >> 23) & 0xFFu; uint m = u & 0x7FFFFFu; bool n = (u >> 31) != 0u;
    if (e == 0xFFu) return m != 0u ? (((m & 0x400000u) != 0u) ? 1u : 0u) : (n ? 2u : 9u);
    if (e == 0u) return m == 0u ? (n ? 5u : 6u) : (n ? 4u : 7u);
    return n ? 3u : 8u;
}
uint fclass64(double f) {
    uint l, h; asuint(f, l, h);
    uint e = (h >> 20) & 0x7FFu; uint m = (h & 0xFFFFFu) | l; bool n = (h >> 31) != 0u;
    if (e == 0x7FFu) return m != 0u ? (((h & 0x80000u) != 0u) ? 1u : 0u) : (n ? 2u : 9u);
    if (e == 0u) return m == 0u ? (n ? 5u : 6u) : (n ? 4u : 7u);
    return n ? 3u : 8u;
}
"#;

#[cfg(test)]
mod opt_out_flag_tests {
    #![cfg(feature = "t-recomp")]
    use super::{
        direct_mesh_wanted, native_16bit_store_wanted, parse_opt_in_flag, parse_opt_out_flag,
        set_direct_mesh_for_test, set_native_16bit_store_for_test,
        set_uniform_mem_handles_for_test, set_wave_uniform_handles_for_test,
        set_x64_compute_linearize_for_test, set_x64_uniform_barrier_sync_for_test,
        uniform_mem_handles_wanted, wave_uniform_handles_wanted, x64_compute_linearize_wanted,
        x64_uniform_barrier_sync_wanted,
    };

    #[test]
    fn opt_out_parser_defaults_on_and_disables_on_zero_false_off() {
        assert!(parse_opt_out_flag(None));
        assert!(parse_opt_out_flag(Some("1")));
        assert!(parse_opt_out_flag(Some("true")));
        assert!(parse_opt_out_flag(Some(" on ")));
        for off in ["0", " 0 ", "false", "FALSE", "False", "off", " OFF "] {
            assert!(!parse_opt_out_flag(Some(off)), "{off:?} must disable opt-out flag");
        }
        for off in [None, Some(""), Some("0"), Some("false"), Some(" OFF ")] {
            assert!(!parse_opt_in_flag(off), "{off:?} must keep opt-in flag off");
        }
        for on in ["1", " 1 ", "true", "TRUE", "on", " ON "] {
            assert!(parse_opt_in_flag(Some(on)), "{on:?} must enable opt-in flag");
        }
    }

    #[test]
    fn uniform_mem_handles_default_on_while_wave_handles_and_barrier_sync_are_opt_in() {
        if std::env::var_os("UCL_UNIFORM_MEM_HANDLES").is_none() {
            assert!(uniform_mem_handles_wanted());
        }
        if std::env::var_os("UCL_WAVE_UNIFORM_HANDLES").is_none() {
            assert!(!wave_uniform_handles_wanted());
        }
        if std::env::var_os("UCL_X64_UNIFORM_BARRIER_SYNC").is_none() {
            assert!(!x64_uniform_barrier_sync_wanted());
        }
        let _u = set_uniform_mem_handles_for_test(false);
        assert!(!uniform_mem_handles_wanted());
        let _w_on = set_wave_uniform_handles_for_test(true);
        assert!(wave_uniform_handles_wanted());
        let _w_off = set_wave_uniform_handles_for_test(false);
        assert!(!wave_uniform_handles_wanted());
        let _b_on = set_x64_uniform_barrier_sync_for_test(true);
        assert!(x64_uniform_barrier_sync_wanted());
        let _b_off = set_x64_uniform_barrier_sync_for_test(false);
        assert!(!x64_uniform_barrier_sync_wanted());
        let _n = set_native_16bit_store_for_test(true);
        assert!(native_16bit_store_wanted());
        if std::env::var_os("UCL_DIRECT_MESH").is_none() {
            assert!(!direct_mesh_wanted());
        }
        let _dm_on = set_direct_mesh_for_test(true);
        assert!(direct_mesh_wanted());
        let _dm_off = set_direct_mesh_for_test(false);
        assert!(!direct_mesh_wanted());
        if std::env::var_os("UCL_X64_COMPUTE_LINEARIZE").is_none() {
            assert!(!x64_compute_linearize_wanted());
        }
        let _cl_on = set_x64_compute_linearize_for_test(true);
        assert!(x64_compute_linearize_wanted());
        let _cl_off = set_x64_compute_linearize_for_test(false);
        assert!(!x64_compute_linearize_wanted());
    }

    #[test]
    fn bvh_intersect_hlsl_matches_dxil_slab_nan_zero_inv_and_tn_clamp() {
        let start = super::PRELUDE_MEM
            .find("uint4 bvh_intersect(")
            .expect("bvh_intersect in PRELUDE_MEM");
        let rest = &super::PRELUDE_MEM[start..];
        let end = rest.find("\n}\n").expect("bvh_intersect closing brace");
        let body = &rest[..end + 2];
        assert!(
            body.contains("or(or(isinf(inv), inv == 0.0f), or(isnan(t1), isnan(t2)))"),
            "HLSL bvh_intersect must guard inv == 0.0f and isnan(t1)/isnan(t2) alongside isinf(inv):\n{body}"
        );
        assert!(
            body.contains("tn[k] = hit ? max(a, 0.0f) : asfloat(0x7F800000u);"),
            "HLSL bvh_intersect must clamp tn[k] to max(a, 0.0f) to match DXIL:\n{body}"
        );
    }
}
