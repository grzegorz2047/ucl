//! Every instruction with many operands and registers, translated and run by the processor itself in
//! its 32-bit mode. Both have to end with the same registers, flags and memory.

mod common;

use common::*;
use x86_jit::{Access, Context};

struct Random(u64);

impl Random {
    fn next(&mut self) -> u32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        (self.0 >> 16) as u32
    }

    fn below(&mut self, end: u32) -> u32 {
        self.next() % end
    }

    fn byte(&mut self) -> u8 {
        self.next() as u8
    }

    /// Values at the borders are the interesting ones.
    fn value(&mut self) -> u32 {
        match self.below(6) {
            0 => [0, 1, 0x7F, 0x80, 0xFF, 0x7FFF, 0x8000, 0xFFFF][self.below(8) as usize],
            1 => [0x7FFF_FFFF, 0x8000_0000, u32::MAX, u32::MAX - 1][self.below(4) as usize],
            2 => self.below(64),
            _ => self.next(),
        }
    }
}

const CF: u32 = 1;
const PF: u32 = 4;
const AF: u32 = 0x10;
const ZF: u32 = 0x40;
const SF: u32 = 0x80;
const DF: u32 = 0x400;
const OF: u32 = 0x800;
const STATUS: u32 = CF | PF | AF | ZF | SF | OF;

/// What an instruction is made of.
#[derive(Clone, Copy)]
struct Form {
    op: &'static [u8],
    /// ModRM's middle field, if it belongs to the opcode.
    ext: Option<u8>,
    modrm: Modrm,
    /// Bytes of the immediate, 4 being 2 with an operand size prefix.
    imm: u8,
    op16: bool,
    lock: bool,
    /// Flags that the manual leaves open.
    open: u32,
    /// Shift counts have to stay in the operand: beyond it the result is open.
    small_count: bool,
}

#[derive(Clone, Copy, PartialEq)]
enum Modrm {
    No,
    Any,
    MemOnly,
    /// A register that may be used as an index into memory, so memory only with a small one.
    Bits,
}

const fn form(op: &'static [u8]) -> Form {
    Form { op, ext: None, modrm: Modrm::Any, imm: 0, op16: true, lock: false, open: 0, small_count: false }
}

impl Form {
    const fn ext(self, ext: u8) -> Self {
        Form { ext: Some(ext), ..self }
    }
    const fn imm(self, imm: u8) -> Self {
        Form { imm, ..self }
    }
    const fn plain(self) -> Self {
        Form { modrm: Modrm::No, ..self }
    }
    const fn modrm(self, modrm: Modrm) -> Self {
        Form { modrm, ..self }
    }
    const fn no16(self) -> Self {
        Form { op16: false, ..self }
    }
    const fn lock(self) -> Self {
        Form { lock: true, ..self }
    }
    const fn open(self, open: u32) -> Self {
        Form { open, ..self }
    }
}

const ONE_BYTE: [[u8; 1]; 256] = {
    let mut all = [[0]; 256];
    let mut n = 0;
    while n < 256 {
        all[n] = [n as u8];
        n += 1;
    }
    all
};
static ONE: [[u8; 1]; 256] = ONE_BYTE;
static TWO: [[u8; 2]; 256] = {
    let mut all = [[0; 2]; 256];
    let mut n = 0;
    while n < 256 {
        all[n] = [0x0F, n as u8];
        n += 1;
    }
    all
};

fn one(op: u8) -> Form {
    form(&ONE[op as usize])
}

fn two(op: u8) -> Form {
    form(&TWO[op as usize])
}

fn forms() -> Vec<Form> {
    let mut all = Vec::new();
    for alu in 0..8 {
        let op = alu * 8;
        all.extend([one(op), one(op + 1), one(op + 2), one(op + 3)]);
        all.extend([one(op + 4).plain().imm(1), one(op + 5).plain().imm(4)]);
        if alu != 7 {
            all.extend([one(op).lock().modrm(Modrm::MemOnly), one(op + 1).lock().modrm(Modrm::MemOnly)]);
        }
        for group in [0x80, 0x82, 0x83] {
            all.push(one(group).ext(alu).imm(1));
        }
        all.push(one(0x81).ext(alu).imm(4));
    }
    for op in [0x27, 0x2F] {
        all.push(one(op).plain().open(OF));
    }
    for op in [0x37, 0x3F] {
        all.push(one(op).plain().open(OF | SF | ZF | PF));
    }
    all.push(one(0xD4).plain().imm(1).open(OF | AF | CF));
    all.push(one(0xD5).plain().imm(1).open(OF | AF | CF));
    all.push(one(0xD6).plain());
    for op in (0x40..=0x5F).chain(0x90..=0x99).chain([0x9E, 0x9F]) {
        all.push(one(op).plain());
    }
    all.extend([one(0x60).plain().no16(), one(0x61).plain().no16()]);
    all.extend([one(0x68).plain().imm(4), one(0x6A).plain().imm(1)]);
    let multiply = SF | ZF | AF | PF;
    all.extend([one(0x69).imm(4).open(multiply), one(0x6B).imm(1).open(multiply)]);
    all.push(two(0xAF).open(multiply));
    for op in 0x84..=0x8B {
        all.push(one(op));
    }
    all.push(one(0x8D).modrm(Modrm::MemOnly));
    all.push(one(0x8F).ext(0));
    all.extend([one(0xA8).plain().imm(1), one(0xA9).plain().imm(4)]);
    for op in 0xB0..=0xBF {
        all.push(one(op).plain().imm(if op < 0xB8 { 1 } else { 4 }));
    }
    for ext in 0..8 {
        // Only a shift by one defines OF, and none defines AF.
        let open = if ext < 4 { OF } else { OF | AF };
        let shift = |op: u8| Form { small_count: true, ..one(op).ext(ext).open(open) };
        all.extend([shift(0xC0).imm(1), shift(0xC1).imm(1), shift(0xD2), shift(0xD3)]);
        let once = if ext < 4 { 0 } else { AF };
        all.extend([one(0xD0).ext(ext).open(once), one(0xD1).ext(ext).open(once)]);
    }
    for op in [0xA4, 0xAC] {
        all.push(Form { small_count: true, ..two(op).imm(1).open(OF | AF) });
        all.push(Form { small_count: true, ..two(op + 1).open(OF | AF) });
    }
    all.extend([one(0xC6).ext(0).imm(1), one(0xC7).ext(0).imm(4)]);
    all.push(one(0xC9).plain().no16());
    all.push(one(0xD7).plain());
    for op in [0xF5, 0xF8, 0xF9, 0xFC, 0xFD] {
        all.push(one(op).plain());
    }
    all.push(one(0x9C).plain());
    for (op, imm) in [(0xF6, 1), (0xF7, 4)] {
        all.extend([one(op).ext(0).imm(imm), one(op).ext(1).imm(imm), one(op).ext(2), one(op).ext(3)]);
        all.extend([one(op).ext(4).open(multiply), one(op).ext(5).open(multiply)]);
        all.extend([one(op).ext(2).lock().modrm(Modrm::MemOnly), one(op).ext(3).lock().modrm(Modrm::MemOnly)]);
    }
    for op in [0xFE, 0xFF] {
        all.extend([one(op).ext(0), one(op).ext(1), one(op).ext(0).lock().modrm(Modrm::MemOnly)]);
    }
    all.push(one(0xFF).ext(6));
    for op in 0x40..=0x4F {
        all.push(two(op));
        all.push(two(op + 0x50).ext(0));
    }
    let bit = OF | SF | AF | PF;
    for op in [0xA3, 0xAB, 0xB3, 0xBB] {
        all.push(two(op).open(bit).modrm(Modrm::Bits));
    }
    for ext in 4..8 {
        all.push(two(0xBA).ext(ext).imm(1).open(bit));
    }
    all.push(two(0xBA).ext(5).imm(1).open(bit).lock().modrm(Modrm::MemOnly));
    all.extend([two(0xBC).open(STATUS & !ZF), two(0xBD).open(STATUS & !ZF)]);
    for op in [0xB0, 0xB1, 0xC0, 0xC1] {
        all.extend([two(op), two(op).lock().modrm(Modrm::MemOnly)]);
    }
    all.extend([two(0xB6), two(0xB7), two(0xBE), two(0xBF)]);
    all.extend([two(0xC7).ext(1).modrm(Modrm::MemOnly), two(0xC7).ext(1).modrm(Modrm::MemOnly).lock()]);
    for op in 0xC8..=0xCF {
        all.push(two(op).plain().no16());
    }
    all.extend([two(0x18).ext(1).modrm(Modrm::MemOnly), two(0x1F).ext(0)]);
    all
}

fn pointer(random: &mut Random) -> u32 {
    DATA + 0x1000 + random.below(0x4000)
}

/// Appends ModRM and what follows it. `state` gets the registers the address needs.
fn operand(random: &mut Random, form: Form, addr16: bool, state: &mut Context, code: &mut Vec<u8>) {
    let reg = form.ext.unwrap_or(random.below(8) as u8);
    // ESP has to stay a stack.
    let reg = if form.modrm == Modrm::Bits && reg == 4 { 5 } else { reg };
    let register = form.modrm != Modrm::MemOnly && random.below(3) == 0;
    if register {
        code.push(0xC0 | reg << 3 | random.below(8) as u8);
        return;
    }
    if form.modrm == Modrm::Bits {
        state.regs[reg as usize] = random.below(0x2000);
    }
    if addr16 {
        // The guest has no memory below 64 KiB, so this is for LEA only.
        let (mode, rm) = (random.below(3) as u8, random.below(8) as u8);
        code.push(mode << 6 | reg << 3 | rm);
        let disp = match (mode, rm) {
            (0, 6) | (2, _) => 2,
            (1, _) => 1,
            _ => 0,
        };
        code.extend((0..disp).map(|_| random.byte()));
        return;
    }
    let want = pointer(random);
    let mode = random.below(3) as u8;
    let disp = match mode {
        1 => random.byte() as i8 as u32,
        _ if random.below(2) == 0 => random.next(),
        _ => random.below(0x20000).wrapping_sub(0x10000),
    };
    let disp_bytes = disp.to_le_bytes();
    let disp_bytes = match mode {
        0 => &[][..],
        1 => &disp_bytes[..1],
        _ => &disp_bytes[..],
    };
    let base = random.below(8) as u8;
    if mode == 0 && base == 5 {
        code.push(reg << 3 | 5);
        code.extend(want.to_le_bytes());
        return;
    }
    let disp = if mode == 0 { 0 } else { disp };
    // ESP has to stay a stack, and a bit's index what it is.
    let taken = |reg_used: u8| reg_used == 4 || form.modrm == Modrm::Bits && reg_used == reg;
    if taken(base) {
        // As much of ESP as there is.
        if base == 4 {
            let disp = random.below(0x100);
            code.extend([0x80 | reg << 3 | 4, 0x24]);
            code.extend(disp.to_le_bytes());
        } else {
            code.push(reg << 3 | 5);
            code.extend(want.to_le_bytes());
        }
        return;
    }
    let index = random.below(8) as u8;
    if random.below(2) == 0 || index == base || taken(index) {
        state.regs[base as usize] = want.wrapping_sub(disp);
        code.push(mode << 6 | reg << 3 | base);
    } else {
        let scale = random.below(4) as u8;
        let by = random.value();
        state.regs[index as usize] = by;
        state.regs[base as usize] = want.wrapping_sub(disp).wrapping_sub(by << scale);
        code.extend([mode << 6 | reg << 3 | 4, scale << 6 | index << 3 | base]);
    }
    code.extend(disp_bytes);
}

fn show(state: &Context) -> String {
    let xmm: Vec<u128> = (0..8).map(|n| state.fx.xmm(n)).collect();
    let mut text = format!("{:08x?} efl {:x} mxcsr {:x} ", state.regs, state.eflags, state.fx.mxcsr());
    text += &format!("xmm {xmm:032x?} x87 {:02x?}", &state.fx.0[..6]);
    for n in 0..8 {
        text += &format!(" st{n} {:02x?}", &state.fx.0[32 + 16 * n..][..10]);
    }
    text
}

struct Compare {
    guest: Guest,
    native: Native,
    random: Random,
    /// How many instructions had their operand from `use_device`.
    devices: u32,
}

impl Compare {
    fn new() -> Self {
        let mut compare = Self { guest: Guest::new(), native: Native::new(), random: Random(0x1234_5678_9ABC_DEF1), devices: 0 };
        let data: Vec<u8> = (0..0x10000 / 4).flat_map(|_| compare.random.next().to_le_bytes()).collect();
        compare.guest.write(DATA, &data);
        compare.native.write(DATA, &data);
        compare
    }

    fn state(&mut self) -> Context {
        let mut state = Context::new(CODE, 0);
        for reg in &mut state.regs {
            *reg = self.random.value();
        }
        state.regs[4] = STACK + 4 * self.random.below(16);
        state.eflags = 0x202 | self.random.next() & STATUS;
        state
    }

    /// Where the operand of `modrm` lies, if in memory.
    fn address(&self, modrm: &[u8], state: &Context) -> Option<u32> {
        if modrm.is_empty() || modrm[0] >= 0xC0 {
            return None;
        }
        let (mode, rm) = (modrm[0] >> 6, modrm[0] & 7);
        let (mut rest, mut base, mut index) = (&modrm[1..], rm, 0);
        if rm == 4 {
            let sib = rest[0];
            (rest, base) = (&rest[1..], sib & 7);
            if sib >> 3 & 7 != 4 {
                index = state.regs[(sib >> 3 & 7) as usize] << (sib >> 6);
            }
        }
        let long = |rest: &[u8]| u32::from_le_bytes(rest[..4].try_into().unwrap());
        let base_value = state.regs[base as usize];
        let sum = match mode {
            0 if base == 5 => long(rest),
            0 => base_value,
            1 => base_value.wrapping_add(rest[0] as i8 as u32),
            _ => base_value.wrapping_add(long(rest)),
        };
        Some(sum.wrapping_add(index))
    }

    fn check(&mut self, code: &[u8], state: Context, open: u32) {
        // The memory both start with is what the last instruction left, and a little new.
        for _ in 0..4 {
            let at = pointer(&mut self.random);
            let value = self.random.next().to_le_bytes();
            self.guest.write(at, &value);
            self.native.write(at, &value);
        }

        let mut native = state;
        self.native.run(code, &mut native);

        self.guest.frame().load(&state);
        // Every other time, the first instruction finds its operand at a device.
        if self.random.below(2) == 0 {
            self.guest.write(CODE, code);
            self.guest.frame().set_eip(CODE);
            let memory = self.guest.base;
            let mut device = |at: u32, len: u8, store: bool, value: &mut u32| unsafe {
                let (at, value) = (memory.add(at as usize), (value as *mut u32).cast::<u8>());
                let (from, to) = if store { (value, at) } else { (at, value) };
                std::ptr::copy_nonoverlapping(from, to, len as usize);
                Access::Done
            };
            let can = self.guest.cpu.can_use_device(CODE);
            let done = unsafe { self.guest.cpu.use_device(&mut device) };
            assert_eq!(can, done, "{code:02x?}");
            self.devices += done as u32;
        }
        self.guest.run_on(code);
        let mut guest = self.guest.frame().save();
        for state in [&mut guest, &mut native] {
            state.eflags &= !open;
            // The address and the opcode of the last x87 instruction, and what 32-bit mode does not
            // know.
            state.fx.0[6..24].fill(0);
            state.fx.0[28..32].fill(0);
            state.fx.0[288..].fill(0);
        }
        assert!(
            (guest.regs, guest.eflags, guest.fx.0) == (native.regs, native.eflags, native.fx.0),
            "{code:02x?}\n  from {}\n guest {}\nnative {}",
            show(&state),
            show(&guest),
            show(&native)
        );
        let at = (DATA - CODE) as usize;
        let (guest, native) = (&self.guest.memory()[at..], &self.native.memory()[at..]);
        assert!(guest == native, "{code:02x?} from {}: memory", show(&state));
    }
}

fn instructions(compare: &mut Compare) {
    for form in forms() {
        for round in 0..200 {
            let op16 = form.op16 && round % 3 == 0;
            let addr16 = form.op == [0x8D] && round % 5 == 0;
            let mut state = compare.state();
            let mut code = Vec::new();
            let random = &mut compare.random;
            if op16 {
                code.push(0x66);
            }
            if addr16 {
                code.push(0x67);
            }
            if form.lock {
                code.push(0xF0);
            }
            code.extend(form.op);
            if form.modrm != Modrm::No {
                operand(random, form, addr16, &mut state, &mut code);
            }
            match form.op {
                // LEAVE and XLAT have their address in a register.
                [0xC9] => state.regs[5] = pointer(random),
                [0xD7] => state.regs[3] = pointer(random),
                _ => {}
            }
            let mut imm = random.value().to_le_bytes();
            if form.small_count {
                imm[0] %= 16;
                state.regs[1] = state.regs[1] & !0xFF | random.below(16);
                // The count's register is not the address as well.
                if form.imm == 0 && code_uses_ecx(&code, &form) {
                    continue;
                }
            }
            if form.op == [0xD4] {
                imm[0] = imm[0].max(1);
            }
            let len = if form.imm == 4 && op16 { 2 } else { form.imm };
            code.extend(&imm[..len as usize]);
            compare.check(&code, state, form.open);
        }
    }
}

fn code_uses_ecx(code: &[u8], form: &Form) -> bool {
    let at = code.len() - code.iter().rev().position(|b| Some(b) == form.op.last()).unwrap();
    let Some(&modrm) = code.get(at) else { return true };
    if modrm >> 6 == 3 {
        return false;
    }
    match (modrm & 7, code.get(at + 1)) {
        (4, Some(sib)) => sib & 7 == 1 || sib >> 3 & 7 == 1,
        (rm, _) => rm == 1,
    }
}

fn strings(compare: &mut Compare) {
    for op in [0xA4, 0xA5, 0xA6, 0xA7, 0xAA, 0xAB, 0xAC, 0xAD, 0xAE, 0xAF] {
        for round in 0..300 {
            let mut state = compare.state();
            state.regs[6] = pointer(&mut compare.random);
            state.regs[7] = pointer(&mut compare.random);
            state.regs[1] = compare.random.below(200);
            if round % 4 == 0 {
                state.eflags |= DF;
            }
            let mut code = Vec::new();
            match compare.random.below(3) {
                0 => {}
                1 => code.push(0xF2),
                _ => code.push(0xF3),
            }
            if round % 3 == 0 {
                code.push(0x66);
            }
            code.push(op);
            compare.check(&code, state, 0);
        }
    }
}

/// Divisions whose result fits.
fn divisions(compare: &mut Compare) {
    for round in 0..4000 {
        let mut state = compare.state();
        let signed = round % 2 == 0;
        let ext = if signed { 7 } else { 6 };
        let divisor = compare.random.value().max(1);
        let quotient = compare.random.value();
        let code: &[u8] = match round / 2 % 3 {
            0 => {
                let [d, q] = [divisor as u8 & 0x7F | 1, quotient as u8 & 0x7F];
                state.regs[0] = d as u32 * q as u32;
                state.regs[1] = d as u32;
                &[0xF6, 0xC1 | ext << 3]
            }
            1 => {
                let [d, q] = [divisor & 0x7FFF | 1, quotient & 0x7FFF];
                let product = d * q;
                state.regs[0] = product & 0xFFFF;
                state.regs[2] = product >> 16;
                state.regs[1] = d;
                &[0x66, 0xF7, 0xC1 | ext << 3]
            }
            _ => {
                let [d, q] = [divisor & 0x7FFF_FFFF | 1, quotient & 0x7FFF_FFFF].map(u64::from);
                let product = d * q;
                state.regs[0] = product as u32;
                state.regs[2] = (product >> 32) as u32;
                state.regs[1] = d as u32;
                &[0xF7, 0xC1 | ext << 3]
            }
        };
        compare.check(code, state, STATUS);
    }
}

/// Short programs that go back and forth.
fn programs(compare: &mut Compare) {
    // With the flags that the manual leaves open at the end.
    let programs: [(&[u8], u32); 6] = [
        // Counts bits: xor edx,edx; l: shr eax,1; adc edx,0; test eax,eax; jne l
        (&[0x31, 0xD2, 0xD1, 0xE8, 0x83, 0xD2, 0x00, 0x85, 0xC0, 0x75, 0xF7], 0),
        // and ecx,31; inc ecx; l: add eax,ecx; rol eax,3; loop l. The cores of one hybrid processor
        // differ in OF after a rotation by more than one.
        (&[0x83, 0xE1, 0x1F, 0x41, 0x01, 0xC8, 0xC1, 0xC0, 0x03, 0xE2, 0xF9], OF),
        // and ecx,3; jecxz +2; mov al,1; cmp al,2; sete dl
        (&[0x83, 0xE1, 0x03, 0xE3, 0x02, 0xB0, 0x01, 0x3C, 0x02, 0x0F, 0x94, 0xC2], 0),
        // push 5; call f; jmp end; f: mov eax,[esp+4]; lea eax,[eax+eax*2]; ret 4; end:
        (&[0x6A, 5, 0xE8, 2, 0, 0, 0, 0xEB, 10, 0x8B, 0x44, 0x24, 4, 0x8D, 0x04, 0x40, 0xC2, 4, 0], 0),
        // enter 16,0; mov [ebp-4],eax; mov ecx,[ebp-4]; leave
        (&[0xC8, 16, 0, 0, 0x89, 0x45, 0xFC, 0x8B, 0x4D, 0xFC, 0xC9], 0),
        // pushfd; pop eax; xor eax,0x8D5; push eax; popfd; sbb ecx,ecx
        (&[0x9C, 0x58, 0x35, 0xD5, 0x08, 0, 0, 0x50, 0x9D, 0x19, 0xC9], 0),
    ];
    for (code, open) in programs {
        for _ in 0..200 {
            let state = compare.state();
            compare.check(code, state, open);
        }
    }
}

/// Numbers of the kinds that matter, as `f32`.
fn float(random: &mut Random) -> f32 {
    match random.below(12) {
        0 => 0.0,
        1 => -0.0,
        2 => f32::INFINITY,
        3 => f32::NAN,
        4 => f32::from_bits(random.below(0x80_0000)),
        5 => f32::from_bits(random.next()),
        6 => random.next() as i32 as f32,
        _ => (random.next() as i32 as f32) / 65536.0,
    }
}

fn floating_point(compare: &mut Compare) {
    let mmx = (0x60..=0x6B).chain([0x6E, 0x6F, 0x74, 0x75, 0x76, 0x7E, 0x7F]);
    let mmx = mmx.chain((0xD1..=0xFE).filter(|op| ![0xD4, 0xD6, 0xE6, 0xF0, 0xF4, 0xF7, 0xFB].contains(op)));
    let mut all: Vec<Form> = mmx.map(two).collect();
    all.extend([0xD7, 0x50].map(two));
    all.extend([two(0x70).imm(1), two(0xC2).imm(1), two(0xC4).imm(1), two(0xC5).imm(1), two(0xC6).imm(1)]);
    for op in 0x71..=0x73 {
        all.extend([2, 4, 6].into_iter().filter(|&ext| (op, ext) != (0x73, 4)).map(|ext| two(op).ext(ext).imm(1)));
    }
    all.extend((0x10..=0x17).chain(0x28..=0x2F).chain(0x51..=0x59).chain(0x5C..=0x5F).map(two));
    all.extend([two(0xAE).ext(2).modrm(Modrm::MemOnly), two(0xAE).ext(3).modrm(Modrm::MemOnly)]);
    all.push(two(0x77).plain());
    for op in 0xD8..=0xDF {
        all.extend((0..8).map(|ext| one(op).ext(ext)));
    }
    let scalar = [0x10, 0x11, 0x2A, 0x2C, 0x2D, 0x51, 0x52, 0x53, 0x58, 0x59, 0x5C, 0x5D, 0x5E, 0x5F, 0xC2];
    for form in all {
        let op = form.op[form.op.len() - 1];
        let x87 = form.op.len() == 1;
        // Some have only one kind of operand.
        let to_register = !x87 && matches!(op, 0x50 | 0x71..=0x73 | 0xC5 | 0xD7);
        let to_memory = !x87 && matches!(op, 0x13 | 0x17 | 0x2B | 0xE7);
        for prefix in [&[][..], &[0xF3]] {
            if !prefix.is_empty() && (x87 || !scalar.contains(&op)) {
                continue;
            }
            for _ in 0..200 {
                let mut state = compare.state();
                let random = &mut compare.random;
                for n in 0..8 {
                    let floats: [u32; 4] = std::array::from_fn(|_| float(random).to_bits());
                    state.fx.set_xmm(n, floats.iter().fold(0, |all, &float| all << 32 | float as u128));
                }
                if form.op != [0x0F, 0xAE] {
                    // Rounding.
                    state.fx.set_mxcsr(0x1F80 | random.below(4) << 13);
                }
                fill_x87(random, &mut state, x87);
                let mut code = prefix.to_vec();
                code.extend(form.op);
                if to_register {
                    let reg = form.ext.unwrap_or(random.below(8) as u8);
                    code.push(0xC0 | reg << 3 | random.below(8) as u8);
                } else if form.modrm != Modrm::No {
                    let form = if to_memory { form.modrm(Modrm::MemOnly) } else { form };
                    operand(random, form, false, &mut state, &mut code);
                }
                if form.imm == 1 {
                    code.push(random.byte() & if op == 0xC2 { 7 } else { 0xFF });
                }
                if skipped(&form, &code, prefix.len(), x87) {
                    continue;
                }
                // Where the packed instructions want 16 bytes, the address has to fit.
                let Some(at) = compare.address(&code[prefix.len() + form.op.len()..], &state) else {
                    compare.check(&code, state, 0);
                    continue;
                };
                if form.op == [0x0F, 0xAE] {
                    let value = (compare.random.below(4) << 13 | 0x1F80 | compare.random.below(64)).to_le_bytes();
                    compare.guest.write(at, &value);
                    compare.native.write(at, &value);
                } else if at % 16 != 0 && !x87 && prefix.is_empty() {
                    continue;
                } else {
                    let floats: Vec<u8> = (0..4).flat_map(|_| float(&mut compare.random).to_le_bytes()).collect();
                    compare.guest.write(at, &floats);
                    compare.native.write(at, &floats);
                }
                compare.check(&code, state, 0);
            }
        }
    }
    // movq mm1,mm2 and a mask: maskmovq mm1,mm2
    for _ in 0..200 {
        let mut state = compare.state();
        fill_x87(&mut compare.random, &mut state, false);
        state.regs[7] = pointer(&mut compare.random);
        compare.check(&[0x0F, 0xF7, 0xCA], state, 0);
    }
    // fldcw [ebx]; fld dword [ebx+4]; fld qword [ebx+8]; fdivp; fsincos; fpatan; f2xm1; fstp tbyte [ebx+16]
    let code = [
        0xD9, 0x2B, 0xD9, 0x43, 4, 0xDD, 0x43, 8, 0xDE, 0xF9, 0xD9, 0xFB, 0xD9, 0xF3, 0xD9, 0xF0, 0xDB, 0x7B, 16,
    ];
    for _ in 0..500 {
        let mut state = compare.state();
        let at = DATA + 0x2000;
        state.regs[3] = at;
        let random = &mut compare.random;
        let mut data = (0x7F | random.below(4) << 8 | random.below(4) << 10).to_le_bytes().to_vec();
        data.extend(float(random).to_le_bytes());
        data.extend((float(random) as f64 * 1.1).to_le_bytes());
        compare.guest.write(at, &data);
        compare.native.write(at, &data);
        compare.check(&code, state, 0);
    }
}

/// The x87 with a few numbers, or for MMX with all registers used.
fn fill_x87(random: &mut Random, state: &mut Context, x87: bool) {
    let image = &mut state.fx.0;
    let used = if x87 { random.below(9) } else { 8 };
    let control = 0x7F | random.below(4) << 8 | random.below(4) << 10;
    image[..2].copy_from_slice(&(control as u16).to_le_bytes());
    let top = if x87 { (8 - used) & 7 } else { 0 };
    image[2..4].copy_from_slice(&((top << 11) as u16).to_le_bytes());
    image[4] = (0xFFu32 << (8 - used)) as u8;
    for n in 0..used as usize {
        let float = float(random);
        // As the processor would load it.
        let mut value = [0u8; 10];
        unsafe {
            std::arch::asm!("fld dword ptr [{}]", "fstp tbyte ptr [{}]", in(reg) &float, in(reg) &mut value,
                out("st(0)") _, out("st(1)") _, out("st(2)") _, out("st(3)") _,
                out("st(4)") _, out("st(5)") _, out("st(6)") _, out("st(7)") _);
        }
        if !x87 {
            value[..8].copy_from_slice(&(random.next() as u64 | (random.next() as u64) << 32).to_le_bytes());
            value[8..].fill(0xFF);
        }
        image[32 + 16 * n..][..10].copy_from_slice(&value);
    }
}

/// Encodings that are no instruction, or that store where the last instruction was.
fn skipped(form: &Form, code: &[u8], prefix: usize, x87: bool) -> bool {
    let modrm = code.get(prefix + form.op.len()).copied().unwrap_or(0xC0);
    let (memory, reg) = (modrm < 0xC0, modrm >> 3 & 7);
    if !x87 {
        // MOVHLPS and MOVLHPS are among the registers of MOVLPS and MOVHPS.
        return false;
    }
    match (form.op[0], memory) {
        (0xD9, true) => matches!(reg, 1 | 4 | 6),
        (0xDB, true) => matches!(reg, 4 | 6),
        (0xDD, true) => matches!(reg, 4..=6),
        (0xD9, false) => matches!(modrm, 0xD1..=0xDF | 0xE2 | 0xE3 | 0xE6 | 0xE7 | 0xEF),
        (0xDA, false) => modrm >= 0xE0 && modrm != 0xE9,
        (0xDB, false) => matches!(modrm, 0xE0 | 0xE1 | 0xE4..=0xE7 | 0xF8..),
        (0xDC, false) => matches!(reg, 2 | 3),
        (0xDD, false) => matches!(reg, 1 | 6 | 7),
        (0xDE, false) => reg == 2 || reg == 3 && modrm != 0xD9,
        (0xDF, false) => reg < 4 || modrm > 0xE0 && reg == 4 || reg == 7,
        _ => false,
    }
}

/// One test, because the processor's own run needs its memory at a fixed address.
#[test]
fn like_the_processor() {
    let mut compare = Compare::new();
    instructions(&mut compare);
    strings(&mut compare);
    divisions(&mut compare);
    programs(&mut compare);
    floating_point(&mut compare);
    assert!(compare.devices > 10_000, "only {}", compare.devices);
}
