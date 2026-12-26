//! What a kernel around the guest relies on: system operations, hooks, interrupts, changed code.

mod common;

use common::*;
use x86_jit::{Access, Context, SysOp, EAX, EBX, ECX, EDI, EDX, ESI, ESP};

#[test]
fn system_operations_stop_at_the_instruction() {
    let mut guest = Guest::new();
    guest.calls.on_call = Some(Box::new(|frame, op, len| {
        if op == SysOp::In {
            assert_eq!(frame.gpr(EDX), 0x8000);
            frame.set_gpr(EAX, 0x1234);
        }
        frame.set_eip(frame.eip() + len);
        true
    }));
    // mov edx,8000h; in eax,dx; int 3Fh; mov ebx,eax; cpuid; mov cr0,eax; cli
    guest.run(&[
        0xBA, 0, 0x80, 0, 0, 0xED, 0xCD, 0x3F, 0x89, 0xC3, 0x0F, 0xA2, 0x0F, 0x22, 0xC0, 0xFA,
    ]);
    let seen = [
        (SysOp::In, CODE + 5, 1),
        (SysOp::Int, CODE + 6, 2),
        (SysOp::Cpuid, CODE + 10, 2),
        (SysOp::MovCr, CODE + 12, 3),
        (SysOp::Cli, CODE + 15, 1),
    ];
    assert_eq!(guest.calls.seen, seen);
    assert_eq!(guest.frame().gpr(EBX), 0x1234);
    // HLT ends the run and stays where it is.
    assert_eq!(guest.frame().eip(), CODE + 16);
}

#[test]
fn an_operation_nobody_takes_ends_the_run() {
    let mut guest = Guest::new();
    // nop; iretd
    guest.write(CODE, &[0x90, 0xCF]);
    guest.frame().set_eip(CODE);
    let unhandled = unsafe { guest.cpu.run() }.unwrap_err();
    assert_eq!((unhandled.op, unhandled.eip), (SysOp::Other, CODE + 1));
}

#[test]
fn hooks() {
    let mut guest = Guest::new();
    // inc eax; inc eax; inc eax, with a hook on the second, reached from the first
    guest.calls.hooks = vec![CODE + 1];
    let mut times = 0;
    guest.calls.on_call = Some(Box::new(move |frame, op, len| {
        assert_eq!((op, len, frame.eip()), (SysOp::Hook, 0, CODE + 1));
        times += 1;
        match times {
            1 => frame.set_eip(CODE),
            2 => frame.bypass_hook(),
            _ => frame.set_eip(CODE + 2),
        }
        true
    }));
    guest.run(&[0x40, 0x40, 0x40]);
    assert_eq!(guest.frame().gpr(EAX), 4);
    guest.frame().set_gpr(EAX, 0);
    guest.frame().set_eip(CODE);
    unsafe { guest.cpu.run() }.unwrap();
    // The bypass was for once.
    assert_eq!(guest.frame().gpr(EAX), 2);
    assert_eq!(guest.calls.seen.len(), 3);
}

#[test]
fn an_interrupt_ends_an_endless_loop() {
    let mut guest = Guest::new();
    guest.calls.on_call = Some(Box::new(|frame, op, len| {
        assert_eq!((op, len, frame.eip()), (SysOp::Interrupt, 0, CODE + 3));
        assert_eq!(frame.eflags(), 0x247);
        assert_eq!([ECX, EDX, EBX].map(|reg| frame.gpr(reg)), [0x8765_4321, 0x1234_5678, 0xFEDC_BA98]);
        frame.clear_interrupt();
        frame.set_eip(CODE + 5);
        true
    }));
    let interrupter = guest.cpu.interrupter();
    let other = std::thread::spawn(move || {
        std::thread::sleep(std::time::Duration::from_millis(50));
        unsafe { interrupter.request() }
    });
    for (reg, value) in [(ECX, 0x8765_4321), (EDX, 0x1234_5678), (EBX, 0xFEDC_BA98)] {
        guest.frame().set_gpr(reg, value);
    }
    // xor eax,eax; stc; l: jmp l; mov cl,7
    guest.run(&[0x31, 0xC0, 0xF9, 0xEB, 0xFE, 0xB1, 7]);
    other.join().unwrap();
    assert_eq!(guest.frame().gpr(ECX), 0x8765_4307);
}

#[test]
fn the_guest_sees_its_own_interrupt_flag() {
    let mut guest = Guest::new();
    guest.frame().set_gpr(ESP, STACK);
    guest.frame().set_eflags(0x246);
    guest.frame().set_interrupts_enabled(false);
    // pushfd; pop eax; push 202h; popfd; pushfd; pop ebx
    let code = [0x9C, 0x58, 0x68, 2, 2, 0, 0, 0x9D, 0x9C, 0x5B];
    guest.run(&code);
    assert_eq!((guest.frame().gpr(EAX), guest.frame().gpr(EBX)), (0x46, 0x202));
    assert!(guest.frame().interrupts_enabled());
    // push 1; popfd; nothing of TF and AC (40100h) reaches the processor
    guest.run(&[0x68, 1, 1, 4, 0, 0x9D]);
    assert_eq!(guest.frame().eflags(), 3);
}

#[test]
fn fs_is_where_the_kernel_put_it() {
    let mut guest = Guest::new();
    guest.write(FS + 0x28, &0xCAFEu32.to_le_bytes());
    guest.frame().set_gpr(ECX, 0x20);
    // mov eax,fs:[28h]; mov edx,fs:[ecx+8]; mov fs:[ecx*2],ecx
    guest.run(&[
        0x64, 0xA1, 0x28, 0, 0, 0, 0x64, 0x8B, 0x51, 8, 0x64, 0x89, 0x0C, 0x4D, 0, 0, 0, 0,
    ]);
    assert_eq!((guest.frame().gpr(EAX), guest.frame().gpr(EDX)), (0xCAFE, 0xCAFE));
    assert_eq!(guest.read(FS + 0x40), 0x20);
}

#[test]
fn changed_code_is_translated_again() {
    let mut guest = Guest::new();
    let function = CODE + 0x1800;
    guest.frame().set_gpr(ESP, STACK);
    guest.write(function, &[0xB8, 1, 0, 0, 0, 0xC3]);
    // mov ecx,function; call ecx; mov ebx,eax; call function
    let mut code = vec![0xB9];
    code.extend(function.to_le_bytes());
    code.extend([0xFF, 0xD1, 0x89, 0xC3, 0xE8]);
    code.extend((function - (CODE + 14)).to_le_bytes());
    guest.run(&code);
    // The calls are linked now, one directly and one by the table.
    for value in 2..5 {
        guest.write(function + 1, &[value]);
        guest.frame().set_eip(CODE);
        unsafe { guest.cpu.run() }.unwrap();
        let value = value as u32;
        assert_eq!((guest.frame().gpr(EAX), guest.frame().gpr(EBX)), (value, value));
    }
    // What a system operation changes further on in the same program.
    let base = guest.base as usize;
    let cpu = &raw const guest.cpu as usize;
    guest.calls.on_call = Some(Box::new(move |frame, _, len| {
        unsafe {
            *((base + function as usize + 1) as *mut u8) = 9;
            (*(cpu as *const x86_jit::Cpu)).invalidate(0, u32::MAX);
        }
        frame.set_eip(frame.eip() + len);
        true
    }));
    let mut code = vec![0xFA, 0xE8];
    code.extend((function - (CODE + 6)).to_le_bytes());
    guest.run(&code);
    assert_eq!(guest.frame().gpr(EAX), 9);
}

#[test]
fn code_may_end_at_the_end_of_memory() {
    let mut guest = Guest::new();
    // The next page is not there.
    let last = CODE + LEN as u32 - 2;
    guest.write(last, &[0x40, HLT]);
    guest.frame().set_eip(last);
    unsafe { guest.cpu.run() }.unwrap();
    assert_eq!(guest.frame().gpr(EAX), 1);
}

/// More blocks than fit: everything is thrown away in between.
#[test]
fn the_code_buffer_fills_up() {
    let mut guest = Guest::new();
    // inc eax and 100 times jo, which is never taken but needs a way out each
    let mut code = vec![0x40];
    for n in 0..100 {
        code.extend([0x70, n]);
    }
    code.push(HLT);
    guest.write(CODE, &code);
    let rounds = 64 * 1024 * 1024 / (100 * 30) * 11 / 10;
    for _ in 0..rounds {
        guest.cpu.invalidate(CODE, 1);
        guest.frame().set_eip(CODE);
        unsafe { guest.cpu.run() }.unwrap();
    }
    assert_eq!(guest.frame().gpr(EAX), rounds);
}

/// Runs `code` up to its fault and returns the registers there. The guest goes on at the HLT.
fn fault(guest: &mut Guest, code: &[u8]) -> ([u32; 8], u32, u32) {
    let cpu = &raw const guest.cpu;
    let seen = std::rc::Rc::new(std::cell::Cell::new(None));
    let set = seen.clone();
    let hlt = CODE + code.len() as u32;
    on_fault(Box::new(move |context| unsafe {
        let Some(frame) = (*cpu).fault_frame(context) else { return false };
        let frame = &mut *frame;
        let regs = std::array::from_fn(|n| frame.gpr(n as u8));
        assert_eq!(set.replace(Some((regs, frame.eip(), frame.eflags()))), None);
        frame.set_gpr(EAX, 0x600D);
        frame.set_eip(hlt);
        (*cpu).fault_resume(context);
        true
    }));
    guest.run(code);
    assert_eq!(guest.frame().gpr(EAX), 0x600D);
    assert_eq!(guest.frame().eip(), hlt);
    seen.take().expect("a fault")
}

#[test]
fn a_fault_shows_the_guest_as_it_was() {
    const NOWHERE: u32 = 0x4000_0000;
    let nowhere = NOWHERE.to_le_bytes();
    let regs = [0x1111_1234, 0x2222_5678, 0x3333_9ABC, NOWHERE, STACK, 0x5555, DATA, NOWHERE - 8];
    let mut guest = Guest::new();
    let mut check = |before: &[u8], code: &[u8], want: [u32; 8]| {
        for (n, reg) in regs.into_iter().enumerate() {
            guest.frame().set_gpr(n as u8, reg);
        }
        guest.frame().set_eflags(0x202);
        let (seen, eip, eflags) = fault(&mut guest, &[before, code].concat());
        assert_eq!((seen, eip), (want, CODE + before.len() as u32), "{code:02x?}: {seen:x?}");
        // The guest's flags, STC being the last before.
        assert_eq!(eflags, 0x203, "{code:02x?}");
    };
    let mut inc_stc = regs;
    inc_stc[1] += 1;
    // inc ecx; stc; mov eax,[ebx]
    check(&[0x41, 0xF9], &[0x8B, 0x03], inc_stc);
    // add [40000000h],eax; mov ah,[ebx]; adc [ebx+eax],ch; push [ebx]; pop [ebx]; call [ebx]
    check(&[0xF9], &[&[0x01, 0x05], &nowhere[..]].concat(), regs);
    check(&[0xF9], &[0x8A, 0x23], regs);
    check(&[0xF9], &[0x10, 0x2C, 0x03], regs);
    check(&[0xF9], &[0xFF, 0x33], regs);
    check(&[0xF9], &[0x8F, 0x03], regs);
    check(&[0xF9], &[0xFF, 0x13], regs);
    // movsb
    check(&[0xF9], &[0xA4], regs);
    // mov edi,esi; mov esi,ebx; stc; rep movsd
    let mut turned = regs;
    (turned[7], turned[6]) = (DATA, NOWHERE);
    check(&[0x89, 0xF7, 0x89, 0xDE, 0xF9], &[0xF3, 0xA5], turned);
    // jmp ebx: the guest is there already
    let (seen, eip, _) = fault(&mut guest, &[0xBB, 0, 0, 0, 0x40, 0xFF, 0xE3]);
    assert_eq!((seen[3], eip), (NOWHERE, NOWHERE));
}

#[test]
fn a_string_stops_where_memory_ends() {
    let mut guest = Guest::new();
    let end = CODE + LEN as u32;
    guest.frame().set_gpr(EAX, 0x77);
    guest.frame().set_gpr(ECX, 100);
    guest.frame().set_gpr(EDI, end - 10);
    // rep stosb
    let (regs, eip, _) = fault(&mut guest, &[0xF3, 0xAA]);
    assert_eq!((regs[1], regs[7], eip), (90, end, CODE));
    assert_eq!(guest.read(end - 4), 0x7777_7777);
}

#[test]
fn threads_have_their_own_registers() {
    let mut guest = Guest::new();
    guest.write(DATA, &1.5f32.to_le_bytes());
    guest.write(DATA + 4, &2.5f32.to_le_bytes());
    // Both threads: fadd dword [ebx]; addss xmm1,[ebx]; cli; fstp dword [ebx+8]; movss [ebx+12],xmm1
    let code = [
        0xD8, 0x03, 0xF3, 0x0F, 0x58, 0x0B, 0xFA, 0xD9, 0x5B, 8, 0xF3, 0x0F, 0x11, 0x4B, 12,
    ];
    let hlt = CODE + code.len() as u32;
    let mut threads = [DATA, DATA + 0x100].map(|data| {
        let mut context = Context::new(CODE, STACK);
        context.regs[EBX as usize] = data;
        context
    });
    guest.write(DATA + 0x100, &10f32.to_le_bytes());
    let mut now = 0;
    // 2.0 on both stacks to begin with: fld1; fadd st0,st0 by hand
    for context in &mut threads {
        context.fx.0[2..4].copy_from_slice(&(7u16 << 11).to_le_bytes());
        context.fx.0[4] = 0x80;
        context.fx.0[32..42].copy_from_slice(&[0, 0, 0, 0, 0, 0, 0, 0x80, 0, 0x40]);
    }
    threads[1].fx.0[40] = 1;
    guest.frame().load(&threads[0]);
    guest.calls.on_call = Some(Box::new(move |frame, op, len| {
        match op {
            // At the CLI of each: on with the other.
            SysOp::Cli => {
                frame.set_eip(frame.eip() + len);
                threads[now] = frame.save();
                now ^= 1;
                frame.load(&threads[now]);
            }
            // The first thread is done.
            SysOp::Sti => frame.load(&threads[now ^ 1]),
            _ => return false,
        }
        true
    }));
    guest.write(CODE, &code);
    guest.write(hlt, &[HLT]);
    unsafe { guest.cpu.run() }.unwrap();
    let value = |guest: &mut Guest, at| f32::from_bits(guest.read(at));
    // The first came back at its FSTP; the second waits behind its CLI.
    assert_eq!((value(&mut guest, DATA + 8), value(&mut guest, DATA + 12)), (3.5, 1.5));
    assert_eq!(guest.read(DATA + 0x108), 0);
    // An empty x87 again.
    assert_eq!(guest.frame().save().fx.0[4], 0);
}

#[test]
fn a_fault_shows_the_vector_registers() {
    let mut guest = Guest::new();
    guest.write(DATA, &[7; 16]);
    let cpu = &raw const guest.cpu;
    on_fault(Box::new(move |context| unsafe {
        let Some(frame) = (*cpu).fault_frame(context) else { return false };
        let state = (*frame).save();
        assert_eq!(state.fx.xmm(7), u128::from_le_bytes([7; 16]));
        assert_eq!(state.fx.mxcsr(), 0x3F80);
        (*frame).set_gpr(EBX, DATA);
        (*cpu).fault_resume(context);
        true
    }));
    guest.write(DATA + 0x20, &0x3F80u32.to_le_bytes());
    // mov ebx,40000000h; ldmxcsr [DATA+20h]; movups xmm7,[DATA]; movaps xmm6,[ebx]
    let mut code = vec![0xBB, 0, 0, 0, 0x40, 0x0F, 0xAE, 0x15];
    code.extend((DATA + 0x20).to_le_bytes());
    code.extend([0x0F, 0x10, 0x3D]);
    code.extend(DATA.to_le_bytes());
    code.extend([0x0F, 0x28, 0x33]);
    guest.run(&code);
    assert_eq!(guest.frame().save().fx.xmm(6), u128::from_le_bytes([7; 16]));
}

#[test]
fn time_passes_as_fast_as_on_the_console() {
    let mut guest = Guest::new();
    let time = |guest: &mut Guest| {
        guest.run(&[0x0F, 0x31]);
        (guest.frame().gpr(EDX) as u64) << 32 | guest.frame().gpr(EAX) as u64
    };
    let start = time(&mut guest);
    let host = std::time::Instant::now();
    std::thread::sleep(std::time::Duration::from_millis(100));
    let ticks = time(&mut guest) - start;
    let expected = host.elapsed().as_secs_f64() * 733_333_333.0;
    assert!((ticks as f64 / expected - 1.0).abs() < 0.05, "{ticks} and not {expected}");
}

#[test]
fn sidt() {
    let mut guest = Guest::new();
    // sidt [DATA+2]
    let mut code = vec![0x0F, 0x01, 0x0D];
    code.extend((DATA + 2).to_le_bytes());
    guest.run(&code);
    assert_eq!((guest.read(DATA), guest.read(DATA + 4)), (0x07FF_0000, 0x8003_4567));
}

#[test]
fn a_device_in_place_of_memory() {
    const REGISTER: u32 = 0xFD00_0000;
    let mut guest = Guest::new();
    let at = |guest: &mut Guest, code: &[u8], answer: Access| {
        guest.write(CODE, code);
        guest.frame().set_eip(CODE);
        let mut seen = Vec::new();
        let did = unsafe {
            guest.cpu.use_device(&mut |at, len, store, value| {
                if at < REGISTER {
                    return Access::Memory;
                }
                seen.push((at - REGISTER, len, store, *value));
                if store {
                    return answer;
                }
                *value = 0x4433_2211;
                Access::Done
            })
        };
        (did, guest.frame().eip() - CODE, seen)
    };

    // add [edi],ecx
    guest.frame().set_gpr(EDI, REGISTER + 8);
    guest.frame().set_gpr(ECX, 1);
    let flags = guest.frame().eflags();
    let seen = vec![(8, 4, false, 0), (8, 4, true, 0x4433_2212)];
    assert_eq!(at(&mut guest, &[0x01, 0x0F], Access::Again), (true, 0, seen.clone()));
    assert_eq!(guest.frame().eflags(), flags);
    assert_eq!(at(&mut guest, &[0x01, 0x0F], Access::Done), (true, 2, seen));

    // Without a device nothing changes: add [edi],ecx; push [edi]; rep stosd
    guest.frame().set_gpr(EDI, DATA);
    guest.frame().set_gpr(ESP, STACK);
    for code in [&[0x01, 0x0F][..], &[0xFF, 0x37], &[0xF3, 0xAB]] {
        assert_eq!(at(&mut guest, code, Access::Done), (false, 0, vec![]));
    }
    assert_eq!((guest.frame().gpr(ESP), guest.frame().gpr(ECX)), (STACK, 1));

    // From the device to memory: rep movsd
    guest.frame().set_gpr(ESI, REGISTER);
    guest.frame().set_gpr(ECX, 2);
    assert_eq!(at(&mut guest, &[0xF3, 0xA5], Access::Done).1, 2);
    assert_eq!((guest.read(DATA), guest.read(DATA + 4)), (0x4433_2211, 0x4433_2211));
    assert_eq!((guest.frame().gpr(ESI), guest.frame().gpr(EDI), guest.frame().gpr(ECX)), (REGISTER + 8, DATA + 8, 0));

    // To the device, which has no room: rep stosb
    guest.frame().set_gpr(EDI, REGISTER);
    guest.frame().set_gpr(ECX, 2);
    assert_eq!(at(&mut guest, &[0xF3, 0xAA], Access::Again).1, 0);
    assert_eq!((guest.frame().gpr(EDI), guest.frame().gpr(ECX)), (REGISTER, 2));

    // jmp [edi] and a register are not for a device.
    for code in [[0xFF, 0x27], [0x01, 0xC8]] {
        guest.write(CODE, &code);
        assert!(!guest.cpu.can_use_device(CODE));
    }
}
