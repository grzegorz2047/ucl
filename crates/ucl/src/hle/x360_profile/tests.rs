//! The parts that need no emulator: finding the functions, the account, and the calls into
//! translated code, with a small stand-in for the console's system.
use super::*;

const BASE: u32 = 0x815F_0000;

fn put32(b: &mut [u8], at: usize, v: u32) {
    b[at..at + 4].copy_from_slice(&v.to_be_bytes());
}

/// A guest module with an export table: function n is at offset 0x4000 + 16 n.
fn guest_module(count: u32) -> Vec<u8> {
    let mut image = vec![0u8; 0x4000 + 16 * (count as usize + 1)];
    put32(&mut image, 0x100, BASE >> 16);
    put32(&mut image, 0x104, count);
    put32(&mut image, 0x108, 1);
    for n in 1..=count {
        put32(&mut image, 0x10C + 4 * (n as usize - 1), 0x4000 + 16 * n);
    }
    image[0x4000 + 16 * 0x2BC..][..12].copy_from_slice(&SIGNIN_CODE);
    image
}

#[test]
fn finds_the_functions_by_their_numbers() {
    let mut image = guest_module(2890);
    let xam = xam_in(&image, BASE).unwrap();
    assert_eq!(xam.signin, BASE + 0x4000 + 16 * 0x2BC);
    assert_eq!(xam.create, BASE + 0x4000 + 16 * 0x230);
    // another base, the kernel (fewer functions), another sign-in function
    assert_eq!(xam_in(&image, BASE + 0x1_0000), None);
    assert_eq!(xam_in(&guest_module(931), BASE), None);
    image[0x4000 + 16 * 0x2BC] = 0;
    assert_eq!(xam_in(&image, BASE), None);
}

#[test]
fn finds_a_function_in_both_kinds_of_translation() {
    let module = |pairs: &[(u32, u32)]| {
        let mut m = vec![0u8; 0x1000];
        for (i, (guest, host)) in pairs.iter().enumerate() {
            m[0x400 + 8 * i..][..4].copy_from_slice(&guest.to_le_bytes());
            m[0x404 + 8 * i..][..4].copy_from_slice(&host.to_le_bytes());
        }
        m
    };
    // functions only, every instruction
    assert_eq!(host_offset(&module(&[(0x90, 0x20), (0x100, 0x50), (0x110, 0x70)]), 0x100, 0x110), Some(0x50));
    let each = [(0xFC, 0x40), (0x100, 0x50), (0x104, 0x58), (0x108, 0x60), (0x10C, 0x68), (0x110, 0x70)];
    assert_eq!(host_offset(&module(&each), 0x100, 0x110), Some(0x50));
    // no room for the jump, no such function, the next function is elsewhere
    assert_eq!(host_offset(&module(&[(0x90, 0x20), (0x100, 0x50), (0x110, 0x5D)]), 0x100, 0x110), None);
    assert_eq!(host_offset(&module(&[(0x90, 0x20), (0x110, 0x70)]), 0x100, 0x110), None);
    assert_eq!(host_offset(&module(&[(0x90, 0x20), (0x100, 0x50), (0x120, 0x70)]), 0x100, 0x110), None);
}

#[test]
fn the_name_is_one_the_console_takes() {
    assert_eq!(profile_name("Player1"), "Player1");
    assert_eq!(profile_name("111 Zoë_the 2nd of her name"), "Zothe 2nd of he");
    assert_eq!(profile_name("ABCDEFGHIJKLMN OP"), "ABCDEFGHIJKLMN");
    assert_eq!(profile_name("123"), "Player1");
    let account = account("Player1");
    assert_eq!(account[..8], [0; 8]);
    assert_eq!(account[8..22], *b"\0P\0l\0a\0y\0e\0r\x001");
    assert!(account[22..].iter().all(|b| *b == 0));
}

/// The stand-in: function numbers are guest addresses 4, 8, …
const FAKE: Xam = Xam { base: 0, signin: 4, signin_for: 8, list: 12, next: 16, create: 20, created: 24, logon: 28 };
const NEW_XUID: u64 = 0xE000_0470_F229_43BE;

thread_local! {
    static CALLS: std::cell::RefCell<Vec<(u32, Vec<u64>)>> = const { std::cell::RefCell::new(Vec::new()) };
    static PROFILES: std::cell::Cell<usize> = const { std::cell::Cell::new(0) };
}

macro_rules! translated {
    ($name:ident, $number:literal) => {
        #[unsafe(naked)]
        unsafe extern "system" fn $name() {
            core::arch::naked_asm!(
                "sub rsp, 0x28", "mov rcx, rbx", "mov rdx, r15", concat!("mov r8d, ", $number), "call {}",
                // what translated code does not keep
                "xor ebp, ebp", "xor r12d, r12d", "xor r13d, r13d", "xorps xmm6, xmm6", "xorps xmm15, xmm15",
                "add rsp, 0x28", "ret",
                sym system,
            )
        }
    };
}
translated!(signin_for, "8");
translated!(list, "12");
translated!(next, "16");
translated!(create, "20");
translated!(created, "24");
translated!(logon, "28");

unsafe extern "system" fn system(regs: *mut u64, memory: *mut u8, function: u32) {
    let arg = |n: usize| unsafe { *regs.byte_add(Guest::ARGS[n]) };
    let put = |at: u64, v: &[u8]| unsafe { std::ptr::copy_nonoverlapping(v.as_ptr(), memory.add(at as usize), v.len()) };
    let before = CALLS.with(|c| {
        c.borrow_mut().push((function, (0..8).map(arg).collect()));
        c.borrow().iter().filter(|c| c.0 == function).count()
    });
    let result = match function {
        8 => 77,
        12 => {
            put(arg(1), &0x1234u32.to_be_bytes());
            0
        }
        16 => {
            assert_eq!(arg(0), 0x1234);
            if before > PROFILES.get() {
                NO_MORE_FILES
            } else {
                put(arg(2), &(NEW_XUID + before as u64 - 1).to_be_bytes());
                0
            }
        }
        20 => {
            assert_eq!(*memory.add(arg(3) as usize + ACCOUNT_NAME + 1), b'P');
            put(arg(7), &0x5678u32.to_be_bytes());
            0
        }
        24 if before < 3 => PENDING,
        24 => {
            assert_eq!(arg(0), 0x5678);
            put(arg(1), &NEW_XUID.to_be_bytes());
            0
        }
        28 => {
            assert_eq!(memory.add(arg(0) as usize).cast::<u64>().read_unaligned(), NEW_XUID.to_be());
            0
        }
        _ => panic!("function {function}"),
    };
    *regs = result as u64;
}

/// One call of the sign-in function: what it called, its result.
fn sign_in(profiles: usize, answered: bool) -> (Vec<(u32, Vec<u64>)>, u64) {
    PROFILES.set(profiles);
    CALLS.take();
    let _ = XAM.set(FAKE);
    ANSWERED.store(answered, Ordering::Release);
    let table = [0usize, 0, signin_for as usize, list as usize, next as usize, create as usize, created as usize, logon as usize];
    let mut memory = vec![0xCCu8; 0x2000];
    // the guest's registers, 0x20 bytes of others before r3
    let mut regs = [0u64; 32];
    regs[0] = 0x8200_1234;
    regs[2] = table.as_ptr() as u64;
    regs[4] = 1;
    regs[5] = 0x1F00;
    regs[7] = 0x40;
    let host = Regs { r15: memory.as_mut_ptr() as u64, r14: 1, r13: 2, r12: 3, rdi: 4, rsi: 5, rbp: 6, rbx: unsafe { regs.as_mut_ptr().add(4) } as u64 };
    unsafe { signin(&host) };
    assert_eq!((regs[0], regs[5]), (0x8200_1234, 0x1F00), "the guest's return address and stack");
    assert!(memory[0x1F00..].iter().all(|b| *b == 0xCC), "the caller's stack");
    (CALLS.take(), regs[4])
}

#[test]
fn a_title_gets_a_profile_when_there_is_none() {
    let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
    let (calls, result) = sign_in(0, false);
    assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), [12, 16, 20, 24, 24, 24, 28]);
    assert_eq!((calls[2].1[0], calls[2].1[2]), (1, 0));
    assert_eq!(calls[6].1[1..3], [ADD_USER_OFFLINE, 0]);
    assert_eq!(result, 0);
    assert!(ANSWERED.load(Ordering::Acquire));
}

#[test]
fn the_only_profile_is_signed_in_without_a_question() {
    let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
    let (calls, result) = sign_in(1, false);
    // (the stand-in checks that it is the listed one)
    assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), [12, 16, 16, 28]);
    assert_eq!(calls[3].1[1..3], [ADD_USER_OFFLINE, 0]);
    assert_eq!(result, 0);
    assert!(ANSWERED.load(Ordering::Acquire));
}

#[test]
fn with_more_profiles_or_a_second_request_the_console_asks() {
    let _one = TEST.lock().unwrap_or_else(|e| e.into_inner());
    for (profiles, answered, expected) in [(2, false, &[12, 16, 16, 8][..]), (1, true, &[8]), (0, true, &[8])] {
        let (calls, result) = sign_in(profiles, answered);
        assert_eq!(calls.iter().map(|c| c.0).collect::<Vec<_>>(), expected);
        assert_eq!(calls.last().unwrap().1[..3], [255, 1, 0x40]);
        assert_eq!(result, 77);
    }
}

/// The tests share `ANSWERED`.
static TEST: std::sync::Mutex<()> = std::sync::Mutex::new(());
