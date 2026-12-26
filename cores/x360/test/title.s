# A title of our own for the Xbox 360: the whole default.xex, headers included, in assembly.
#
#   python3 title_test.py --make <folder>
#
# Neither encrypted nor compressed nor signed. It checks the processor and the kernel, says what it
# found through DbgPrint ("title: ...") and shows 60 frames of a picture drawn by the processor.
# With USER_MODE it also does what the .NET runtime of XNA titles does; Xenia translates all code of
# such a title in another way, so this is a second one.
        .machine "ppc64"
        .machine "altivec"
        .set BASE, 0x82000000
        .set PAGE, 0x10000              # of the memory from BASE on
        .ifdef USER_MODE
        .set TITLE, 0x55434C03
        .else
        .set TITLE, 0x55434C02
        .endif
        .set WIDTH, 1280
        .set HEIGHT, 720
        .set RING_WRITTEN, 0x7FC80714   # the GPU's register: up to where its commands are written

        .text
xex:
        .ascii "XEX2"
        .long 1                         # a title
        .long image - xex
        .long 0
        .long security - xex
        .long (options_end - options) / 8
options:
        .long 0x000003FF, file_format - xex
        .long 0x00010100, entry
        .long 0x00010201, BASE
        .long 0x000103FF, imports - xex
        .long 0x00020200, 0x40000       # stack
        .long 0x00040006, execution - xex
options_end:
file_format:
        .long 8
        .short 0, 0                     # no encryption, no compression
execution:
        .long 0, 0, 0, TITLE            # media, versions
        .byte 0, 0, 1, 1                # disc 1 of 1
        .long 0
imports:
        .long imports_end - imports
        .long imports_library - imports_names, 1
imports_names:
        .asciz "xboxkrnl.exe"
        .balign 4
imports_library:
        .long imports_end - imports_library
        .fill 20, 1, 0
        .long 0, 0x20000000, 0x20000000
        .short 0, (imports_end - imports_table) / 4
imports_table:
        .macro import_entries name, ordinal
        .long \name\()_import, \name
        .endm
        .macro import_descriptors name, ordinal
\name\()_import: .long \ordinal
        .endm
        .macro import_thunks name, ordinal
\name:  .long 0x01000000 | \ordinal      # the loader puts its own code here
        .long 0, 0, 0
        .endm
        .macro functions what
        \what DbgPrint, 0x03
        \what ExCreateThread, 0x0D
        \what HalReturnToFirmware, 0x28
        \what KeDelayExecutionThread, 0x5A
        \what KeSetTimerEx, 0xA7
        \what KeWaitForSingleObject, 0xB0
        \what MmAllocatePhysicalMemoryEx, 0xBA
        \what MmGetPhysicalAddress, 0xBE
        \what NtClose, 0xCF
        \what NtCreateFile, 0xD2
        \what NtReadFile, 0xF0
        \what NtResumeThread, 0xF5
        \what NtSuspendThread, 0xFC
        \what NtWaitForSingleObjectEx, 0xFD
        \what VdEnableRingBufferRPtrWriteBack, 0x1B6
        \what VdInitializeRingBuffer, 0x1C3
        \what VdSwap, 0x25B
        .ifdef USER_MODE
        \what KeCreateUserMode, 0x58
        \what KeEnterUserMode, 0x60
        \what KeLeaveUserMode, 0x7E
        \what KeSweepIcacheRange, 0xAB
        .endif
        .endm
        functions import_entries
        .long KeTimeStampBundle
imports_end:

        .balign 16
security:
        .long security_end - security
        .long image_end - image
        .fill 0x100, 1, 0               # no signature
        .long 0x174
        .long 0
        .long BASE
        .fill 0x14, 1, 0
        .long 1
        .fill 0x14 + 0x10 + 0x10, 1, 0
        .long 0                         # no exports
        .fill 0x14, 1, 0
        .long 0xFFFFFFFF, 0xFFFFFFFF    # everywhere, from everything
        .long 2
        .long 1 << 4 | 1                # a page of code
        .fill 0x14, 1, 0
        .long 1 << 4 | 2                # a page of data
        .fill 0x14, 1, 0
security_end:
        .org xex + PAGE                 # so that pages of the image are aligned here too

# The image starts as a PE file, whose numbers are the other way round.
        .macro short_le values:vararg
        .irp value, \values
        .byte (\value) & 0xFF, (\value) >> 8 & 0xFF
        .endr
        .endm
        .macro long_le values:vararg
        .irp value, \values
        .byte (\value) & 0xFF, (\value) >> 8 & 0xFF, (\value) >> 16 & 0xFF, (\value) >> 24 & 0xFF
        .endr
        .endm
image:
        .ascii "MZ"
        short_le 0x90                   # (Xenia knows an image it has read well by this)
        .org image + 0x3C
        long_le 0x40
        .ascii "PE\0\0"
        short_le 0x1F2, 1               # big-endian PowerPC, one section
        long_le 0, 0, 0
        short_le 0xE0, 0x102
optional:
        short_le 0x10B, 0
        long_le PAGE, PAGE, 0, 0x200, 0x200, PAGE, BASE, PAGE, 0x200
        short_le 0, 0, 0, 0, 0, 0
        long_le 0, 2 * PAGE, 0x200, 0
        short_le 14, 0                  # for the Xbox
        .org optional + 0xE0
        .ascii ".text\0\0\0"
        long_le PAGE - 0x200, 0x200, PAGE - 0x200, 0x200, 0, 0, 0, 0x60000020
        .org image + 0x200

        .macro la reg, symbol
        lis \reg, \symbol@h
        ori \reg, \reg, \symbol@l
        .endm
        # say <text>: the values are in r4 and up
        .macro say text
        la 3, 9f
        bl DbgPrint
        .pushsection .text, 1
9:      .asciz "title: \text\n"
        .popsection
        .endm

entry:
        mflr 12
        stw 12, -8(1)
        stwu 1, -0x100(1)
        la 31, data
        say "started"

        # 64-bit integers
        lis 4, 0x1234
        ori 4, 4, 0x5678
        sldi 4, 4, 32
        oris 4, 4, 0x9ABC
        ori 4, 4, 0xDEF1
        li 5, 0x7F
        mulhdu 5, 4, 5
        rldicl 4, 4, 8, 56
        say "integers %x (12), %x (9)"

        # the sum of 1/n^2 for n to 1000, in thousandths of thousandths
        lfd 1, zero - data(31)
        lfd 2, one - data(31)
        fmr 3, 2
        li 6, 1000
        mtctr 6
1:      fmul 4, 3, 3
        fdiv 4, 2, 4
        fadd 1, 1, 4
        fadd 3, 3, 2
        bdnz 1b
        lfd 2, million - data(31)
        fmul 1, 1, 2
        fctiw 1, 1
        stfd 1, 0x80(1)
        lwz 4, 0x84(1)
        say "float %d (1643935)"

        # vectors: a dot product
        la 6, vector
        lvx 1, 0, 6
        vxor 0, 0, 0
        vmaddfp 2, 1, 1, 0
        vsldoi 3, 2, 2, 8
        vaddfp 2, 2, 3
        vsldoi 3, 2, 2, 4
        vaddfp 2, 2, 3
        vctsxs 2, 2, 0
        addi 6, 1, 0x80
        stvx 2, 0, 6
        lwz 4, 0x80(1)
        say "vector %d (30)"

        # the first bytes of its own file
        addi 3, 31, file_handle - data
        lis 4, 0x8010                   # to read, waiting for it
        la 5, file_object
        addi 6, 31, file_status - data
        li 7, 0
        li 8, 0
        li 9, 1
        li 10, 1                        # one that exists
        li 11, 0x20
        stw 11, 0x54(1)
        bl NtCreateFile
        mr 30, 3
        lwz 3, file_handle - data(31)
        li 4, 0
        li 5, 0
        li 6, 0
        addi 7, 31, file_status - data
        addi 8, 31, scratch - data
        li 9, 4
        li 10, 0
        bl NtReadFile
        mr 29, 3
        lwz 3, file_handle - data(31)
        bl NtClose
        mr 4, 30
        mr 5, 29
        lwz 6, file_status + 4 - data(31)
        lwz 7, scratch - data(31)
        say "file %x (0), read %x (0), %d bytes (4), %x (58455832)"

        # a thread, and what it leaves behind
        addi 3, 31, thread_handle - data
        lis 4, 1
        li 5, 0
        li 6, 0
        la 7, thread
        li 8, 1234
        li 9, 0
        bl ExCreateThread
        mr 30, 3
        lwz 3, thread_handle - data(31)
        li 4, 1
        li 5, 0
        li 6, 0
        bl NtWaitForSingleObjectEx
        mr 5, 3
        mr 4, 30
        lwz 6, thread_got - data(31)
        say "thread %x (0), wait %x (0), it got %d (1234)"

        # a thread that suspends itself, which this one ends after 3 frames
        addi 3, 31, thread_handle - data
        lis 4, 1
        li 5, 0
        li 6, 0
        la 7, sleeper
        li 8, 4321
        li 9, 1                         # suspended, so that it finds its handle
        bl ExCreateThread
        lwz 3, thread_handle - data(31)
        li 4, 0
        bl NtResumeThread
        li 30, 3
1:      li 3, 1
        li 4, 0
        la 5, delay
        bl KeDelayExecutionThread
        addic. 30, 30, -1
        bne 1b
        lwz 29, thread_got - data(31)
        lwz 3, thread_handle - data(31)
        addi 4, 31, scratch - data
        bl NtResumeThread
        lwz 3, thread_handle - data(31)
        li 4, 1
        li 5, 0
        addi 6, 31, second - data
        bl NtWaitForSingleObjectEx
        mr 6, 3
        lwz 4, scratch - data(31)
        mr 5, 29
        lwz 7, thread_got - data(31)
        say "suspended %d (1), it got %d (1234), wait %x (0), now %d (4321)"

        # a timer in its own memory, and the routine that goes with it
        addi 3, 31, timer - data
        lis 4, -2                       # in 13 ms
        li 5, 0
        addi 6, 31, dpc - data
        bl KeSetTimerEx
        mr 30, 3
        addi 3, 31, timer - data
        li 4, 3
        li 5, 1
        li 6, 0
        addi 7, 31, second - data
        bl KeWaitForSingleObject
        mr 29, 3
        li 3, 1
        li 4, 0
        la 5, delay
        bl KeDelayExecutionThread
        mr 4, 30
        mr 5, 29
        lwz 6, dpc_got - data(31)
        lwz 7, timer + 4 - data(31)
        say "timer %d (0), wait %x (0), its routine got %d (5678), signal %d (0)"

        .ifdef USER_MODE
        # code in physical memory, which user mode has at other addresses and a stack beside
        li 3, 0
        li 4, 0
        bl KeCreateUserMode
        mr 26, 3
        li 3, 0
        lis 4, 1
        lis 5, 0x2000                   # pages of 64 KiB
        ori 5, 5, 4
        li 6, 0
        li 7, -1
        li 8, 0
        bl MmAllocatePhysicalMemoryEx
        mr 30, 3
        la 6, user_code - 4
        addi 7, 30, -4
        li 8, (user_code_end - user_code) / 4
        mtctr 8
1:      lwzu 9, 4(6)
        stwu 9, 4(7)
        bdnz 1b
        mr 3, 30
        li 4, user_code_end - user_code
        bl KeSweepIcacheRange
        subis 29, 30, 0x8000            # where user mode has it
        la 28, user_context
        addi 6, 29, 0x7F00
        stw 6, 0x24(28)                 # r1
        addi 6, 29, user_add - user_code
        stw 6, 0x14(28)                 # ctr
        mr 4, 29
        li 5, 5
        bl enter
        mr 25, 3
        # on from its second system call, as it left there
        addi 4, 29, user_on - user_code
        li 5, 200
        bl enter
        mr 24, 3
        # from the start again, with another first instruction
        lis 6, 0x3863
        ori 6, 6, 2                     # addi 3, 3, 2
        stw 6, 0(30)
        mr 3, 30
        li 4, user_code_end - user_code
        bl KeSweepIcacheRange
        mr 4, 29
        li 5, 5
        bl enter
        mr 7, 3
        mr 4, 26
        mr 5, 25
        mr 6, 24
        lwz 8, traps - data(31)
        say "user mode %x (0), left with %d (120), %d (201), %d (121) after %d (5) calls"
        .endif

        # the picture: red to the right, green downwards, blue in squares
        li 3, 0
        lis 4, (WIDTH * HEIGHT * 4 + 0xFFFF) >> 16
        li 5, 0x404                     # write combined
        li 6, 0
        li 7, -1
        lis 8, 1
        bl MmAllocatePhysicalMemoryEx
        stw 3, picture - data(31)
        mr 28, 3
        addi 6, 3, -4
        li 7, 0
2:      li 8, 0
3:      rlwinm 9, 8, 13, 8, 15          # (x / 8 & 0xFF) << 16
        rlwimi 9, 7, 6, 16, 23          # (y / 4 & 0xFF) << 8
        xor 10, 7, 8
        rlwimi 9, 10, 1, 24, 24         # (x ^ y) & 64
        oris 9, 9, 0xFF00
        stwu 9, 4(6)
        addi 8, 8, 1
        cmpwi 8, WIDTH
        blt 3b
        addi 7, 7, 1
        cmpwi 7, HEIGHT
        blt 2b
        mr 4, 28
        say "picture at %x"

        # its description for the GPU: 32 bits a pixel, in rows
        lwz 6, fetch + 4 - data(31)
        or 6, 6, 28
        stw 6, fetch + 4 - data(31)

        # the GPU's commands: a ring of 4 KiB, and behind it how far the GPU has read
        li 3, 0
        li 4, 0x2000
        li 5, 0x404
        li 6, 0
        li 7, -1
        li 8, 0x1000
        bl MmAllocatePhysicalMemoryEx
        mr 27, 3
        bl MmGetPhysicalAddress
        mr 23, 3
        li 4, 9
        bl VdInitializeRingBuffer
        addi 3, 23, 0x1000
        li 4, 6
        bl VdEnableRingBufferRPtrWriteBack

        lwz 26, KeTimeStampBundle - data(31)
        lwz 25, 0x10(26)
        li 24, 0
frame:  mulli 6, 24, 20 * WIDTH         # a white line more in every frame
        add 6, 6, 28
        addi 6, 6, -4
        li 7, WIDTH
        mtctr 7
        li 7, -1
4:      stwu 7, 4(6)
        bdnz 4b
        clrlwi 6, 24, 28
        slwi 6, 6, 8
        add 3, 27, 6
        la 4, fetch
        li 5, 0
        li 6, 0
        li 7, 0
        addi 8, 31, picture - data
        addi 9, 31, format - data
        addi 10, 31, colours - data
        addi 11, 31, width - data
        stw 11, 0x54(1)
        addi 11, 31, height - data
        stw 11, 0x5C(1)
        bl VdSwap
        sync
        addi 23, 24, 1
        clrlwi 23, 23, 28
        slwi 23, 23, 6
        lis 7, RING_WRITTEN@ha
        stw 23, RING_WRITTEN@l(7)
        eieio
5:      li 3, 1
        li 4, 0
        la 5, delay
        bl KeDelayExecutionThread
        lwz 6, 0x1000(27)
        cmpw 6, 23                      # until the GPU has shown it
        bne 5b
        addi 24, 24, 1
        cmpwi 24, 60
        blt frame
        lwz 4, 0x10(26)
        subf 4, 25, 4
        say "60 frames in %d ms (over 900)"

        li 3, 1                         # back to the dashboard
        bl HalReturnToFirmware
        trap

thread:                                 # (context)
        la 4, thread_got
        stw 3, 0(4)
        li 3, 0
        blr

sleeper:                                # (context)
        mflr 12
        stw 12, -8(1)
        stwu 1, -0x80(1)
        stw 3, 0x70(1)
        la 4, thread_handle
        lwz 3, 0(4)
        li 4, 0
        bl NtSuspendThread
        lwz 3, 0x70(1)
        la 4, thread_got
        stw 3, 0(4)
        li 3, 0
        addi 1, 1, 0x80
        lwz 12, -8(1)
        mtlr 12
        blr

timer_routine:                          # (dpc, context, the time)
        la 3, dpc_got
        stw 4, 0(3)
        blr

        .ifdef USER_MODE
enter:                                  # (, where, r3)
        stw 4, 0x08(28)
        stw 5, 0x34(28)
        mr 3, 28
        la 4, user_call
        li 5, 0
        li 6, 0
        b KeEnterUserMode

user_code:
        addi 3, 3, 1
        bl user_add
        bctrl                           # it again
        sc                              # adds 100
        addi 3, 3, 10
        sc                              # leaves
user_on: addi 3, 3, 1
        sc                              # leaves
user_add: addi 3, 3, 2
        blr
user_code_end:

user_call:                              # (0, the registers)
        la 6, traps
        lwz 7, 0(6)
        addi 7, 7, 1
        stw 7, 0(6)
        lwz 3, 0x6C(4)                  # r3
        cmpwi 3, 100
        blt 1f
        bl KeLeaveUserMode              # (which does not come back)
1:      addi 3, 3, 100
        stw 3, 0x6C(4)
        blr
        .endif

        .balign 16
        functions import_thunks

        .text 2                         # behind the texts
        .balign PAGE
data:
        functions import_descriptors
KeTimeStampBundle: .long 0xAD           # its address from the loader on
        .balign 16
vector: .float 1, 2, 3, 4
zero:   .double 0
one:    .double 1
million: .double 1000000
delay:  .quad -166667                   # a frame, in units of 100 ns
second: .quad -10000000
timer:  .byte 9, 0, 10, 0               # lets one waiter through each time
        .fill 0x24, 1, 0
dpc:    .short 19, 0
        .long 0, 0, timer_routine, 5678, 0, 0
dpc_got: .long 0
file_object: .long 0xFFFFFFFD, file_name, 0x40
file_name: .short file_name_end - file_path, file_name_end - file_path + 1
        .long file_path
file_path: .ascii "game:\\default.xex"
file_name_end: .byte 0
        .balign 4
fetch:  .long WIDTH / 32 << 22 | 2      # a texture
        .long 2 << 6 | 6                # 8 bits each, words the other way round
        .long (HEIGHT - 1) << 13 | WIDTH - 1
        .long (3 << 9 | 0 << 6 | 1 << 3 | 2) << 1 # red, green, blue, alpha are its 3rd, 2nd, 1st, 4th
        .long 0
        .long 1 << 9                    # flat
picture: .long 0
format: .long 6
colours: .long 0
width:  .long WIDTH
height: .long HEIGHT
file_handle: .long 0
file_status: .long 0, 0
thread_handle: .long 0
thread_got: .long 0
scratch: .long 0
        .ifdef USER_MODE
traps:  .long 0
        .balign 16
user_context: .fill 0xA40, 1, 0
        .endif
        .balign PAGE
image_end:
