# A title of our own for the first Xbox: the whole default.xbe, headers included, in assembly.
#
#   python3 title_test.py --make <folder>
#
# It checks the processor and the kernel, says what it found through DbgPrint ("title: ..."), draws a
# picture with the processor and shows 60 frames in which a white bar moves. Then the GPU clears another
# picture and draws a triangle, and the processor reads what came out.
        .intel_syntax noprefix
        .set BASE, 0x10000
        .set DEBUG_ENTRY, 0x94859D4B    # what a development kit's title has over its entry and imports
        .set DEBUG_THUNK, 0xEFB1F152
        .set WIDTH, 640
        .set HEIGHT, 480
        .set ONE, 0x3F800000
        .set GPU, 0xFD000000            # its registers

        .text
header:
        .ascii "XBEH"
        .fill 256, 1, 0                 # no signature
        .long BASE
        .long headers_end - header
        .long image_end - header
        .fill 1, 4, 0x178               # the size of this header
        .long 0
        .long certificate
        .long 1, sections               # one section
        .long 0                         # initialisation flags
        .long (entry - header + BASE) ^ DEBUG_ENTRY
        .long 0                         # no thread local storage
        .long 0x10000, 0x100000, 0x1000 # stack, heap
        .org header + 0x14C
        .long name_a, name_a, name_w
        .long (thunks - header + BASE) ^ DEBUG_THUNK
        .long 0, 0, certificate, 0, 0   # no library versions (their address is checked)
        .org header + 0x178

certificate:
        .long 0x1D0, 0
        .long 0x55434C01                # the title's number
        .word 'U', 'C', 'L', ' ', 't', 'e', 's', 't'
        .org certificate + 0x9C
        .long 0x400001FF, 0x80000007, 0xFFFFFFFF, 0, 1
        .org certificate + 0x1D0

sections:
        .long 0x7                       # writable, preloaded, executable
        .long code, image_end - code, code - header, image_end - code
        .long section_name, 0, references, references
        .fill 20, 1, 0
references: .long 0
section_name: .asciz ".text"
name_w: .word 'd', 0
name_a: .asciz "default.exe"
headers_end:
        .balign 0x1000

code:
thunks:                                 # filled in by the kernel
AvSetDisplayMode:             .long 0x80000000 + 3
DbgPrint:                     .long 0x80000000 + 8
HalReturnToFirmware:          .long 0x80000000 + 49
KeDelayExecutionThread:       .long 0x80000000 + 99
KeInitializeEvent:            .long 0x80000000 + 108
KeSetEvent:                   .long 0x80000000 + 145
KeTickCount:                  .long 0x80000000 + 156
KeWaitForSingleObject:        .long 0x80000000 + 159
MmAllocateContiguousMemoryEx: .long 0x80000000 + 166
NtAllocateVirtualMemory:      .long 0x80000000 + 184
NtClose:                      .long 0x80000000 + 187
NtCreateFile:                 .long 0x80000000 + 190
NtWriteFile:                  .long 0x80000000 + 236
NtWriteFileGather:            .long 0x80000000 + 237
PsCreateSystemThreadEx:       .long 0x80000000 + 255
PsTerminateSystemThread:      .long 0x80000000 + 258
        .long 0

        .macro say text, values:vararg
        push_all \values
        push offset 9f
        call [DbgPrint]
        add esp, 24
        .pushsection .text, 1
9:      .asciz "title: \text\n"
        .popsection
        .endm
        .macro push_all a=0, b=0, c=0, d=0, e=0
        push \e
        push \d
        push \c
        push \b
        push \a
        .endm

entry:
        say "started"

        # x87: the sum of 1/n^2 for n to 1000, in thousandths of thousandths
        fldz
        mov ecx, 1000
1:      mov [number], ecx
        fld1
        fild dword ptr [number]
        fmul st(0), st(0)
        fdivp st(1), st
        faddp st(1), st
        loop 1b
        fmul dword ptr [million]
        fistp dword ptr [number]
        say "x87 %d (1643935)", [number]

        # SSE: a dot product and a shuffle
        movups xmm0, [vector]
        movaps xmm1, xmm0
        mulps xmm0, xmm1
        movaps xmm1, xmm0
        shufps xmm1, xmm1, 0x4E
        addps xmm0, xmm1
        movaps xmm1, xmm0
        shufps xmm1, xmm1, 0xB1
        addss xmm0, xmm1
        cvttss2si eax, xmm0
        say "sse %d (30)", eax

        # string instructions
        cld
        mov edi, offset scratch
        mov ecx, 64
        mov eax, 0x01020304
        rep stosd
        mov esi, offset scratch
        xor ebx, ebx
        mov ecx, 256
2:      lodsb
        movzx eax, al
        add ebx, eax
        loop 2b
        say "strings %d (640)", ebx

        # a thread, and an event it sets
        push 0
        push 1
        push offset event
        call [KeInitializeEvent]
        push offset thread_routine
        push 0
        push 0
        push 0x1234                     # its argument
        push offset thread_body
        push 0
        push 0x10000
        push 0
        push 0
        push offset thread_handle
        call [PsCreateSystemThreadEx]
        mov ebx, eax
        push 0
        push 0
        push 0
        push 0
        push offset event
        call [KeWaitForSingleObject]
        say "thread %x (0), wait %x (0), it got %x (1234)", ebx, eax, [thread_got]

        # a file on the hard disk
        push 0x60                       # synchronous, not a folder
        push 5                          # made, or written over
        push 0
        push 0x80
        push 0
        push offset file_status
        push offset file_object
        push 0xC0100000
        push offset file_handle
        call [NtCreateFile]
        mov ebx, eax
        push 0
        push 5
        push offset saved_text
        push offset file_status
        push 0
        push 0
        push 0
        push [file_handle]
        call [NtWriteFile]
        mov esi, eax
        say "file %x (0), written %x (0), %d bytes (5)", ebx, esi, [file_status+4]

        # behind it, two pages from wherever they are: the second, and 5 bytes of the first
        push 4
        push 0
        push 0x3FFFFFF
        push 0
        push 0x2000
        call [MmAllocateContiguousMemoryEx]
        mov [segments+4], eax
        mov edi, eax
        mov ecx, 0x1000
        mov al, 'a'
        rep stosb
        mov [segments], edi
        mov ecx, 0x1000
        mov al, 'b'
        rep stosb
        push 0
        push 0x1005
        push offset segments
        push offset file_status
        push 0
        push 0
        push 0
        push [file_handle]
        call [NtWriteFileGather]
        mov esi, eax
        push [file_handle]
        call [NtClose]
        say "gathered %x (0), %d bytes (4101)", esi, [file_status+4]

        # two blocks of memory whose pages of 4 KiB come in turns, so that each block has every other
        # page of the console's memory: a system with larger pages cannot map them as they are
        xor ebp, ebp
10:     push 4
        push 0x2000                     # reserved
        push offset block_size
        push 0
        lea eax, [blocks + ebp*4]
        push eax
        call [NtAllocateVirtualMemory]
        inc ebp
        cmp ebp, 2
        jb 10b
        xor ebp, ebp
        xor ebx, ebx
11:     mov eax, ebp                    # page ebp/2 of block ebp%2
        shr eax, 1
        shl eax, 12
        mov ecx, ebp
        and ecx, 1
        add eax, [blocks + ecx*4]
        mov [page], eax
        push 0x40                       # to run code in, too
        push 0x1000                     # committed
        push offset page_size
        push 0
        push offset page
        call [NtAllocateVirtualMemory]
        or ebx, eax
        inc ebp
        cmp ebp, 32
        jb 11b
        mov edi, [blocks]               # every word its own address
        mov ecx, 0x4000
12:     mov [edi], edi
        add edi, 4
        dec ecx
        jnz 12b
        mov esi, [blocks]               # to the other block in one go, and up by one there
        mov edi, [blocks+4]
        mov ecx, 0x4000
        rep movsd
        mov edi, [blocks+4]
        mov ecx, 0x4000
13:     add dword ptr [edi], 1
        add edi, 4
        dec ecx
        jnz 13b
        xor ebp, ebp                    # how many are wrong
        mov esi, [blocks]
        mov edi, [blocks+4]
        mov ecx, 0x4000
14:     cmp [esi], esi
        je 15f
        inc ebp
15:     lea eax, [esi+1]
        cmp [edi], eax
        je 16f
        inc ebp
16:     add esi, 4
        add edi, 4
        dec ecx
        jnz 14b
        say "scattered pages: %x (0), wrong %d (0)", ebx, ebp
        mov edi, [blocks]               # 16 bytes and a function, each from one page into the next
        movups xmm0, [vector]
        movups [edi+0x1FF8], xmm0
        movups xmm1, [edi+0x1FF8]
        subps xmm1, xmm0
        movmskps ebx, xmm1
        mov eax, [edi+0x2000]           # 3 as a float
        sub eax, 0x40400000
        or ebx, eax
        mov byte ptr [edi+0x5FFE], 0xB8 # mov eax, 1234
        mov dword ptr [edi+0x5FFF], 1234
        mov byte ptr [edi+0x6003], 0xC3 # ret
        lea eax, [edi+0x5FFE]
        call eax
        say "over their edges: %x (0), a function gave %d (1234)", ebx, eax

        # the picture's memory: write combined, a multiple of 64 KiB
        push 0x404
        push 0
        push 0x3FFFFFF
        push 0
        push WIDTH * HEIGHT * 4
        call [MmAllocateContiguousMemoryEx]
        mov [picture], eax
        mov edi, eax
        xor edx, edx
3:      xor ecx, ecx
4:      mov eax, ecx                    # red to the right, green downwards, blue in squares
        shr eax, 2
        shl eax, 16
        mov ebx, edx
        shr ebx, 1
        shl ebx, 8
        or eax, ebx
        mov ebx, ecx
        xor ebx, edx
        test ebx, 32
        jz 5f
        or eax, 0x80
5:      or eax, 0xFF000000
        stosd
        inc ecx
        cmp ecx, WIDTH
        jb 4b
        inc edx
        cmp edx, HEIGHT
        jb 3b
        push [picture]
        push WIDTH * 4
        push 0x12                       # 32 bits a pixel, in rows
        push 0x04010101                 # 640 x 480
        push 0
        push 0xFD000000
        call [AvSetDisplayMode]
        say "picture at %x", [picture]

        mov eax, [KeTickCount]
        mov eax, [eax]
        mov [started], eax
        xor ebp, ebp
frame:  imul edi, ebp, 4 * WIDTH * 4    # four white lines more in every frame
        add edi, [picture]
        mov ecx, 4 * WIDTH
        or eax, -1
        rep stosd
        push offset delay
        push 0
        push 0
        call [KeDelayExecutionThread]
        inc ebp
        cmp ebp, 60
        jb frame
        mov eax, [KeTickCount]
        mov eax, [eax]
        sub eax, [started]
        say "60 frames in %d ms (over 960)", eax

        # the GPU's memory for objects: a table of names, a class to draw with, all of memory
        .macro gpu register, value
        mov dword ptr ds:[GPU + \register], \value
        .endm
        gpu 0x700008, 1                 # name 1
        gpu 0x70000C, 0x80000200        #   is at 0x2000
        gpu 0x700010, 2
        gpu 0x700014, 0x80000201
        gpu 0x702000, 0x97              # the class of the 3D engine
        gpu 0x702010, 0x3D              # memory, to read and write,
        gpu 0x702014, 0x03FFFFFF        #   this large,
        gpu 0x702018, 3                 #   from 0
        gpu 0x002210, 0                 # the table: at 0, 4 KiB
        gpu 0x003204, 0                 # channel 0
        gpu 0x00322C, 0x201             # its commands are in all of memory
        gpu 0x400720, 1                 # commands are carried out

        push 0x404
        push 0x10000
        push 0x3FFFFFF
        push 0
        push WIDTH * HEIGHT * 4
        call [MmAllocateContiguousMemoryEx]
        mov [drawn], eax
        push 0x404
        push 0
        push 0x3FFFFFF
        push 0
        push 0x10000
        call [MmAllocateContiguousMemoryEx]
        mov ebx, eax                    # the commands
        mov eax, [drawn]
        and eax, 0x3FFFFFF
        mov [drawn_at], eax
        mov esi, offset commands
        mov edi, ebx
        mov ecx, (commands_end - commands) / 4
        rep movsd
        and ebx, 0x3FFFFFF
        mov ds:[GPU + 0x800044], ebx    # from here
        and edi, 0x3FFFFFF
        mov ds:[GPU + 0x800040], edi    # to here
        mov ebp, 200
6:      cmp ds:[GPU + 0x800044], edi    # until they are read
        je 7f
        push offset delay
        push 0
        push 0
        call [KeDelayExecutionThread]
        dec ebp
        jnz 6b
7:      mov ebx, [drawn]
        say "gpu cleared %x (ff204060), triangle %x (ffff8000)", [ebx+4*(100*WIDTH+20)], [ebx+4*(240*WIDTH+320)]
        mov eax, [drawn_at]
        mov ds:[GPU + 0x600800], eax    # show it
        mov ebp, 10
8:      push offset delay
        push 0
        push 0
        call [KeDelayExecutionThread]
        dec ebp
        jnz 8b
        push 1                          # turn the console off
        call [HalReturnToFirmware]
        hlt

thread_routine:                         # (StartRoutine, StartContext)
        push [esp + 8]
        call [esp + 8]
        ret
thread_body:
        mov eax, [esp + 4]
        mov [thread_got], eax
        push 0
        push 0
        push offset event
        call [KeSetEvent]
        push 0
        call [PsTerminateSystemThread]
        hlt

        .text 1                         # all in one section
million: .float 1000000
        .balign 16
vector: .float 1, 2, 3, 4
delay:  .quad -166667                   # a frame, in units of 100 ns
file_object: .long 0, file_name, 0x40
file_name: .word file_name_end - file_path, file_name_end - file_path + 1
        .long file_path
file_path: .ascii "\\Device\\Harddisk0\\Partition1\\UCLTEST.TXT"
file_name_end: .byte 0
saved_text: .ascii "saved"

        .macro method number, values:vararg # of the 3D engine
        .long (8f - 7f) << 16 | \number
7:      .long \values
8:
        .endm
        .balign 16
commands:
        method 0x0000, 1                # draw with name 1
        method 0x0194, 2, 2             # colour and depth are in name 2
        method 0x0200, WIDTH << 16, HEIGHT << 16
        method 0x0208, 0x128, WIDTH * 4 << 16 | WIDTH * 4 # 32 bits of colour, 24 of depth and 8 of stencil
        .long 1 << 18 | 0x0210
drawn_at: .long 0
        method 0x0300, 0, 0, 0, 0, 0, 0 # no alpha test, blending, culling, depth test, dithering, lighting
        method 0x032C, 0                # no stencil
        method 0x02A4, 0                # no fog
        method 0x0358, 0x01010101, 0    # writes colour, not depth
        method 0x037C, 0x1D01           # colours between the corners
        method 0x0394, 0, 0x4B7FFFFF    # depth from 0 to 2^24
        method 0x1D90, 0xFF204060
        method 0x1D98, (WIDTH - 1) << 16, (HEIGHT - 1) << 16
        method 0x1D94, 0xF0             # clear
        method 0x1E94, 0                # fixed transformation, by nothing but the unit matrix
        method 0x0680, ONE, 0, 0, 0, 0, ONE, 0, 0, 0, 0, ONE, 0, 0, 0, 0, ONE
        method 0x0A20, 0, 0, 0, 0
        method 0x1E60, 1                # one combiner, whose result is the corners' colour,
        method 0x0AC0, 0x04200000
        method 0x0260, 0x14300000
        method 0x1E40, 0xC0
        method 0x0AA0, 0xC0
        method 0x0288, 0x0C, 0x1C80     #   and of the last one too
        method 0x1E70, 0                # no textures
        method 0x17FC, 5                # triangles
        method 0x194C, 0xFF0080FF       # red 255, green 128, blue 0
        method 0x1518, 0x42C80000, 0x42480000, 0, ONE # 100, 50
        method 0x1518, 0x440B0000, 0x42480000, 0, ONE # 556, 50
        method 0x1518, 0x43A00000, 0x43DC0000, 0, ONE # 320, 440
        method 0x17FC, 0
commands_end:

        .balign 16
number: .long 0
blocks: .long 0, 0
block_size: .long 0x10000
page: .long 0
page_size: .long 0x1000
started: .long 0
picture: .long 0
drawn: .long 0
thread_got: .long 0
thread_handle: .long 0
file_handle: .long 0
file_status: .long 0, 0
segments: .long 0, 0, 0
event:  .fill 16, 1, 0
scratch: .fill 256, 1, 0
        .balign 0x1000
image_end:
