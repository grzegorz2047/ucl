/*
 * The kernel functions of src/kernel_more.c, called as a title's call arrives there, without a title.
 * Ends with 0 and "all as it should be".
 */
#include "ucl_xbox_core.h"

#include <unistd.h>

#include "native/kernel/rtl_case.h"

static NcVm g_vm;
static NcKernel g_kernel;
static NcFrame *g_frame;
static uint32_t g_memory, g_used; /* of the guest */
static int g_checks, g_wrong;

#define CHECK_IS(got, want)                                                                                     \
    do {                                                                                                        \
        const uint64_t got_ = (got), want_ = (want);                                                            \
        g_checks++;                                                                                             \
        if (got_ != want_) {                                                                                    \
            printf("line %d: %s is %llx, not %llx\n", __LINE__, #got, (unsigned long long)got_,                 \
                   (unsigned long long)want_);                                                                  \
            g_wrong++;                                                                                          \
        }                                                                                                       \
    } while (0)
#define CHECK(what) CHECK_IS(!!(what), 1)

#define MEMORY 0x20000u

static void *at(uint32_t va)
{
    return nc_vm_host(&g_vm, va);
}

static uint32_t rd(uint32_t va)
{
    return nc_vm_rd32(&g_vm, va);
}

static uint32_t take(uint32_t len)
{
    const uint32_t va = g_memory + g_used;
    g_used += (len + 15) & ~15u;
    if (g_used > MEMORY) {
        printf("the test needs more memory\n");
        exit(1);
    }
    memset(at(va), 0xCC, (len + 15) & ~15u);
    return va;
}

static uint32_t words(unsigned n, const uint32_t *values)
{
    const uint32_t va = take(4 * n);
    memcpy(at(va), values, 4 * n);
    return va;
}
#define WORDS(...) words(sizeof((uint32_t[]){__VA_ARGS__}) / 4, (uint32_t[]){__VA_ARGS__})

static uint32_t text(const char *s)
{
    const uint32_t va = take((uint32_t)strlen(s) + 1);
    strcpy(at(va), s);
    return va;
}

static uint32_t wide(const char *s)
{
    const uint32_t len = (uint32_t)strlen(s), va = take(2 * len + 2);
    for (uint32_t i = 0; i <= len; i++) {
        ((uint16_t *)at(va))[i] = (uint8_t)s[i];
    }
    return va;
}

/* STRING */
static uint32_t ansi(const char *s, uint32_t max)
{
    const uint32_t len = (uint32_t)strlen(s), buffer = take(max > len ? max : len + 1);
    strcpy(at(buffer), s);
    return WORDS(len | (max ? max : len) << 16, buffer);
}

static uint32_t unicode(const char *s, uint32_t max)
{
    const uint32_t len = 2 * (uint32_t)strlen(s), buffer = take(max > len ? max : len + 2);
    memcpy(at(buffer), at(wide(s)), len);
    return WORDS(len | (max ? max : len) << 16, buffer);
}

static bool is_wide(uint32_t string, const char *s)
{
    const uint32_t len = rd(string) & 0xFFFF;
    const uint16_t *c = at(rd(string + 4));
    for (uint32_t i = 0; i < len / 2; i++) {
        if (c[i] != (uint8_t)s[i]) {
            return false;
        }
    }
    return len == 2 * strlen(s);
}

static uint64_t call(const char *name, unsigned n, const uint32_t *args)
{
    for (unsigned ordinal = 1; ordinal < NC_KORDINAL_MAX; ordinal++) {
        const NcKExport *export = nc_kernel_export(ordinal);
        if (export && !strcmp(export->name, name)) {
            if (!g_kernel.impl[ordinal]) {
                break;
            }
            uint32_t a[16] = {0};
            memcpy(a, args, 4 * n);
            /* The stack: the return address, the arguments. */
            const uint32_t stack = g_memory + MEMORY;
            nc_vm_wr32(&g_vm, stack, 0x12345);
            memcpy(at(stack + 4), a, sizeof(a));
            nc_frame_set_gpr(g_frame, NC_ESP, stack);
            return g_kernel.impl[ordinal](&g_kernel, g_frame, a);
        }
    }
    printf("%s is missing\n", name);
    g_wrong++;
    return 0;
}
#define CALL(name, ...) call(name, sizeof((uint32_t[]){__VA_ARGS__}) / 4, (uint32_t[]){__VA_ARGS__})
#define CALL32(...) (uint32_t)CALL(__VA_ARGS__)

static void strings(void)
{
    uint32_t s = ansi("ab", 5);
    CHECK_IS(CALL("RtlAppendStringToString", s, ansi("cde", 0)), 0);
    CHECK_IS(rd(s), 5 | 5 << 16);
    CHECK(!memcmp(at(rd(s + 4)), "abcde", 5));
    CHECK_IS(CALL("RtlAppendStringToString", s, ansi("f", 0)), 0xC0000023);
    CALL("RtlCopyString", s, ansi("longer than it", 0));
    CHECK(!memcmp(at(rd(s + 4)), "longe", 5));

    s = unicode("ab", 20);
    CHECK_IS(CALL("RtlAppendUnicodeStringToString", s, unicode("cd", 0)), 0);
    CHECK_IS(CALL("RtlAppendUnicodeToString", s, wide("ef")), 0);
    CHECK(is_wide(s, "abcdef"));
    CHECK_IS(((uint16_t *)at(rd(s + 4)))[6], 0);
    CHECK_IS(CALL("RtlAppendUnicodeToString", s, wide("ghijk")), 0xC0000023);
    CHECK_IS(CALL("RtlAppendUnicodeToString", s, 0), 0);
    CALL("RtlCopyUnicodeString", s, unicode("xy", 0));
    CHECK(is_wide(s, "xy"));
    CALL("RtlCopyUnicodeString", s, 0);
    CHECK(is_wide(s, ""));

    s = take(8);
    CHECK_IS(CALL("RtlCreateUnicodeString", s, wide("Hello")), 1);
    CHECK(is_wide(s, "Hello"));
    CHECK_IS(rd(s) >> 16, 12);
    CHECK_IS(((uint16_t *)at(rd(s + 4)))[5], 0);
    CALL("RtlFreeUnicodeString", s);

    CHECK_IS(CALL32("RtlCompareUnicodeString", unicode("abc", 0), unicode("abd", 0), 0), -1u);
    CHECK_IS(CALL32("RtlCompareUnicodeString", unicode("abcd", 0), unicode("ABC", 0), 1), 1);
    CHECK((int32_t)CALL("RtlCompareUnicodeString", unicode("a", 0), unicode("A", 0), 0) > 0);
    CHECK_IS(CALL("RtlEqualUnicodeString", unicode("Name", 0), unicode("nAME", 0), 1), 1);
    CHECK_IS(CALL("RtlEqualUnicodeString", unicode("Name", 0), unicode("nAME", 0), 0), 0);

    CHECK_IS(CALL("RtlDowncaseUnicodeChar", 'Q'), 'q');
    CHECK_IS(CALL("RtlDowncaseUnicodeChar", '['), '[');
    CHECK_IS(CALL("RtlDowncaseUnicodeChar", 0x410), 0x430);
    CHECK_IS(CALL("RtlDowncaseUnicodeChar", 0x3A3), 0x3C3);
    CHECK_IS(CALL("RtlDowncaseUnicodeChar", 0xD7), 0xD7);
    unsigned bad = 0;
    for (uint32_t c = 0; c < 0x10000; c++) {
        const uint16_t lower = (uint16_t)CALL("RtlDowncaseUnicodeChar", c), upper = nc_rtl_upcase((uint16_t)c);
        /* What is lower case stays, and what is upper case comes back. */
        bad += upper != c ? lower != c : nc_rtl_upcase(lower) != c;
        /* Every pair is known from both sides, but for the letters that are another one's second lower case. */
        bad += upper != c && c != 0x17F && c != 0xB5 && c != 0x3C2 && c != 0x131 && CALL("RtlDowncaseUnicodeChar", upper) != c;
    }
    CHECK_IS(bad, 0);
    s = unicode("ABC1", 0);
    CHECK_IS(CALL("RtlDowncaseUnicodeString", s, s, 0), 0);
    CHECK(is_wide(s, "abc1"));

    const uint32_t out = take(32), n = take(4);
    CHECK_IS(CALL("RtlMultiByteToUnicodeN", out, 6, n, text("abcd"), 4), 0);
    CHECK_IS(rd(n), 6);
    CHECK(!memcmp(at(out), "a\0b\0c", 6));
    CHECK_IS(CALL("RtlUnicodeToMultiByteN", out, 32, n, WORDS('x' | 0x434 << 16, 'z'), 6), 0);
    CHECK_IS(rd(n), 3);
    CHECK(!memcmp(at(out), "x?z", 3));
    CALL("RtlMultiByteToUnicodeSize", n, 0, 7);
    CHECK_IS(rd(n), 14);
    CALL("RtlUnicodeToMultiByteSize", n, 0, 14);
    CHECK_IS(rd(n), 7);
}

static void numbers(void)
{
    const uint32_t out = take(40);
    static const struct {
        const char *text;
        uint32_t base, value;
    } integers[] = {{" -12z", 0, -12u}, {"0x1fG", 0, 0x1F}, {"0b101", 0, 5}, {"0o17", 0, 15}, {"ff", 16, 255}, {"", 0, 0}};
    for (unsigned i = 0; i < 6; i++) {
        CHECK_IS(CALL("RtlCharToInteger", text(integers[i].text), integers[i].base, out), 0);
        CHECK_IS(rd(out), integers[i].value);
        CHECK_IS(CALL("RtlUnicodeStringToInteger", unicode(integers[i].text, 0), integers[i].base, out), 0);
        CHECK_IS(rd(out), integers[i].value);
    }
    CHECK_IS(CALL("RtlCharToInteger", text("1"), 3, out), 0xC000000D);

    CHECK_IS(CALL("RtlIntegerToChar", 0xBEEF, 16, 10, out), 0);
    CHECK(!strcmp(at(out), "BEEF"));
    CHECK_IS(CALL("RtlIntegerToChar", 7, 2, -8, out), 0);
    CHECK(!memcmp(at(out), "00000111", 8));
    CHECK_IS(CALL("RtlIntegerToChar", 1000, 10, 3, out), 0x80000005);
    const uint32_t s = unicode("", 22);
    CHECK_IS(CALL("RtlIntegerToUnicodeString", 4294967295u, 0, s), 0);
    CHECK(is_wide(s, "4294967295"));

    CHECK_IS(CALL("RtlExtendedIntegerMultiply", -5u, -1u, 3), (uint64_t)-15);
    CHECK_IS(CALL("RtlExtendedIntegerMultiply", 0x80000000, 1, 2), 0x300000000);
    CHECK_IS(CALL("RtlExtendedLargeIntegerDivide", 7, 1, 10, out), 0x100000007 / 10);
    CHECK_IS(rd(out), 0x100000007 % 10);
    /* By ten, as NT's own headers have it for 100 ns to ms: 0xD1B71758E219652C, shifted by 13 */
    CHECK_IS(CALL("RtlExtendedMagicDivide", 123456789, 0, 0xE219652C, 0xD1B71758, 13), 12345);
    CHECK_IS(CALL("RtlExtendedMagicDivide", -123456789u, -1u, 0xE219652C, 0xD1B71758, 13), (uint64_t)-12345);
    CHECK_IS(CALL("RtlUlongByteSwap", 0x12345678), 0x78563412);
    CHECK_IS(CALL("RtlUshortByteSwap", 0xFFFF1234), 0x3412);
    const uint32_t mask = WORDS(0x80000001);
    CALL("RtlMapGenericMask", mask, WORDS(0x20, 0x40, 0x80, 0xF0));
    CHECK_IS(rd(mask), 0x21);
}

static bool prints(const char *want, const char *format, unsigned n, const uint32_t *args)
{
    uint32_t a[12] = {take(256), text(format)};
    memcpy(a + 2, args, 4 * n);
    const uint32_t len = (uint32_t)call("RtlSprintf", n + 2, a);
    if (len != strlen(want) || strcmp(at(a[0]), want)) {
        printf("\"%s\" gives \"%s\" (%u), not \"%s\"\n", format, (char *)at(a[0]), len, want);
        return false;
    }
    return true;
}
#define PRINTS(want, format, ...) CHECK(prints(want, format, sizeof((uint32_t[]){__VA_ARGS__}) / 4, (uint32_t[]){__VA_ARGS__}))

static void printing(void)
{
    PRINTS("-5 5 0005 ff FF 0x1f 17 100%", "%d %u %04d %x %X %#x %o 100%%", -5u, 5, 5, 255, 255, 31, 15);
    PRINTS("[   42][42   ][+42][ 42][00042][  042]", "[%5d][%-5d][%+d][% d][%05d][%5.3d]", 42, 42, 42, 42, 42, 42);
    PRINTS("[  ab][ab  ][a][(null)]", "[%4s][%-4s][%.1s][%s]", text("ab"), text("ab"), text("ab"), 0);
    PRINTS("wide wide str uni", "%S %ls %Z %wZ", wide("wide"), wide("wide"), ansi("str", 0), unicode("uni", 0));
    PRINTS("123456789012 -1 c", "%I64d %lld %c", 0xBE991A14, 0x1C, -1u, -1u, 'c');
    PRINTS("  7|8  |3", "%*d|%*d|%hd", 3, 7, -3u, 8, 0x10003);
    PRINTS("0000BEEF", "%p", 0xBEEF);
    PRINTS("1.500000 -2.3 1.5e+000 0.5", "%f %.1f %.1e %g", 0, 0x3FF80000, 0, 0xC0026000, 0, 0x3FF80000, 0, 0x3FE00000);

    const uint32_t out = take(16);
    CHECK_IS(CALL32("RtlSnprintf", out, 4, text("%d"), 123456), -1u);
    CHECK(!memcmp(at(out), "1234\xCC", 5));
    CHECK_IS(CALL32("RtlSnprintf", out, 6, text("%d"), 123456), 6);
    CHECK_IS(CALL32("RtlVsprintf", out, text("%s-%d"), WORDS(text("a"), 9)), 3);
    CHECK(!strcmp(at(out), "a-9"));
    CHECK_IS(CALL32("RtlVsnprintf", out, 16, text("%u"), WORDS(77)), 2);
    CHECK(!strcmp(at(out), "77"));
}

static void lists(void)
{
    const uint32_t number = WORDS(0xFFFFFFFF, 1);
    CHECK_IS(CALL("ExInterlockedAddLargeInteger", number, 2, 0, 0), 0x1FFFFFFFF);
    CALL("ExInterlockedAddLargeStatistic", number, 1);
    CHECK_IS(rd(number), 2);
    CHECK_IS(rd(number + 4), 2);
    CHECK_IS(CALL("ExInterlockedCompareExchange64", number, WORDS(7, 8), WORDS(2, 3)), 0x200000002);
    CHECK_IS(rd(number), 2);
    CHECK_IS(CALL("ExInterlockedCompareExchange64", number, WORDS(7, 8), WORDS(2, 2)), 0x200000002);
    CHECK_IS(rd(number + 4), 8);

    const uint32_t head = take(8), a = take(8), b = take(8), c = take(8);
    nc_vm_wr32(&g_vm, head, head);
    nc_vm_wr32(&g_vm, head + 4, head);
    CHECK_IS(CALL("ExfInterlockedInsertTailList", head, b), 0);
    CHECK_IS(CALL("ExfInterlockedInsertTailList", head, c), b);
    CHECK_IS(CALL("ExfInterlockedInsertHeadList", head, a), b);
    CHECK_IS(CALL("ExfInterlockedRemoveHeadList", head), a);
    CHECK_IS(CALL("ExfInterlockedRemoveHeadList", head), b);
    CHECK_IS(CALL("ExfInterlockedRemoveHeadList", head), c);
    CHECK_IS(CALL("ExfInterlockedRemoveHeadList", head), 0);
    CHECK_IS(rd(head + 4), head);

    const uint32_t stack = WORDS(0, 0);
    CHECK_IS(CALL("InterlockedPushEntrySList", stack, a), 0);
    CHECK_IS(CALL("InterlockedPushEntrySList", stack, b), a);
    CHECK_IS(rd(stack + 4), 2 | 2 << 16);
    CHECK_IS(CALL("InterlockedPopEntrySList", stack), b);
    CALL("InterlockedPushEntrySList", stack, c);
    CHECK_IS(CALL("InterlockedFlushSList", stack), c);
    CHECK_IS(rd(c), a);
    CHECK_IS(rd(stack + 4), 3 << 16);
    CHECK_IS(CALL("InterlockedPopEntrySList", stack), 0);
}

static void callers(void)
{
    /* Two frames; the outer one has no caller. */
    const uint32_t outer = WORDS(0, 0x2222), inner = take(8), out = WORDS(0, 0, 0), hash = take(4);
    const uint32_t higher = outer + 16;
    CHECK_IS(inner, higher);
    nc_vm_wr32(&g_vm, outer, inner);
    nc_vm_wr32(&g_vm, outer + 4, 0x1111);
    nc_vm_wr32(&g_vm, inner, 0);
    nc_vm_wr32(&g_vm, inner + 4, 0x2222);
    nc_frame_set_gpr(g_frame, NC_EBP, outer);
    CHECK_IS(CALL("RtlWalkFrameChain", out, 3, 0), 2);
    CHECK_IS(rd(out), 0x1111);
    CHECK_IS(rd(out + 4), 0x2222);
    CHECK_IS(CALL("RtlCaptureStackBackTrace", 1, 3, out, hash), 1);
    CHECK_IS(rd(out), 0x2222);
    CHECK_IS(rd(hash), 0x2222);
    CALL("RtlGetCallersAddress", out, out + 4);
    CHECK_IS(rd(out), 0x1111);
    CHECK_IS(rd(out + 4), 0x2222);
}

static void objects(void)
{
    const uint32_t handle = take(4), second = take(4), info = take(8);
    CHECK_IS(CALL("NtCreateEvent", handle, 0, 1, 1), 0);
    const uint32_t event = nc_ob_lookup(&g_kernel, rd(handle), NULL);
    CHECK_IS(CALL("NtQueryEvent", rd(handle), info), 0);
    CHECK_IS(rd(info), 1);
    CHECK_IS(rd(info + 4), 1);
    CHECK_IS(CALL("NtQuerySemaphore", rd(handle), info), 0xC0000024);
    CHECK_IS(CALL("NtQueryEvent", 0x7770, info), 0xC0000008);
    CALL("NtClearEvent", rd(handle));
    CALL("KeSetEventBoostPriority", event, 0);
    CHECK_IS(rd(event + 4), 1);

    const uint32_t count = rd(event - 0x10);
    CALL("ObfReferenceObject", event);
    CHECK_IS(rd(event - 0x10), count + 1);
    CHECK_IS(CALL("ObReferenceObjectByPointer", event, rd(event - 8)), 0);
    CHECK_IS(CALL("ObReferenceObjectByPointer", event, 0x1234), 0xC0000024);
    CHECK_IS(rd(event - 0x10), count + 2);
    CHECK_IS(CALL("ObOpenObjectByPointer", event, 0, second), 0);
    CHECK(rd(second) != rd(handle));
    CHECK_IS(nc_ob_lookup(&g_kernel, rd(second), NULL), event);

    CHECK_IS(CALL("NtCreateSemaphore", handle, 0, 2, 5), 0);
    CHECK_IS(CALL("NtQuerySemaphore", rd(handle), info), 0);
    CHECK_IS(rd(info), 2);
    CHECK_IS(rd(info + 4), 5);
    CHECK_IS(CALL("NtCreateMutant", handle, 0, 1), 0);
    CHECK_IS(CALL("NtQueryMutant", rd(handle), info), 0);
    CHECK_IS(rd(info), 0);
    CHECK_IS(rd(info + 4) & 0xFFFF, 1);

    const uint32_t statistics = WORDS(12, 0, 0);
    CHECK_IS(CALL("PsQueryStatistics", statistics), 0);
    CHECK_IS(rd(statistics + 4), 2);
    CHECK_IS(rd(statistics + 8), 4);
}

/* The next calls are this thread's, which runs until it waits. */
static void as(unsigned thread)
{
    g_kernel.current = &g_kernel.threads[thread];
    g_kernel.current->state = NC_T_RUNNING;
}

static uint32_t woken_with(unsigned thread)
{
    return g_kernel.threads[thread].state == NC_T_READY ? nc_context_gpr(&g_kernel.threads[thread].ctx, NC_EAX) : 0xBAD;
}

static void queues(void)
{
    const uint32_t queue = take(0x28), a = take(8), b = take(8), c = take(8);
    CALL("KeInitializeQueue", queue, 1);
    CHECK_IS(CALL("KeInsertQueue", queue, b), 0);
    CHECK_IS(CALL("KeInsertQueue", queue, c), 1);
    CHECK_IS(CALL("KeInsertHeadQueue", queue, a), 2);
    CHECK_IS(CALL("KeRemoveQueue", queue, 0, 0), a);
    CHECK_IS(CALL("KeRundownQueue", queue), b);
    CHECK_IS(rd(b), c);
    CHECK_IS(rd(c), b);
    CHECK_IS(rd(queue + 4), 0);
    CHECK_IS(CALL("KeRundownQueue", queue), 0);

    /* Not a moment, and then a while that ends. */
    CHECK_IS(CALL("KeRemoveQueue", queue, 0, WORDS(0, 0)), 0x102);
    CHECK_IS(g_kernel.current->state, NC_T_RUNNING);
    CALL("KeRemoveQueue", queue, 0, WORDS(-10000u, -1u));
    CHECK_IS(g_kernel.current->state, NC_T_WAITING);
    usleep(3000);
    nc_ke_check_waits(&g_kernel);
    CHECK_IS(woken_with(0), 0x102);
    as(0);
    CHECK_IS(CALL("KeInsertQueue", queue, a), 0);
    CHECK_IS(CALL("KeRemoveQueue", queue, 0, 0), a);

    /* Two wait, and each gets one, in their order. */
    as(0);
    CALL("KeRemoveQueue", queue, 0, 0);
    as(1);
    CALL("KeRemoveQueue", queue, 0, 0);
    nc_ke_check_waits(&g_kernel);
    CHECK_IS(g_kernel.threads[0].state, NC_T_WAITING);
    CALL("KeInsertQueue", queue, b);
    CHECK_IS(woken_with(0), b);
    CHECK_IS(g_kernel.threads[1].state, NC_T_WAITING);
    CALL("KeInsertQueue", queue, c);
    CHECK_IS(woken_with(1), c);
    CHECK_IS(rd(queue + 4), 0);

    as(0);
    const uint32_t port = take(4), key = take(4), apc = take(4), status = take(8), n = take(4);
    CHECK_IS(CALL("NtCreateIoCompletion", port, 0, 0, 0), 0);
    CHECK_IS(CALL("NtSetIoCompletion", rd(port), 1, 2, 3, 4), 0);
    CHECK_IS(CALL("NtQueryIoCompletion", rd(port), n), 0);
    CHECK_IS(rd(n), 1);
    CHECK_IS(CALL("NtRemoveIoCompletion", rd(port), key, apc, status, 0), 0);
    CHECK_IS(rd(key) | rd(apc) << 8 | rd(status) << 16 | rd(status + 4) << 24, 0x04030201);
    CALL("NtRemoveIoCompletion", rd(port), key, apc, status, 0);
    CHECK_IS(g_kernel.current->state, NC_T_WAITING);
    CHECK_IS(CALL("NtSetIoCompletion", rd(port), 5, 6, 7, 8), 0);
    CHECK_IS(woken_with(0), 0);
    CHECK_IS(rd(key) | rd(apc) << 8 | rd(status) << 16 | rd(status + 4) << 24, 0x08070605);
    CHECK_IS(CALL("NtQueryEvent", rd(port), n), 0xC0000024);
    CHECK_IS(CALL("NtClose", rd(port)), 0);
    CHECK_IS(CALL("NtSetIoCompletion", rd(port), 1, 2, 3, 4), 0xC0000008);
    as(0);
}

/* Everything runs in the one kernel call of a title that is nothing else, so there is a frame. */
static bool on_system_operation(void *opaque, NcFrame *frame, enum NcSysOp op, unsigned size)
{
    (void)opaque, (void)size;
    if (op != NC_SYSOP_INT) {
        return false;
    }
    g_frame = frame;
    void (*const parts[])(void) = {strings, numbers, printing, lists, callers, objects, queues};
    const uint32_t used = g_used;
    for (unsigned i = 0; i < sizeof(parts) / sizeof(parts[0]); i++) {
        g_used = used;
        parts[i]();
    }
    nc_frame_set_eip(frame, g_kernel.stop_va);
    return true;
}

int main(void)
{
    setvbuf(stdout, NULL, _IONBF, 0);
    if (!nc_vm_init(&g_vm, 64u << 20) || !nc_kernel_init(&g_kernel, &g_vm)) {
        printf("no kernel\n");
        return 1;
    }
    g_memory = nc_pool_alloc(&g_kernel, MEMORY + 0x100); /* the stack above */
    const uint32_t code = take(2);
    memcpy(at(code), "\xCD\x3F", 2);
    g_kernel.threads_hi = 2;
    for (unsigned i = 0; i < 2; i++) {
        g_kernel.threads[i].id = i + 1;
        g_kernel.threads[i].ethread = take(0x200);
        memset(at(g_kernel.threads[i].ethread), 0, 0x200);
        g_kernel.threads[i].state = NC_T_READY;
    }
    as(0);
    const NcCpuConfig config = {.membase = g_vm.base, .sysop = on_system_operation, .opaque = &g_kernel};
    NcCpu *cpu = nc_cpu_create(&config, g_kernel.kpcr_va);
    NcCpuContext start;
    nc_context_init(cpu, &start, code, g_memory + MEMORY);
    nc_cpu_run(cpu, &start);
    printf("%d checks, %d wrong%s\n", g_checks, g_wrong, g_checks && !g_wrong ? ": all as it should be" : "");
    return !g_checks || g_wrong;
}
