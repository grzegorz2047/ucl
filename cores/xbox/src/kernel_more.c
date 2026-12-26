/*
 * Kernel functions that hakuX does not have. A call to one that is missing ends the title.
 *
 * Still missing are those for drivers of the title's own (IRPs, device queues, share access, new types
 * of objects), the ports' string instructions, named directories of objects, alerts, and a few more.
 */
#include "ucl_xbox_core.h"

#include "native/kernel/rtl_case.h"

#define CALL(name) static uint64_t name(NcKernel *k, NcFrame *f, const uint32_t *a)

#define STATUS_BUFFER_OVERFLOW 0x80000005u
#define STATUS_BUFFER_TOO_SMALL 0xC0000023u
#define STATUS_OBJECT_NAME_NOT_FOUND 0xC0000034u

static void *at(NcKernel *k, uint32_t va)
{
    return nc_vm_host(k->vm, va);
}

static uint32_t rd(NcKernel *k, uint32_t va)
{
    return nc_vm_rd32(k->vm, va);
}

static void wr(NcKernel *k, uint32_t va, uint32_t value)
{
    nc_vm_wr32(k->vm, va, value);
}

static void wr_if(NcKernel *k, uint32_t va, uint32_t value)
{
    if (va) {
        wr(k, va, value);
    }
}

/* One of hakuX's functions. */
static uint64_t call(NcKernel *k, NcFrame *f, const char *name, const uint32_t *a)
{
    for (unsigned ordinal = 1; ordinal < NC_KORDINAL_MAX; ordinal++) {
        const NcKExport *export = nc_kernel_export(ordinal);
        if (export && k->impl[ordinal] && !strcmp(export->name, name)) {
            return k->impl[ordinal](k, f, a);
        }
    }
    nc_kernel_request_stop(k, f, "%s is missing", name);
    return 0;
}

/* ------------------------------------------------------------ strings */

/* ANSI_STRING and UNICODE_STRING: the lengths are in bytes. */
typedef struct String {
    uint16_t len, max;
    uint32_t buffer;
} String;

static String *string(NcKernel *k, uint32_t va)
{
    return at(k, va);
}

static uint16_t downcase(uint16_t c)
{
    if (c < 0x80) {
        return c >= 'A' && c <= 'Z' ? c + 32 : c;
    }
    if (c == 0x178) {
        return 0xFF;
    }
    /* rtl_case.h only knows the other way (and takes the dotless i for the dotted I's lower case).
     * These are how far apart the pairs are. */
    static const uint8_t distances[] = {32, 1, 80, 48, 38, 37, 64, 63};
    for (unsigned i = 0; i < sizeof(distances); i++) {
        const uint16_t lower = (uint16_t)(c + distances[i]);
        if (lower != 0x131 && nc_rtl_upcase(lower) == c && nc_rtl_upcase(c) == c) {
            return lower;
        }
    }
    return c;
}

static uint64_t append(NcKernel *k, uint32_t to, const void *from, uint32_t len, bool wide)
{
    String *s = string(k, to);
    if ((uint32_t)s->len + len > s->max) {
        return STATUS_BUFFER_TOO_SMALL;
    }
    uint8_t *end = (uint8_t *)at(k, s->buffer) + s->len;
    memmove(end, from, len);
    s->len += (uint16_t)len;
    if (wide && s->len + 2u <= s->max) {
        memset(end + len, 0, 2);
    }
    return NC_STATUS_SUCCESS;
}

/* (Destination, Source) */
CALL(RtlAppendStringToString)
{
    const String *from = string(k, a[1]);
    return append(k, a[0], at(k, from->buffer), from->len, false);
}

CALL(RtlAppendUnicodeStringToString)
{
    const String *from = string(k, a[1]);
    return append(k, a[0], at(k, from->buffer), from->len, true);
}

static uint32_t wide_len(const uint16_t *text)
{
    uint32_t n = 0;
    while (text[n]) {
        n++;
    }
    return n;
}

/* (Destination, Source: ends with a zero) */
CALL(RtlAppendUnicodeToString)
{
    return a[1] ? append(k, a[0], at(k, a[1]), 2 * wide_len(at(k, a[1])), true) : NC_STATUS_SUCCESS;
}

static void copy(NcKernel *k, uint32_t to, uint32_t from, bool wide)
{
    String *s = string(k, to);
    s->len = 0;
    if (from) {
        const String *source = string(k, from);
        append(k, to, at(k, source->buffer), source->len < s->max ? source->len : s->max, wide);
    }
}

/* (Destination, Source) */
CALL(RtlCopyString)
{
    copy(k, a[0], a[1], false);
    return 0;
}

CALL(RtlCopyUnicodeString)
{
    copy(k, a[0], a[1], true);
    return 0;
}

/* (Destination, Source: ends with a zero) -> whether there was memory. RtlFreeUnicodeString frees it. */
CALL(RtlCreateUnicodeString)
{
    const uint32_t len = 2 * wide_len(at(k, a[1]));
    const uint32_t scratch = len > 0xFFFC ? 0 : nc_pool_alloc(k, 16);
    if (!scratch) {
        return 0;
    }
    /* RtlFreeUnicodeString wants memory of rtl.c's, and this makes a copy there: with the zero, and in
     * upper case until the text itself is put in. */
    *string(k, scratch) = (String){(uint16_t)(len + 2), (uint16_t)(len + 2), a[1]};
    const uint64_t status = call(k, f, "RtlUpcaseUnicodeString", (const uint32_t[]){a[0], scratch, 1});
    nc_pool_free(k, scratch, 16);
    if (status != NC_STATUS_SUCCESS) {
        return 0;
    }
    String *made = string(k, a[0]);
    memcpy(at(k, made->buffer), at(k, a[1]), len + 2);
    made->len = (uint16_t)len;
    return 1;
}

static int32_t compare(NcKernel *k, uint32_t left, uint32_t right, bool any_case)
{
    const String *l = string(k, left), *r = string(k, right);
    const uint16_t *lc = at(k, l->buffer), *rc = at(k, r->buffer);
    const unsigned ln = l->len / 2, rn = r->len / 2;
    for (unsigned i = 0; i < ln && i < rn; i++) {
        const uint16_t x = any_case ? nc_rtl_upcase(lc[i]) : lc[i], y = any_case ? nc_rtl_upcase(rc[i]) : rc[i];
        if (x != y) {
            return (int32_t)x - y;
        }
    }
    return (int32_t)ln - (int32_t)rn;
}

/* (String1, String2, CaseInSensitive) */
CALL(RtlCompareUnicodeString)
{
    return (uint32_t)compare(k, a[0], a[1], a[2] & 0xFF);
}

CALL(RtlEqualUnicodeString)
{
    return compare(k, a[0], a[1], a[2] & 0xFF) == 0;
}

CALL(RtlDowncaseUnicodeChar)
{
    return downcase((uint16_t)a[0]);
}

/* (Destination, Source, AllocateDestinationString) */
CALL(RtlDowncaseUnicodeString)
{
    const String source = *string(k, a[1]); /* may be the destination */
    const uint64_t status = call(k, f, "RtlUpcaseUnicodeString", a);
    if (status == NC_STATUS_SUCCESS) {
        uint16_t *to = at(k, string(k, a[0])->buffer);
        const uint16_t *from = at(k, source.buffer);
        for (unsigned i = 0; i < source.len / 2u; i++) {
            to[i] = downcase(from[i]);
        }
    }
    return status;
}

/* The console's code page is Latin-1. */

/* (Unicode, BytesInUnicodeBuffer, *BytesInUnicode, MultiByte, BytesInMultiByte) */
CALL(RtlMultiByteToUnicodeN)
{
    const uint32_t n = a[1] / 2 < a[4] ? a[1] / 2 : a[4];
    uint16_t *to = at(k, a[0]);
    const uint8_t *from = at(k, a[3]);
    for (uint32_t i = 0; i < n; i++) {
        to[i] = from[i];
    }
    wr_if(k, a[2], 2 * n);
    return NC_STATUS_SUCCESS;
}

/* (*BytesInUnicode, MultiByte, BytesInMultiByte) */
CALL(RtlMultiByteToUnicodeSize)
{
    wr(k, a[0], 2 * a[2]);
    return NC_STATUS_SUCCESS;
}

/* (MultiByte, BytesInMultiByteBuffer, *BytesInMultiByte, Unicode, BytesInUnicode) */
CALL(RtlUnicodeToMultiByteN)
{
    const uint32_t n = a[4] / 2 < a[1] ? a[4] / 2 : a[1];
    uint8_t *to = at(k, a[0]);
    const uint16_t *from = at(k, a[3]);
    for (uint32_t i = 0; i < n; i++) {
        to[i] = from[i] < 0x100 ? (uint8_t)from[i] : '?';
    }
    wr_if(k, a[2], n);
    return NC_STATUS_SUCCESS;
}

/* (*BytesInMultiByte, Unicode, BytesInUnicode) */
CALL(RtlUnicodeToMultiByteSize)
{
    wr(k, a[0], a[2] / 2);
    return NC_STATUS_SUCCESS;
}

/* ------------------------------------------------------------ numbers */

static uint32_t digit(uint32_t c)
{
    return c >= '0' && c <= '9' ? c - '0' : c >= 'A' && c <= 'F' ? c - 'A' + 10 : c >= 'a' && c <= 'f' ? c - 'a' + 10 : 99;
}

/* Character `n` of the text, 0 behind its end. */
static uint32_t character(const void *text, uint32_t n, uint32_t count, bool wide)
{
    return n >= count ? 0 : wide ? ((const uint16_t *)text)[n] : ((const uint8_t *)text)[n];
}

static uint64_t to_integer(NcKernel *k, const void *text, uint32_t count, bool wide, uint32_t base, uint32_t out)
{
    uint32_t n = 0, value = 0;
    uint32_t c;
    while ((c = character(text, n, count, wide)) && c <= ' ') {
        n++;
    }
    const bool minus = c == '-';
    n += c == '-' || c == '+';
    if (!base) {
        base = 10;
        if (character(text, n, count, wide) == '0') {
            const uint32_t kind = character(text, n + 1, count, wide);
            base = kind == 'x' ? 16 : kind == 'o' ? 8 : kind == 'b' ? 2 : 10;
            n += base == 10 ? 0 : 2;
        }
    } else if (base != 2 && base != 8 && base != 10 && base != 16) {
        return NC_STATUS_INVALID_PARAMETER;
    }
    for (uint32_t d; (d = digit(character(text, n, count, wide))) < base; n++) {
        value = value * base + d;
    }
    wr(k, out, minus ? 0u - value : value);
    return NC_STATUS_SUCCESS;
}

/* (String: ends with a zero, Base, *Value) */
CALL(RtlCharToInteger)
{
    return to_integer(k, at(k, a[0]), UINT32_MAX, false, a[1], a[2]);
}

/* (String, Base, *Value) */
CALL(RtlUnicodeStringToInteger)
{
    const String *s = string(k, a[0]);
    return to_integer(k, at(k, s->buffer), s->len / 2, true, a[1], a[2]);
}

/* The digits of `value` without a zero at the end; 0: no such base. */
static unsigned to_digits(uint32_t value, uint32_t base, char out[33])
{
    base = base ? base : 10;
    if (base != 2 && base != 8 && base != 10 && base != 16) {
        return 0;
    }
    char turned[33];
    unsigned n = 0;
    do {
        turned[n++] = "0123456789ABCDEF"[value % base];
        value /= base;
    } while (value);
    for (unsigned i = 0; i < n; i++) {
        out[i] = turned[n - 1 - i];
    }
    return n;
}

/* (Value, Base, OutputLength, String). A negative length fills up with zeros at the left. */
CALL(RtlIntegerToChar)
{
    char digits[33];
    const unsigned n = to_digits(a[0], a[1], digits);
    const int32_t len = (int32_t)a[2];
    const uint32_t room = len < 0 ? 0u - a[2] : a[2];
    if (!n) {
        return NC_STATUS_INVALID_PARAMETER;
    }
    if (n > room) {
        return STATUS_BUFFER_OVERFLOW;
    }
    char *to = at(k, a[3]);
    if (len < 0) {
        memset(to, '0', room - n);
        to += room - n;
    }
    memcpy(to, digits, n);
    if (len > 0 && n < room) {
        to[n] = 0;
    }
    return NC_STATUS_SUCCESS;
}

/* (Value, Base, String) */
CALL(RtlIntegerToUnicodeString)
{
    char digits[33];
    const unsigned n = to_digits(a[0], a[1], digits);
    String *s = string(k, a[2]);
    if (!n) {
        return NC_STATUS_INVALID_PARAMETER;
    }
    if (2 * n > s->max) {
        return STATUS_BUFFER_OVERFLOW;
    }
    uint16_t *to = at(k, s->buffer);
    for (unsigned i = 0; i < n; i++) {
        to[i] = (uint8_t)digits[i];
    }
    if (2 * n < s->max) {
        to[n] = 0;
    }
    s->len = (uint16_t)(2 * n);
    return NC_STATUS_SUCCESS;
}

static uint64_t both(uint32_t low, uint32_t high)
{
    return low | (uint64_t)high << 32;
}

/* (Multiplicand: 64 bits, Multiplier) */
CALL(RtlExtendedIntegerMultiply)
{
    return both(a[0], a[1]) * (uint64_t)(int64_t)(int32_t)a[2];
}

/* (Dividend: 64 bits, Divisor, *Remainder) */
CALL(RtlExtendedLargeIntegerDivide)
{
    const uint64_t dividend = both(a[0], a[1]);
    if (!a[2]) {
        return call(k, f, "ExRaiseStatus", (const uint32_t[]){0xC0000094u}); /* STATUS_INTEGER_DIVIDE_BY_ZERO */
    }
    wr_if(k, a[3], (uint32_t)(dividend % a[2]));
    return dividend / a[2];
}

/* (Dividend: 64 bits, MagicDivisor: 64 bits, ShiftCount) */
CALL(RtlExtendedMagicDivide)
{
    const int64_t dividend = (int64_t)both(a[0], a[1]);
    const uint64_t size = dividend < 0 ? 0u - (uint64_t)dividend : (uint64_t)dividend;
    const uint64_t high = (uint64_t)((unsigned __int128)size * both(a[2], a[3]) >> 64);
    const uint64_t result = high >> (a[4] & 63);
    return dividend < 0 ? 0u - result : result;
}

CALL(RtlUlongByteSwap)
{
    return __builtin_bswap32(a[0]);
}

CALL(RtlUshortByteSwap)
{
    return __builtin_bswap16((uint16_t)a[0]);
}

/* (*AccessMask, GenericMapping: read, write, execute, all) */
CALL(RtlMapGenericMask)
{
    uint32_t mask = rd(k, a[0]);
    for (unsigned i = 0; i < 4; i++) {
        if (mask & 0x80000000u >> i) {
            mask |= rd(k, a[1] + 4 * i);
        }
    }
    wr(k, a[0], mask & 0x0FFFFFFF);
    return 0;
}

/* ------------------------------------------------------------- printf */

typedef struct Text {
    char *out;
    uint32_t room, len; /* len goes on past the room */
} Text;

static void put(Text *t, char c)
{
    if (t->len < t->room) {
        t->out[t->len] = c;
    }
    t->len++;
}

/* A field of `width` with the text at one side. */
static void field(Text *t, const char *text, uint32_t len, const char *sign, int width, bool left, bool zeros)
{
    const int gap = width - (int)(len + strlen(sign));
    for (int i = 0; !left && !zeros && i < gap; i++) {
        put(t, ' ');
    }
    while (*sign) {
        put(t, *sign++);
    }
    for (int i = 0; !left && zeros && i < gap; i++) {
        put(t, '0');
    }
    for (uint32_t i = 0; i < len; i++) {
        put(t, text[i]);
    }
    for (int i = 0; left && i < gap; i++) {
        put(t, ' ');
    }
}

/* The C library's _vsnprintf of the time: -1 for what does not fit, and no zero at the end then. */
static uint64_t format(NcKernel *k, uint32_t out, uint32_t room, uint32_t text, uint32_t args)
{
    Text t = {at(k, out), room, 0};
    const char *p = at(k, text);
#define NEXT() (args += 4, rd(k, args - 4))
    for (; *p; p++) {
        if (*p != '%') {
            put(&t, *p);
            continue;
        }
        bool left = false, zeros = false, plus = false, space = false, alternate = false;
        for (p++;; p++) {
            if (*p == '-') {
                left = true;
            } else if (*p == '0') {
                zeros = true;
            } else if (*p == '+') {
                plus = true;
            } else if (*p == ' ') {
                space = true;
            } else if (*p == '#') {
                alternate = true;
            } else {
                break;
            }
        }
        int width = 0, precision = -1;
        if (*p == '*') {
            width = (int)NEXT();
            left |= width < 0;
            width = width < 0 ? -width : width;
            p++;
        } else {
            for (; *p >= '0' && *p <= '9'; p++) {
                width = width * 10 + (*p - '0');
            }
        }
        if (*p == '.') {
            precision = 0;
            if (*++p == '*') {
                precision = (int)NEXT();
                p++;
            } else {
                for (; *p >= '0' && *p <= '9'; p++) {
                    precision = precision * 10 + (*p - '0');
                }
            }
        }
        bool wide = false, narrow = false, twice = false;
        for (;; p++) {
            if (!strncmp(p, "I64", 3)) {
                twice = true;
                p += 2;
            } else if (!strncmp(p, "I32", 3)) {
                p += 2;
            } else if (*p == 'l' || *p == 'w') {
                twice |= *p == 'l' && p[1] == 'l';
                wide = true;
            } else if (*p == 'h') {
                narrow = true;
            } else if (*p != 'L') {
                break;
            }
        }
        char digits[400];
        const char *sign = "";
        uint32_t base = 10;
        switch (*p) {
        case 0:
            p--;
            continue;
        case 'c':
        case 'C':
            digits[0] = (char)NEXT();
            field(&t, digits, 1, "", width, left, false);
            continue;
        case 'S':
            wide = !narrow;
            /* fall through */
        case 's':
        case 'Z': {
            uint32_t from = NEXT();
            uint32_t len = precision >= 0 ? (uint32_t)precision : UINT32_MAX;
            if (*p == 'Z' && from) {
                const String *s = string(k, from);
                const uint32_t has = wide ? s->len / 2 : s->len;
                len = has < len ? has : len;
                from = s->buffer;
            }
            const void *source = from ? at(k, from) : wide ? (const void *)u"(null)" : "(null)";
            uint32_t n = 0;
            while (n < len && character(source, n, UINT32_MAX, wide)) {
                n++;
            }
            for (int i = n; !left && i < width; i++) {
                put(&t, ' ');
            }
            for (uint32_t i = 0; i < n; i++) {
                const uint32_t c = character(source, i, n, wide);
                put(&t, c < 0x100 ? (char)c : '?');
            }
            for (int i = n; left && i < width; i++) {
                put(&t, ' ');
            }
            continue;
        }
        case 'n':
            wr(k, NEXT(), t.len);
            continue;
        case 'e':
        case 'E':
        case 'f':
        case 'g':
        case 'G': {
            const uint32_t low = NEXT();
            const uint64_t bits = both(low, NEXT());
            double value;
            memcpy(&value, &bits, sizeof(value));
            const char spec[] = {'%', alternate ? '#' : '.', alternate ? '.' : '*', alternate ? '*' : *p, alternate ? *p : 0, 0};
            const bool minus = __builtin_signbit(value);
            snprintf(digits, sizeof(digits), spec, precision < 0 ? 6 : precision < 40 ? precision : 40, minus ? -value : value);
            /* Its exponents have three digits. */
            char *e = strpbrk(digits, "eE");
            if (e && (e[1] == '+' || e[1] == '-') && strlen(e) == 4) {
                memmove(e + 3, e + 2, 3);
                e[2] = '0';
            }
            sign = minus ? "-" : plus ? "+" : space ? " " : "";
            field(&t, digits, (uint32_t)strlen(digits), sign, width, left, zeros);
            continue;
        }
        case 'd':
        case 'i':
        case 'u':
            break;
        case 'o':
            base = 8;
            sign = alternate ? "0" : "";
            break;
        case 'p':
            precision = 8;
            /* fall through */
        case 'x':
        case 'X':
            base = 16;
            sign = !alternate ? "" : *p == 'x' ? "0x" : "0X";
            break;
        default:
            put(&t, *p); /* %% too */
            continue;
        }
        uint64_t value = NEXT();
        if (twice) {
            value |= (uint64_t)NEXT() << 32;
        } else if (*p == 'd' || *p == 'i') {
            value = narrow ? (uint64_t)(int64_t)(int16_t)value : (uint64_t)(int64_t)(int32_t)value;
        } else if (narrow) {
            value &= 0xFFFF;
        }
        if (*p == 'd' || *p == 'i') {
            const bool minus = (int64_t)value < 0;
            sign = minus ? "-" : plus ? "+" : space ? " " : "";
            value = minus ? 0u - value : value;
        } else if (!value) {
            sign = "";
        }
        char *end = digits + sizeof(digits), *first = end;
        const int least = precision < 0 ? 1 : precision < 300 ? precision : 300;
        for (; value || end - first < least; value /= base) {
            *--first = (*p == 'x' ? "0123456789abcdef" : "0123456789ABCDEF")[value % base];
        }
        field(&t, first, (uint32_t)(end - first), sign, width, left, zeros && precision < 0);
    }
#undef NEXT
    if (t.len < room) {
        t.out[t.len] = 0;
    }
    return t.len <= room ? t.len : UINT32_MAX;
}

/* What follows `n` arguments on the stack of a call. */
static uint32_t more_arguments(NcFrame *f, unsigned n)
{
    return nc_frame_gpr(f, NC_ESP) + 4 + 4 * n;
}

CALL(RtlSprintf)
{
    return format(k, a[0], INT32_MAX, a[1], more_arguments(f, 2));
}

CALL(RtlSnprintf)
{
    return format(k, a[0], a[1], a[2], more_arguments(f, 3));
}

CALL(RtlVsprintf)
{
    return format(k, a[0], INT32_MAX, a[1], a[2]);
}

CALL(RtlVsnprintf)
{
    return format(k, a[0], a[1], a[2], a[3]);
}

/* -------------------------------------------- lists and interlocked */

/* No other thread runs within a kernel call. */

/* (*Addend, Increment: 64 bits, Lock) -> what was there */
CALL(ExInterlockedAddLargeInteger)
{
    const uint64_t old = both(rd(k, a[0]), rd(k, a[0] + 4)), sum = old + both(a[1], a[2]);
    wr(k, a[0], (uint32_t)sum);
    wr(k, a[0] + 4, (uint32_t)(sum >> 32));
    return old;
}

/* (*Addend, Increment) */
CALL(ExInterlockedAddLargeStatistic)
{
    ExInterlockedAddLargeInteger(k, f, (const uint32_t[]){a[0], a[1], 0});
    return 0;
}

/* (*Destination, *Exchange, *Comparand) -> what was there */
CALL(ExInterlockedCompareExchange64)
{
    const uint64_t old = both(rd(k, a[0]), rd(k, a[0] + 4));
    if (old == both(rd(k, a[2]), rd(k, a[2] + 4))) {
        const uint32_t low = rd(k, a[1]), high = rd(k, a[1] + 4);
        wr(k, a[0], low);
        wr(k, a[0] + 4, high);
    }
    return old;
}

/* LIST_ENTRY: next, previous */
static void list_init(NcKernel *k, uint32_t head)
{
    wr(k, head, head);
    wr(k, head + 4, head);
}

static void list_insert(NcKernel *k, uint32_t entry, uint32_t before)
{
    const uint32_t previous = rd(k, before + 4);
    wr(k, entry, before);
    wr(k, entry + 4, previous);
    wr(k, previous, entry);
    wr(k, before + 4, entry);
}

/* 0: there is none. */
static uint32_t list_take_first(NcKernel *k, uint32_t head)
{
    const uint32_t entry = rd(k, head);
    if (entry == head) {
        return 0;
    }
    const uint32_t next = rd(k, entry);
    wr(k, head, next);
    wr(k, next + 4, head);
    return entry;
}

/* (ListHead, ListEntry) -> the neighbour until now, if any */
CALL(ExfInterlockedInsertHeadList)
{
    const uint32_t first = rd(k, a[0]);
    list_insert(k, a[1], first);
    return first == a[0] ? 0 : first;
}

CALL(ExfInterlockedInsertTailList)
{
    const uint32_t last = rd(k, a[0] + 4);
    list_insert(k, a[1], a[0]);
    return last == a[0] ? 0 : last;
}

CALL(ExfInterlockedRemoveHeadList)
{
    return list_take_first(k, a[0]);
}

/* SLIST_HEADER: the first entry, how many there are, how many there ever were */
static void slist_set(NcKernel *k, uint32_t head, uint32_t first, int more)
{
    uint16_t *counts = at(k, head + 4);
    wr(k, head, first);
    counts[0] = (uint16_t)(counts[0] + more);
    counts[1] = (uint16_t)(counts[1] + (more > 0));
}

/* (ListHead, ListEntry) -> the first until now */
CALL(InterlockedPushEntrySList)
{
    const uint32_t first = rd(k, a[0]);
    wr(k, a[1], first);
    slist_set(k, a[0], a[1], 1);
    return first;
}

/* (ListHead) */
CALL(InterlockedPopEntrySList)
{
    const uint32_t first = rd(k, a[0]);
    if (first) {
        slist_set(k, a[0], rd(k, first), -1);
    }
    return first;
}

/* (ListHead) -> all of it */
CALL(InterlockedFlushSList)
{
    const uint32_t first = rd(k, a[0]);
    slist_set(k, a[0], 0, -*(uint16_t *)at(k, a[0] + 4));
    return first;
}

/* ------------------------------------------------ exceptions, debugger */

/* (ExceptionRecord) */
CALL(ExRaiseException)
{
    return call(k, f, "RtlRaiseException", a);
}

/* (Status) */
CALL(ExRaiseStatus)
{
    const uint32_t from = rd(k, nc_frame_gpr(f, NC_ESP));
    if (nc_seh_exception(k, f, a[0], from, 0, 0, 0)) {
        k->redirected = true;
    } else {
        nc_kernel_request_stop(k, f, "status %08x raised from %08x, and nobody handles it", a[0], from);
    }
    return 0;
}

/* (BugCheckCode, four parameters) */
CALL(KeBugCheckEx)
{
    nc_kernel_request_stop(k, f, "KeBugCheckEx(%08x, %08x, %08x, %08x, %08x)", a[0], a[1], a[2], a[3], a[4]);
    return 0;
}

static const char *or_none(NcKernel *k, uint32_t text)
{
    return text ? at(k, text) : "";
}

/* (FailedAssertion, FileName, LineNumber, Message) */
CALL(RtlAssert)
{
    nc_log("hakuX-native-dbg", "assertion failed: %s %s, %s line %u", or_none(k, a[3]), or_none(k, a[0]), or_none(k, a[1]),
           a[2]);
    return 0;
}

/* (ApiName, Expression, Message) */
CALL(RtlRip)
{
    nc_log("hakuX-native-dbg", "RIP: %s: %s %s", or_none(k, a[0]), or_none(k, a[1]), or_none(k, a[2]));
    return 0;
}

/* (Prompt, Response, MaximumResponseLength) -> the length of the answer, which nobody gives */
CALL(DbgPrompt)
{
    nc_log("hakuX-native-dbg", "asks: %s", or_none(k, a[0]));
    return 0;
}

/* (Status) */
CALL(DbgBreakPointWithStatus)
{
    return call(k, f, "DbgBreakPoint", a);
}

/* Without a debugger, and without the memory that is set apart for one. */
CALL(nothing)
{
    return 0;
}

/* EBP leads to the caller's and the return address. -> how many were written */
static uint32_t callers(NcKernel *k, NcFrame *f, uint32_t skip, uint32_t count, uint32_t out)
{
    uint32_t ebp = nc_frame_gpr(f, NC_EBP), n = 0;
    while (n < count + skip) {
        if (ebp & 3 || nc_vm_phys(k->vm, ebp) == UINT32_MAX || nc_vm_phys(k->vm, ebp + 4) == UINT32_MAX) {
            break;
        }
        const uint32_t from = rd(k, ebp + 4), next = rd(k, ebp);
        if (!from) {
            break;
        }
        if (n >= skip) {
            wr(k, out + 4 * (n - skip), from);
        }
        n++;
        if (next <= ebp) {
            break;
        }
        ebp = next;
    }
    return n > skip ? n - skip : 0;
}

/* (*Callers, Count, Flags) */
CALL(RtlWalkFrameChain)
{
    return callers(k, f, 0, a[1], a[0]);
}

/* (FramesToSkip, FramesToCapture, *BackTrace, *BackTraceHash) */
CALL(RtlCaptureStackBackTrace)
{
    const uint32_t n = callers(k, f, a[0], a[1], a[2]);
    uint32_t hash = 0;
    for (uint32_t i = 0; i < n; i++) {
        hash += rd(k, a[2] + 4 * i);
    }
    wr_if(k, a[3], hash);
    return n;
}

/* (*CallersAddress, *CallersCaller) */
CALL(RtlGetCallersAddress)
{
    const uint32_t scratch = nc_pool_alloc(k, 16);
    if (scratch) {
        wr(k, scratch, 0);
        wr(k, scratch + 4, 0);
        callers(k, f, 0, 2, scratch);
        wr_if(k, a[0], rd(k, scratch));
        wr_if(k, a[1], rd(k, scratch + 4));
        nc_pool_free(k, scratch, 16);
    }
    return 0;
}

/* ---------------------------------------------------- threads, objects */

/* Kernel APCs never come between a thread's instructions, so a critical region is nothing. */

CALL(RtlEnterCriticalSectionAndRegion)
{
    return call(k, f, "RtlEnterCriticalSection", a);
}

CALL(RtlLeaveCriticalSectionAndRegion)
{
    return call(k, f, "RtlLeaveCriticalSection", a);
}

/* (Event, *Thread) */
CALL(KeSetEventBoostPriority)
{
    nc_ke_set_event(k, a[0]);
    return 0;
}

/* (*ThreadHandle, *ThreadId, StartRoutine, StartContext, DebuggerThread) */
CALL(PsCreateSystemThread)
{
    const uint32_t ex[] = {a[0], 0, 0x3000, 0, a[1], a[2], a[3], 0, a[4], 0};
    return call(k, f, "PsCreateSystemThreadEx", ex);
}

/* (*Statistics: Length, ThreadCount, HandleCount) */
CALL(PsQueryStatistics)
{
    if (rd(k, a[0]) != 12) {
        return NC_STATUS_INVALID_PARAMETER;
    }
    uint32_t threads = 0, handles = 0;
    for (unsigned i = 0; i < k->threads_hi; i++) {
        threads += k->threads[i].state != NC_T_FREE && k->threads[i].state != NC_T_TERMINATED;
    }
    for (unsigned i = 0; i < NC_MAX_HANDLES; i++) {
        handles += k->handle_table[i].object != 0;
    }
    wr(k, a[0] + 4, threads);
    wr(k, a[0] + 8, handles);
    return NC_STATUS_SUCCESS;
}

/* What is behind the handle, when it is of this type. */
static uint64_t object_of(NcKernel *k, uint32_t handle, enum NcObType want, uint32_t *object)
{
    enum NcObType type;
    *object = nc_ob_lookup(k, handle, &type);
    return !*object ? NC_STATUS_INVALID_HANDLE : type != want ? NC_STATUS_OBJECT_TYPE_MISMATCH : NC_STATUS_SUCCESS;
}

/* DISPATCHER_HEADER: the type is its first byte, the state is at 4. */
#define SIGNAL_STATE 4u

/* (Handle, *Information: type, state) */
CALL(NtQueryEvent)
{
    uint32_t object;
    const uint64_t status = object_of(k, a[0], NC_OB_EVENT, &object);
    if (status == NC_STATUS_SUCCESS) {
        const uint8_t type = *(uint8_t *)at(k, object);
        if (type > 1) {
            return NC_STATUS_OBJECT_TYPE_MISMATCH; /* a completion port */
        }
        wr(k, a[1], type);
        wr(k, a[1] + 4, rd(k, object + SIGNAL_STATE));
    }
    return status;
}

/* (Handle, *Information: count, limit) */
CALL(NtQuerySemaphore)
{
    uint32_t object;
    const uint64_t status = object_of(k, a[0], NC_OB_SEMAPHORE, &object);
    if (status == NC_STATUS_SUCCESS) {
        wr(k, a[1], rd(k, object + SIGNAL_STATE));
        wr(k, a[1] + 4, rd(k, object + 0x10));
    }
    return status;
}

/* (Handle, *Information: count, a byte for owned by the caller, a byte for abandoned) */
CALL(NtQueryMutant)
{
    uint32_t object;
    const uint64_t status = object_of(k, a[0], NC_OB_MUTANT, &object);
    if (status == NC_STATUS_SUCCESS) {
        uint8_t *flags = at(k, a[1] + 4);
        wr(k, a[1], rd(k, object + SIGNAL_STATE));
        flags[0] = k->current && rd(k, object + 0x18) == k->current->ethread;
        flags[1] = *(uint8_t *)at(k, object + 0x1C);
    }
    return status;
}

/* In front of an object: how many hold it, how many handles it has, its type. */
#define OB_HEADER 0x10u

/* (Object) */
CALL(ObfReferenceObject)
{
    wr(k, a[0] - OB_HEADER, rd(k, a[0] - OB_HEADER) + 1);
    return 0;
}

/* (Object, ObjectType) */
CALL(ObReferenceObjectByPointer)
{
    if (a[1] && rd(k, a[0] - OB_HEADER + 8) != a[1]) {
        return NC_STATUS_OBJECT_TYPE_MISMATCH;
    }
    return ObfReferenceObject(k, f, a);
}

/* (Object, ObjectType, *Handle) */
CALL(ObOpenObjectByPointer)
{
    const uint32_t type = rd(k, a[0] - OB_HEADER + 8);
    if (a[1] && type != a[1]) {
        return NC_STATUS_OBJECT_TYPE_MISMATCH;
    }
    for (unsigned t = 0; t < NC_OB_TYPES; t++) {
        if (k->type_va[t] == type) {
            const uint32_t handle = nc_ob_handle(k, a[0], (enum NcObType)t);
            wr(k, a[2], handle);
            return handle ? NC_STATUS_SUCCESS : NC_STATUS_INSUFFICIENT_RESOURCES;
        }
    }
    return NC_STATUS_OBJECT_TYPE_MISMATCH;
}

/* (ObjectAttributes, ObjectType, ParseContext, *Handle). hakuX keeps no names of events and the like. */
CALL(ObOpenObjectByName)
{
    wr(k, a[3], 0);
    return STATUS_OBJECT_NAME_NOT_FOUND;
}

/* As NtCreateFile, with Options at the end. */
CALL(IoCreateFile)
{
    return call(k, f, "NtCreateFile", a);
}

/* (FileHandle, Event, ApcRoutine, ApcContext, IoStatusBlock, SegmentArray, Length, ByteOffset): as
 * NtWriteFile, from the pages the array names. */
CALL(NtWriteFileGather)
{
    const uint32_t len = a[6];
    if (!nc_kernel_resident(k, a[5], nc_align_up(len, NC_PAGE) / NC_PAGE * 4, false)) {
        return 0;
    }
    for (uint32_t done = 0; done < len; done += NC_PAGE) {
        if (!nc_kernel_resident(k, rd(k, a[5] + done / NC_PAGE * 4), 1, false)) {
            return 0; /* the title maps it, and calls again */
        }
    }
    const uint32_t gathered = (uint32_t)call(k, f, "ExAllocatePool", (const uint32_t[]){len ? len : 1});
    if (!gathered) {
        return NC_STATUS_INSUFFICIENT_RESOURCES;
    }
    for (uint32_t done = 0; done < len; done += NC_PAGE) {
        const uint32_t page = rd(k, a[5] + done / NC_PAGE * 4) & ~(NC_PAGE - 1);
        memcpy(at(k, gathered + done), at(k, page), len - done < NC_PAGE ? len - done : NC_PAGE);
    }
    const uint32_t write[] = {a[0], a[1], a[2], a[3], a[4], gathered, len, a[7]};
    const uint64_t status = call(k, f, "NtWriteFile", write);
    call(k, f, "ExFreePool", &gathered);
    return status;
}

/* -------------------------------------------------------------- queues */

/* KQUEUE: a dispatcher header whose state is the number of entries, their list, how many threads work
 * on one, how many may, the list of those. */
#define QUEUE_TYPE 4
#define QUEUE_ENTRIES 0x10u
#define QUEUE_CURRENT 0x18u
#define QUEUE_MAXIMUM 0x1Cu
#define QUEUE_THREADS 0x20u
#define QUEUE_SIZE 0x28u

/* An entry of a completion port. */
#define PACKET_KEY 0x08u
#define PACKET_APC 0x0Cu
#define PACKET_STATUS 0x10u
#define PACKET_INFORMATION 0x14u
#define PACKET_SIZE 0x18u

/* Threads that wait for an entry, the first first. */
typedef struct Waiter {
    NcThread *thread; /* NULL: none */
    uint32_t id, queue;
    uint64_t order;
    /* For NtRemoveIoCompletion: *KeyContext, *ApcContext, *IoStatusBlock. */
    bool packet;
    uint32_t out[3];
} Waiter;

static Waiter g_waiters[NC_MAX_THREADS];
static uint64_t g_order;

/* The wait may have ended with its time. hakuX sees one for a dispatcher object, which is never
 * signalled: the state is only more than 0 while no thread waits. */
static bool still_waits(const Waiter *w)
{
    return w->thread && w->thread->id == w->id && w->thread->state == NC_T_WAITING && w->thread->wait.count == 1 &&
           w->thread->wait.objects[0] == w->queue;
}

static void unpack(NcKernel *k, const uint32_t out[3], uint32_t packet)
{
    wr(k, out[0], rd(k, packet + PACKET_KEY));
    wr(k, out[1], rd(k, packet + PACKET_APC));
    wr(k, out[2], rd(k, packet + PACKET_STATUS));
    wr(k, out[2] + 4, rd(k, packet + PACKET_INFORMATION));
    nc_pool_free(k, packet, PACKET_SIZE);
}

static void queue_init(NcKernel *k, uint32_t queue, uint32_t count)
{
    memset(at(k, queue), 0, QUEUE_SIZE);
    *(uint8_t *)at(k, queue) = QUEUE_TYPE;
    *((uint8_t *)at(k, queue) + 2) = QUEUE_SIZE / 4;
    list_init(k, queue + 8);
    list_init(k, queue + QUEUE_ENTRIES);
    list_init(k, queue + QUEUE_THREADS);
    wr(k, queue + QUEUE_MAXIMUM, count ? count : 1);
    for (unsigned i = 0; i < NC_MAX_THREADS; i++) {
        if (g_waiters[i].queue == queue) {
            g_waiters[i].thread = NULL; /* of what was at this address before */
        }
    }
}

/* -> how many entries there were */
static uint32_t queue_insert(NcKernel *k, uint32_t queue, uint32_t entry, bool first)
{
    const uint32_t old = rd(k, queue + SIGNAL_STATE);
    Waiter *next = NULL;
    for (unsigned i = 0; i < NC_MAX_THREADS && !old; i++) {
        Waiter *w = &g_waiters[i];
        if (w->queue == queue && still_waits(w) && (!next || w->order < next->order)) {
            next = w;
        }
    }
    if (next) {
        NcThread *thread = next->thread;
        next->thread = NULL;
        if (next->packet) {
            unpack(k, next->out, entry);
        }
        nc_ke_wake(k, thread, next->packet ? NC_STATUS_SUCCESS : entry);
        return old;
    }
    list_insert(k, entry, first ? rd(k, queue + QUEUE_ENTRIES) : queue + QUEUE_ENTRIES);
    wr(k, queue + SIGNAL_STATE, old + 1);
    return old;
}

/* Gives an entry, or lets the thread wait: `timeout` is the address of one as in KeWaitForSingleObject. */
static uint64_t queue_remove(NcKernel *k, uint32_t queue, uint32_t timeout, const uint32_t *out)
{
    const uint32_t entry = list_take_first(k, queue + QUEUE_ENTRIES);
    if (entry) {
        wr(k, queue + SIGNAL_STATE, rd(k, queue + SIGNAL_STATE) - 1);
        if (!out) {
            return entry;
        }
        unpack(k, out, entry);
        return NC_STATUS_SUCCESS;
    }
    uint64_t deadline = 0;
    if (timeout) {
        int64_t ticks = (int64_t)both(rd(k, timeout), rd(k, timeout + 4));
        ticks = ticks <= 0 ? -ticks : ticks - (int64_t)nc_ke_system_time();
        if (ticks <= 0) {
            return NC_STATUS_TIMEOUT;
        }
        deadline = nc_ke_now_ns() + (uint64_t)ticks * 100;
    }
    NcThread *thread = k->current;
    Waiter *w = &g_waiters[thread - k->threads];
    *w = (Waiter){.thread = thread, .id = thread->id, .queue = queue, .order = g_order++, .packet = out != NULL};
    if (out) {
        memcpy(w->out, out, sizeof(w->out));
    }
    nc_ke_block(k);
    thread->wait.objects[0] = queue;
    thread->wait.count = 1;
    if (deadline) {
        thread->wait.deadline_ns = deadline;
        if (!k->wait_due_ns || deadline < k->wait_due_ns) {
            k->wait_due_ns = deadline;
            nc_kernel_clock_arm(k);
        }
    }
    return NC_STATUS_TIMEOUT; /* unless it is woken */
}

/* (Queue, Count) */
CALL(KeInitializeQueue)
{
    queue_init(k, a[0], a[1]);
    return 0;
}

/* (Queue, Entry) */
CALL(KeInsertQueue)
{
    return queue_insert(k, a[0], a[1], false);
}

CALL(KeInsertHeadQueue)
{
    return queue_insert(k, a[0], a[1], true);
}

/* (Queue, WaitMode, *Timeout) -> the entry, or STATUS_TIMEOUT */
CALL(KeRemoveQueue)
{
    return queue_remove(k, a[0], a[2], NULL);
}

/* (Queue) -> the first of its entries, which stay linked */
CALL(KeRundownQueue)
{
    const uint32_t head = a[0] + QUEUE_ENTRIES, first = rd(k, head);
    if (first == head) {
        return 0;
    }
    const uint32_t last = rd(k, head + 4);
    wr(k, first + 4, last);
    wr(k, last, first);
    list_init(k, head);
    wr(k, a[0] + SIGNAL_STATE, 0);
    return first;
}

/* A completion port is a queue. hakuX has no type of object for it, so it counts as an event. */
static uint64_t port_of(NcKernel *k, uint32_t handle, uint32_t *queue)
{
    const uint64_t status = object_of(k, handle, NC_OB_EVENT, queue);
    return status == NC_STATUS_SUCCESS && *(uint8_t *)at(k, *queue) != QUEUE_TYPE ? NC_STATUS_OBJECT_TYPE_MISMATCH : status;
}

/* (*Handle, DesiredAccess, ObjectAttributes, Count) */
CALL(NtCreateIoCompletion)
{
    const uint32_t queue = nc_ob_create(k, NC_OB_EVENT, QUEUE_SIZE);
    if (!queue) {
        return NC_STATUS_INSUFFICIENT_RESOURCES;
    }
    queue_init(k, queue, a[3]);
    const uint32_t handle = nc_ob_handle(k, queue, NC_OB_EVENT);
    wr(k, a[0], handle);
    return handle ? NC_STATUS_SUCCESS : NC_STATUS_INSUFFICIENT_RESOURCES;
}

/* (IoCompletion, KeyContext, ApcContext, IoStatus, IoStatusInformation) */
CALL(IoSetIoCompletion)
{
    const uint32_t packet = nc_pool_alloc(k, PACKET_SIZE);
    if (!packet) {
        return NC_STATUS_INSUFFICIENT_RESOURCES;
    }
    for (unsigned i = 0; i < 4; i++) {
        wr(k, packet + PACKET_KEY + 4 * i, a[1 + i]);
    }
    queue_insert(k, a[0], packet, false);
    return NC_STATUS_SUCCESS;
}

/* The same with a handle. */
CALL(NtSetIoCompletion)
{
    uint32_t queue;
    const uint64_t status = port_of(k, a[0], &queue);
    return status == NC_STATUS_SUCCESS ? IoSetIoCompletion(k, f, (const uint32_t[]){queue, a[1], a[2], a[3], a[4]}) : status;
}

/* (Handle, *KeyContext, *ApcContext, *IoStatusBlock, *Timeout) */
CALL(NtRemoveIoCompletion)
{
    uint32_t queue;
    const uint64_t status = port_of(k, a[0], &queue);
    return status == NC_STATUS_SUCCESS ? queue_remove(k, queue, a[4], a + 1) : status;
}

/* (Handle, *Information: how many entries) */
CALL(NtQueryIoCompletion)
{
    uint32_t queue;
    const uint64_t status = port_of(k, a[0], &queue);
    if (status == NC_STATUS_SUCCESS) {
        wr(k, a[1], rd(k, queue + SIGNAL_STATE));
    }
    return status;
}

void ucl_xbox_more_kernel(NcKernel *k)
{
    static const struct {
        const char *name;
        NcKFn function;
    } functions[] = {
#define F(name) {#name, name}
        F(RtlAppendStringToString), F(RtlAppendUnicodeStringToString), F(RtlAppendUnicodeToString),
        F(RtlCopyString), F(RtlCopyUnicodeString), F(RtlCreateUnicodeString),
        F(RtlCompareUnicodeString), F(RtlEqualUnicodeString),
        F(RtlDowncaseUnicodeChar), F(RtlDowncaseUnicodeString),
        F(RtlMultiByteToUnicodeN), F(RtlMultiByteToUnicodeSize),
        F(RtlUnicodeToMultiByteN), F(RtlUnicodeToMultiByteSize),
        F(RtlCharToInteger), F(RtlUnicodeStringToInteger), F(RtlIntegerToChar), F(RtlIntegerToUnicodeString),
        F(RtlExtendedIntegerMultiply), F(RtlExtendedLargeIntegerDivide), F(RtlExtendedMagicDivide),
        F(RtlUlongByteSwap), F(RtlUshortByteSwap), F(RtlMapGenericMask),
        F(RtlSprintf), F(RtlSnprintf), F(RtlVsprintf), F(RtlVsnprintf),
        F(ExInterlockedAddLargeInteger), F(ExInterlockedAddLargeStatistic), F(ExInterlockedCompareExchange64),
        F(ExfInterlockedInsertHeadList), F(ExfInterlockedInsertTailList), F(ExfInterlockedRemoveHeadList),
        F(InterlockedPushEntrySList), F(InterlockedPopEntrySList), F(InterlockedFlushSList),
        F(ExRaiseException), F(ExRaiseStatus), {"RtlRaiseStatus", ExRaiseStatus}, F(KeBugCheckEx),
        F(RtlAssert), F(RtlRip), F(DbgPrompt), F(DbgBreakPointWithStatus),
        {"DbgLoadImageSymbols", nothing}, {"DbgUnLoadImageSymbols", nothing},
        {"MmDbgAllocateMemory", nothing}, {"MmDbgFreeMemory", nothing}, {"MmDbgQueryAvailablePages", nothing},
        {"MmDbgWriteCheck", nothing}, {"MmDbgReleaseAddress", nothing},
        F(RtlWalkFrameChain), F(RtlCaptureStackBackTrace), F(RtlGetCallersAddress),
        F(RtlEnterCriticalSectionAndRegion), F(RtlLeaveCriticalSectionAndRegion),
        F(KeSetEventBoostPriority), F(PsCreateSystemThread), F(PsQueryStatistics),
        F(NtQueryEvent), F(NtQuerySemaphore), F(NtQueryMutant),
        F(ObfReferenceObject), F(ObReferenceObjectByPointer), F(ObOpenObjectByPointer), F(ObOpenObjectByName),
        {"ObMakeTemporaryObject", nothing}, /* without names, all are */
        F(IoCreateFile), F(NtWriteFileGather),
        F(KeInitializeQueue), F(KeInsertQueue), F(KeInsertHeadQueue), F(KeRemoveQueue), F(KeRundownQueue),
        F(NtCreateIoCompletion), F(IoSetIoCompletion), F(NtSetIoCompletion), F(NtRemoveIoCompletion),
        F(NtQueryIoCompletion),
        /* DPCs run as soon as they may, and the disc is the host's to cache. */
        {"HalRequestSoftwareInterrupt", nothing}, {"HalClearSoftwareInterrupt", nothing},
        {"FscInvalidateIdleBlocks", nothing},
        /* It would tell the next title what this one left. */
        {"HalWriteSMCScratchRegister", nothing},
#undef F
    };
    memset(g_waiters, 0, sizeof(g_waiters));
    for (unsigned i = 0; i < sizeof(functions) / sizeof(functions[0]); i++) {
        nc_kernel_impl(k, functions[i].name, functions[i].function);
    }
}
