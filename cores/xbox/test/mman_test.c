/*
 * The console's memory as hakuX maps it: every page of RAM visible in the large windows and wherever
 * else it is mapped, in steps of 4 KiB.
 *
 *   gcc -O1 -Wall -Wextra -Werror -Iwin/include test/mman_test.c win/mman.c -o mman_test    (Windows)
 */
#include <errno.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>

#include <windows.h>

#define PAGE 0x1000u
#define RAM (64u << 20)
#define WINDOW 0x80000000u
#define GUARD 0x10000u

static int g_checks;
#define CHECK(what)                                                                                             \
    do {                                                                                                        \
        g_checks++;                                                                                             \
        if (!(what)) {                                                                                          \
            printf("%s:%d: %s (errno %d, error %lu)\n", __FILE__, __LINE__, #what, errno, GetLastError());      \
            exit(1);                                                                                            \
        }                                                                                                       \
    } while (0)

static DWORD protection_at(const void *at)
{
    MEMORY_BASIC_INFORMATION info;
    CHECK(VirtualQuery(at, &info, sizeof(info)));
    return info.State == MEM_COMMIT ? info.Protect : 0;
}

int main(void)
{
    const size_t space = (1ull << 32) + 2 * GUARD;
    uint8_t *reserved = mmap(NULL, space, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
    CHECK(reserved != MAP_FAILED);
    uint8_t *base = reserved + GUARD;
    const int fd = win_memfd(RAM);
    CHECK(fd >= 0);
    uint8_t *phys = mmap(NULL, RAM, PROT_READ | PROT_WRITE, MAP_SHARED, fd, 0);
    CHECK(phys != MAP_FAILED);

    const int rw = PROT_READ | PROT_WRITE, fixed = MAP_SHARED | MAP_FIXED;
    CHECK(mmap(base + WINDOW, RAM, rw, fixed, fd, 0) == base + WINDOW);
    base[WINDOW + 0x5123] = 0x42;
    CHECK(phys[0x5123] == 0x42);

    /* An address and an offset that are multiples of 4 KiB only. */
    uint8_t *odd = base + 0x11000;
    CHECK(mmap(odd, 3 * PAGE, rw, fixed, fd, 0x5000) == odd);
    CHECK(odd[0x123] == 0x42);
    odd[2 * PAGE + 7] = 9;
    CHECK(base[WINDOW + 0x7007] == 9);
    CHECK(protection_at(odd - PAGE) == 0 && protection_at(odd + 3 * PAGE) == 0);

    /* The middle page goes elsewhere, then away. */
    CHECK(mmap(odd + PAGE, PAGE, rw, fixed, fd, RAM - PAGE) == odd + PAGE);
    odd[PAGE] = 3;
    CHECK(phys[RAM - PAGE] == 3 && phys[0x6000] == 0);
    CHECK(mmap(odd + PAGE, PAGE, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == odd + PAGE);
    CHECK(protection_at(odd + PAGE) == 0);
    CHECK(odd[0x123] == 0x42 && odd[2 * PAGE + 7] == 9);
    CHECK(mmap(odd, 3 * PAGE, rw, fixed, fd, 0x5000) == odd);
    CHECK(odd[2 * PAGE + 7] == 9);

    /* Write tracking: one page in each view. */
    CHECK(!mprotect(odd, 2 * PAGE, PROT_READ));
    CHECK(protection_at(odd) == PAGE_READONLY && protection_at(odd + PAGE) == PAGE_READONLY);
    CHECK(protection_at(odd + 2 * PAGE) == PAGE_READWRITE);
    CHECK(!mprotect(base + WINDOW + 0x5000, PAGE, PROT_READ));
    CHECK(protection_at(base + WINDOW + 0x5000) == PAGE_READONLY);
    CHECK(protection_at(base + WINDOW + 0x6000) == PAGE_READWRITE);
    CHECK(protection_at(phys + 0x5000) == PAGE_READWRITE);
    CHECK(!mprotect(base + WINDOW + 0x4000, 4 * PAGE, PROT_NONE));
    CHECK(protection_at(base + WINDOW + 0x7000) == PAGE_NOACCESS);
    CHECK(!mprotect(base + WINDOW + 0x4000, 4 * PAGE, rw));
    CHECK(mprotect(base + 0x100000, PAGE, rw) != 0);

    /* A large piece, of which a part goes away. */
    uint8_t *large = base + 0x8000000;
    CHECK(mmap(large, 20u << 20, rw, fixed, fd, 0x3000) == large);
    CHECK(mmap(large + (4u << 20), 8u << 20, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) ==
          large + (4u << 20));
    CHECK(protection_at(large + (4u << 20)) == 0 && large[0x2123] == 0x42);
    CHECK(protection_at(large + (12u << 20)) == PAGE_READWRITE);

    /* All of RAM in single pages, in the opposite order, as a title could have it. */
    LARGE_INTEGER start, end, frequency;
    QueryPerformanceFrequency(&frequency);
    QueryPerformanceCounter(&start);
    uint8_t *all = base + 0x1000000;
    for (uint32_t at = 0; at < RAM; at += PAGE) {
        CHECK(mmap(all + at, PAGE, rw, fixed, fd, RAM - PAGE - at) == all + at);
    }
    QueryPerformanceCounter(&end);
    printf("%.2f us for each page\n", (double)(end.QuadPart - start.QuadPart) * 1e6 / (double)frequency.QuadPart / (RAM / PAGE));
    for (uint32_t at = 0; at < RAM; at += PAGE) {
        *(uint32_t *)(all + at) = at;
    }
    for (uint32_t at = 0; at < RAM; at += PAGE) {
        CHECK(*(uint32_t *)(phys + RAM - PAGE - at) == at);
    }
    CHECK(mmap(all, RAM / 2, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS | MAP_FIXED | MAP_NORESERVE, -1, 0) == all);
    CHECK(protection_at(all) == 0 && protection_at(all + RAM / 2) == PAGE_READWRITE);

    /* A file. */
    FILE *file = tmpfile();
    CHECK(file && fwrite("contents", 1, 8, file) == 8 && !fflush(file));
    char *copy = mmap(NULL, 8, PROT_READ, MAP_PRIVATE, _fileno(file), 0);
    CHECK(copy != MAP_FAILED && !memcmp(copy, "contents", 8));
    CHECK(!munmap(copy, 8) && !munmap(phys, RAM));
    printf("%d checks, 0 failed\n", g_checks);
    return 0;
}
