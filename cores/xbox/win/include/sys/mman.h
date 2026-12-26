/* The part of mmap that hakuX uses, for Windows (mman.c). */
#ifndef UCL_XBOX_SYS_MMAN_H
#define UCL_XBOX_SYS_MMAN_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define PROT_NONE 0
#define PROT_READ 1
#define PROT_WRITE 2

#define MAP_SHARED 0x01
#define MAP_PRIVATE 0x02
#define MAP_FIXED 0x10
#define MAP_ANONYMOUS 0x20
#define MAP_NORESERVE 0x4000
#define MAP_FAILED ((void *)-1)

/*
 * What works:
 *  - a private, anonymous PROT_NONE mapping: the one reservation that MAP_FIXED places others in;
 *  - MAP_SHARED of a descriptor from win_memfd, there in steps of 4 KiB, or anywhere;
 *  - MAP_FIXED, private, anonymous, PROT_NONE: takes a range of the reservation back;
 *  - a private, readable mapping of a file: a copy of it.
 */
void *mmap(void *address, size_t len, int prot, int flags, int fd, int64_t offset);
int munmap(void *address, size_t len);
/* The range may span mappings. */
int mprotect(void *address, size_t len, int prot);

/* Memory that can be mapped more than once. The descriptor is only for mmap. -1: none left. */
int win_memfd(size_t size);

#ifdef __cplusplus
}
#endif

#endif
