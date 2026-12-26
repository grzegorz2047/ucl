/* The network needs one, and there is none: native/net/net.c leaves it off (src/no_net.c). */
#include <errno.h>
#define EFD_NONBLOCK 0
#define EFD_CLOEXEC 0
#define eventfd(value, flags) (errno = ENOSYS, -1)
