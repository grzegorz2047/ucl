/* For native/net/net.c, whose thread waits for the backends' sockets. */
#ifndef UCL_WIN_POLL_H
#define UCL_WIN_POLL_H
#include <winsock2.h>
typedef unsigned long nfds_t;
static inline int poll(struct pollfd *fds, nfds_t n, int timeout)
{
    return WSAPoll(fds, n, timeout);
}
#endif
