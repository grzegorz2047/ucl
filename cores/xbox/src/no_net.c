/*
 * The parts of hakuX's network (native/net) that are not built in: `nat` everywhere, as it needs
 * libslirp, and on Windows also `lan` and `kai`, which are written for POSIX sockets. A title that is
 * asked to use one finds no cable in the console.
 */
#include "native/core/nc.h"
#include "native/net/net.h"

static bool none(void)
{
    nc_log("ucl", "this kind of network is not built in");
    return false;
}

const NcNetBackend nc_net_nat = {.name = "nat", .init = none};
#ifdef _WIN32
const NcNetBackend nc_net_lan = {.name = "lan", .init = none}, nc_net_kai = {.name = "kai", .init = none};
#endif
