/*
 * The faults hakuX works by: device registers, memory the GPU follows, and pages the title maps as it
 * goes. The rest is a crash, of the title or of the core.
 */
#include "ucl_xbox_core.h"

#include "native/core/jmp.h"
#include "native/core/mmio.h"

#ifdef _WIN32
#include <windows.h>
#endif
#include <signal.h>

/* native/kernel/kernel.c: the page INVLPG names, or that it is not known (all are looked at then) */
uint32_t g_xog_invlpg_va = UINT32_MAX;

bool ucl_xbox_readable(void *opaque, uint32_t va)
{
    const NcKernel *kernel = opaque;
    return nc_vm_phys(kernel->vm, va) != UINT32_MAX;
}

bool ucl_xbox_device_fault(void *context, uint32_t address)
{
    NcCore *core = &ucl_xbox_core;
    NcFrame *frame = nc_cpu_fault_frame(core->cpu, context);
    if (!frame) {
        nc_log("ucl-fault", "the core itself touched device register %08x", address);
        return false;
    }
    const uint32_t eip = nc_frame_eip(frame);
    if (!nc_x86mmio_emulate(&core->kernel, frame, eip) && !nc_x86mmio_defer(&core->kernel, eip)) {
        const uint8_t *code = nc_vm_host(&core->vm, eip);
        nc_log("ucl-fault", "%08x touches device register %08x in a way that is not known: %02x %02x %02x %02x %02x %02x",
               eip, address, code[0], code[1], code[2], code[3], code[4], code[5]);
        return false;
    }
    nc_cpu_fault_resume(core->cpu, context);
    return true;
}

/* The processor's floating point units are the title's when it faults. */
static void own_float_units(void)
{
    const uint32_t mxcsr = 0x1F80;
    __asm__ volatile("fninit\n\tldmxcsr %0" : : "m"(mxcsr));
}

static void crashed(const void *context, const void *address)
{
    static bool told;
    if (__atomic_exchange_n(&told, true, __ATOMIC_RELAXED)) {
        return;
    }
    const uintptr_t pc = ucl_host_pc(context);
    const uint32_t eip = nc_cpu_guest_eip_at(ucl_xbox_core.cpu, pc);
    nc_log("ucl-fault", "crash at %p over address %p, title at %08x", (void *)pc, address, eip);
    nc_kernel_dump_recent(-1);
    nc_kernel_dump_threads(&ucl_xbox_core.kernel, -1);
}

/* The processor's trap after each instruction. */
#define TRAP_FLAG 0x100
/* native/core/vmblocks_ps5.inc: an instruction whose memory the host can't map runs by itself, over
 * copies of its pages, which are put back when it is through. */
#ifdef XOG_LARGE_PAGES
extern volatile uint32_t g_steps_n;
void rx_steps_end(NcVm *vm);
#endif

#ifdef _WIN32

/* Of the fault this thread is handling: its state, and the way back into on_exception. */
static __thread CONTEXT *t_context;
static __thread uint64_t *t_back;

/* A signal handler may be left by a jump. Here the state that Windows goes on with is changed to the
 * one in `env` (the layout is of native/core/jmp.c), and it is Windows that leaves the handler. */
void ucl_xbox_leave_fault(const uint64_t *env)
{
    CONTEXT *context = t_context;
    context->Rbx = env[0];
    context->Rbp = env[1];
    context->R12 = env[2];
    context->R13 = env[3];
    context->R14 = env[4];
    context->R15 = env[5];
    context->Rsp = env[6];
    context->Rip = env[7];
    context->Rax = 1;
    context->FltSave.ControlWord = (WORD)env[8];
    context->MxCsr = context->FltSave.MxCsr = (DWORD)env[9];
    nc_longjmp(t_back, 1);
}

static LONG CALLBACK on_exception(EXCEPTION_POINTERS *exception)
{
    const EXCEPTION_RECORD *record = exception->ExceptionRecord;
#ifdef XOG_LARGE_PAGES
    if (record->ExceptionCode == EXCEPTION_SINGLE_STEP && g_steps_n) {
        exception->ContextRecord->EFlags &= ~TRAP_FLAG;
        own_float_units();
        rx_steps_end(&ucl_xbox_core.vm);
        return EXCEPTION_CONTINUE_EXECUTION;
    }
#endif
    if (record->ExceptionCode != EXCEPTION_ACCESS_VIOLATION) {
        return EXCEPTION_CONTINUE_SEARCH;
    }
    own_float_units();
    nc_jmp_buf back;
    if (nc_setjmp(back)) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    t_context = exception->ContextRecord;
    t_back = back;
    siginfo_t info = {.si_addr = (void *)record->ExceptionInformation[1]};
    /* An address that is not canonical gives -1 here, which no one takes. */
    if (nc_core_fault(&ucl_xbox_core, SIGSEGV, &info, exception)) {
        return EXCEPTION_CONTINUE_EXECUTION;
    }
    crashed(exception, info.si_addr);
    return EXCEPTION_CONTINUE_SEARCH;
}

#ifdef XOG_LARGE_PAGES
void nc_cpu_fault_step(void *context)
{
    ((EXCEPTION_POINTERS *)context)->ContextRecord->EFlags |= TRAP_FLAG;
}
#endif

void ucl_xbox_take_faults(void)
{
    AddVectoredExceptionHandler(1, on_exception);
}

#else

static void on_signal(int signal_number, siginfo_t *info, void *context)
{
    own_float_units();
    if (nc_core_fault(&ucl_xbox_core, signal_number, info, context)) {
        return;
    }
    crashed(context, info->si_addr);
    signal(signal_number, SIG_DFL); /* it happens again */
}

#ifdef XOG_LARGE_PAGES
#include <ucontext.h>

void nc_cpu_fault_step(void *context)
{
    ((ucontext_t *)context)->uc_mcontext.gregs[REG_EFL] |= TRAP_FLAG;
}

static void on_step(int signal_number, siginfo_t *info, void *context)
{
    (void)signal_number, (void)info;
    ((ucontext_t *)context)->uc_mcontext.gregs[REG_EFL] &= ~(greg_t)TRAP_FLAG;
    own_float_units();
    rx_steps_end(&ucl_xbox_core.vm);
}
#endif

void ucl_xbox_take_faults(void)
{
#ifdef XOG_LARGE_PAGES
    struct sigaction step = {.sa_sigaction = on_step, .sa_flags = SA_SIGINFO};
    sigaction(SIGTRAP, &step, NULL);
#endif
    struct sigaction action = {.sa_sigaction = on_signal, .sa_flags = SA_SIGINFO};
    sigaction(SIGSEGV, &action, NULL);
    sigaction(SIGBUS, &action, NULL);
}

#endif
