/* Timers are exact here without being asked (win/posix.c). */
#define PR_SET_TIMERSLACK 29
#define prctl(option, ...) 0
