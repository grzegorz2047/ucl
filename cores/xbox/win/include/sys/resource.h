/* hakuX lowers the priority of the threads that compile shaders (win/posix.c). */
#ifndef UCL_WIN_RESOURCE_H
#define UCL_WIN_RESOURCE_H
#define PRIO_PROCESS 0
typedef int id_t;
int setpriority(int which, id_t thread, int nice);
#endif
