/* The only system call hakuX makes by its number here. */
#define SYS_gettid 186
#define syscall(number) gettid()
