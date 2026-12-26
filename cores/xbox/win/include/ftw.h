/* As much of it as hakuX uses: every file under a folder (win/posix.c). */
#ifndef UCL_WIN_FTW_H
#define UCL_WIN_FTW_H
struct FTW {
    int base, level;
};
#define FTW_F 0
#define FTW_PHYS 1
int nftw(const char *path, int (*each)(const char *, const struct stat *, int, struct FTW *), int depth, int flags);
#endif
