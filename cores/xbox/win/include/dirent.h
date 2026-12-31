/* mingw-w64's would take paths in the system's code page (win/posix.c). */
#ifndef UCL_WIN_DIRENT_H
#define UCL_WIN_DIRENT_H
struct dirent {
    char d_name[260 * 3 + 1];
};
typedef struct ucl_dir DIR;
DIR *opendir(const char *path);
struct dirent *readdir(DIR *dir);
int closedir(DIR *dir);
#endif
