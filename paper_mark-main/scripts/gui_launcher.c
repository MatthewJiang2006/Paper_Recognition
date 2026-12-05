/*
 * PaperMark 图形界面点击入口（ELF 可执行，双击直接运行）。
 *
 * 为什么不是 .desktop：Ubuntu 22.04 的 Nautilus 42 会把 .desktop 的双击
 * 固定为"用文本编辑器打开"，不执行其中的 Exec，因此桌面文件在本机点不动。
 * 可执行文件（application/x-executable）双击则直接运行，且不依赖任何
 * trusted 标记，也不依赖绝对路径。
 *
 * 自定位：读 /proc/self/exe 得到本程序真实路径，取其所在目录作为工程根，
 * 再 exec 同目录下的 start-gui.sh。整个工程目录可以随意移动、改名。
 *
 * 重新编译（在工作目录为你自己的工程根）：
 *   gcc -O2 -o 启动阅卷界面 paper_mark-main/scripts/gui_launcher.c
 */
#define _GNU_SOURCE
#include <errno.h>
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <sys/wait.h>
#include <unistd.h>

/* 双击启动时没有终端，失败信息要能在桌面上被看到 */
static void report(const char *title, const char *msg)
{
    fprintf(stderr, "%s：%s\n", title, msg);
    if (isatty(STDERR_FILENO))
        return;

    pid_t pid = fork();
    if (pid == 0) {
        execlp("zenity", "zenity", "--error", "--title", "PaperMark 阅卷界面",
               "--text", msg, (char *)NULL);
        execlp("notify-send", "notify-send", "PaperMark 阅卷界面", msg, (char *)NULL);
        _exit(127);
    } else if (pid > 0) {
        waitpid(pid, NULL, 0);
    }
}

int main(int argc, char **argv)
{
    char exe[PATH_MAX];
    ssize_t n = readlink("/proc/self/exe", exe, sizeof(exe) - 1);
    if (n <= 0) {
        report("无法定位自身路径", "无法读取 /proc/self/exe。");
        return 1;
    }
    exe[n] = '\0';

    char *slash = strrchr(exe, '/');
    if (slash == NULL) {
        report("无法解析工程目录", exe);
        return 1;
    }
    *slash = '\0';

    if (chdir(exe) != 0) {
        report("无法进入工程目录", exe);
        return 1;
    }

    struct stat st;
    if (stat("./start-gui.sh", &st) != 0) {
        report("找不到启动脚本",
               "本程序必须与 start-gui.sh 放在同一个工程目录里。\n"
               "请把它放回 Paper_Recognition 根目录后重试。");
        return 1;
    }

    /* 把自身的参数原样转给 start-gui.sh，例如 ./启动阅卷界面 550 */
    char **args = calloc((size_t)argc + 2, sizeof(char *));
    if (args == NULL) {
        report("内存不足", "无法分配参数数组。");
        return 1;
    }
    args[0] = "bash";
    args[1] = "./start-gui.sh";
    for (int i = 1; i < argc; i++)
        args[i + 1] = argv[i];
    args[argc + 1] = NULL;

    execvp("bash", args);
    report("启动失败", strerror(errno));
    return 127;
}
