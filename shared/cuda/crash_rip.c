#define _GNU_SOURCE
#include <signal.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ptrace.h>
#include <sys/types.h>
#include <sys/user.h>
#include <sys/wait.h>
#include <unistd.h>

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: crash_rip program [args...]\n");
        return 2;
    }
    pid_t child = fork();
    if (child == 0) {
        ptrace(PTRACE_TRACEME, 0, NULL, NULL);
        raise(SIGSTOP);
        execvp(argv[1], &argv[1]);
        perror("execvp");
        _exit(127);
    }
    int status = 0;
    waitpid(child, &status, 0);
    ptrace(PTRACE_CONT, child, NULL, NULL);
    for (;;) {
        waitpid(child, &status, 0);
        if (WIFEXITED(status)) {
            fprintf(stderr, "exit %d\n", WEXITSTATUS(status));
            return WEXITSTATUS(status);
        }
        if (WIFSIGNALED(status)) {
            fprintf(stderr, "signaled %d\n", WTERMSIG(status));
            return 128 + WTERMSIG(status);
        }
        if (WIFSTOPPED(status)) {
            int sig = WSTOPSIG(status);
            if (sig == SIGSEGV || sig == SIGABRT || sig == SIGILL || sig == SIGBUS) {
                struct user_regs_struct regs;
                ptrace(PTRACE_GETREGS, child, NULL, &regs);
                fprintf(stderr,
                        "crash sig=%d rip=0x%llx rsp=0x%llx rbp=0x%llx rdi=0x%llx rsi=0x%llx rdx=0x%llx rcx=0x%llx rax=0x%llx\n",
                        sig,
                        (unsigned long long)regs.rip,
                        (unsigned long long)regs.rsp,
                        (unsigned long long)regs.rbp,
                        (unsigned long long)regs.rdi,
                        (unsigned long long)regs.rsi,
                        (unsigned long long)regs.rdx,
                        (unsigned long long)regs.rcx,
                        (unsigned long long)regs.rax);
                char maps_path[64];
                snprintf(maps_path, sizeof(maps_path), "/proc/%d/maps", child);
                FILE *maps = fopen(maps_path, "r");
                if (maps) {
                    char line[512];
                    while (fgets(line, sizeof(line), maps)) {
                        unsigned long long start = 0, end = 0;
                        if (sscanf(line, "%llx-%llx", &start, &end) == 2 &&
                            regs.rip >= start && regs.rip < end) {
                            fprintf(stderr, "map %s", line);
                        }
                    }
                    fclose(maps);
                }
                ptrace(PTRACE_KILL, child, NULL, NULL);
                return 128 + sig;
            }
            ptrace(PTRACE_CONT, child, NULL, (void *)(long)(sig == SIGTRAP ? 0 : sig));
        }
    }
}
