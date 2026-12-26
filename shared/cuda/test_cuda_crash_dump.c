/* Verify a CUDA failure prints the driver error name and crash breadcrumbs. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern void cuda_check_or_die(unsigned code, const char *op);

static int run_dump(char *output, size_t output_size) {
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        return -1;
    }
    pid_t child = fork();
    if (child < 0) {
        return -1;
    }
    if (child == 0) {
        close(pipefd[0]);
        dup2(pipefd[1], STDERR_FILENO);
        close(pipefd[1]);
        cuda_check_or_die(500, "cuModuleGetFunction");
        _exit(0);
    }
    close(pipefd[1]);
    ssize_t n = read(pipefd[0], output, output_size - 1);
    close(pipefd[0]);
    if (n < 0) {
        return -1;
    }
    output[n] = '\0';
    int status = 0;
    waitpid(child, &status, 0);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int main(void) {
    char output[2048];
    int status = run_dump(output, sizeof(output));
    if (status != 1) {
        fprintf(stderr, "expected crash dump exit 1, got %d\n", status);
        return 1;
    }
    if (!strstr(output, "CUresult=500") ||
        !strstr(output, "CUDA_ERROR_NOT_FOUND") ||
        !strstr(output, "[CUDA CRASH]") ||
        !strstr(output, "kernel=")) {
        fprintf(stderr, "crash dump missing expected fields:\n%s\n", output);
        return 1;
    }
    return 0;
}
