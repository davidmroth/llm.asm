/* CPU checks for live token files and checkpoint payload offsets. */
#define _POSIX_C_SOURCE 200809L
#include "cli_live.h"

#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

void engine_snapshot(uint32_t depth) { (void)depth; }
void engine_prefix(uint32_t restore) { (void)restore; }
void engine_reset(void) {}
void cuda_htod(uintptr_t destination, const void *source, uint64_t bytes)
{
    (void)destination;
    (void)source;
    (void)bytes;
}
void cuda_dtoh(void *destination, uintptr_t source, uint64_t bytes)
{
    (void)destination;
    (void)source;
    (void)bytes;
}
uint64_t g_prev_tok1;
uint64_t g_prev_tok2;

static void write_tokens(const char *path, const uint32_t *tokens, unsigned count)
{
    FILE *file = fopen(path, "wb");
    assert(file);
    assert(fwrite(tokens, 4, count, file) == count);
    fclose(file);
}

static void test_it_loads_a_binary_token_file(void)
{
    char path[] = "/tmp/cli-live-tokens-XXXXXX";
    uint32_t tokens[] = {11, 22, 33, 44};
    uint32_t loaded[8] = {0};
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    write_tokens(path, tokens, 4);
    assert(cli_load_token_file(path, loaded, 8) == 4);
    assert(memcmp(tokens, loaded, sizeof tokens) == 0);
    unlink(path);
}

static void test_it_rejects_a_truncated_token_file(void)
{
    char path[] = "/tmp/cli-live-bad-XXXXXX";
    uint32_t loaded[4] = {0};
    FILE *file;
    int fd = mkstemp(path);
    assert(fd >= 0);
    close(fd);
    file = fopen(path, "wb");
    assert(file);
    fputc(1, file);
    fclose(file);
    assert(cli_load_token_file(path, loaded, 4) < 0);
    unlink(path);
}

static void test_checkpoint_payload_starts_after_the_saved_tokens(void)
{
    assert(cli_checkpoint_payload_offset(117760) == 32 + 117760 * 4);
}

int main(void)
{
    test_it_loads_a_binary_token_file();
    test_it_rejects_a_truncated_token_file();
    test_checkpoint_payload_starts_after_the_saved_tokens();
    puts("cli live token and checkpoint helpers OK");
    return 0;
}
