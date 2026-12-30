/* Live-prefix restore for the grouped lookahead CLI.
 * Production workers already speak this snapshot layout. The CLI uses the
 * same bytes so a live chat prefix can be restored without a synthetic rebuild. */
#define _POSIX_C_SOURCE 200809L
#include "cli_live.h"

#include <fcntl.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

extern void engine_snapshot(uint32_t depth);
extern void engine_prefix(uint32_t restore);
extern void engine_reset(void);
extern void cuda_htod(uintptr_t destination, const void *source, uint64_t bytes);
extern void cuda_dtoh(void *destination, uintptr_t source, uint64_t bytes);
extern uint64_t g_prev_tok1;
extern uint64_t g_prev_tok2;

static void load_ple_history(const unsigned char *bytes)
{
    memcpy(&g_prev_tok1, bytes, sizeof g_prev_tok1);
    memcpy(&g_prev_tok2, bytes + sizeof g_prev_tok1, sizeof g_prev_tok2);
}

static void save_ple_history(unsigned char *bytes)
{
    memcpy(bytes, &g_prev_tok1, sizeof g_prev_tok1);
    memcpy(bytes + sizeof g_prev_tok1, &g_prev_tok2, sizeof g_prev_tok2);
}

enum { SNAPSHOT_CHUNK = 4 * 1024 * 1024 };

uint32_t cli_live_mode;

static int snapshot_loading;
static const unsigned char *snapshot_read;
static size_t snapshot_read_left;
static int snapshot_fd = -1;
static unsigned char *snapshot_bounce;
static char decode_snapshot_path[4096] = "/tmp/asm-live-decode.snap";

unsigned cli_checkpoint_payload_offset(unsigned depth)
{
    return CLI_LIVE_CHECKSUM + depth * 4u;
}

void cli_set_decode_snapshot(const char *path)
{
    if (!path || !path[0])
        return;
    snprintf(decode_snapshot_path, sizeof decode_snapshot_path, "%s", path);
}

const char *cli_decode_snapshot_path(void)
{
    const char *override = getenv("ASM_LIVE_DECODE_SNAP");
    if (override && override[0])
        return override;
    return decode_snapshot_path;
}

static int ensure_bounce(void)
{
    if (snapshot_bounce)
        return 0;
    snapshot_bounce = mmap(NULL, SNAPSHOT_CHUNK, PROT_READ | PROT_WRITE,
                           MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    return snapshot_bounce == MAP_FAILED ? -1 : 0;
}

static int write_all(int fd, const void *bytes, size_t length)
{
    const unsigned char *cursor = bytes;
    while (length) {
        ssize_t wrote = write(fd, cursor, length);
        if (wrote <= 0)
            return -1;
        cursor += wrote;
        length -= (size_t)wrote;
    }
    return 0;
}

static int read_all(int fd, void *bytes, size_t length)
{
    unsigned char *cursor = bytes;
    while (length) {
        ssize_t got = read(fd, cursor, length);
        if (got <= 0)
            return -1;
        cursor += got;
        length -= (size_t)got;
    }
    return 0;
}

void snapshot_region(uintptr_t device, uint64_t bytes)
{
    if (ensure_bounce())
        _exit(1);
    while (bytes) {
        size_t chunk = bytes > SNAPSHOT_CHUNK ? SNAPSHOT_CHUNK : (size_t)bytes;
        if (snapshot_loading) {
            if (snapshot_read) {
                if (snapshot_read_left < chunk)
                    _exit(1);
                cuda_htod(device, snapshot_read, chunk);
                snapshot_read += chunk;
                snapshot_read_left -= chunk;
            } else if (read_all(snapshot_fd, snapshot_bounce, chunk)) {
                _exit(1);
            } else {
                cuda_htod(device, snapshot_bounce, chunk);
            }
        } else {
            cuda_dtoh(snapshot_bounce, device, chunk);
            if (write_all(snapshot_fd, snapshot_bounce, chunk))
                _exit(1);
        }
        device += chunk;
        bytes -= chunk;
    }
}

int cli_load_token_file(const char *path, uint32_t *out, unsigned cap)
{
    int fd;
    struct stat info;
    size_t bytes;
    unsigned count;

    if (!path || !out || !cap)
        return -1;
    fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;
    if (fstat(fd, &info) || info.st_size <= 0 || (info.st_size % 4) != 0) {
        close(fd);
        return -1;
    }
    bytes = (size_t)info.st_size;
    count = (unsigned)(bytes / 4u);
    if (count < 2 || count > cap) {
        close(fd);
        return -1;
    }
    if (read_all(fd, out, bytes)) {
        close(fd);
        return -1;
    }
    close(fd);
    return (int)count;
}

static int map_checkpoint(const char *path, unsigned depth, const unsigned char **payload,
                          size_t *payload_bytes, void **mapping, size_t *mapping_bytes)
{
    int fd;
    struct stat info;
    unsigned offset;
    void *mapped;

    fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;
    if (fstat(fd, &info) || info.st_size <= 0) {
        close(fd);
        return -1;
    }
    offset = cli_checkpoint_payload_offset(depth);
    if ((uint64_t)info.st_size < (uint64_t)offset + CLI_LIVE_PLE_BYTES) {
        close(fd);
        return -1;
    }
    mapped = mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED)
        return -1;
    *mapping = mapped;
    *mapping_bytes = (size_t)info.st_size;
    *payload = (const unsigned char *)mapped + offset;
    *payload_bytes = (size_t)info.st_size - offset;
    return 0;
}

static int apply_snapshot_bytes(const unsigned char *payload, size_t payload_bytes, unsigned depth,
                                int loading)
{
    if (payload_bytes < CLI_LIVE_PLE_BYTES)
        return -1;
    snapshot_loading = loading;
    snapshot_read = payload;
    snapshot_read_left = payload_bytes - CLI_LIVE_PLE_BYTES;
    snapshot_fd = -1;
    engine_snapshot(depth);
    if (snapshot_read_left != 0)
        return -1;
    load_ple_history(payload + payload_bytes - CLI_LIVE_PLE_BYTES);
    engine_prefix(0);
    return 0;
}

int cli_restore_checkpoint(const char *path, unsigned depth)
{
    const unsigned char *payload;
    size_t payload_bytes, mapping_bytes;
    void *mapping;
    int status;

    if (!path || depth < 256 || (depth % 256) != 0)
        return -1;
    if (map_checkpoint(path, depth, &payload, &payload_bytes, &mapping, &mapping_bytes))
        return -1;
    engine_reset();
    status = apply_snapshot_bytes(payload, payload_bytes, depth, 1);
    munmap(mapping, mapping_bytes);
    return status;
}

int cli_save_decode_state(const char *path, unsigned depth)
{
    int fd;
    unsigned char history[CLI_LIVE_PLE_BYTES];

    if (!path || !depth)
        return -1;
    fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0)
        return -1;
    snapshot_loading = 0;
    snapshot_read = NULL;
    snapshot_read_left = 0;
    snapshot_fd = fd;
    engine_snapshot(depth);
    save_ple_history(history);
    if (write_all(fd, history, sizeof history)) {
        close(fd);
        return -1;
    }
    close(fd);
    engine_prefix(0);
    return 0;
}

int cli_load_decode_state(const char *path, unsigned depth)
{
    int fd;
    struct stat info;
    void *mapped;
    int status;

    if (!path || !depth)
        return -1;
    fd = open(path, O_RDONLY);
    if (fd < 0)
        return -1;
    if (fstat(fd, &info) || info.st_size < CLI_LIVE_PLE_BYTES) {
        close(fd);
        return -1;
    }
    mapped = mmap(NULL, (size_t)info.st_size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (mapped == MAP_FAILED)
        return -1;
    engine_reset();
    status = apply_snapshot_bytes(mapped, (size_t)info.st_size, depth, 1);
    munmap(mapped, (size_t)info.st_size);
    return status;
}
