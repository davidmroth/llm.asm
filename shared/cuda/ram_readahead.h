/* Asynchronous 128 KiB-chunked MADV_WILLNEED readahead queue.
 *
 * Linux caps a single MADV_WILLNEED call at max(io_pages, ra_pages) (128 KiB
 * on the NVMe queue), so a 2.64 MiB expert bundle needs ~22 calls to cover
 * every page. Running those calls synchronously on the GPU thread blocks on
 * NVMe queue tags; offloading them to a bounded background worker lets the
 * GPU thread keep launching kernels while all pages stream into RAM.
 */
#ifndef ASM_CUDA_RAM_READAHEAD_H
#define ASM_CUDA_RAM_READAHEAD_H

#include <stddef.h>

enum {
    RAM_READAHEAD_CHUNK_BYTES = 131072
};

/* Enqueue [addr, addr + len) for 128 KiB-chunked MADV_WILLNEED readahead.
 * Never blocks the caller on disk I/O; drops the oldest queued hint if full. */
void ram_readahead_submit(void *addr, size_t len);

/* Block until all currently queued hints have finished issuing MADV_WILLNEED. */
void ram_readahead_drain(void);

/* Stop and join the background worker; safe to call repeatedly. */
void ram_readahead_shutdown(void);

#endif /* ASM_CUDA_RAM_READAHEAD_H */
