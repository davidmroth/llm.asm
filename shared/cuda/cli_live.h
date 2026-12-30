#ifndef CLI_LIVE_H
#define CLI_LIVE_H

#include <stdint.h>

enum { CLI_LIVE_TOKEN_CAP = 1024 * 1024, CLI_LIVE_CHECKSUM = 32, CLI_LIVE_PLE_BYTES = 16 };

/* Binary token file and Q4S3 checkpoint helpers for live-shaped lookahead. */
int cli_load_token_file(const char *path, uint32_t *out, unsigned cap);
int cli_restore_checkpoint(const char *path, unsigned depth);
int cli_save_decode_state(const char *path, unsigned depth);
int cli_load_decode_state(const char *path, unsigned depth);
void cli_set_decode_snapshot(const char *path);
const char *cli_decode_snapshot_path(void);
unsigned cli_checkpoint_payload_offset(unsigned depth);

extern uint32_t cli_live_mode;

#endif
