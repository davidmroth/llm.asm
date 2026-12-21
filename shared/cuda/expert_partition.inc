; Partition view filled by the caller of expert_partition.
%define PART_TILE_TOKENS 32     ; moe_bucket_tokens ABI
%define PART_TASKS      0
%define PART_KEYS       8
%define PART_GPU        16
%define PART_RARE       24
%define PART_NTILES     32
%define PART_LAYER      36
%define PART_NEXP       40
%define PART_CUTOFF     44
%define PART_CAP        48
%define PART_GPU_N      52
%define PART_RARE_N     56
%define PART_RARE_TOK   60
%define PART_ADMIT      64
%define PART_SHARE      72
%define PART_SIZE       80

; A long prompt gives the main computer specialists used by at most this
; many tokens. Busier specialists stay on the cards. The batch is how many
; tokens share one read of those weights.
%define CPU_SHARE_PROMPT 1000
%define CPU_SHARE_TOKENS 32
%define CPU_SHARE_BATCH  8
