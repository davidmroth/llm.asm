; DMA staging offsets shared by the expert cache and the rare-expert CPU path.
; expert_cache.asm is the owner of the bytes; this file only publishes them.
%define DMA_OFF_EXP_IDS     0
%define DMA_OFF_SLOT_IDS    128
%define DMA_OFF_PF_IN       4096
%define DMA_OFF_PF_WAVE     69632
%define PF_TASKS_MAX_BYTES  65536
%define DMA_OFF_PF_MISSES   (DMA_OFF_PF_WAVE + PF_TASKS_MAX_BYTES)
%ifdef STREAM_OVERLAP
; The resident task table may still be in flight when the CPU writes misses.
%define DMA_HDR_BYTES       (DMA_OFF_PF_MISSES + PF_TASKS_MAX_BYTES)
%else
%define DMA_HDR_BYTES       DMA_OFF_PF_MISSES
%endif
