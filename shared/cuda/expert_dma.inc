; DMA staging offsets shared by the expert cache and the rare-expert CPU path.
; expert_cache.asm is the owner of the bytes; this file only publishes them.
%define DMA_OFF_EXP_IDS     0
%define DMA_OFF_SLOT_IDS    128
%define DMA_OFF_PF_IN       4096
%define DMA_OFF_PF_WAVE     69632
%define DMA_HDR_BYTES       135168
%define PF_TASKS_MAX_BYTES  65536
