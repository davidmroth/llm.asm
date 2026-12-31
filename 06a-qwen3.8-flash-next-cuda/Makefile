NASM        := nasm
LD          := ld
BUILD       := build
SHARED      := ../shared
SHARED_CUDA := $(SHARED)/cuda
KERNELS     := $(SHARED_CUDA)/kernels

AFLAGS      := -f elf64 -I$(SHARED)/ -I$(SHARED_CUDA)/ -I./ -DMOE_ACCOUNT
LDFLAGS     := -dynamic-linker /lib64/ld-linux-x86-64.so.2 -z noexecstack -s --gc-sections

# Keep experimental objects out of release builds, including incremental builds.
OVERLAP     ?= 0
ifneq ($(PREFILL),)
ifneq ($(words $(PREFILL)),1)
$(error Select a single PREFILL experiment)
endif
ifeq ($(filter stream pipeline layered,$(PREFILL)),)
$(error PREFILL must be stream, pipeline or layered)
endif
BUILD := build/$(PREFILL)
AFLAGS += -DPREFILL_$(PREFILL)
ifeq ($(PREFILL),stream)
OVERLAP := 1
else
AFLAGS += -DPREFILL_PAIR
endif
endif
ifeq ($(OVERLAP),1)
ifeq ($(PREFILL),)
BUILD := build/overlap
else ifneq ($(PREFILL),stream)
BUILD := build/$(PREFILL)-overlap
endif
AFLAGS += -DSTREAM_OVERLAP
endif

# Keep the larger residual reservation and cache control out of release objects.
ifeq ($(SUPERCHUNK),1)
ifneq ($(PREFILL),layered)
$(error SUPERCHUNK requires PREFILL=layered)
endif
BUILD := $(BUILD)-wide
AFLAGS += -DPREFILL_WIDE
endif
ifeq ($(CACHE_LRU),1)
BUILD := $(BUILD)-lru
AFLAGS += -DCACHE_LRU
endif
ifeq ($(ROUTED_READAHEAD),1)
BUILD := $(BUILD)-routed
AFLAGS += -DROUTED_READAHEAD
endif
ifeq ($(STREAM_STAGING),1)
BUILD := $(BUILD)-nt
AFLAGS += -DSTREAM_STAGING
endif
# Optional pinned host tier. Off in production until GPU gates pass.
ifeq ($(HOST_TIER),1)
BUILD := $(BUILD)-hosttier
AFLAGS += -DHOST_TIER
HOST_TIER_OBJ := $(BUILD)/expert_host_tier.o
endif

# Locked RAM for experts the GPUs do not hold. Off until exact gates pass.
ifeq ($(LOCKED_RAM),1)
ifeq ($(HOST_TIER),1)
$(error LOCKED_RAM and HOST_TIER cannot both be enabled)
endif
BUILD := $(BUILD)-lockedram
AFLAGS += -DLOCKED_RAM
LOCKED_RAM_OBJ := $(BUILD)/expert_locked_ram.o
endif

# Optional fast AVX2+FMA+F16C CPU rare-miss offload (keeps global SLRU pool).
ifeq ($(CPU_OFFLOAD),1)
BUILD := $(BUILD)-cpu
AFLAGS += -DFAST_CPU_OFFLOAD
CPU_OFFLOAD_OBJ := $(BUILD)/expert_gem_avx2.o
endif

# Paired decode is independent of two-card prefill and is not release-qualified.
ifeq ($(DECODE_PAIR),1)
BUILD := $(BUILD)-decode-pair
AFLAGS += -DEXPERIMENTAL_DECODE_PAIR
DECODE_PAIR_OBJ := $(BUILD)/decode_pair.o
endif

ENGINE_PTX := \
	$(KERNELS)/gemv_q4_0.ptx \
	$(KERNELS)/gemm_q4_0_tc.ptx \
	$(KERNELS)/rotary.ptx \
	$(KERNELS)/hyperconnection.ptx \
	$(KERNELS)/deltanet.ptx \
	$(KERNELS)/attention.ptx \
	$(KERNELS)/moe.ptx \
	$(KERNELS)/decode_fast.ptx \
	$(KERNELS)/prefill_fast.ptx

GPU_MATH_SRCS := gpu_math gpu_math_settings kernel_profile launch_router recurrent_mirror prefill_math prefill_router
GPU_MATH_OBJS := $(GPU_MATH_SRCS:%=$(BUILD)/%.o)
GPU_MATH_HDRS := $(wildcard $(SHARED_CUDA)/gpu_math_settings.h $(SHARED_CUDA)/kernel_profile.h $(SHARED_CUDA)/launch_router.h $(SHARED_CUDA)/recurrent_mirror.h $(SHARED_CUDA)/gpu_math_driver.h $(SHARED_CUDA)/prefill_math.h $(SHARED_CUDA)/prefill_router.h)

ENGINE_HDRS := \
	model.inc \
	$(SHARED_CUDA)/moe_account.inc \
	$(SHARED_CUDA)/decode_timing.inc \
	$(SHARED_CUDA)/prefill_timing.inc \
	$(SHARED_CUDA)/gpu_math.inc \
	$(SHARED)/constants.inc \
	$(SHARED_CUDA)/cuda_driver.inc \
	$(SHARED_CUDA)/model_format.inc \
	$(SHARED_CUDA)/engine_state.inc

MAIN_TARGET   := $(BUILD)/flash-next-gpu
WORKER_TARGET := $(BUILD)/flash-next-worker
VISION_TARGET := $(BUILD)/flash-next-vision

MAIN_OBJS := \
	$(GPU_MATH_OBJS) \
	$(BUILD)/moe_account.o \
	$(BUILD)/decode_timing.o \
	$(BUILD)/prefill_timing.o \
	$(BUILD)/decode_timing_guard.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(BUILD)/expert_ram.o \
	$(BUILD)/ram_readahead.o \
	$(BUILD)/ram_decode_prep.o \
	$(BUILD)/ram_tune.o \
	$(BUILD)/expertCache.o \
	$(BUILD)/vision_cache.o \
	$(BUILD)/expert_preload.o \
	$(HOST_TIER_OBJ) \
	$(LOCKED_RAM_OBJ) \
	$(CPU_OFFLOAD_OBJ) \
	$(DECODE_PAIR_OBJ) \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/stage_copy.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill_pipeline.o \
	$(BUILD)/prefill_dump.o \
	$(BUILD)/layer_dump.o \
	$(BUILD)/verify_parity.o \
	$(BUILD)/prefill.o \
	$(BUILD)/ple.o \
	$(BUILD)/ple_parallel.o \
	$(BUILD)/engine.o \
	$(BUILD)/cli_main.o

WORKER_OBJS := \
	$(GPU_MATH_OBJS) \
	$(BUILD)/moe_account.o \
	$(BUILD)/decode_timing.o \
	$(BUILD)/prefill_timing.o \
	$(BUILD)/decode_timing_guard.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/worker_memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(BUILD)/expert_ram.o \
	$(BUILD)/ram_readahead.o \
	$(BUILD)/ram_decode_prep.o \
	$(BUILD)/ram_tune.o \
	$(BUILD)/expertCache.o \
	$(BUILD)/vision_cache.o \
	$(BUILD)/expert_preload.o \
	$(HOST_TIER_OBJ) \
	$(LOCKED_RAM_OBJ) \
	$(CPU_OFFLOAD_OBJ) \
	$(DECODE_PAIR_OBJ) \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/stage_copy.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill_pipeline.o \
	$(BUILD)/prefill_dump.o \
	$(BUILD)/layer_dump.o \
	$(BUILD)/verify_parity.o \
	$(BUILD)/prefill.o \
	$(BUILD)/ple.o \
	$(BUILD)/ple_parallel.o \
	$(BUILD)/engine.o \
	$(BUILD)/worker_main.o

.PHONY: all worker vision check clean test-cpu

all: $(MAIN_TARGET)

worker: $(WORKER_TARGET)

vision: $(VISION_TARGET)

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/moe_account.o: $(SHARED_CUDA)/moe_account.asm $(SHARED_CUDA)/expert_dma.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/decode_timing.o: $(SHARED_CUDA)/decode_timing.c $(SHARED_CUDA)/decode_timing.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(GPU_MATH_OBJS): $(BUILD)/%.o: $(SHARED_CUDA)/%.c $(GPU_MATH_HDRS) | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_gpu_math: $(SHARED_CUDA)/test_gpu_math.c $(filter-out %/gpu_math.o %/prefill_math.o,$(GPU_MATH_OBJS))
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

# Lets the standalone kernel test drive the engine's own launch router.
$(BUILD)/liblaunch_router.so: $(SHARED_CUDA)/launch_router.c $(SHARED_CUDA)/launch_router_probe.c $(SHARED_CUDA)/prefill_router.c $(SHARED_CUDA)/launch_router.h $(SHARED_CUDA)/prefill_router.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -shared -fPIC $(filter %.c,$^) -o $@

$(BUILD)/decode_timing_guard.o: $(SHARED_CUDA)/decode_timing_guard.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_timing.o: $(SHARED_CUDA)/prefill_timing.c $(SHARED_CUDA)/prefill_timing.h $(SHARED_CUDA)/decode_timing.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_prefill_timing: $(SHARED_CUDA)/test_prefill_timing.c $(BUILD)/prefill_timing.o $(BUILD)/decode_timing.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/test_decode_timing: $(SHARED_CUDA)/test_decode_timing.c $(BUILD)/decode_timing.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cuda_driver.o: $(SHARED_CUDA)/cuda_driver.asm $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_memory_manager.o: AFLAGS += -DQWEN4_WORKER
$(BUILD)/worker_memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(SHARED_CUDA)/vision_positions.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_cache.o: $(SHARED_CUDA)/expert_cache.asm $(SHARED_CUDA)/expert_window_loan.inc $(SHARED_CUDA)/expert_dma.inc $(SHARED_CUDA)/expert_stream.inc q2_gguf.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_ram.o: $(SHARED_CUDA)/expert_ram.asm $(SHARED_CUDA)/expert_dma.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/ram_readahead.o: $(SHARED_CUDA)/ram_readahead.c $(SHARED_CUDA)/ram_readahead.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -pthread -c $< -o $@

$(BUILD)/ram_decode_prep.o: $(SHARED_CUDA)/ram_decode_prep.c $(SHARED_CUDA)/ram_decode_prep.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -pthread -c $< -o $@

$(BUILD)/ram_tune.o: $(SHARED_CUDA)/ram_tune.c $(SHARED_CUDA)/ram_tune.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/expertCache.o: $(SHARED_CUDA)/expertCache.c $(SHARED_CUDA)/expertCache.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/vision_cache.o: $(SHARED_CUDA)/vision_cache.c $(SHARED_CUDA)/vision_cache.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/expert_preload.o: $(SHARED_CUDA)/expert_preload.c $(SHARED_CUDA)/expert_preload.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_expertCache: $(SHARED_CUDA)/test_expertCache.c $(BUILD)/expertCache.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/test_ram_tune: $(SHARED_CUDA)/test_ram_tune.c $(BUILD)/ram_tune.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/expert_host_tier.o: $(SHARED_CUDA)/expert_host_tier.c $(SHARED_CUDA)/expert_host_tier.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_expert_host_tier: $(SHARED_CUDA)/test_expert_host_tier.c $(BUILD)/expert_host_tier.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/expert_locked_ram.o: $(SHARED_CUDA)/expert_locked_ram.c $(SHARED_CUDA)/expert_locked_ram.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_expert_locked_ram: $(SHARED_CUDA)/test_expert_locked_ram.c $(BUILD)/expert_locked_ram.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/decode_pair.o: $(SHARED_CUDA)/decode_pair.asm $(SHARED_CUDA)/expert_dma.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_gem.o: $(SHARED_CUDA)/expert_gem.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_gem_avx2.o: $(SHARED_CUDA)/expert_gem_avx2.c $(SHARED_CUDA)/expert_gem_avx2.h | $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -Werror -O3 -mavx2 -mfma -mf16c -fPIC -c $< -o $@

$(BUILD)/test_expert_gem_avx2: $(SHARED_CUDA)/test_expert_gem_avx2.c $(BUILD)/expert_gem_avx2.o | $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -no-pie -Wl,-z,noexecstack $(filter %.c %.o,$^) -lm -o $@

$(BUILD)/expert_partition.o: $(SHARED_CUDA)/expert_partition.asm $(SHARED_CUDA)/expert_partition.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_cpu.o: $(SHARED_CUDA)/expert_cpu.asm $(SHARED_CUDA)/expert_dma.inc $(SHARED_CUDA)/expert_partition.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_bind.o: $(SHARED_CUDA)/prefill_bind.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/stage_copy.o: $(SHARED_CUDA)/stage_copy.c $(SHARED_CUDA)/stage_copy.h | $(BUILD)
	$(CC) -std=c11 -O3 -Wall -Wextra -Werror -pthread -c $< -o $@

$(BUILD)/test_stage_copy: $(SHARED_CUDA)/test_stage_copy.c $(BUILD)/stage_copy.o
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -pthread $^ -o $@

$(BUILD)/prefill_split.o: $(SHARED_CUDA)/prefill_split.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_pipeline.o: $(SHARED_CUDA)/prefill_pipeline.asm $(SHARED_CUDA)/prefill_pair.inc $(SHARED_CUDA)/prefill_windows.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_dump.o: $(SHARED_CUDA)/prefill_dump.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/layer_dump.o: $(SHARED_CUDA)/layer_dump.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/verify_parity.o: $(SHARED_CUDA)/verify_parity.c $(SHARED_CUDA)/verify_parity.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_verify_parity: $(SHARED_CUDA)/test_verify_parity.c $(BUILD)/verify_parity.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/test_layer_dump: $(SHARED_CUDA)/test_layer_dump.c $(BUILD)/layer_dump.o $(BUILD)/syscalls.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -no-pie -Wl,-z,noexecstack $^ -o $@

$(BUILD)/prefill.o: $(SHARED_CUDA)/prefill.asm $(SHARED_CUDA)/prefill.inc $(SHARED_CUDA)/cuda_driver.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/ple.o: $(SHARED_CUDA)/ple.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/ple_parallel.o: $(SHARED_CUDA)/ple_parallel.c $(SHARED_CUDA)/ple_parallel.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -pthread -c $< -o $@

$(BUILD)/test_ple_parallel: $(SHARED_CUDA)/test_ple_parallel.c $(BUILD)/ple_parallel.o $(BUILD)/ple.o $(BUILD)/memory_manager.o $(BUILD)/expertCache.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -no-pie -Wl,-z,noexecstack,--gc-sections $^ -pthread -o $@

$(BUILD)/engine.o: $(SHARED_CUDA)/engine.asm $(SHARED_CUDA)/prefill_profile.inc $(SHARED_CUDA)/engine_dispatch.inc $(SHARED_CUDA)/decode_pair.inc $(SHARED_CUDA)/expert_dma.inc $(SHARED_CUDA)/engine_decode.inc $(SHARED_CUDA)/engine_prefill.inc $(SHARED_CUDA)/engine_verify.inc $(ENGINE_HDRS) $(ENGINE_PTX) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cli_main.o: $(SHARED_CUDA)/cli_main.asm model.inc $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(SHARED_CUDA)/moe_account.inc $(SHARED_CUDA)/prefill.inc $(SHARED_CUDA)/cli_oracle.inc $(SHARED_CUDA)/oracle_replay.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_main.o: $(SHARED_CUDA)/worker_main.asm $(ENGINE_HDRS) $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/prefill.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/vision.o: $(SHARED_CUDA)/vision.asm $(SHARED_CUDA)/vision_weights.inc model.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(KERNELS)/vision.ptx $(KERNELS)/vision_input.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(MAIN_TARGET): $(MAIN_OBJS)
	$(LD) $(LDFLAGS) $^ -lcuda -lpthread -lc -o $@

# Only this CLI links route recording and asynchronous upload jobs. Never
# reuse instrumented objects for the regular CLI, worker or CPU suites.
LOOKAHEAD_CORE := $(addprefix $(BUILD)/,engine.o expert_cache.o cli_main.o)
LOOKAHEAD_OBJS := $(LOOKAHEAD_CORE:%.o=%_lookahead.o) $(BUILD)/expert_lookahead.o $(BUILD)/prompt_draft.o $(BUILD)/cli_live.o $(BUILD)/worker_memory_manager.o
$(BUILD)/%_lookahead.o: $(SHARED_CUDA)/%.asm $(BUILD)/%.o $(SHARED_CUDA)/expert_lookahead.h
	$(NASM) $(AFLAGS) -DEXPERT_LOOKAHEAD $< -o $@

$(BUILD)/expert_lookahead.o: $(SHARED_CUDA)/expert_lookahead.c $(SHARED_CUDA)/expert_lookahead.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -pthread -c $< -o $@

$(BUILD)/cli_live.o: $(SHARED_CUDA)/cli_live.c $(SHARED_CUDA)/cli_live.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_cli_live: $(SHARED_CUDA)/test_cli_live.c $(BUILD)/cli_live.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/prompt_draft.o: $(SHARED_CUDA)/prompt_draft.c $(SHARED_CUDA)/prompt_draft.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

$(BUILD)/test_prompt_draft: $(SHARED_CUDA)/test_prompt_draft.c $(BUILD)/prompt_draft.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

.PHONY: lookahead
lookahead: $(BUILD)/flash-next-lookahead
$(BUILD)/flash-next-lookahead: $(filter-out $(LOOKAHEAD_CORE) $(BUILD)/memory_manager.o,$(MAIN_OBJS)) $(LOOKAHEAD_OBJS)
	$(LD) $(LDFLAGS) $^ -lcuda -lpthread -lc -o $@

$(BUILD)/test_expert_lookahead: $(SHARED_CUDA)/test_expert_lookahead.c $(BUILD)/expert_lookahead.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -pthread $^ -o $@

$(WORKER_TARGET): $(WORKER_OBJS)
	$(LD) $(LDFLAGS) $^ -lcuda -lpthread -lc -o $@

# Only the diagnostic binary samples RAM at every upload. Production keeps
# the same protocol, timers and staging path without additional syscalls.
.PHONY: ram-probe
ram-probe: $(BUILD)/flash-next-ram-probe

$(BUILD)/prefill_ram_probe.o: $(SHARED_CUDA)/prefill_ram_probe.c | $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -c $< -o $@

$(BUILD)/flash-next-ram-probe: $(WORKER_OBJS) $(BUILD)/prefill_ram_probe.o
	$(LD) $(LDFLAGS) --wrap=moe_reset --wrap=moe_begin --wrap=prefill_yield_memcpy $^ -lcuda -lpthread -lc -o $@

$(BUILD)/test_prefill_ram_probe: $(SHARED_CUDA)/test_prefill_ram_probe.c $(BUILD)/prefill_ram_probe.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 $^ -o $@

$(BUILD)/test_prefill_cpu.o: $(SHARED_CUDA)/test_prefill_cpu.asm $(SHARED_CUDA)/expert_partition.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_prefill_cpu: $(BUILD)/test_prefill_cpu.o $(BUILD)/expert_gem.o $(BUILD)/expert_partition.o $(BUILD)/prefill_split.o
	$(LD) -z noexecstack $^ -o $@

$(BUILD)/test_prefill_layout: CPPFLAGS += -DTEST_Q4_DECODE_SCRATCH
$(BUILD)/test_prefill_reset $(BUILD)/test_prefill_layout: $(BUILD)/test_prefill_%: $(SHARED_CUDA)/test_prefill_%.c $(BUILD)/memory_manager.o $(BUILD)/ple.o $(BUILD)/expertCache.o
	$(CC) $(CPPFLAGS) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack,--gc-sections $^ -o $@

$(BUILD)/test_expert_cache: $(SHARED_CUDA)/test_expert_cache.c $(BUILD)/expert_cache.o $(BUILD)/expert_ram.o $(BUILD)/ram_readahead.o $(BUILD)/ram_decode_prep.o $(BUILD)/ram_tune.o $(BUILD)/expertCache.o $(BUILD)/vision_cache.o $(BUILD)/expert_preload.o $(HOST_TIER_OBJ) $(LOCKED_RAM_OBJ) $(CPU_OFFLOAD_OBJ) $(BUILD)/expert_cpu.o $(BUILD)/expert_partition.o $(BUILD)/expert_gem.o $(BUILD)/prefill_bind.o $(BUILD)/stage_copy.o $(BUILD)/syscalls.o $(BUILD)/moe_account.o $(BUILD)/decode_timing.o $(BUILD)/prefill_timing.o $(BUILD)/decode_timing_guard.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack,--wrap=sys_clock_ns $(PREFILL_TEST_DEFS) $^ -pthread -o $@

$(BUILD)/test_expert_ram: $(SHARED_CUDA)/test_expert_ram.c $(BUILD)/expert_ram.o $(BUILD)/ram_readahead.o $(BUILD)/ram_decode_prep.o $(BUILD)/ram_tune.o $(BUILD)/expert_partition.o $(BUILD)/syscalls.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack,--wrap=sys_mincore,--wrap=sys_mem_available,--wrap=sys_madvise,--wrap=ram_readahead_submit $^ -pthread -o $@

$(BUILD)/test_decode_pair_engine.o: $(SHARED_CUDA)/test_decode_pair_engine.asm $(SHARED_CUDA)/decode_pair.inc $(SHARED_CUDA)/expert_dma.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_decode_pair: $(SHARED_CUDA)/test_decode_pair.c $(BUILD)/decode_pair.o $(BUILD)/test_decode_pair_engine.o
	$(CC) -std=c11 -Wall -Wextra -Werror -O2 -no-pie -Wl,-z,noexecstack $^ -o $@

$(BUILD)/test_oracle_engine.o: $(SHARED_CUDA)/test_oracle_engine.asm $(SHARED_CUDA)/oracle_replay.inc $(SHARED_CUDA)/engine_verify.inc $(SHARED_CUDA)/model_format.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_oracle_verify: $(SHARED_CUDA)/test_oracle_verify.c $(SHARED_CUDA)/oracle_verify.c $(SHARED_CUDA)/oracle_verify.h $(BUILD)/test_oracle_engine.o $(BUILD)/verify_parity.o | $(BUILD)
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $(filter %.c %.o,$^) -o $@

ifneq ($(filter pipeline layered,$(PREFILL)),)
$(BUILD)/test_prefill_pair: $(SHARED_CUDA)/test_prefill_pair.c $(BUILD)/prefill_pipeline.o $(BUILD)/prefill_split.o $(BUILD)/prefill_bind.o $(BUILD)/stage_copy.o $(BUILD)/prefill.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack,--wrap=pthread_create $(PREFILL_TEST_DEFS) $^ -pthread -o $@

test-cpu: $(BUILD)/test_prefill_pair
endif

$(BUILD)/test_moe_account: $(SHARED_CUDA)/test_moe_account.c $(BUILD)/moe_account.o $(BUILD)/expert_partition.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $^ -o $@

$(BUILD)/test_moe_worker.o: $(SHARED_CUDA)/test_moe_worker.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_moe_worker: $(BUILD)/test_moe_worker.o $(BUILD)/worker_main.o $(BUILD)/moe_account.o $(BUILD)/expert_partition.o $(BUILD)/syscalls.o $(BUILD)/decode_timing.o $(BUILD)/prefill_timing.o $(BUILD)/decode_timing_guard.o
	$(LD) $(LDFLAGS) $^ -lc -o $@

PREFILL_TEST_DEFS := $(filter -DPREFILL_PAIR -DPREFILL_WIDE -DHOST_TIER,$(AFLAGS))

$(BUILD)/test_prefill: $(SHARED_CUDA)/test_prefill.c $(BUILD)/prefill.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $(PREFILL_TEST_DEFS) $^ -o $@

.PHONY: test-host-tier test-gem-avx2
test-host-tier: $(BUILD)/test_expert_host_tier
	$(BUILD)/test_expert_host_tier

test-locked-ram: $(BUILD)/test_expert_locked_ram
	$(BUILD)/test_expert_locked_ram

test-gem-avx2: $(BUILD)/test_expert_gem_avx2
	$(BUILD)/test_expert_gem_avx2

test-cpu: $(BUILD)/test_gpu_math $(BUILD)/test_prefill_timing $(BUILD)/test_decode_timing $(BUILD)/test_layer_dump $(BUILD)/test_prompt_draft $(BUILD)/test_prefill_ram_probe $(BUILD)/test_expert_host_tier $(BUILD)/test_expert_locked_ram $(BUILD)/test_expert_gem_avx2 $(BUILD)/test_verify_parity $(BUILD)/test_ram_tune $(BUILD)/test_expertCache $(BUILD)/test_ple_parallel $(BUILD)/test_stage_copy
test-cpu: $(BUILD)/test_prefill_cpu $(BUILD)/test_prefill_reset $(BUILD)/test_prefill_layout $(BUILD)/test_expert_cache $(BUILD)/test_expert_ram $(BUILD)/test_moe_account $(BUILD)/test_moe_worker $(BUILD)/test_decode_pair $(BUILD)/test_oracle_verify $(BUILD)/test_prefill $(BUILD)/test_expert_lookahead $(BUILD)/test_cli_live
	$(BUILD)/test_verify_parity
	$(BUILD)/test_ram_tune
	$(BUILD)/test_expertCache
	$(BUILD)/test_ple_parallel
	$(BUILD)/test_stage_copy
	$(BUILD)/test_cli_live
	$(BUILD)/test_prompt_draft
	$(BUILD)/test_prefill_ram_probe
	$(BUILD)/test_expert_host_tier
	$(BUILD)/test_expert_locked_ram
	$(BUILD)/test_expert_gem_avx2
	$(BUILD)/test_expert_lookahead
	$(BUILD)/test_prefill_reset
	$(BUILD)/test_prefill_layout
	$(BUILD)/test_prefill
	$(BUILD)/test_moe_account
	$(BUILD)/test_decode_timing
	$(BUILD)/test_gpu_math
	$(BUILD)/test_prefill_timing
	PYTHONDONTWRITEBYTECODE=1 python3 $(KERNELS)/gen/build.py --check
	$(BUILD)/test_expert_ram
	$(BUILD)/test_expert_ram pressure
	python3 $(SHARED_CUDA)/compare_layer_residual.py --self-test $(BUILD)/test_layer_dump
	python3 $(SHARED_CUDA)/compare_prefill_residual.py --self-test
	python3 $(SHARED_CUDA)/test_moe_worker.py $(BUILD)/test_moe_worker
	python3 $(SHARED_CUDA)/test_prefill_cpu.py $(BUILD)/test_prefill_cpu
	$(BUILD)/test_expert_cache single
	$(BUILD)/test_expert_cache split
	$(BUILD)/test_expert_cache halves
	$(BUILD)/test_expert_cache pairquota
	$(BUILD)/test_expert_cache pairroutes
	$(BUILD)/test_expert_cache spills
	$(BUILD)/test_expert_cache short
	$(BUILD)/test_expert_cache rerank
	$(BUILD)/test_expert_cache slru_scan
	$(BUILD)/test_expert_cache tinylfu_age
	$(BUILD)/test_expert_cache evictions
	$(BUILD)/test_expert_cache preload
	$(BUILD)/test_expert_cache vision
	$(BUILD)/test_expert_cache vision_dynamic
ifeq ($(SUPERCHUNK),1)
	$(BUILD)/test_expert_cache loan
	$(BUILD)/test_expert_cache loan_lru
endif
	$(BUILD)/test_expert_cache peer
	$(BUILD)/test_expert_cache successive
	$(BUILD)/test_decode_pair
	$(BUILD)/test_oracle_verify
ifeq ($(OVERLAP),1)
	$(BUILD)/test_expert_cache overlap
	$(BUILD)/test_expert_cache stream
	$(BUILD)/test_expert_cache short_stream
	$(BUILD)/test_expert_cache long
endif
ifneq ($(filter pipeline layered,$(PREFILL)),)
	$(BUILD)/test_prefill_pair $(PREFILL)
endif

$(VISION_TARGET): $(BUILD)/syscalls.o $(BUILD)/cuda_driver.o $(BUILD)/vision.o
	$(LD) $(LDFLAGS) $^ -lcuda -o $@

check: $(MAIN_TARGET) $(WORKER_TARGET) $(VISION_TARGET)
	ls -la $^
	file $^
	ldd $^

clean:
	rm -rf $(BUILD)
