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
	$(KERNELS)/moe.ptx

ENGINE_HDRS := \
	model.inc \
	$(SHARED_CUDA)/moe_account.inc \
	$(SHARED)/constants.inc \
	$(SHARED_CUDA)/cuda_driver.inc \
	$(SHARED_CUDA)/model_format.inc \
	$(SHARED_CUDA)/engine_state.inc

MAIN_TARGET   := $(BUILD)/flash-next-gpu
WORKER_TARGET := $(BUILD)/flash-next-worker
VISION_TARGET := $(BUILD)/flash-next-vision

MAIN_OBJS := \
	$(BUILD)/moe_account.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(DECODE_PAIR_OBJ) \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill_pipeline.o \
	$(BUILD)/prefill_dump.o \
	$(BUILD)/prefill.o \
	$(BUILD)/ple.o \
	$(BUILD)/engine.o \
	$(BUILD)/cli_main.o

WORKER_OBJS := \
	$(BUILD)/moe_account.o \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/worker_memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(DECODE_PAIR_OBJ) \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill_pipeline.o \
	$(BUILD)/prefill_dump.o \
	$(BUILD)/prefill.o \
	$(BUILD)/ple.o \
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

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cuda_driver.o: $(SHARED_CUDA)/cuda_driver.asm $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_memory_manager.o: AFLAGS += -DQWEN4_WORKER
$(BUILD)/worker_memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(SHARED_CUDA)/vision_positions.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_cache.o: $(SHARED_CUDA)/expert_cache.asm $(SHARED_CUDA)/expert_dma.inc $(SHARED_CUDA)/expert_stream.inc q2_gguf.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/decode_pair.o: $(SHARED_CUDA)/decode_pair.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_gem.o: $(SHARED_CUDA)/expert_gem.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_partition.o: $(SHARED_CUDA)/expert_partition.asm $(SHARED_CUDA)/expert_partition.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_cpu.o: $(SHARED_CUDA)/expert_cpu.asm $(SHARED_CUDA)/expert_dma.inc $(SHARED_CUDA)/expert_partition.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_bind.o: $(SHARED_CUDA)/prefill_bind.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_split.o: $(SHARED_CUDA)/prefill_split.asm | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_pipeline.o: $(SHARED_CUDA)/prefill_pipeline.asm $(SHARED_CUDA)/prefill_pair.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_dump.o: $(SHARED_CUDA)/prefill_dump.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill.o: $(SHARED_CUDA)/prefill.asm $(SHARED_CUDA)/prefill.inc $(SHARED_CUDA)/cuda_driver.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/ple.o: $(SHARED_CUDA)/ple.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/engine.o: $(SHARED_CUDA)/engine.asm $(SHARED_CUDA)/prefill_profile.inc $(SHARED_CUDA)/engine_dispatch.inc $(SHARED_CUDA)/decode_pair.inc $(SHARED_CUDA)/engine_decode.inc $(SHARED_CUDA)/engine_prefill.inc $(ENGINE_HDRS) $(ENGINE_PTX) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cli_main.o: $(SHARED_CUDA)/cli_main.asm model.inc $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(SHARED_CUDA)/moe_account.inc $(SHARED_CUDA)/prefill.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_main.o: $(SHARED_CUDA)/worker_main.asm $(ENGINE_HDRS) $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/prefill.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/vision.o: $(SHARED_CUDA)/vision.asm $(SHARED_CUDA)/vision_weights.inc model.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(KERNELS)/vision.ptx $(KERNELS)/vision_input.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(MAIN_TARGET): $(MAIN_OBJS)
	$(LD) $(LDFLAGS) $^ -lcuda -lpthread -lc -o $@

$(WORKER_TARGET): $(WORKER_OBJS)
	$(LD) $(LDFLAGS) $^ -lcuda -lpthread -lc -o $@

$(BUILD)/test_prefill_cpu.o: $(SHARED_CUDA)/test_prefill_cpu.asm $(SHARED_CUDA)/expert_partition.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_prefill_cpu: $(BUILD)/test_prefill_cpu.o $(BUILD)/expert_gem.o $(BUILD)/expert_partition.o $(BUILD)/prefill_split.o
	$(LD) -z noexecstack $^ -o $@

$(BUILD)/test_prefill_reset $(BUILD)/test_prefill_layout: $(BUILD)/test_prefill_%: $(SHARED_CUDA)/test_prefill_%.c $(BUILD)/memory_manager.o $(BUILD)/ple.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack,--gc-sections $^ -o $@

$(BUILD)/test_expert_cache: $(SHARED_CUDA)/test_expert_cache.c $(BUILD)/expert_cache.o $(BUILD)/expert_cpu.o $(BUILD)/expert_partition.o $(BUILD)/expert_gem.o $(BUILD)/prefill_bind.o $(BUILD)/syscalls.o $(BUILD)/moe_account.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack,--wrap=sys_clock_ns $^ -pthread -o $@

$(BUILD)/test_decode_pair: $(SHARED_CUDA)/test_decode_pair.c $(BUILD)/decode_pair.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $^ -o $@

ifneq ($(filter pipeline layered,$(PREFILL)),)
$(BUILD)/test_prefill_pair: $(SHARED_CUDA)/test_prefill_pair.c $(BUILD)/prefill_pipeline.o $(BUILD)/prefill_split.o $(BUILD)/prefill_bind.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $^ -pthread -o $@

test-cpu: $(BUILD)/test_prefill_pair
endif

$(BUILD)/test_moe_account: $(SHARED_CUDA)/test_moe_account.c $(BUILD)/moe_account.o $(BUILD)/expert_partition.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $^ -o $@

$(BUILD)/test_moe_worker.o: $(SHARED_CUDA)/test_moe_worker.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_moe_worker: $(BUILD)/test_moe_worker.o $(BUILD)/worker_main.o $(BUILD)/moe_account.o $(BUILD)/expert_partition.o $(BUILD)/syscalls.o
	$(LD) -z noexecstack $^ -o $@

PREFILL_TEST_DEFS :=
ifneq ($(filter -DPREFILL_PAIR,$(AFLAGS)),)
PREFILL_TEST_DEFS := -DPREFILL_PAIR
endif

$(BUILD)/test_prefill: $(SHARED_CUDA)/test_prefill.c $(BUILD)/prefill.o
	$(CC) -std=c11 -Wall -Wextra -O2 -no-pie -Wl,-z,noexecstack $(PREFILL_TEST_DEFS) $^ -o $@

test-cpu: $(BUILD)/test_prefill_cpu $(BUILD)/test_prefill_reset $(BUILD)/test_prefill_layout $(BUILD)/test_expert_cache $(BUILD)/test_moe_account $(BUILD)/test_moe_worker $(BUILD)/test_decode_pair $(BUILD)/test_prefill
	$(BUILD)/test_prefill_reset
	$(BUILD)/test_prefill_layout
	$(BUILD)/test_prefill
	$(BUILD)/test_moe_account
	python3 $(SHARED_CUDA)/test_moe_worker.py $(BUILD)/test_moe_worker
	python3 $(SHARED_CUDA)/test_prefill_cpu.py $(BUILD)/test_prefill_cpu
	$(BUILD)/test_expert_cache single
	$(BUILD)/test_expert_cache split
	$(BUILD)/test_expert_cache halves
	$(BUILD)/test_expert_cache spills
	$(BUILD)/test_expert_cache short
	$(BUILD)/test_expert_cache rerank
	$(BUILD)/test_expert_cache peer
	$(BUILD)/test_expert_cache successive
	$(BUILD)/test_decode_pair
ifeq ($(OVERLAP),1)
	$(BUILD)/test_expert_cache overlap
	$(BUILD)/test_expert_cache stream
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
