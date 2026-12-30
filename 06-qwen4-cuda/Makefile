NASM        := nasm
LD          := ld
BUILD       := build
SHARED      := ../shared
SHARED_CUDA := $(SHARED)/cuda
KERNELS     := $(SHARED_CUDA)/kernels

AFLAGS      := -f elf64 -I$(SHARED)/ -I$(SHARED_CUDA)/ -I./
LDFLAGS     := -dynamic-linker /lib64/ld-linux-x86-64.so.2 -z noexecstack -s --gc-sections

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
	$(SHARED)/constants.inc \
	$(SHARED_CUDA)/cuda_driver.inc \
	$(SHARED_CUDA)/model_format.inc \
	$(SHARED_CUDA)/engine_state.inc

BENCH_TARGET := $(BUILD)/bench_gemv
BENCH_OBJS   := $(BUILD)/syscalls.o $(BUILD)/cuda_driver.o $(BUILD)/bench_gemv.o

QWEN4_TARGET := $(BUILD)/qwen4-gpu
QWEN4_OBJS   := \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(BUILD)/expert_ram.o \
	$(BUILD)/expertCache.o \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill.o \
	$(BUILD)/ple.o \
	$(BUILD)/engine.o \
	$(BUILD)/cli_main.o

WORKER_OBJS  := \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/worker_memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(BUILD)/expert_ram.o \
	$(BUILD)/expertCache.o \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill.o \
	$(BUILD)/ple.o \
	$(BUILD)/engine.o \
	$(BUILD)/worker_main.o

.PHONY: all bench qwen4 vision worker run check clean

all: $(BENCH_TARGET) $(QWEN4_TARGET)

bench: $(BENCH_TARGET)

qwen4: $(QWEN4_TARGET)

vision: $(BUILD)/qwen4-vision

$(BUILD)/qwen4-vision: $(BUILD)/syscalls.o $(BUILD)/cuda_driver.o $(BUILD)/vision.o
	$(LD) $(LDFLAGS) $^ -lcuda -o $@

$(BUILD)/vision.o: $(SHARED_CUDA)/vision.asm $(SHARED_CUDA)/vision_weights.inc model.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(KERNELS)/vision.ptx $(KERNELS)/vision_input.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

worker: $(BUILD)/qwen4-worker

$(BUILD)/qwen4-worker: $(WORKER_OBJS)
	$(LD) $(LDFLAGS) $^ -lcuda -lpthread -lc -o $@

$(BUILD)/worker_main.o: $(SHARED_CUDA)/worker_main.asm model.inc $(SHARED_CUDA)/prompt_bpe.inc $(SHARED)/constants.inc $(SHARED_CUDA)/prefill.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_prompt_bpe.o: test_prompt_bpe.asm $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/model_format.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_prompt_bpe: $(BUILD)/test_prompt_bpe.o $(BUILD)/tokenizer.o $(BUILD)/syscalls.o
	$(LD) -z noexecstack $^ -o $@

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cuda_driver.o: $(SHARED_CUDA)/cuda_driver.asm $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/bench_gemv.o: bench_gemv.asm $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(KERNELS)/gemv_q4_0.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_memory_manager.o: AFLAGS += -DQWEN4_WORKER
$(BUILD)/worker_memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(SHARED_CUDA)/vision_positions.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_cache.o: $(SHARED_CUDA)/expert_cache.asm $(SHARED_CUDA)/expert_dma.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_ram.o: $(SHARED_CUDA)/expert_ram.asm $(SHARED_CUDA)/expert_dma.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expertCache.o: $(SHARED_CUDA)/expertCache.c $(SHARED_CUDA)/expertCache.h | $(BUILD)
	$(CC) -std=c11 -O2 -Wall -Wextra -Werror -c $< -o $@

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

$(BUILD)/prefill.o: $(SHARED_CUDA)/prefill.asm $(SHARED_CUDA)/prefill.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/ple.o: $(SHARED_CUDA)/ple.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/engine.o: $(SHARED_CUDA)/engine.asm $(SHARED_CUDA)/prefill_profile.inc $(SHARED_CUDA)/engine_dispatch.inc $(SHARED_CUDA)/engine_decode.inc $(SHARED_CUDA)/engine_prefill.inc $(ENGINE_HDRS) $(ENGINE_PTX) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cli_main.o: $(SHARED_CUDA)/cli_main.asm model.inc $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc $(SHARED_CUDA)/prefill.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BENCH_TARGET): $(BENCH_OBJS)
	$(LD) $(LDFLAGS) $(BENCH_OBJS) -lcuda -o $@

$(QWEN4_TARGET): $(QWEN4_OBJS)
	$(LD) $(LDFLAGS) $(QWEN4_OBJS) -lcuda -lpthread -lc -o $@

run: $(BENCH_TARGET)
	./$(BENCH_TARGET)

check: $(QWEN4_TARGET)
	ls -la $(QWEN4_TARGET)
	file $(QWEN4_TARGET)
	ldd $(QWEN4_TARGET)

clean:
	rm -rf $(BUILD)
