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

MAIN_TARGET   := $(BUILD)/flash-next-gpu
WORKER_TARGET := $(BUILD)/flash-next-worker
VISION_TARGET := $(BUILD)/flash-next-vision

MAIN_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill_pipeline.o \
	$(BUILD)/prefill_dump.o \
	$(BUILD)/ple.o \
	$(BUILD)/engine.o \
	$(BUILD)/cli_main.o

WORKER_OBJS := \
	$(BUILD)/syscalls.o \
	$(BUILD)/tokenizer.o \
	$(BUILD)/cuda_driver.o \
	$(BUILD)/worker_memory_manager.o \
	$(BUILD)/expert_cache.o \
	$(BUILD)/expert_gem.o \
	$(BUILD)/expert_partition.o \
	$(BUILD)/expert_cpu.o \
	$(BUILD)/prefill_bind.o \
	$(BUILD)/prefill_split.o \
	$(BUILD)/prefill_pipeline.o \
	$(BUILD)/prefill_dump.o \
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

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cuda_driver.o: $(SHARED_CUDA)/cuda_driver.asm $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_memory_manager.o: AFLAGS += -DQWEN4_WORKER
$(BUILD)/worker_memory_manager.o: $(SHARED_CUDA)/memory_manager.asm $(SHARED_CUDA)/vision_positions.inc $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/expert_cache.o: $(SHARED_CUDA)/expert_cache.asm $(SHARED_CUDA)/expert_dma.inc q2_gguf.inc $(ENGINE_HDRS) | $(BUILD)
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

$(BUILD)/prefill_pipeline.o: $(SHARED_CUDA)/prefill_pipeline.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/prefill_dump.o: $(SHARED_CUDA)/prefill_dump.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/ple.o: $(SHARED_CUDA)/ple.asm $(ENGINE_HDRS) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/engine.o: $(SHARED_CUDA)/engine.asm $(SHARED_CUDA)/prefill_profile.inc $(SHARED_CUDA)/engine_dispatch.inc $(SHARED_CUDA)/engine_decode.inc $(SHARED_CUDA)/engine_prefill.inc $(ENGINE_HDRS) $(ENGINE_PTX) | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cli_main.o: $(SHARED_CUDA)/cli_main.asm model.inc $(SHARED_CUDA)/prompt_bpe.inc $(SHARED_CUDA)/cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_main.o: $(SHARED_CUDA)/worker_main.asm model.inc $(SHARED_CUDA)/prompt_bpe.inc $(SHARED)/constants.inc | $(BUILD)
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

test-cpu: $(BUILD)/test_prefill_cpu
	python3 $(SHARED_CUDA)/test_prefill_cpu.py $<

$(VISION_TARGET): $(BUILD)/syscalls.o $(BUILD)/cuda_driver.o $(BUILD)/vision.o
	$(LD) $(LDFLAGS) $^ -lcuda -o $@

check: $(MAIN_TARGET) $(WORKER_TARGET) $(VISION_TARGET)
	ls -la $^
	file $^
	ldd $^

clean:
	rm -rf $(BUILD)
