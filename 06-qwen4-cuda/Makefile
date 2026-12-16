NASM    := nasm
LD      := ld
BUILD   := build
SHARED  := ../shared

AFLAGS  := -f elf64 -I$(SHARED)/ -I./
LDFLAGS := -dynamic-linker /lib64/ld-linux-x86-64.so.2 -z noexecstack -s --gc-sections

BENCH_TARGET := $(BUILD)/bench_gemv
BENCH_OBJS   := $(BUILD)/syscalls.o $(BUILD)/cuda_driver.o $(BUILD)/bench_gemv.o

QWEN4_TARGET := $(BUILD)/qwen4-gpu
QWEN4_OBJS   := $(BUILD)/syscalls.o $(BUILD)/tokenizer.o $(BUILD)/cuda_driver.o $(BUILD)/qwen4_engine.o $(BUILD)/qwen4_main.o

.PHONY: all bench qwen4 run check clean

all: $(BENCH_TARGET) $(QWEN4_TARGET)

bench: $(BENCH_TARGET)

qwen4: $(QWEN4_TARGET)

.PHONY: vision
vision: $(BUILD)/qwen4-vision

$(BUILD)/qwen4-vision: $(BUILD)/syscalls.o $(BUILD)/cuda_driver.o $(BUILD)/vision.o
	$(LD) $(LDFLAGS) $^ -lcuda -o $@

$(BUILD)/vision.o: vision.asm vision_weights.inc cuda_driver.inc $(SHARED)/constants.inc kernels/vision.ptx kernels/vision_input.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

.PHONY: worker
worker: $(BUILD)/qwen4-worker

$(BUILD)/qwen4-worker: $(BUILD)/syscalls.o $(BUILD)/tokenizer.o $(BUILD)/cuda_driver.o $(BUILD)/worker_engine.o $(BUILD)/qwen4_worker.o
	$(LD) $(LDFLAGS) $^ -lcuda -o $@

$(BUILD)/qwen4_worker.o: qwen4_worker.asm prompt_bpe.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_prompt_bpe.o: test_prompt_bpe.asm prompt_bpe.inc qwen4_format.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/test_prompt_bpe: $(BUILD)/test_prompt_bpe.o $(BUILD)/tokenizer.o $(BUILD)/syscalls.o
	$(LD) -z noexecstack $^ -o $@

$(BUILD):
	mkdir -p $(BUILD)

$(BUILD)/syscalls.o: $(SHARED)/syscalls.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/tokenizer.o: $(SHARED)/tokenizer.asm $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/cuda_driver.o: cuda_driver.asm cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/bench_gemv.o: bench_gemv.asm cuda_driver.inc $(SHARED)/constants.inc kernels/gemv_q4_0.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/worker_engine.o: AFLAGS += -DQWEN4_WORKER
$(BUILD)/worker_engine.o: vision_positions.inc
$(BUILD)/qwen4_engine.o $(BUILD)/worker_engine.o: kernels/rotary.ptx
$(BUILD)/qwen4_engine.o $(BUILD)/worker_engine.o: qwen4_engine.asm prefill_profile.inc cuda_driver.inc qwen4_format.inc $(SHARED)/constants.inc kernels/gemv_q4_0.ptx kernels/gemm_q4_0_tc.ptx kernels/qwen4_kernels.ptx kernels/qwen4_prefill.ptx | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BUILD)/qwen4_main.o: qwen4_main.asm prompt_bpe.inc cuda_driver.inc $(SHARED)/constants.inc | $(BUILD)
	$(NASM) $(AFLAGS) $< -o $@

$(BENCH_TARGET): $(BENCH_OBJS)
	$(LD) $(LDFLAGS) $(BENCH_OBJS) -lcuda -o $@

$(QWEN4_TARGET): $(QWEN4_OBJS)
	$(LD) $(LDFLAGS) $(QWEN4_OBJS) -lcuda -o $@

run: $(BENCH_TARGET)
	./$(BENCH_TARGET)

check: $(QWEN4_TARGET)
	ls -la $(QWEN4_TARGET)
	file $(QWEN4_TARGET)
	ldd $(QWEN4_TARGET)

clean:
	rm -rf $(BUILD)
