CC ?= clang
CFLAGS ?= -O3 -Wall -Wextra -std=c11
SME_ASFLAGS ?= -march=armv9.2-a+sme+sme-f64f64
BUILD_DIR := build
BIN := $(BUILD_DIR)/bench_m5_sme_clusters
CONTROLS_BIN := $(BUILD_DIR)/bench_m5_controls
DGEMM_DYLIB := $(BUILD_DIR)/libhybrid_dgemm.dylib
KERNEL_OBJECTS := $(BUILD_DIR)/neon_kernels.o $(BUILD_DIR)/sme_kernels.o

.PHONY: all controls dgemm run run-fp32 json clean test

all: $(BIN)

controls: $(CONTROLS_BIN)

dgemm: $(DGEMM_DYLIB)

$(BUILD_DIR):
	@mkdir -p $(BUILD_DIR)

$(BUILD_DIR)/sme_kernels.o: src/sme_kernels.S src/bench_kernels.h | $(BUILD_DIR)
	@$(CC) -c $(SME_ASFLAGS) $< -o $@

$(BUILD_DIR)/neon_kernels.o: src/neon_kernels.c src/bench_kernels.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/bench_m5_sme_clusters.o: src/bench_m5_sme_clusters.c src/bench_kernels.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -c $< -o $@

$(BIN): $(BUILD_DIR)/bench_m5_sme_clusters.o $(KERNEL_OBJECTS)
	@$(CC) $^ -o $@ -lpthread

$(BUILD_DIR)/controls_kernels.o: src/controls_kernels.S src/bench_kernels.h | $(BUILD_DIR)
	@$(CC) -c $(SME_ASFLAGS) $< -o $@

$(BUILD_DIR)/bench_m5_controls.o: src/bench_m5_controls.c src/bench_kernels.h src/controls_kernels.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -c $< -o $@

$(CONTROLS_BIN): $(BUILD_DIR)/bench_m5_controls.o $(BUILD_DIR)/controls_kernels.o $(KERNEL_OBJECTS)
	@$(CC) $^ -o $@ -lpthread

$(BUILD_DIR)/hybrid_dgemm_sme.o: src/hybrid_dgemm_sme.S | $(BUILD_DIR)
	@$(CC) -c $< -o $@

$(BUILD_DIR)/hybrid_dgemm_neon.o: src/hybrid_dgemm_neon.S | $(BUILD_DIR)
	@$(CC) -c $< -o $@

$(BUILD_DIR)/hybrid_dgemm.o: src/hybrid_dgemm.c src/hybrid_dgemm.h src/hybrid_dgemm_internal.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -fPIC -ffp-contract=off -c $< -o $@

$(DGEMM_DYLIB): $(BUILD_DIR)/hybrid_dgemm.o $(BUILD_DIR)/hybrid_dgemm_sme.o $(BUILD_DIR)/hybrid_dgemm_neon.o
	@$(CC) -shared $^ -o $@ -lpthread -lm -Wl,-install_name,@rpath/libhybrid_dgemm.dylib

run: $(BIN)
	$(BIN) $(ARGS)

run-fp32: $(BIN)
	$(BIN) --fp32 $(ARGS)

json: $(BIN)
	@$(BIN) --json $(ARGS)

clean:
	rm -rf $(BUILD_DIR)

$(BUILD_DIR)/bench_test_hooks.o: src/bench_m5_sme_clusters.c src/bench_kernels.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -DBENCH_TESTING -c $< -o $@

$(BUILD_DIR)/bench_test_hooks: $(BUILD_DIR)/bench_test_hooks.o $(KERNEL_OBJECTS)
	@$(CC) $^ -o $@ -lpthread

$(BUILD_DIR)/sme_abi_probe.o: tests/sme_abi_probe.S | $(BUILD_DIR)
	@$(CC) -c $(SME_ASFLAGS) $< -o $@

$(BUILD_DIR)/test_kernels.o: tests/test_kernels.c src/bench_kernels.h src/controls_kernels.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -c $< -o $@

$(BUILD_DIR)/test_kernels: $(BUILD_DIR)/test_kernels.o $(BUILD_DIR)/sme_abi_probe.o $(BUILD_DIR)/controls_kernels.o $(KERNEL_OBJECTS)
	@$(CC) $^ -o $@ -lpthread

$(BUILD_DIR)/hybrid_dgemm_test.o: src/hybrid_dgemm.c src/hybrid_dgemm.h src/hybrid_dgemm_internal.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -ffp-contract=off -DHYBRID_DGEMM_STATS -c $< -o $@

$(BUILD_DIR)/hybrid_dgemm_sme_test.o: src/hybrid_dgemm_sme.S | $(BUILD_DIR)
	@$(CC) -DHYBRID_SME_ABI_TEST -c $< -o $@

$(BUILD_DIR)/hybrid_dgemm_neon_test.o: src/hybrid_dgemm_neon.S | $(BUILD_DIR)
	@$(CC) -DHYBRID_SME_ABI_TEST -c $< -o $@

$(BUILD_DIR)/test_dgemm.o: tests/test_dgemm.c src/hybrid_dgemm.h src/hybrid_dgemm_internal.h | $(BUILD_DIR)
	@$(CC) $(CFLAGS) -DHYBRID_DGEMM_STATS -DHYBRID_SME_ABI_TEST -c $< -o $@

$(BUILD_DIR)/test_dgemm: $(BUILD_DIR)/test_dgemm.o $(BUILD_DIR)/hybrid_dgemm_test.o $(BUILD_DIR)/hybrid_dgemm_sme_test.o $(BUILD_DIR)/hybrid_dgemm_neon_test.o
	@$(CC) $^ -o $@ -lpthread -lm

test: $(BIN) $(CONTROLS_BIN) $(DGEMM_DYLIB) $(BUILD_DIR)/bench_test_hooks $(BUILD_DIR)/test_kernels $(BUILD_DIR)/test_dgemm
	@$(BUILD_DIR)/test_kernels
	@$(BUILD_DIR)/test_dgemm
	@HYBRID_SME_STATIC_QOS=1 $(BUILD_DIR)/test_dgemm --tail-fault-check
	@HYBRID_SME_STATIC_QOS=1 $(BUILD_DIR)/test_dgemm --config-check qos-default
	@HYBRID_SME_STATIC_QOS=1 HYBRID_SME_THREADS=0 $(BUILD_DIR)/test_dgemm --config-check qos-s0
	@HYBRID_SME_STATIC_QOS=1 HYBRID_SME_THREADS=0 HYBRID_NEON_THREADS=0 $(BUILD_DIR)/test_dgemm --config-check qos-s0-n0
	@HYBRID_SME_STATIC_QOS=1 HYBRID_SME_THREADS=64 $(BUILD_DIR)/test_dgemm --config-check qos-all-sme
	@HYBRID_SME_DYNAMIC_CLUSTER=1 HYBRID_SME_THREADS="" $(BUILD_DIR)/test_dgemm --config-check dyn-invalid-override
	@HYBRID_SME_DYNAMIC_CLUSTER=1 HYBRID_SME_THREADS=abc $(BUILD_DIR)/test_dgemm --config-check dyn-invalid-override
	@HYBRID_SME_DYNAMIC_CLUSTER=1 HYBRID_SME_CLUSTER_INJECT_INVALID=1 $(BUILD_DIR)/test_dgemm --tail-fault-check
	@HYBRID_SME_DYNAMIC_CLUSTER=1 HYBRID_SME_CLUSTER_SCHEDULE=per-tile HYBRID_SME_CLUSTER_INJECT_INVALID=1 $(BUILD_DIR)/test_dgemm --tail-fault-check
	@python3 tests/test_benchmark.py $(BIN) $(BUILD_DIR)/bench_test_hooks
	@python3 tests/test_controls.py $(CONTROLS_BIN)
	@python3 tests/test_p0_collectors.py $(BIN) $(CONTROLS_BIN) $(DGEMM_DYLIB)
