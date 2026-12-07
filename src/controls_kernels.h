#ifndef CONTROLS_KERNELS_H
#define CONTROLS_KERNELS_H

#include "bench_kernels.h"

#include <stdatomic.h>
#include <stdint.h>

uint64_t add_chain64_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                          struct placement_trace *trace);

uint64_t sme_fmopa_f64_t1_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f64_t2_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f64_t4_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f64_t8_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f64_multi_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                                  const void *operand_buf, struct placement_trace *trace);

uint64_t sme_fmopa_f32_t1_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f32_t2_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f32_t4_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                               const void *operand_buf, struct placement_trace *trace);
uint64_t sme_fmopa_f32_multi_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                                  const void *operand_buf, struct placement_trace *trace);

uint64_t sme_fmopa_f64_live_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                                 _Atomic uint64_t *live_chunks);
uint64_t sme_fmopa_f32_live_loop(_Atomic int *phase, _Atomic int *ready, uint64_t inner_iters,
                                 _Atomic uint64_t *live_chunks);

#endif
