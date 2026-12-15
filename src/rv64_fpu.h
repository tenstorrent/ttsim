// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full-system RV64 F/D floating point interfaces/helpers.
#pragma once
#include "riscv_defines.h"
#include "rv64_system.h"

static inline void rv64_fpu_mark_dirty(Rv64SysHartState *h) {
    h->mstatus |= MSTATUS_FS | MSTATUS_SD;
}

void rv64_fpu_load(Rv64SysHartState *h, uint32_t inst, uint32_t size);
void rv64_fpu_store(Rv64SysHartState *h, uint32_t inst, uint32_t size);
void rv64_fpu_load_h(Rv64SysHartState *h, uint32_t inst);
void rv64_fpu_store_h(Rv64SysHartState *h, uint32_t inst);
void rv64_fpu_op(Rv64SysHartState *h, uint32_t inst);
void rv64_fpu_fma(Rv64SysHartState *h, uint32_t inst, bool neg_product, bool neg_addend);

// The arithmetic V's floating point shares with the scalar instructions, element by element on raw bits (binary32 in
// the low 32, unboxed), raising flags into *fl: rv64_fpu_elem()'s operations (FMA: a x b + c; the compares give 0 or
// 1, FCLASS its mask) and rv64_fpu_convert()'s formats (integers of 16, 32 and 64 bits, binary16 only to and from
// binary32; rm RV64_FP_ROD rounds a double to single to odd)
enum : uint32_t {
    RV64_FP_ADD, RV64_FP_SUB, RV64_FP_MUL, RV64_FP_DIV, RV64_FP_SQRT, RV64_FP_FMA, RV64_FP_MIN, RV64_FP_MAX,
    RV64_FP_LE, RV64_FP_LT, RV64_FP_EQ, RV64_FP_CLASS, RV64_FP_REC7, RV64_FP_RSQRT7,
};
enum : uint32_t {
    RV64_FP_I16, RV64_FP_U16, RV64_FP_I32, RV64_FP_U32, RV64_FP_I64, RV64_FP_U64, RV64_FP_H, RV64_FP_S, RV64_FP_D,
};
constexpr uint32_t RV64_FP_ROD = 8;
uint64_t rv64_fpu_elem(uint32_t op, bool dbl, uint64_t a, uint64_t b, uint64_t c, uint32_t rm, uint32_t *fl);
uint64_t rv64_fpu_convert(uint32_t from, uint32_t to, uint64_t a, uint32_t rm, uint32_t *fl);
