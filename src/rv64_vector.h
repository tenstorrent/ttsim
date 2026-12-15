// SPDX-FileCopyrightText: (c) 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full-system RV64 V extension (VLEN 256, ELEN 64), shaped like Ascalon's.
#pragma once
#include "rv64_system.h"

void rv64_vec_op(Rv64SysHartState *h, uint32_t inst); // OP-V
void rv64_vec_load(Rv64SysHartState *h, uint32_t inst); // LOAD-FP with a vector width
void rv64_vec_store(Rv64SysHartState *h, uint32_t inst); // STORE-FP with a vector width
