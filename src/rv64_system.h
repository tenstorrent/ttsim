// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Definitions and state for the full-system RV64 (TTSIM_RV64_SYSTEM) machine.
#pragma once
#include "common.h"
#include "riscv_defines.h"

#define MAX_HARTS 16

enum class MemAccess { Fetch, Load, Store };

struct RvSystem; // the board (DRAM + devices), defined in rv64_system.cpp

#define DTLB_N 16u
#define L2TLB_N 128u
#define TLB_VALID_BIT (1ull << 63)

struct TlbEntry {
    uint64_t vpn;
    uint8_t *host_page;
};
static_assert(sizeof(TlbEntry) == 16, "L1 TLB entry must stay 16 bytes");
// PMP: 16 entries (spike's default), granularity 4 bytes (G = 0)
#define PMP_N 16u
#define PMP_R 0x01u
#define PMP_W 0x02u
#define PMP_X 0x04u
#define PMP_A 0x18u
#define PMP_A_TOR 0x08u
#define PMP_A_NA4 0x10u
#define PMP_A_NAPOT 0x18u
#define PMP_L 0x80u
#define PMPADDR_MASK ((1ull << 54) - 1) // pmpaddr holds physical address bits 55:2
#define VLENB 32u // V: VLEN 256, as Ascalon's
#define HPM_N 11u // mcycle, (time), minstret and the eight event counters, mhpmcounter3-10
// H: the S-level registers each world (HS-mode, and the guest's VS-mode) has a copy of, kept in alt[] while the other
// world's are live
enum { ALT_STATUS, ALT_STVEC, ALT_SSCRATCH, ALT_SEPC, ALT_SCAUSE, ALT_STVAL, ALT_SATP, ALT_N };
#define XLATE_VIRT 15u // xlate_mode while loads and stores are translated in two stages

struct PmpSeg { // physical addresses [lo, last] whose first matching PMP entry is the same one (or none)
    uint64_t lo;
    uint64_t last;
    uint32_t allow; // bits 0-2: S/U may read, write, execute; bits 3-5: M may
};

struct L2TlbEntry {
    uint64_t vpn;
    uint64_t tag;
    uint64_t pa_page;
    uint64_t pte;
    uint32_t pmp_allow; // what PMP allows S/U on the whole page (PmpSeg::allow's bits 0-2), 0 if it varies
    uint32_t gpte; // H, an entry of the guest's: its G-stage leaf's bits 7:0
};

struct Rv64SysHartState {
    RvSystem *p_sys;
    uint64_t pc;
    uint64_t x_regs[32];
    uint64_t f_regs[32];
    uint32_t priv;
    uint32_t hart_id;

    uint64_t mstatus;
    uint64_t misa;
    uint64_t medeleg;
    uint64_t mideleg;
    uint64_t mie;
    uint64_t mip;
    uint64_t mip_seip_sw; // the software-writable SEIP; mip.SEIP is its OR with the PLIC's
    uint64_t mtvec;
    uint64_t mscratch;
    uint64_t mepc;
    uint64_t mcause;
    uint64_t mtval;
    uint64_t mcounteren;
    uint64_t mcountinhibit;
    uint64_t menvcfg;
    uint64_t mseccfg;
    uint64_t mstateen[4]; // Smstateen
    uint64_t seed_count; // Zkr: seed reads so far
    uint64_t stvec;
    uint64_t sscratch;
    uint64_t sepc;
    uint64_t scause;
    uint64_t stval;
    uint64_t satp;
    uint64_t srmcfg; // Ssqosid
    uint64_t scounteren;
    uint64_t senvcfg;
    uint64_t sstateen0; // as written: it reads masked by mstateen0
    // H. While V (virt) is set, mstatus's S-level fields, stvec, sscratch, sepc, scause, stval and satp are the guest's
    // (vsstatus, vstvec, ...) and HS-mode's wait in alt[]; while V is clear, alt[] holds the guest's
    bool virt;
    uint64_t alt[ALT_N];
    uint64_t vs_own; // while V is set: vsstatus's own FS, VS and MXR (mstatus has FS and VS Off where either world's
                     // is Off, else Initial until an instruction makes them Dirty, and MXR set where either's is)
    uint64_t hstatus;
    uint64_t hedeleg;
    uint64_t hideleg;
    uint64_t hvip; // VSTIP and VSEIP as written (VSSIP is mip's)
    uint64_t hcounteren;
    uint64_t htimedelta;
    uint64_t htval;
    uint64_t htinst;
    uint64_t hgatp;
    uint64_t henvcfg;
    uint64_t hstateen[4]; // as written: they read masked by mstateen0-3
    uint64_t mtval2;
    uint64_t mtinst;
    uint64_t vstimecmp;
    uint64_t trap_gpa; // set by the walk that raises a guest-page fault: the guest physical address >> 2
    uint32_t trap_implicit; // ... and 1 (a read) or 2 (a write) when it was a VS-stage PTE's access
    uint32_t fcsr;
    uint8_t pmpcfg[PMP_N];
    uint64_t pmpaddr[PMP_N];
    // mcycle (0), minstret (2) and mhpmcounter3-10, counted lazily: a counter's value is hpm_base plus how far its
    // event's count has moved since hpm_snap
    uint64_t hpm_base[HPM_N];
    uint64_t hpm_snap[HPM_N];
    uint8_t hpm_kind[HPM_N]; // what each counts until the next fold (HPM_OFF: nothing)
    uint64_t mhpmevent[HPM_N];
    uint64_t hpm_ovf_at; // Sscofpmf: no event counter overflows before this visible count (UINT64_MAX: none will)
    uint64_t hpm_wake_at; // ... and none of those counting cycles, which count while a WFI waits, before this one
    uint32_t hpm_filt; // the counting event counters whose mhpmevent sets MINH, SINH or UINH
    // This hart's instructions are the system's (retired, less WFI's waits) less those run while it wasn't the
    // active hart: away holds them, up to left_at, the system's count when it last stopped being active
    uint64_t away;
    uint64_t left_at;
    uint64_t ecall_ebreak_count; // ECALL/EBREAK traps: counted in visible_icount, but they do not retire

    bool reservation_valid;
    uint64_t reservation_paddr; // the 64-byte block an LR reserved

    bool wfi_retired;
    bool wfi_sleeping;
    bool trap_pending;
    bool faults_as_store; // during CBO.CLEAN/FLUSH/INVAL: their load-like checks raise store faults
    bool faults_quiet; // a vector fault-only-first load past element 0: a fault only sets faulted
    bool faulted;
    uint8_t hlv; // H: during HLV or HSV 1, HLVX 2: the access is the guest's (the hart is in alt[]'s world otherwise)
    uint64_t quiet_cause; // the fault a faults_quiet access raised
    uint64_t quiet_tval;
    uint64_t trap_npc;
    uint64_t pc_adjust;
    uint64_t irq_deliverable;
    uint64_t irq_next_check;

    TlbEntry itlb[1];
    TlbEntry dtlb_load[DTLB_N];
    TlbEntry dtlb_store[DTLB_N];
    L2TlbEntry l2tlb[L2TLB_N];

    uint64_t steps_left;
    bool itlb_once; // itlb[0] is valid for the current instruction only (PMP doesn't allow its whole page)

    PmpSeg pmp_segs[2 * PMP_N + 1]; // the whole address space, in order
    uint32_t pmp_nsegs;
    uint32_t pmp_seg_last; // the segment the last check found
    uint32_t pmp_nrules; // entries that can match (A != OFF, not an empty TOR range)
    bool pmp_m_fast; // no rule is locked and every rule's bounds are 8-byte aligned: an M-mode access that
                     // doesn't cross an 8-byte boundary can't fail PMP
    uint64_t stimecmp; // Sstc: with menvcfg.STCE set, mip.STIP is time >= stimecmp
    bool access_crosses; // the load or store being translated is one page's part of a page-crossing one
    bool access_atomic; // the access being translated is an LR, SC or AMO
    uint64_t mmio_va_page; // the virtual page of the last translation to a page outside DRAM
    uint64_t pm_keep; // the address bits pointer masking keeps for loads and stores now (all ones: none masked)
    uint32_t xlate_mode; // how loads and stores below M-mode are translated now: satp's mode, or XLATE_VIRT
    // V (rv64_vector.cpp): v0-v31, VLENB bytes each, element i of a SEW-bit vector at bytes [i * SEW / 8, ...)
    alignas(32) uint8_t vreg[32][VLENB];
    uint64_t vtype; // bit 63: vill
    uint64_t vl;
    uint64_t vstart;
    uint32_t vxrm;
    uint32_t vxsat;
};

static inline uint8_t *rv64_dtlb_host(Rv64SysHartState *p_hart, uint64_t vaddr, uint32_t size, bool is_store) {
    if ((uint32_t(vaddr) & (size - 1)) != 0) {
        return nullptr; // misaligned
    }
    if (((uint32_t(vaddr) & 0xFFF) + size) > 0x1000) {
        return nullptr; // crosses a page -- XXX alignment check should be sufficient here to avoid?
    }
    uint64_t vpn = vaddr >> 12;
    auto *e = is_store ? &p_hart->dtlb_store[vpn & (DTLB_N - 1)] : &p_hart->dtlb_load[vpn & (DTLB_N - 1)];
    if (e->vpn == vpn) [[likely]] {
        return e->host_page + (uint32_t(vaddr) & 0xFFF);
    }
    return nullptr;
}

// Translate+access; on fault, set the hart's pending trap and return false.
bool rv64_sys_load(Rv64SysHartState *p_hart, uint64_t vaddr, void *dst, uint32_t size);
bool rv64_sys_store(Rv64SysHartState *p_hart, uint64_t vaddr, const void *src, uint32_t size);
bool rv64_sys_store_check(Rv64SysHartState *p_hart, uint64_t vaddr, uint32_t size);

// LR/SC/AMO target check: true only if vaddr translates to DRAM. A device/MMIO target raises an
// access fault (LR -> load-access, else store/AMO-access); a translation fault sets its own trap.
bool rv64_sys_atomic_dram(Rv64SysHartState *p_hart, uint64_t vaddr, uint32_t size, bool is_load, uint64_t *paddr);
// A misaligned LR/SC/AMO: an access fault (no atomicity granule), after every page's translation and PMP faults.
void rv64_sys_atomic_misaligned(Rv64SysHartState *p_hart, uint64_t vaddr, uint32_t size, bool is_load);
uint64_t rv64_sys_pm_addr(const Rv64SysHartState *p_hart, uint64_t vaddr);
// H: HLV, HLVX or HSV's access (hlv: 1, or 2 for HLVX): as VS or VU (hstatus.SPVP), translated in two stages
bool rv64_sys_hlsv(Rv64SysHartState *p_hart, uint64_t vaddr, void *data, uint32_t size, bool store, uint32_t hlv);

// Physical access used by loaders, device DMA, and page-table walks (no translation, no trap).
void rv64_phys_read(RvSystem *p_sys, uint64_t paddr, void *dst, uint32_t size);
void rv64_phys_write(RvSystem *p_sys, uint64_t paddr, const void *src, uint32_t size);
bool rv64_sys_in_dram(RvSystem *p_sys, uint64_t paddr, uint64_t size);

uint64_t rv64_sys_csr_denied(Rv64SysHartState *p_hart, uint32_t csr, bool write);
uint64_t rv64_sys_read_csr(Rv64SysHartState *p_hart, uint32_t csr, bool *ok);
void rv64_sys_write_csr(Rv64SysHartState *p_hart, uint32_t csr, uint64_t val, bool *ok);
void rv64_sys_raise(Rv64SysHartState *p_hart, uint64_t cause, uint64_t tval);
void rv64_sys_xret(Rv64SysHartState *p_hart, bool from_machine);
void rv64_sys_sfence(Rv64SysHartState *p_hart, uint64_t vaddr, uint64_t asid);
void rv64_sys_cbo(Rv64SysHartState *p_hart, uint32_t inst, uint64_t vaddr);

RvSystem *rv64_sys_create(uint64_t dram_base, uint64_t dram_size, uint32_t num_harts,
                          uint32_t timer_insns_per_tick);
Rv64SysHartState *rv64_sys_hart(RvSystem *p_sys, uint32_t hart_id);
void rv64_sys_init_reset_rom(RvSystem *p_sys, uint64_t entry, uint64_t fdt_addr);
uint64_t rv64_sys_set_fw_dynamic_info(RvSystem *p_sys, uint64_t next_addr);
uint64_t rv64_sys_reset_rom_base();
void rv64_sys_pause_yield(Rv64SysHartState *p_hart);
void rv64_sys_lr_reserve(Rv64SysHartState *p_hart, uint64_t paddr);
void rv64_sys_run(RvSystem *p_sys, uint64_t max_insns);
void rv64_sys_set_disk(RvSystem *p_sys, const char *path, bool persist);
void rv64_sys_set_irq(RvSystem *p_sys, uint32_t source, bool level);
void rv64_sys_set_interactive(RvSystem *p_sys);
void rv64_sys_uart_inject(RvSystem *p_sys, uint64_t at, const uint8_t *data, size_t len);
void rv64_sys_uart_stop(RvSystem *p_sys, const char *text);
void rv64_sys_tt_attach(RvSystem *p_sys, const char *path);
