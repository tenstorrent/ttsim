// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Full-system RV64 board: guest DRAM + the Sv39 MMU, the M/S CSR file, etc. RV64GC instruction
// semantics are reused from riscv_impl.h.

#define XLEN 64
#define RiscvHartState Rv64SysHartState
#include "riscv_impl.h" // pulls in rv64_system.h
#include "plic.h"

#include <algorithm>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <termios.h>
#include <time.h>
#include <unistd.h>
#include <sys/mman.h>

// Interrupt bits that wake a hart from WFI
#define MIP_PLATFORM_MASK (MIP_MSIP | MIP_MTIP | MIP_SEIP | MIP_MEIP)

#define MENVCFG_STCE (1ull << 63) // Sstc: stimecmp drives mip.STIP
#define MENVCFG_PBMTE (1ull << 62) // Svpbmt: a leaf PTE's bits 62:61 are its PBMT
#define PBMT_IO 2

#define CLINT_BASE   0x02000000ull
#define CLINT_SIZE   0x00010000ull
#define PLIC_BASE    0x0c000000ull
#define PLIC_SIZE    0x00600000ull
#define UART_BASE    0x10000000ull
#define UART_SIZE    0x00000100ull
#define UART_IRQ     10
#define RTC_BASE     0x00101000ull
#define RTC_SIZE     0x00001000ull
#define SYSCON_BASE  0x00100000ull
#define SYSCON_SIZE  0x00001000ull
#define VIRTIO_BASE  0x10001000ull
#define VIRTIO_SIZE  0x00008000ull
#define RESET_ROM_BASE 0x00001000ull
#define RESET_ROM_SIZE 0x00001000ull
#define TT_ECAM_BASE 0x30000000ull
#define TT_ECAM_SIZE 0x100000ull // one PCI bus: 32 devices x 8 functions x 4 KiB

#define PLIC_NDEV 53

#define UART_RX_FIFO_SIZE 4096
#define INTERACTIVE_SERIAL_POLL_INSNS 65536

#define RTC_BASE_NS 946684800000000000ull // 2000-01-01

#define TT_CLOCK_BURST 256

#define VIO_MAGIC 0x74726976u
#define VIRTIO_BLK_T_IN 0
#define VIRTIO_BLK_T_OUT 1
#define VIRTIO_BLK_T_FLUSH 4
#define VIRTIO_BLK_T_GET_ID 8
#define VRING_DESC_F_NEXT 1
#define VRING_DESC_F_WRITE 2
#define VRING_DESC_F_INDIRECT 4

// One modern (v2) virtio-blk transport in slot 0 (0x10001000, IRQ 1), advertising this sim's own
// vendor id ("TTSM").
#define VIO_BLK_SLOT 0
#define VIRTIO_BLK_IRQ 1
#define VIO_VERSION 2
#define VIO_VENDOR 0x4d535454u // "TTSM"

struct Uart16550 {
    uint8_t dll, dlm, ier, fcr, lcr;
    bool thr_ipending;
    uint8_t rx_fifo[UART_RX_FIFO_SIZE];
    uint32_t rx_head, rx_tail, rx_count;

    // Deterministic input injection (--uart-inject-at N + --uart-inject-text/-file): push the bytes
    // into the RX FIFO once the guest has retired N instructions. Useful for scripted boots.
    bool inject_enabled;
    uint64_t inject_at;
    uint8_t *inject_data;
    size_t inject_len, inject_pos;

    // Interactive console (-i): raw, non-blocking stdin polled into the RX FIFO on a coarse cadence.
    bool interactive;
    uint64_t interactive_next_poll;
    int stdin_flags; // saved stdin O_* flags for restore (-1 if not saved)
    struct termios stdin_termios;
    bool stdin_termios_valid;

    // --stop-on-uart-text: end the run once the console output ends with stop_text.
    const char *stop_text;
    char *stop_tail; // the last stop_len bytes written
    size_t stop_len;
    struct timespec stop_t0;
};

struct RvSystem {
    uint8_t *dram;
    uint64_t dram_base;
    uint64_t dram_size;
    uint8_t reset_rom[RESET_ROM_SIZE];
    uint32_t num_harts;
    uint32_t hart_quantum; // SMP round-robin slice (instructions per hart before yielding)
    uint32_t timer_insns_per_tick; // mtime advances once per this many retired instructions
    uint64_t insn_count; // all instructions executed, and each faulting fetch (so --max ends a fetch-fault loop)
    uint64_t visible_icount; // retired (drives mtime and cycle; a faulting fetch is not counted)
    uint64_t idle_count; // what WFI's waits added to visible_icount: time (cycle), not instructions (instret)

    Rv64SysHartState harts[MAX_HARTS];

    uint64_t mtimecmp[MAX_HARTS];
    uint32_t msip[MAX_HARTS];
    uint64_t mtime_base;
    Rv64SysHartState *active_hart;
    uint32_t yield_hart;

    Uart16550 uart;

    FILE *disk;
    uint8_t *disk_map;
    uint64_t disk_bytes;
    uint64_t disk_sectors;
    uint32_t vio_status;
    uint32_t vio_dev_feat_sel;
    uint32_t vio_queue_num;
    uint32_t vio_queue_ready;
    uint64_t vio_desc;
    uint64_t vio_avail;
    uint64_t vio_used;
    uint16_t vio_last_avail;
    uint16_t vio_used_idx;
    uint32_t vio_int_status;

    uint32_t rtc_latched_high;

    Plic plic;

    bool tt_active;
    uint64_t tt_bar_base[3];
    uint64_t tt_bar_size[3];
};

RvSystem g_sys;
static Uart16550 *s_interactive_uart = nullptr;
static void *s_tt_handle;
static void (*s_tt_init)();
static void (*s_tt_clock)(uint32_t);
static uint32_t (*s_tt_cfg_rd)(uint32_t, uint32_t);
static void (*s_tt_cfg_wr)(uint32_t, uint32_t, uint32_t);
static void (*s_tt_mem_rd)(uint64_t, void *, uint32_t);
static void (*s_tt_mem_wr)(uint64_t, const void *, uint32_t);
static void (*s_tt_set_dma_cb)(void (*)(uint64_t, void *, uint32_t),
                               void (*)(uint64_t, const void *, uint32_t));

uint64_t ttsim_get_clock() {
    return g_sys.insn_count; // use retired instruction count for prints/errors
}

static void clint_refresh_irq(Rv64SysHartState *p_hart);
static void irq_reschedule(Rv64SysHartState *p_hart);
static void irq_recompute_deliverable(Rv64SysHartState *p_hart);
static void hart_write_mip(Rv64SysHartState *p_hart, uint64_t v);
static void fault(Rv64SysHartState *p_hart, uint64_t cause, uint64_t tval);
static void take_trap(Rv64SysHartState *p_hart, uint64_t *npc, uint64_t cause, uint64_t tval, bool is_interrupt);
static void check_interrupts(Rv64SysHartState *p_hart);
static void pmp_update(Rv64SysHartState *h);
static inline void clear_load_reservations_if_overlap(RvSystem *p_sys, const Rv64SysHartState *storer,
                                                      uint64_t pa, uint64_t len);
static void hpm_update(Rv64SysHartState *h, uint64_t inc);
static void pm_update(Rv64SysHartState *h);
static inline uint64_t current_insn_pc(const Rv64SysHartState *p_hart);

static inline void tlb_flush_l1(Rv64SysHartState *p_hart) {
    p_hart->itlb[0].vpn = ~uint64_t(0);
    for (uint32_t e = 0; e < DTLB_N; e++) {
        p_hart->dtlb_load[e].vpn = ~uint64_t(0);
        p_hart->dtlb_store[e].vpn = ~uint64_t(0);
    }
}

static inline void tlb_flush(Rv64SysHartState *p_hart) {
    tlb_flush_l1(p_hart);
    memset(p_hart->l2tlb, 0, sizeof(p_hart->l2tlb));
}

RvSystem *rv64_sys_create(uint64_t dram_base, uint64_t dram_size, uint32_t num_harts,
                          uint32_t timer_insns_per_tick) {
    TTSIM_VERIFY((num_harts >= 1) && (num_harts <= MAX_HARTS), ConfigurationError, "num_harts=%u", num_harts);
    RvSystem *p_sys = &g_sys;
    memset(p_sys, 0, sizeof(*p_sys));
    p_sys->dram_base = dram_base;
    p_sys->dram_size = dram_size;
    p_sys->num_harts = num_harts;
    static_assert((2 * MAX_HARTS <= PLIC_MAX_CONTEXTS) && (PLIC_NDEV < PLIC_MAX_WORDS * 32), "PLIC too small");
    p_sys->plic.num_sources = PLIC_NDEV;
    p_sys->plic.num_contexts = 2 * num_harts; // M and S of each hart
    p_sys->hart_quantum = 100;
    p_sys->timer_insns_per_tick = timer_insns_per_tick;
    p_sys->dram = (uint8_t *)mmap(nullptr, dram_size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    TTSIM_VERIFY(p_sys->dram != MAP_FAILED, SystemError, "failed to allocate %llu bytes of guest DRAM", dram_size);
    for (uint32_t i = 0; i < MAX_HARTS; i++) {
        p_sys->mtimecmp[i] = ~0ull; // CLINT mtimecmp resets to all-ones (no timer alarm pending)
    }
    for (uint32_t i = 0; i < num_harts; i++) {
        Rv64SysHartState *p_hart = &p_sys->harts[i];
        p_hart->p_sys = p_sys;
        p_hart->hart_id = i;
        p_hart->priv = PRIV_M;
        pmp_update(p_hart); // no PMP entry is active at reset
        // misa: RV64 (MXL=2) with extensions IMAFDC and B (Zba, Zbb, Zbs)
        const uint64_t ext = (1u << ('I' - 'A')) | (1u << ('M' - 'A')) | (1u << ('A' - 'A')) | (1u << ('B' - 'A')) |
                             (1u << ('F' - 'A')) | (1u << ('D' - 'A')) | (1u << ('C' - 'A')) |
                             (1u << ('S' - 'A')) | (1u << ('U' - 'A'));
        p_hart->misa = (2ull << 62) | ext;
        p_hart->mstatus = MSTATUS_UXL | MSTATUS_SXL; // 64-bit S/U
        p_hart->stimecmp = 0xFFFFFFFFull;
        hpm_update(p_hart, 0);
        pm_update(p_hart);
    }
    return p_sys;
}

Rv64SysHartState *rv64_sys_hart(RvSystem *p_sys, uint32_t hart_id) {
    TTSIM_ASSERT(hart_id < p_sys->num_harts, "hart_id=%u", hart_id);
    return &p_sys->harts[hart_id];
}

void rv64_sys_init_reset_rom(RvSystem *p_sys, uint64_t entry, uint64_t fdt_addr) {
    static const uint32_t rom[] = {
        0x00000297, // auipc t0,0      -> t0 = RESET_ROM_BASE
        0x02828613, // addi  a2,t0,40
        0xF1402573, // csrr  a0,mhartid
        0x0202B583, // ld    a1,32(t0) -> a1 = fdt_addr
        0x0182B283, // ld    t0,24(t0) -> t0 = entry
        0x00028067, // jr    t0        -> jump to entry
    };
    memset(p_sys->reset_rom, 0, sizeof(p_sys->reset_rom));
    memcpy(p_sys->reset_rom, rom, sizeof(rom));
    mem_wr<uint64_t>(p_sys->reset_rom + 0x18, entry);    // read by `ld t0,24(t0)`
    mem_wr<uint64_t>(p_sys->reset_rom + 0x20, fdt_addr); // read by `ld a1,32(t0)`
}

// OpenSBI's fw_dynamic info block (version 2), at the address the reset ROM passes in a2 (`addi a2,t0,40`), where
uint64_t rv64_sys_set_fw_dynamic_info(RvSystem *p_sys, uint64_t next_addr) {
    static const uint64_t FW_DYNAMIC_INFO_OFFSET = 0x28;
    uint8_t *p = p_sys->reset_rom + FW_DYNAMIC_INFO_OFFSET;
    mem_wr<uint64_t>(p + 0x00, 0x4942534full); // magic "OSBI"
    mem_wr<uint64_t>(p + 0x08, 2);             // version
    mem_wr<uint64_t>(p + 0x10, next_addr);     // next_addr
    mem_wr<uint64_t>(p + 0x18, 1);             // next_mode: S
    mem_wr<uint64_t>(p + 0x20, 0);             // options
    mem_wr<uint64_t>(p + 0x28, 0);             // boot_hart
    return RESET_ROM_BASE + FW_DYNAMIC_INFO_OFFSET;
}

uint64_t rv64_sys_reset_rom_base() {
    return RESET_ROM_BASE;
}

void rv64_sys_pause_yield(Rv64SysHartState *p_hart) {
    RvSystem *p_sys = p_hart->p_sys;
    if (p_sys->num_harts > 1) {
        p_sys->yield_hart = (p_hart->hart_id + 1) % p_sys->num_harts;
        p_hart->steps_left = 0;
    }
}

// Recompute the (derived) SD bit from FS/XS, keeping mstatus self-consistent after any change.
static inline void rv64_normalize_mstatus(uint64_t *mstatus) {
    bool dirty = ((*mstatus & MSTATUS_FS) == MSTATUS_FS) || ((*mstatus & MSTATUS_XS) == MSTATUS_XS);
    if (dirty) {
        *mstatus |= MSTATUS_SD;
    } else {
        *mstatus &= ~MSTATUS_SD;
    }
}

static inline uint64_t mtime_now(const RvSystem *p_sys) {
    return p_sys->visible_icount / p_sys->timer_insns_per_tick;
}

static uint64_t clint_read(RvSystem *p_sys, uint32_t offset, uint32_t size) {
    TTSIM_VERIFY((size == 4) || (size == 8), UnimplementedFunctionality, "size=%d", size);
    TTSIM_VERIFY(!(offset & (size - 1)), UnimplementedFunctionality, "misaligned offset=0x%x", offset);
    if ((offset >= 0x4000) && (offset < 0x4000 + 8 * MAX_HARTS)) {
        uint64_t v = p_sys->mtimecmp[(offset - 0x4000) / 8];
        return (size == 4 && (offset & 4)) ? (v >> 32) : v;
    }
    if ((offset >= 0xBFF8) && (offset < 0xC000)) {
        uint64_t mt = mtime_now(p_sys);
        return (size == 4 && (offset & 4)) ? (mt >> 32) : mt;
    }
    if (offset < 4 * MAX_HARTS) {
        return p_sys->msip[offset / 4];
    }
    TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
}

static void clint_write(RvSystem *p_sys, uint32_t offset, uint32_t size, uint64_t val) {
    TTSIM_VERIFY((size == 4) || (size == 8), UnimplementedFunctionality, "size=%d", size);
    TTSIM_VERIFY(!(offset & (size - 1)), UnimplementedFunctionality, "misaligned offset=0x%x", offset);
    if ((offset >= 0x4000) && (offset < 0x4000 + 8 * MAX_HARTS)) {
        if ((offset - 0x4000) / 8 >= p_sys->num_harts) {
            return; // no such hart
        }
        uint64_t *p = &p_sys->mtimecmp[(offset - 0x4000) / 8];
        if (size == 4) {
            *p = (offset & 4) ? ((*p & 0xFFFFFFFFull) | (val << 32)) : ((*p & ~0xFFFFFFFFull) | uint32_t(val));
        } else {
            *p = val;
        }
        clint_refresh_irq(&p_sys->harts[(offset - 0x4000) / 8]); // mtimecmp changed -> re-latch MTIP
        return;
    }
    if ((offset >= 0xBFF8) && (offset < 0xC000)) {
        return; // ignore writes to mtime
    }
    if (offset < 4 * MAX_HARTS) {
        uint32_t hart_id = uint32_t(offset / 4);
        if (hart_id >= p_sys->num_harts) {
            return; // no such hart
        }
        p_sys->msip[hart_id] = val & 1;
        if ((val & 1) && p_sys->active_hart && (p_sys->active_hart->hart_id != hart_id)) {
            p_sys->yield_hart = hart_id; // yield immediately to target hart on IPI
            p_sys->active_hart->steps_left = 0;
        }
        clint_refresh_irq(&p_sys->harts[hart_id]); // MSIP changed -> re-latch + reschedule
        return;
    }
    TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
}

static void uart_update_irq(RvSystem *p_sys) {
    Uart16550 *u = &p_sys->uart;
    bool pending = ((u->ier & 0x01) && u->rx_count) || ((u->ier & 0x02) && u->thr_ipending);
    rv64_sys_set_irq(p_sys, UART_IRQ, pending);
}

static bool uart_rx_push(RvSystem *p_sys, uint8_t v) {
    Uart16550 *u = &p_sys->uart;
    if (u->rx_count == UART_RX_FIFO_SIZE) {
        return false;
    }
    u->rx_fifo[u->rx_tail] = v;
    u->rx_tail = (u->rx_tail + 1) % UART_RX_FIFO_SIZE;
    u->rx_count++;
    uart_update_irq(p_sys);
    return true;
}

static uint8_t uart_rx_pop(RvSystem *p_sys) {
    Uart16550 *u = &p_sys->uart;
    uint8_t v = u->rx_fifo[u->rx_head];
    u->rx_head = (u->rx_head + 1) % UART_RX_FIFO_SIZE;
    u->rx_count--;
    uart_update_irq(p_sys);
    return v;
}

static uint64_t uart_read(RvSystem *p_sys, uint32_t offset) {
    Uart16550 *u = &p_sys->uart;
    switch (offset) {
        case 0: // RBR (pop one RX byte)/DLL
            if (u->lcr & 0x80) {
                return u->dll;
            }
            return u->rx_count ? uart_rx_pop(p_sys) : 0;
        case 1: return (u->lcr & 0x80) ? u->dlm : u->ier;
        case 2: { // IIR
            uint8_t fifo = (u->fcr & 0x01) ? 0xC0 : 0x00;
            if ((u->ier & 0x01) && u->rx_count) {
                return fifo | 0x04; // RX data available
            }
            if (u->thr_ipending && (u->ier & 0x02)) {
                u->thr_ipending = false;
                uart_update_irq(p_sys);
                return fifo | 0x02; // THR empty
            }
            return fifo | 0x01; // no interrupt pending
        }
        case 3: return u->lcr;
        case 5: return 0x60 | (u->rx_count ? 0x01 : 0); // LSR: THRE+TEMT, plus Data-Ready when RX queued
        case 6: return 0xB0; // MSR
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

static void uart_stop_check(RvSystem *p_sys, uint8_t val) {
    Uart16550 *u = &p_sys->uart;
    memmove(u->stop_tail, u->stop_tail + 1, u->stop_len - 1);
    u->stop_tail[u->stop_len - 1] = char(val);
    if (memcmp(u->stop_tail, u->stop_text, u->stop_len)) {
        return;
    }
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    printf("\nttsim: stop text found after %llu instructions, %.1f s\n", (unsigned long long)p_sys->insn_count,
        double(t.tv_sec - u->stop_t0.tv_sec) + 1e-9 * double(t.tv_nsec - u->stop_t0.tv_nsec));
    fflush(stdout);
    exit(0);
}

static void uart_write(RvSystem *p_sys, uint32_t offset, uint8_t val) {
    Uart16550 *u = &p_sys->uart;
    switch (offset) {
        case 0:
            if (u->lcr & 0x80) {
                u->dll = val;
            } else {
                putchar(val); // UART -> console
                fflush(stdout);
                u->thr_ipending = true;
                if (u->stop_len) {
                    uart_stop_check(p_sys, val);
                }
            }
            break;
        case 1:
            if (u->lcr & 0x80) {
                u->dlm = val;
            } else {
                uint8_t old_ier = u->ier;
                u->ier = val;
                if ((val & 0x02) && !(old_ier & 0x02)) {
                    u->thr_ipending = true;
                }
            }
            break;
        case 2: u->fcr = val; break;
        case 3: u->lcr = val; break;
        case 4: case 7: break; // MCR, SCR: nothing reads them
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
    uart_update_irq(p_sys); // THR/IER (and others) may have changed the pending THRE interrupt
}

static void interactive_serial_restore() {
    Uart16550 *u = s_interactive_uart;
    if (!u) {
        return;
    }
    if (u->stdin_flags >= 0) {
        fcntl(STDIN_FILENO, F_SETFL, u->stdin_flags);
        u->stdin_flags = -1;
    }
    if (u->stdin_termios_valid) {
        tcsetattr(STDIN_FILENO, TCSANOW, &u->stdin_termios);
        u->stdin_termios_valid = false;
    }
}

// Put stdin into raw, non-blocking mode so guest keystrokes pass through unbuffered and a poll never
// blocks. Restored on exit. Ctrl-\ still kills the simulator; Ctrl-C is delivered to the guest.
static void interactive_serial_enable(Uart16550 *u) {
    u->interactive = true;
    u->stdin_flags = fcntl(STDIN_FILENO, F_GETFL);
    TTSIM_VERIFY(u->stdin_flags >= 0, SystemError, "fcntl(F_GETFL) failed: %s", strerror(errno));
    TTSIM_VERIFY(fcntl(STDIN_FILENO, F_SETFL, u->stdin_flags | O_NONBLOCK) == 0,
        SystemError, "fcntl(F_SETFL O_NONBLOCK) failed: %s", strerror(errno));
    if (isatty(STDIN_FILENO)) {
        TTSIM_VERIFY(tcgetattr(STDIN_FILENO, &u->stdin_termios) == 0,
            SystemError, "tcgetattr(stdin) failed: %s", strerror(errno));
        u->stdin_termios_valid = true;
        struct termios t = u->stdin_termios;
        t.c_iflag &= ~(BRKINT | ICRNL | INPCK | ISTRIP | IXON);
        t.c_oflag &= ~OPOST;
        t.c_cflag |= CS8;
        t.c_lflag &= ~(ECHO | ICANON | IEXTEN); // keep ISIG (Ctrl-\); clear VINTR so Ctrl-C reaches guest
        t.c_cc[VMIN] = 0;
        t.c_cc[VTIME] = 0;
        t.c_cc[VINTR] = _POSIX_VDISABLE;
        TTSIM_VERIFY(tcsetattr(STDIN_FILENO, TCSANOW, &t) == 0,
            SystemError, "tcsetattr(stdin) failed: %s", strerror(errno));
    }
    s_interactive_uart = u;
    atexit(interactive_serial_restore);
}

static void interactive_serial_poll(RvSystem *p_sys) {
    Uart16550 *u = &p_sys->uart;
    uint8_t buf[256];
    while (u->rx_count < UART_RX_FIFO_SIZE) {
        ssize_t n = read(STDIN_FILENO, buf, sizeof(buf));
        if (n > 0) {
            for (ssize_t i = 0; i < n; i++) {
                if (!uart_rx_push(p_sys, buf[i] == '\n' ? '\r' : buf[i])) { // guest TTYs expect CR
                    break;
                }
            }
            continue;
        }
        if ((n == 0) || (errno == EAGAIN) || (errno == EWOULDBLOCK) || (errno == EINTR)) {
            return; // EOF or nothing queued
        }
        TTSIM_ERROR(SystemError, "read(stdin) failed: %s", strerror(errno));
    }
}

static void interactive_serial_poll_if_due(RvSystem *p_sys) {
    Uart16550 *u = &p_sys->uart;
    if (!u->interactive || (p_sys->visible_icount < u->interactive_next_poll)) {
        return;
    }
    u->interactive_next_poll = p_sys->visible_icount + INTERACTIVE_SERIAL_POLL_INSNS;
    interactive_serial_poll(p_sys);
}

// Deterministic scripted input: once the guest has retired inject_at instructions, drain inject_data
// into the RX FIFO (over multiple calls if the FIFO fills). '\n' is normalized to CR like a real TTY.
static void uart_inject_pump(RvSystem *p_sys) {
    Uart16550 *u = &p_sys->uart;
    if (!u->inject_enabled || (p_sys->insn_count < u->inject_at)) {
        return;
    }
    while ((u->inject_pos < u->inject_len) && (u->rx_count < UART_RX_FIFO_SIZE)) {
        uint8_t ch = u->inject_data[u->inject_pos++];
        uart_rx_push(p_sys, ch == '\n' ? '\r' : ch);
    }
    if (u->inject_pos == u->inject_len) {
        u->inject_enabled = false;
    }
}

static void plic_update(RvSystem *p_sys) {
    for (uint32_t ctx = 0; ctx < p_sys->plic.num_contexts; ctx++) {
        bool pend = plic_best(&p_sys->plic, ctx) != 0;
        Rv64SysHartState *h = &p_sys->harts[ctx / 2];
        uint64_t bit = (ctx & 1) ? MIP_SEIP : MIP_MEIP;
        uint64_t old = h->mip;
        if (pend || (h->mip_seip_sw & bit)) {
            h->mip |= bit;
        } else {
            h->mip &= ~bit;
        }
        if (h->mip != old) {
            irq_reschedule(h); // external IRQ (de)asserted -> recompute irq_next_check (deliver promptly)
        }
    }
}

void rv64_sys_set_irq(RvSystem *p_sys, uint32_t source, bool level) {
    plic_set_level(&p_sys->plic, source, level);
    plic_update(p_sys);
}

void rv64_sys_set_interactive(RvSystem *p_sys) {
    interactive_serial_enable(&p_sys->uart);
}

void rv64_sys_uart_inject(RvSystem *p_sys, uint64_t at, const uint8_t *data, size_t len) {
    Uart16550 *u = &p_sys->uart;
    u->inject_data = (uint8_t *)malloc(len);
    TTSIM_VERIFY(u->inject_data || len == 0, SystemError, "malloc(%zu) for UART injection failed", len);
    memcpy(u->inject_data, data, len);
    u->inject_len = len;
    u->inject_pos = 0;
    u->inject_at = at;
    u->inject_enabled = true;
}

// Wall time is measured from this call
void rv64_sys_uart_stop(RvSystem *p_sys, const char *text) {
    Uart16550 *u = &p_sys->uart;
    u->stop_len = strlen(text);
    TTSIM_VERIFY(u->stop_len, ConfigurationError, "--stop-on-uart-text requires a nonempty text");
    u->stop_text = text;
    u->stop_tail = (char *)calloc(u->stop_len, 1);
    TTSIM_VERIFY(u->stop_tail, SystemError, "calloc(%zu) for --stop-on-uart-text failed", u->stop_len);
    clock_gettime(CLOCK_MONOTONIC, &u->stop_t0);
}

static inline uint8_t *virtio_dram_ptr(RvSystem *p_sys, uint64_t addr, uint64_t len) {
    if (rv64_sys_in_dram(p_sys, addr, len)) {
        return p_sys->dram + (addr - p_sys->dram_base);
    }
    return nullptr;
}

static void virtio_blk_process(RvSystem *p_sys) {
    if (!p_sys->vio_queue_ready || !p_sys->disk || !p_sys->vio_queue_num) {
        return;
    }
    uint32_t qsz = p_sys->vio_queue_num;
    TTSIM_VERIFY((qsz <= 1024) && ((qsz & (qsz - 1)) == 0), NonContractualBehavior,
        "virtio: invalid QueueNum %u (must be a power of two <= 1024)", qsz);
    uint16_t avail_idx;
    rv64_phys_read(p_sys, p_sys->vio_avail + 2, &avail_idx, 2);
    while (p_sys->vio_last_avail != avail_idx) {
        uint16_t head;
        uint64_t ring_addr = p_sys->vio_avail + 4 + 2 * (p_sys->vio_last_avail % qsz);
        rv64_phys_read(p_sys, ring_addr, &head, 2);
        TTSIM_VERIFY(head < qsz, NonContractualBehavior, "virtio: avail head %u >= qsz %u", head, qsz);
        uint8_t hd[16];
        rv64_phys_read(p_sys, p_sys->vio_desc + 16 * head, hd, 16);
        uint16_t hflags;
        memcpy(&hflags, hd + 12, 2);
        uint64_t desc_table = p_sys->vio_desc;
        uint16_t d = head;
        bool need_read = false;
        uint32_t desc_count = qsz; // descriptors addressable in the current table (split or indirect)
        if (hflags & VRING_DESC_F_INDIRECT) {
            uint32_t ind_len;
            memcpy(&ind_len, hd + 8, 4);
            TTSIM_VERIFY(ind_len && !(ind_len & 15), NonContractualBehavior,
                "virtio: invalid indirect table length %u", ind_len);
            memcpy(&desc_table, hd, 8);
            d = 0;
            need_read = true;
            desc_count = ind_len / 16;
        }
        uint32_t type = 0xFFFFFFFFu;
        uint64_t sector = 0, disk_off = 0;
        uint32_t used_len = 0; // used.ring len = sum of device-WRITABLE descriptor lengths (virtio spec)
        bool first = true;
        for (uint32_t chain = 0;; chain++) {
            TTSIM_VERIFY((d < desc_count) && (chain < desc_count), NonContractualBehavior,
                "virtio: bad descriptor chain (d=%u count=%u chain=%u)", d, desc_count, chain);
            uint8_t dd[16];
            if (need_read) {
                rv64_phys_read(p_sys, desc_table + 16 * d, dd, 16);
            } else { // first non-indirect desc == head, already read
                memcpy(dd, hd, 16);
                need_read = true;
            }
            uint64_t addr;
            uint32_t len;
            uint16_t flags;
            uint16_t next;
            memcpy(&addr, dd, 8);
            memcpy(&len, dd + 8, 4);
            memcpy(&flags, dd + 12, 2);
            memcpy(&next, dd + 14, 2);
            TTSIM_VERIFY(!(flags & VRING_DESC_F_INDIRECT), NonContractualBehavior,
                "virtio: nested indirect descriptor is illegal (d=%u)", d);
            if (flags & VRING_DESC_F_WRITE) {
                used_len += len; // only count device-WRITABLE buffers
            }
            if (first) { // request header (device-readable): le32 type, le32 reserved, le64 sector
                uint8_t *hp = virtio_dram_ptr(p_sys, addr, len);
                // The header is device-readable (must NOT be write-flagged) and at least 16 bytes.
                TTSIM_VERIFY(hp && (len >= 16) && !(flags & VRING_DESC_F_WRITE), NonContractualBehavior,
                    "virtio: bad request header desc (addr=0x%llx len=%u flags=0x%x)", addr, len, flags);
                memcpy(&type, hp, 4);
                memcpy(&sector, hp + 8, 8);
                // The start sector must be within the disk; this also keeps sector*512 from overflowing.
                TTSIM_VERIFY(sector <= p_sys->disk_sectors, NonContractualBehavior,
                    "virtio: start sector %llu past end-of-disk (%llu sectors)", sector, p_sys->disk_sectors);
                disk_off = sector * 512;
                first = false;
            } else if ((flags & VRING_DESC_F_WRITE) && (len == 1)) { // trailing status byte
                uint8_t s = ((type == VIRTIO_BLK_T_IN) || (type == VIRTIO_BLK_T_OUT) ||
                             (type == VIRTIO_BLK_T_FLUSH) || (type == VIRTIO_BLK_T_GET_ID)) ? 0 : 1;
                rv64_phys_write(p_sys, addr, &s, 1);
                clear_load_reservations_if_overlap(p_sys, nullptr, addr, 1); // a device's write ends any reservation of it
            } else { // data buffer: transfer directly between the COW disk and guest DRAM
                uint8_t *dp = virtio_dram_ptr(p_sys, addr, len);
                TTSIM_VERIFY(dp, NonContractualBehavior, "virtio: data buffer 0x%llx+%u not in DRAM", addr, len);
                if ((type == VIRTIO_BLK_T_IN) || (type == VIRTIO_BLK_T_OUT)) {
                    TTSIM_VERIFY(disk_off + len <= p_sys->disk_bytes, NonContractualBehavior,
                        "virtio: %s past end-of-disk (off=%llu len=%u disk=%llu)",
                        (type == VIRTIO_BLK_T_IN) ? "read" : "write", disk_off, len, p_sys->disk_bytes);
                    // Direction: a T_IN data buffer is device-WRITABLE; a T_OUT data buffer is readable.
                    TTSIM_VERIFY((type == VIRTIO_BLK_T_IN) == ((flags & VRING_DESC_F_WRITE) != 0), NonContractualBehavior,
                        "virtio: data buffer direction mismatch (type=0x%x flags=0x%x)", type, flags);
                    if (type == VIRTIO_BLK_T_IN) {
                        memcpy(dp, p_sys->disk_map + disk_off, len);
                        clear_load_reservations_if_overlap(p_sys, nullptr, addr, len);
                    } else {
                        memcpy(p_sys->disk_map + disk_off, dp, len);
                    }
                } else if (type == VIRTIO_BLK_T_GET_ID) {
                    uint8_t z = 0; // empty ID string
                    rv64_phys_write(p_sys, addr, &z, 1);
                    clear_load_reservations_if_overlap(p_sys, nullptr, addr, 1);
                }
                disk_off += len;
            }
            if (!(flags & VRING_DESC_F_NEXT)) {
                break;
            }
            d = next;
        }
        if (type == VIRTIO_BLK_T_FLUSH) {
            fflush(p_sys->disk); // honor guest cache flush
        }
        // Used ring: write the completed buffer (id, len), then bump the (internally tracked) used idx.
        uint32_t id32 = head;
        uint32_t len32 = used_len;
        uint8_t ue[8];
        memcpy(ue, &id32, 4);
        memcpy(ue + 4, &len32, 4);
        uint64_t ue_addr = p_sys->vio_used + 4 + 8 * (p_sys->vio_used_idx % qsz);
        rv64_phys_write(p_sys, ue_addr, ue, 8);
        clear_load_reservations_if_overlap(p_sys, nullptr, ue_addr, 8);
        p_sys->vio_used_idx++;
        uint16_t uidx = p_sys->vio_used_idx;
        rv64_phys_write(p_sys, p_sys->vio_used + 2, &uidx, 2);
        clear_load_reservations_if_overlap(p_sys, nullptr, p_sys->vio_used + 2, 2);
        p_sys->vio_last_avail++;
    }
    p_sys->vio_int_status |= 1; // used-buffer notification
    rv64_sys_set_irq(p_sys, VIRTIO_BLK_IRQ, true);
}

static uint8_t vio_cfg_byte(RvSystem *p_sys, uint32_t i) {
    if (i < 8) { // capacity (u64 sectors)
        return uint8_t(p_sys->disk_sectors >> (8 * i));
    }
    return 0; // modern device advertises no other config fields, so return 0
}

static uint64_t virtio_read(RvSystem *p_sys, uint64_t paddr) {
    uint32_t slot = uint32_t((paddr - VIRTIO_BASE) / 0x1000);
    uint64_t off = (paddr - VIRTIO_BASE) % 0x1000;
    if ((slot != VIO_BLK_SLOT) || !p_sys->disk) {
        return 0; // unused slot (including the blk slot if no disk image is attached)
    }
    switch (off) {
        case 0x000: return VIO_MAGIC;
        case 0x004: return VIO_VERSION;
        case 0x008: return 2; // virtio-blk
        case 0x00C: return VIO_VENDOR;
        case 0x010: // (Host/Device)Features, selected word
            return (p_sys->vio_dev_feat_sel == 1) ? 1 : 0; // only VIRTIO_F_VERSION_1 (bit 32)
        case 0x034: return 1024; // QueueNumMax
        case 0x040: return 0;
        case 0x044: return p_sys->vio_queue_ready;
        case 0x060: return p_sys->vio_int_status;
        case 0x070: return p_sys->vio_status;
        case 0x0FC: return 0; // ConfigGeneration
        case 0x100 ... 0x13F: {
            uint64_t v = 0;
            for (int k = 0; k < 8; k++) {
                uint32_t i = uint32_t(off - 0x100) + k;
                if (i < 0x40) {
                    v |= uint64_t(vio_cfg_byte(p_sys, i)) << (8 * k);
                }
            }
            return v;
        }
        default:
            TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%llx", off);
    }
}

static void virtio_write(RvSystem *p_sys, uint64_t paddr, uint32_t val) {
    uint32_t slot = uint32_t((paddr - VIRTIO_BASE) / 0x1000);
    uint64_t off = (paddr - VIRTIO_BASE) % 0x1000;
    if (slot != VIO_BLK_SLOT) {
        return; // empty transports ignore writes
    }
    switch (off) {
        case 0x014: p_sys->vio_dev_feat_sel = val; break; // (Host/Device)FeaturesSel
        case 0x020: break; // (Guest/Driver)Features (accepted)
        case 0x024: break; // (Guest/Driver)FeaturesSel (accepted)
        case 0x030: break; // QueueSel (only queue 0)
        case 0x038: p_sys->vio_queue_num = val; break; // QueueNum
        case 0x050: virtio_blk_process(p_sys); break; // QueueNotify
        case 0x064:
            p_sys->vio_int_status &= ~val;
            rv64_sys_set_irq(p_sys, VIRTIO_BLK_IRQ, p_sys->vio_int_status != 0);
            break;
        case 0x070:
            p_sys->vio_status = val;
            if (val == 0) { // reset
                p_sys->vio_queue_ready = 0;
                p_sys->vio_last_avail = 0;
                p_sys->vio_used_idx = 0;
                p_sys->vio_int_status = 0;
            }
            break;
        case 0x044: p_sys->vio_queue_ready = val; break; // QueueReady
        case 0x080: p_sys->vio_desc = (p_sys->vio_desc & ~0xFFFFFFFFull) | val; break;
        case 0x084: p_sys->vio_desc = (p_sys->vio_desc & 0xFFFFFFFFull) | (uint64_t(val) << 32); break;
        case 0x090: p_sys->vio_avail = (p_sys->vio_avail & ~0xFFFFFFFFull) | val; break;
        case 0x094: p_sys->vio_avail = (p_sys->vio_avail & 0xFFFFFFFFull) | (uint64_t(val) << 32); break;
        case 0x0a0: p_sys->vio_used = (p_sys->vio_used & ~0xFFFFFFFFull) | val; break;
        case 0x0a4: p_sys->vio_used = (p_sys->vio_used & 0xFFFFFFFFull) | (uint64_t(val) << 32); break;
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%llx", off);
    }
}

// Guest writes go to a private copy of the image, or with persist to the image file itself
void rv64_sys_set_disk(RvSystem *p_sys, const char *path, bool persist) {
    p_sys->disk = fopen(path, persist ? "r+b" : "rb");
    TTSIM_VERIFY(p_sys->disk, ConfigurationError, "cannot open --disk '%s'", path);
    fseeko(p_sys->disk, 0, SEEK_END);
    p_sys->disk_bytes = uint64_t(ftello(p_sys->disk));
    p_sys->disk_sectors = p_sys->disk_bytes / 512;
    p_sys->disk_map = (uint8_t *)mmap(nullptr, p_sys->disk_bytes, PROT_READ | PROT_WRITE,
        persist ? MAP_SHARED : MAP_PRIVATE, fileno(p_sys->disk), 0);
    TTSIM_VERIFY(p_sys->disk_map != MAP_FAILED, ConfigurationError, "cannot mmap --disk '%s'", path);
}

static uint64_t rtc_read(RvSystem *p_sys, uint32_t offset) {
    switch (offset) {
        case 0x00: {
            uint64_t insns = p_sys->visible_icount;
            // XXX Tweak formula for cases where 100 / timer_insns_per_tick is not integral?
            uint64_t ns = RTC_BASE_NS + insns * (100 / p_sys->timer_insns_per_tick);
            p_sys->rtc_latched_high = uint32_t(ns >> 32);
            return uint32_t(ns);
        }
        case 0x04: return p_sys->rtc_latched_high;
        case 0x08: case 0x0C: case 0x18: return 0;
        default: TTSIM_ERROR(UnimplementedFunctionality, "offset=0x%x", offset);
    }
}

// SiFive test device ("sifive,test0"): a 32-bit write to offset 0 of 0x5555 ends the simulation with exit
// status 0, of 0x3333 | (code << 16) with the code's low byte (1 if that is 0). Reads return 0.
static uint64_t syscon_read(uint32_t offset, uint32_t size) {
    TTSIM_VERIFY((offset == 0) && (size == 4), UnimplementedFunctionality, "syscon: offset=0x%x size=%d", offset, size);
    return 0;
}

static void syscon_write(uint32_t offset, uint32_t size, uint64_t val) {
    TTSIM_VERIFY((offset == 0) && (size == 4), UnimplementedFunctionality, "syscon: offset=0x%x size=%d", offset, size);
    uint32_t code = (uint32_t(val) >> 16) & 0xFF;
    switch (val & 0xFFFF) {
        case 0x5555: fflush(stdout); exit(0);
        case 0x3333: fflush(stdout); exit(code ? code : 1);
        default: TTSIM_ERROR(UnimplementedFunctionality, "syscon: val=0x%llx", val); // includes 0x7777 (reset)
    }
}

// DMA callbacks - currently no IOMMU
static void tt_dma_rd(uint64_t paddr, void *p, uint32_t size) {
    rv64_phys_read(&g_sys, paddr, p, size);
}

static void tt_dma_wr(uint64_t paddr, const void *p, uint32_t size) {
    rv64_phys_write(&g_sys, paddr, p, size);
    clear_load_reservations_if_overlap(&g_sys, nullptr, paddr, size);
}

static uint32_t tt_ecam_read(uint32_t offset, uint32_t size) {
    TTSIM_VERIFY((size == 1) || (size == 2) || (size == 4), UnimplementedFunctionality, "size=%d", size);
    TTSIM_VERIFY(!(offset & (size - 1)), UnimplementedFunctionality, "misaligned offset=0x%x", offset);
    uint32_t bdf = offset >> 12;
    uint32_t reg = offset & 0xFFC;
    uint32_t value = s_tt_cfg_rd(bdf, reg);
    if (size < 4) {
        uint32_t shift = (offset & 3) * 8;
        value = (value >> shift) & ((1u << (size * 8)) - 1);
    }
    return value;
}

static void tt_ecam_write(uint32_t offset, uint32_t size, uint32_t value) {
    TTSIM_VERIFY((size == 1) || (size == 2) || (size == 4), UnimplementedFunctionality, "size=%d", size);
    TTSIM_VERIFY(!(offset & (size - 1)), UnimplementedFunctionality, "misaligned offset=0x%x", offset);
    uint32_t bdf = offset >> 12;
    uint32_t reg = offset & 0xFFC;
    if (size < 4) {
        uint32_t shift = (offset & 3) * 8;
        uint32_t write_mask = ((1u << (size * 8)) - 1) << shift;
        value = (s_tt_cfg_rd(bdf, reg) & ~write_mask) | ((value << shift) & write_mask);
    }
    s_tt_cfg_wr(bdf, reg, value);
}

// A load from a device; false when nothing is at paddr (an access fault)
static bool device_read(RvSystem *p_sys, uint64_t paddr, uint32_t size, uint64_t *v) {
    if ((paddr >= RESET_ROM_BASE) && (paddr - RESET_ROM_BASE <= RESET_ROM_SIZE - size)) {
        *v = 0;
        memcpy(v, p_sys->reset_rom + (paddr - RESET_ROM_BASE), size);
        return true;
    }
    if ((paddr >= CLINT_BASE) && (paddr < CLINT_BASE + CLINT_SIZE)) {
        *v = clint_read(p_sys, paddr - CLINT_BASE, size);
        return true;
    }
    if ((paddr >= PLIC_BASE) && (paddr < PLIC_BASE + PLIC_SIZE)) {
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "plic read size=%d", size);
        *v = plic_read(&p_sys->plic, uint32_t(paddr - PLIC_BASE));
        plic_update(p_sys); // a claim takes its source out of the running
        return true;
    }
    if ((paddr >= VIRTIO_BASE) && (paddr < VIRTIO_BASE + VIRTIO_SIZE)) {
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "virtio read size=%d", size);
        *v = virtio_read(p_sys, paddr);
        return true;
    }
    if ((paddr >= RTC_BASE) && (paddr < RTC_BASE + RTC_SIZE)) {
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "rtc read size=%d", size);
        *v = rtc_read(p_sys, paddr - RTC_BASE);
        return true;
    }
    if ((paddr >= UART_BASE) && (paddr < UART_BASE + UART_SIZE)) {
        TTSIM_VERIFY(size == 1, UnimplementedFunctionality, "uart read size=%d", size);
        *v = uart_read(p_sys, paddr - UART_BASE);
        return true;
    }
    if ((paddr >= SYSCON_BASE) && (paddr < SYSCON_BASE + SYSCON_SIZE)) {
        *v = syscon_read(uint32_t(paddr - SYSCON_BASE), size);
        return true;
    }
    if (p_sys->tt_active) {
        if ((paddr >= TT_ECAM_BASE) && (paddr < TT_ECAM_BASE + TT_ECAM_SIZE)) {
            *v = tt_ecam_read(paddr - TT_ECAM_BASE, size);
            return true;
        }
        for (uint32_t b = 0; b < 3; b++) {
            if ((paddr >= p_sys->tt_bar_base[b]) && (paddr < p_sys->tt_bar_base[b] + p_sys->tt_bar_size[b])) {
                s_tt_clock(TT_CLOCK_BURST); // advance the device on BAR reads
                *v = 0;
                TTSIM_VERIFY(size <= sizeof(*v), UnimplementedFunctionality, "tt bar size=%d", size);
                s_tt_mem_rd(paddr, v, size);
                return true;
            }
        }
    }
    return false;
}

// A store to a device; false when nothing is at paddr (an access fault)
static bool device_write(RvSystem *p_sys, uint64_t paddr, uint32_t size, uint64_t val) {
    if ((paddr >= CLINT_BASE) && (paddr < CLINT_BASE + CLINT_SIZE)) {
        clint_write(p_sys, paddr - CLINT_BASE, size, val);
        return true;
    }
    if ((paddr >= PLIC_BASE) && (paddr < PLIC_BASE + PLIC_SIZE)) {
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "plic write size=%d", size);
        plic_write(&p_sys->plic, uint32_t(paddr - PLIC_BASE), uint32_t(val));
        plic_update(p_sys);
        return true;
    }
    if ((paddr >= VIRTIO_BASE) && (paddr < VIRTIO_BASE + VIRTIO_SIZE)) {
        TTSIM_VERIFY(size == 4, UnimplementedFunctionality, "virtio write size=%d", size);
        virtio_write(p_sys, paddr, uint32_t(val));
        return true;
    }
    if ((paddr >= RTC_BASE) && (paddr < RTC_BASE + RTC_SIZE)) {
        TTSIM_ERROR(UnimplementedFunctionality, "rtc: paddr=0x%llx size=%d val=0x%llx", paddr, size, val);
    }
    if ((paddr >= UART_BASE) && (paddr < UART_BASE + UART_SIZE)) {
        TTSIM_VERIFY(size == 1, UnimplementedFunctionality, "uart write size=%d", size);
        uart_write(p_sys, paddr - UART_BASE, uint8_t(val));
        return true;
    }
    if ((paddr >= SYSCON_BASE) && (paddr < SYSCON_BASE + SYSCON_SIZE)) {
        syscon_write(uint32_t(paddr - SYSCON_BASE), size, val);
        return true;
    }
    if (p_sys->tt_active) {
        if ((paddr >= TT_ECAM_BASE) && (paddr < TT_ECAM_BASE + TT_ECAM_SIZE)) {
            tt_ecam_write(paddr - TT_ECAM_BASE, size, val);
            return true;
        }
        for (uint32_t b = 0; b < 3; b++) {
            if ((paddr >= p_sys->tt_bar_base[b]) && (paddr < p_sys->tt_bar_base[b] + p_sys->tt_bar_size[b])) {
                s_tt_mem_wr(paddr, &val, size);
                return true;
            }
        }
    }
    return false;
}

void rv64_sys_tt_attach(RvSystem *p_sys, const char *path) {
    // Load simulator and query entry points
    s_tt_handle = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!s_tt_handle) {
        TTSIM_ERROR(ConfigurationError, "dlopen '%s' failed: %s", path, dlerror());
    }
    s_tt_init = (decltype(s_tt_init))dlsym(s_tt_handle, "libttsim_init");
    s_tt_clock = (decltype(s_tt_clock))dlsym(s_tt_handle, "libttsim_clock");
    s_tt_cfg_rd = (decltype(s_tt_cfg_rd))dlsym(s_tt_handle, "libttsim_pci_config_rd32");
    s_tt_cfg_wr = (decltype(s_tt_cfg_wr))dlsym(s_tt_handle, "libttsim_pci_config_wr32");
    s_tt_mem_rd = (decltype(s_tt_mem_rd))dlsym(s_tt_handle, "libttsim_pci_mem_rd_bytes");
    s_tt_mem_wr = (decltype(s_tt_mem_wr))dlsym(s_tt_handle, "libttsim_pci_mem_wr_bytes");
    s_tt_set_dma_cb = (decltype(s_tt_set_dma_cb))dlsym(s_tt_handle, "libttsim_set_pci_dma_mem_callbacks");
    if (!s_tt_init || !s_tt_clock || !s_tt_cfg_rd || !s_tt_cfg_wr || !s_tt_mem_rd || !s_tt_mem_wr || !s_tt_set_dma_cb) {
        TTSIM_ERROR(ConfigurationError, "'%s' is missing a required libttsim entry point", path);
    }
    s_tt_set_dma_cb(tt_dma_rd, tt_dma_wr);
    s_tt_init();

    // Probe BAR addresses and sizes
    for (uint32_t b = 0; b < 3; b++) {
        uint32_t bar_off = 0x10 + 8*b; // BAR0/2/4
        uint32_t lo = s_tt_cfg_rd(0, bar_off);
        bool is_64 = (lo & 0x6) == 0x4;
        uint32_t hi = is_64 ? s_tt_cfg_rd(0, bar_off + 4) : 0;
        s_tt_cfg_wr(0, bar_off, 0xFFFFFFFFu);
        if (is_64) {
            s_tt_cfg_wr(0, bar_off + 4, 0xFFFFFFFFu);
        }
        uint64_t mask_hi = is_64 ? s_tt_cfg_rd(0, bar_off + 4) : 0xFFFFFFFFu;
        uint64_t mask = (mask_hi << 32) | (s_tt_cfg_rd(0, bar_off) & ~0xFu);
        s_tt_cfg_wr(0, bar_off, lo); // restore the firmware assignment (probe-only keeps it)
        if (is_64) {
            s_tt_cfg_wr(0, bar_off + 4, hi);
        }
        p_sys->tt_bar_base[b] = ((uint64_t(hi) << 32) | lo) & ~0xFull;
        p_sys->tt_bar_size[b] = ~mask + 1;
        TTSIM_VERIFY((p_sys->tt_bar_base[b] >= p_sys->dram_base + p_sys->dram_size) ||
            (p_sys->tt_bar_base[b] + p_sys->tt_bar_size[b] <= p_sys->dram_base), ConfigurationError,
            "tt bar%u [0x%llx, 0x%llx) overlaps guest DRAM; reduce --mem-size", 2 * b, p_sys->tt_bar_base[b],
            p_sys->tt_bar_base[b] + p_sys->tt_bar_size[b]);
    }
    p_sys->tt_active = true;
}

// paddr + size may wrap past 2^64: compare offsets instead
static inline bool in_dram(RvSystem *p_sys, uint64_t paddr, uint32_t size) {
    return (paddr >= p_sys->dram_base) && (size <= p_sys->dram_size) &&
           (paddr - p_sys->dram_base <= p_sys->dram_size - size);
}

// Public 64-bit-size variant for the loader (file sizes can exceed 32 bits); overflow-safe form.
bool rv64_sys_in_dram(RvSystem *p_sys, uint64_t paddr, uint64_t size) {
    return (paddr >= p_sys->dram_base) && (size <= p_sys->dram_size) &&
           (paddr - p_sys->dram_base) <= (p_sys->dram_size - size);
}

void rv64_phys_read(RvSystem *p_sys, uint64_t paddr, void *dst, uint32_t size) {
    if (in_dram(p_sys, paddr, size)) {
        memcpy(dst, p_sys->dram + (paddr - p_sys->dram_base), size);
        return;
    }
    TTSIM_VERIFY(size <= 8, UnimplementedFunctionality, "%u-byte device read at paddr=0x%llx", size, paddr);
    uint64_t v;
    TTSIM_VERIFY(device_read(p_sys, paddr, size, &v), UnimplementedFunctionality, "paddr=0x%llx size=%d", paddr, size);
    memcpy(dst, &v, size);
}

void rv64_phys_write(RvSystem *p_sys, uint64_t paddr, const void *src, uint32_t size) {
    if (in_dram(p_sys, paddr, size)) {
        memcpy(p_sys->dram + (paddr - p_sys->dram_base), src, size);
        return;
    }
    TTSIM_VERIFY(size <= 8, UnimplementedFunctionality, "%u-byte device write at paddr=0x%llx", size, paddr);
    uint64_t v = 0;
    memcpy(&v, src, size);
    TTSIM_VERIFY(device_write(p_sys, paddr, size, v), UnimplementedFunctionality, "paddr=0x%llx size=%d", paddr, size);
}

static inline bool page_has_reservation(const RvSystem *p_sys, uint64_t pa_page) {
    for (uint32_t i = 0; i < p_sys->num_harts; i++) {
        const Rv64SysHartState *o = &p_sys->harts[i];
        if (o->reservation_valid && ((o->reservation_paddr & ~0xFFFull) == pa_page)) {
            return true;
        }
    }
    return false;
}

static inline void clear_load_reservations_if_overlap(RvSystem *p_sys, const Rv64SysHartState *storer,
                                                      uint64_t pa, uint64_t len) {
    for (uint32_t i = 0; i < p_sys->num_harts; i++) {
        Rv64SysHartState *o = &p_sys->harts[i];
        if ((o != storer) && o->reservation_valid &&
            (pa < o->reservation_paddr + 64) && (o->reservation_paddr < pa + len)) {
            o->reservation_valid = false;
        }
    }
}

// PMP (physical memory protection). Whenever a pmpcfg or pmpaddr changes, the entries are flattened into
// segments of the address space, each the largest range whose first matching entry is the same one (or none),
// with that entry's decision for S/U and for M. An access spanning two segments fails: the lowest-numbered entry
// that matches any of its bytes can't match all of them. The L1 TLBs only cache a page PMP allows whole, so a TLB
// hit needs no check. PMP changes flush the TLBs. As in Ascalon, the grain is 4 KiB and an entry is OFF or NAPOT.
static void pmp_update(Rv64SysHartState *h) {
    struct {
        uint64_t lo, hi;
        uint32_t perm;
    } rules[PMP_N];
    uint32_t n = 0;
    bool m_fast = true;
    for (uint32_t i = 0; i < PMP_N; i++) {
        uint32_t cfg = h->pmpcfg[i];
        if ((cfg & PMP_A) != PMP_A_NAPOT) {
            continue; // OFF
        }
        uint64_t size = 8ull << __builtin_ctzll(~(h->pmpaddr[i] | 0x1FF)); // pmpaddr's trailing ones give the size
        uint64_t lo = (h->pmpaddr[i] << 2) & ~(size - 1);
        rules[n++] = {lo, lo + size, cfg & (PMP_R | PMP_W | PMP_X | PMP_L)};
        if (cfg & PMP_L) {
            m_fast = false;
        }
    }
    h->pmp_nrules = n;
    h->pmp_m_fast = m_fast;

    uint64_t bounds[2 * PMP_N + 1];
    uint32_t nb = 0;
    bounds[nb++] = 0;
    for (uint32_t i = 0; i < n; i++) {
        bounds[nb++] = rules[i].lo;
        bounds[nb++] = rules[i].hi;
    }
    std::sort(bounds, bounds + nb);
    nb = uint32_t(std::unique(bounds, bounds + nb) - bounds);
    h->pmp_nsegs = 0;
    int prev_rule = -2;
    for (uint32_t b = 0; b < nb; b++) {
        int first = -1; // the first entry matching [bounds[b], next bound): every entry matches it all or none of it
        for (uint32_t i = 0; i < n; i++) {
            if ((bounds[b] >= rules[i].lo) && (bounds[b] < rules[i].hi)) {
                first = int(i);
                break;
            }
        }
        if (first == prev_rule) {
            continue; // the same first entry as the segment before: one segment
        }
        uint32_t allow = (PMP_R | PMP_W | PMP_X) << 3; // no entry: M may do anything, S and U nothing
        if (first >= 0) {
            uint32_t perm = rules[first].perm & (PMP_R | PMP_W | PMP_X);
            allow = perm | ((rules[first].perm & PMP_L) ? perm : (PMP_R | PMP_W | PMP_X)) << 3;
        }
        if (h->pmp_nsegs) {
            h->pmp_segs[h->pmp_nsegs - 1].last = bounds[b] - 1;
        }
        h->pmp_segs[h->pmp_nsegs++] = {bounds[b], ~0ull, allow};
        prev_rule = first;
    }
    h->pmp_seg_last = 0;
    tlb_flush(h);
}

// Whether PMP allows an access of len bytes at physical address pa (not crossing a page) at privilege priv. The
// first entry that matches any byte decides, and fails the access if it doesn't match every byte; with none, M
// may and S/U may not (entries are implemented).
static inline uint32_t pmp_need(MemAccess acc) {
    return (acc == MemAccess::Fetch) ? PMP_X : (acc == MemAccess::Store) ? PMP_W : PMP_R;
}

static const PmpSeg *pmp_seg(Rv64SysHartState *h, uint64_t pa) {
    const PmpSeg *s = &h->pmp_segs[h->pmp_seg_last];
    if ((pa < s->lo) || (pa > s->last)) {
        uint32_t i = 0;
        while (pa > h->pmp_segs[i].last) {
            i++;
        }
        h->pmp_seg_last = i;
        s = &h->pmp_segs[i];
    }
    return s;
}

static bool pmp_ok(Rv64SysHartState *h, uint64_t pa, uint64_t len, MemAccess acc, uint32_t priv) {
    const PmpSeg *s = pmp_seg(h, pa);
    if (pa + len - 1 > s->last) {
        return false;
    }
    return (s->allow >> ((priv == PRIV_M) ? 3 : 0)) & pmp_need(acc);
}

// What PMP allows S/U on the whole page at pa_page (PmpSeg::allow's bits 0-2), or 0 if that varies in the page.
static uint32_t pmp_page_allow_su(Rv64SysHartState *h, uint64_t pa_page) {
    const PmpSeg *s = pmp_seg(h, pa_page);
    return (pa_page + 0xFFF <= s->last) ? (s->allow & (PMP_R | PMP_W | PMP_X)) : 0;
}

static inline uint64_t access_fault_cause(MemAccess acc) {
    return (acc == MemAccess::Fetch) ? EXC_INST_ACCESS : (acc == MemAccess::Store) ? EXC_STORE_ACCESS : EXC_LOAD_ACCESS;
}

static inline bool pte_access_ok(const Rv64SysHartState *h, uint64_t pte, MemAccess acc, uint32_t eff_priv) {
    if (!(pte & PTE_A)) {
        return false;
    }
    if ((acc == MemAccess::Store) && !(pte & PTE_D)) {
        return false;
    }
    bool u = pte & PTE_U;
    if (acc == MemAccess::Fetch) {
        return (pte & PTE_X) && (eff_priv == PRIV_S ? !u : u);
    }
    if (acc == MemAccess::Load) {
        bool allow_r = (pte & PTE_R) || ((h->mstatus & MSTATUS_MXR) && (pte & PTE_X));
        return allow_r && (eff_priv == PRIV_S ? (!u || (h->mstatus & MSTATUS_SUM)) : u);
    }
    return (pte & PTE_W) && (eff_priv == PRIV_S ? (!u || (h->mstatus & MSTATUS_SUM)) : u);
}

static inline uint64_t l2_tlb_tag(const Rv64SysHartState *h) {
    return (h->satp & ((1ull << 60) - 1)) | TLB_VALID_BIT;
}

// A PTE's bits 63:54 are reserved (no Svrsw60t59b) but for a leaf's PBMT (Svpbmt: bits 62:61, with menvcfg.PBMTE,
// not its reserved value 3) and N (Svnapot: bit 63, on a 4 KiB leaf whose PPN ends 1000, a 64 KiB page)
static bool pte_high_bits_ok(const Rv64SysHartState *h, uint64_t pte, int lv) {
    uint64_t hi = pte >> 54;
    if (pte & (PTE_R | PTE_X)) {
        if ((h->menvcfg & MENVCFG_PBMTE) && (((pte >> 61) & 3) != 3)) {
            hi &= ~(3ull << 7);
        }
        if ((lv == 0) && (((pte >> 10) & 0xF) == 8)) {
            hi &= ~(1ull << 9);
        }
    }
    return !hi;
}

// Through a page whose PBMT (Svpbmt) is NC or IO there is no LR, SC or AMO, and through an IO page no misaligned
// load or store, nor any part of a page-crossing one: an access fault. (Such pages stay out of the L2 TLB.)
static bool pbmt_refuses(const Rv64SysHartState *h, uint64_t pte, uint64_t vaddr,
    MemAccess acc, uint32_t size) {
    return (acc != MemAccess::Fetch) &&
           (h->access_atomic || ((((pte >> 61) & 3) == PBMT_IO) && ((vaddr & (size - 1)) || h->access_crosses)));
}

static __attribute__((noinline)) bool translate_slow(Rv64SysHartState *h, uint64_t vaddr, MemAccess acc,
    uint32_t size, uint32_t eff_priv, uint64_t vpn_full, uint64_t *paddr, bool *page_ok) {
    uint32_t mode = (h->satp >> SATP_MODE_SHIFT) & 15;
    TTSIM_VERIFY(mode == SATP_MODE_SV39, UnimplementedFunctionality, "satp mode=%d (only Sv39 supported)", mode);
    if ((acc != MemAccess::Fetch) && (h->pm_keep != ~0ull)) { // pointer masking (pm_update())
        vaddr = uint64_t(int64_t(vaddr << 7) >> 7);
        vpn_full = vaddr >> 12;
    }

    uint64_t fault_cause = (acc == MemAccess::Fetch) ? EXC_INST_PAGE_FAULT :
                           (acc == MemAccess::Store) ? EXC_STORE_PAGE_FAULT : EXC_LOAD_PAGE_FAULT;
    uint64_t access_cause = access_fault_cause(acc);

    L2TlbEntry *l2 = &h->l2tlb[vpn_full & (L2TLB_N - 1)];
    uint64_t l2tag = l2_tlb_tag(h);
    uint64_t ppn_base;
    uint32_t pmp_allow;
    if ((l2->tag == l2tag) && (l2->vpn == vpn_full) && pte_access_ok(h, l2->pte, acc, eff_priv)) {
        ppn_base = l2->pa_page;
        pmp_allow = l2->pmp_allow;
    } else {
        if (((int64_t(vaddr) >> 38) != 0) && ((int64_t(vaddr) >> 38) != -1)) { // bits 63:39 must equal bit 38
            rv64_sys_raise(h, fault_cause, vaddr);
            return false;
        }
        uint64_t vpn[3] = {(vaddr >> 12) & 0x1FF, (vaddr >> 21) & 0x1FF, (vaddr >> 30) & 0x1FF};
        uint64_t pte = 0, pte_addr = 0;
        uint32_t level = 0;
        uint64_t a = (h->satp & ((1ull << 44) - 1)) << 12; // root page table physical address
        bool found = false;
        for (int lv = 2; lv >= 0; lv--) {
            pte_addr = a + vpn[lv] * 8;
            // a PTE read outside memory, or that PMP denies S-mode, is an access fault of the access's type
            if (!in_dram(h->p_sys, pte_addr, 8) || !pmp_ok(h, pte_addr, 8, MemAccess::Load, PRIV_S)) {
                rv64_sys_raise(h, access_cause, vaddr);
                return false;
            }
            rv64_phys_read(h->p_sys, pte_addr, &pte, 8);
            // Bits 63:54 are reserved but for a leaf's PBMT and N (pte_high_bits_ok()), and so are D, A and U in a
            // non-leaf PTE
            if (!(pte & PTE_V) || (!(pte & PTE_R) && (pte & PTE_W)) || ((pte >> 54) && !pte_high_bits_ok(h, pte, lv)) ||
                (!(pte & (PTE_R | PTE_X)) && (pte & (PTE_D | PTE_A | PTE_U)))) {
                rv64_sys_raise(h, fault_cause, vaddr);
                return false;
            }
            if (pte & (PTE_R | PTE_X)) { // leaf
                uint64_t ppn = (pte >> 10) & ((1ull << 44) - 1);
                if ((lv > 0) && (ppn & ((1ull << (9 * lv)) - 1))) { // misaligned superpage
                    rv64_sys_raise(h, fault_cause, vaddr);
                    return false;
                }
                level = uint32_t(lv);
                found = true;
                break;
            }
            a = (((pte >> 10) & ((1ull << 44) - 1)) << 12); // descend to next level
        }
        if (!found) { // ran out of levels
            rv64_sys_raise(h, fault_cause, vaddr);
            return false;
        }

        // leaf permission (kind + U/S + SUM/MXR)
        bool ok;
        if (acc == MemAccess::Fetch) {
            ok = pte & PTE_X;
        } else if (acc == MemAccess::Store) {
            ok = pte & PTE_W;
        } else {
            ok = (pte & PTE_R) || ((h->mstatus & MSTATUS_MXR) && (pte & PTE_X));
        }
        bool user_page = pte & PTE_U;
        if ((eff_priv == PRIV_U) && !user_page) {
            ok = false;
        }
        if ((eff_priv == PRIV_S) && user_page) {
            if ((acc == MemAccess::Fetch) || !(h->mstatus & MSTATUS_SUM)) {
                ok = false;
            }
        }
        if (!ok) {
            rv64_sys_raise(h, fault_cause, vaddr);
            return false;
        }
        // set A (and D on store); set-on-access, written once.
        uint64_t newpte = pte | PTE_A | ((acc == MemAccess::Store) ? PTE_D : 0);
        if (newpte != pte) {
            if (!pmp_ok(h, pte_addr, 8, MemAccess::Store, PRIV_S)) {
                rv64_sys_raise(h, access_cause, vaddr);
                return false;
            }
            rv64_phys_write(h->p_sys, pte_addr, &newpte, 8);
            if (h->p_sys->num_harts > 1) { // a PTE A/D write is a store too (cross-hart only)
                clear_load_reservations_if_overlap(h->p_sys, h, pte_addr, 8);
            }
            pte = newpte;
        }
        if ((pte & (3ull << 61)) && pbmt_refuses(h, pte, vaddr, acc, size)) [[unlikely]] {
            rv64_sys_raise(h, access_cause, vaddr);
            return false;
        }
        // compose physical page base (superpage low bits come from the vaddr)
        uint64_t ppn = (pte >> 10) & ((1ull << 44) - 1);
        if (level == 0) {
            if (pte >> 63) { // a 64 KiB NAPOT page: the low four PPN bits come from the vaddr
                ppn = (ppn & ~0xFull) | (vpn[0] & 0xF);
            }
            ppn_base = (ppn << 12);
        } else if (level == 1) {
            ppn_base = ((ppn >> 9) << 21) | (vpn[0] << 12);
        } else {
            ppn_base = ((ppn >> 18) << 30) | (vpn[1] << 21) | (vpn[0] << 12);
        }
        pmp_allow = pmp_page_allow_su(h, ppn_base);
        if ((ppn_base >= h->p_sys->dram_base) && (ppn_base + 4096 <= h->p_sys->dram_base + h->p_sys->dram_size) &&
            !(pte & (3ull << 61))) {
            l2->vpn = vpn_full;
            l2->tag = l2tag;
            l2->pa_page = ppn_base;
            l2->pte = pte;
            l2->pmp_allow = pmp_allow;
        } else {
            l2->tag = 0; // do not cache MMIO leaves, nor NC or IO pages
            h->mmio_va_page = vaddr & ~0xFFFull; // a device access's fault reports it
        }
    }

    *paddr = ppn_base | (vaddr & 0xFFF);
    *page_ok = pmp_allow & pmp_need(acc);
    if (!*page_ok && !pmp_ok(h, *paddr, size, acc, eff_priv)) {
        rv64_sys_raise(h, access_cause, vaddr);
        return false;
    }
    bool page_in_dram = (ppn_base >= h->p_sys->dram_base) &&
                        (ppn_base + 4096 <= h->p_sys->dram_base + h->p_sys->dram_size) && *page_ok;
    TlbEntry *l1 = (acc == MemAccess::Fetch) ? &h->itlb[0] :
                   (acc == MemAccess::Store) ? &h->dtlb_store[vpn_full & (DTLB_N - 1)] :
                                               &h->dtlb_load[vpn_full & (DTLB_N - 1)];
    if (!(h->p_sys->num_harts > 1 && acc == MemAccess::Store && page_has_reservation(h->p_sys, ppn_base))) {
        if (page_in_dram) {
            l1->vpn = vpn_full;
            l1->host_page = h->p_sys->dram + (ppn_base - h->p_sys->dram_base);
        } else {
            l1->vpn = ~uint64_t(0);
        }
    }
    return true;
}

// Translate an access of size bytes (not crossing a page) and check it against PMP. *page_ok is set when PMP
// allows the access's kind on the whole physical page, so it may be cached in an L1 TLB.
static inline bool translate(Rv64SysHartState *h, uint64_t vaddr, MemAccess acc, uint32_t size, uint64_t *paddr,
    bool *page_ok) {
    uint32_t eff_priv = h->priv; // loads/stores honor MPRV (use mstatus.MPP); fetches use current priv
    if ((acc != MemAccess::Fetch) && (h->mstatus & MSTATUS_MPRV)) {
        eff_priv = (h->mstatus & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT;
    }
    uint32_t mode = (h->satp >> SATP_MODE_SHIFT) & 15;
    if ((eff_priv == PRIV_M) || (mode == SATP_MODE_BARE)) {
        if (acc != MemAccess::Fetch) {
            vaddr &= h->pm_keep; // pointer masking (pm_update())
        }
        *paddr = vaddr;
        *page_ok = false; // only fetches cache a page here (the L1 ITLB)
        if (acc == MemAccess::Fetch) {
            *page_ok = ((eff_priv == PRIV_M) && (h->pmp_nrules == 0)) ||
                       pmp_ok(h, vaddr & ~0xFFFull, 4096, acc, eff_priv);
        }
        if (!*page_ok && !((eff_priv == PRIV_M) && h->pmp_m_fast && ((vaddr & 7) + size <= 8)) &&
            !pmp_ok(h, vaddr, size, acc, eff_priv)) {
            rv64_sys_raise(h, access_fault_cause(acc), vaddr);
            return false;
        }
        return true;
    }
    return translate_slow(h, vaddr, acc, size, eff_priv, vaddr >> 12, paddr, page_ok);
}

// An LR reserves the 64-byte block holding paddr, as Ascalon does; only an SC, a WRS and a store to the block
// by another hart or a device end the reservation (traps, xRETs and fences don't). The block's page leaves every
// hart's store DTLB, so other harts' stores to it take the path that ends the reservation.
void rv64_sys_lr_reserve(Rv64SysHartState *h, uint64_t paddr) {
    RvSystem *p_sys = h->p_sys;
    h->reservation_valid = true;
    h->reservation_paddr = paddr & ~63ull;
    if (p_sys->num_harts <= 1) {
        return;
    }
    uint64_t pa_page = paddr & ~0xFFFull;
    if ((pa_page < p_sys->dram_base) || (pa_page >= p_sys->dram_base + p_sys->dram_size)) {
        return;
    }
    uint8_t *host_page = p_sys->dram + (pa_page - p_sys->dram_base);
    for (uint32_t i = 0; i < p_sys->num_harts; i++) {
        Rv64SysHartState *o = &p_sys->harts[i];
        for (uint32_t e = 0; e < 16; e++) {
            if ((o->dtlb_store[e].vpn != ~uint64_t(0)) && (o->dtlb_store[e].host_page == host_page)) {
                o->dtlb_store[e].vpn = ~uint64_t(0); // evict: force a re-translate (-> fill-refused)
            }
        }
    }
}

// An LR's, SC's, AMO's or CBO's address as pointer masking transforms it (translate() does the same to a load's or
// store's): its traps report it, and an SC's reservation compares it
uint64_t rv64_sys_pm_addr(const Rv64SysHartState *h, uint64_t vaddr) {
    if (h->pm_keep == ~0ull) {
        return vaddr;
    }
    uint32_t eff_priv = (h->mstatus & MSTATUS_MPRV) ? uint32_t((h->mstatus & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT) : h->priv;
    bool xlate = (eff_priv != PRIV_M) && (((h->satp >> SATP_MODE_SHIFT) & 15) != SATP_MODE_BARE);
    return xlate ? uint64_t(int64_t(vaddr << 7) >> 7) : (vaddr & h->pm_keep);
}

// The virtual address of a load or store that translate() just mapped to paddr outside DRAM
static uint64_t mmio_vaddr(const Rv64SysHartState *h, uint64_t paddr) {
    uint32_t eff_priv = (h->mstatus & MSTATUS_MPRV) ? uint32_t((h->mstatus & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT) : h->priv;
    bool xlate = (eff_priv != PRIV_M) && (((h->satp >> SATP_MODE_SHIFT) & 15) != SATP_MODE_BARE);
    return xlate ? (h->mmio_va_page | (paddr & 0xFFF)) : paddr;
}

// A load or store outside DRAM (out of line, with no virtual address: the DRAM paths stay as they were); an access
// fault where nothing is, and for a misaligned access (or part of a page-crossing one), as Ascalon's I/O regions
static __attribute__((noinline, cold)) bool device_load(Rv64SysHartState *h, uint64_t paddr, void *dst, uint32_t size) {
    uint64_t v;
    if ((paddr & (size - 1)) || h->access_crosses || !device_read(h->p_sys, paddr, size, &v)) {
        rv64_sys_raise(h, EXC_LOAD_ACCESS, mmio_vaddr(h, paddr));
        return false;
    }
    memcpy(dst, &v, size);
    h->steps_left = 0; // a device read can change interrupt state
    return true;
}

static __attribute__((noinline, cold)) bool device_store(Rv64SysHartState *h, uint64_t paddr, const void *src,
    uint32_t size) {
    uint64_t v = 0;
    memcpy(&v, src, size);
    if ((paddr & (size - 1)) || h->access_crosses || !device_write(h->p_sys, paddr, size, v)) {
        rv64_sys_raise(h, EXC_STORE_ACCESS, mmio_vaddr(h, paddr));
        return false;
    }
    h->steps_left = 0; // a device write may raise an interrupt/etc.
    return true;
}

static bool rv64_load_crossing(Rv64SysHartState *h, uint64_t vaddr, uint8_t *dst, uint32_t size) {
    while (size) {
        uint32_t chunk = 0x1000 - (uint32_t(vaddr) & 0xFFF);
        if (chunk > size) {
            chunk = size;
        }
        h->access_crosses = true;
        bool ok = rv64_sys_load(h, vaddr, dst, chunk);
        h->access_crosses = false;
        if (!ok) {
            return false;
        }
        vaddr += chunk;
        dst += chunk;
        size -= chunk;
    }
    return true;
}

static bool rv64_store_crossing(Rv64SysHartState *h, uint64_t vaddr, const uint8_t *src, uint32_t size) {
    while (size) {
        uint32_t chunk = 0x1000 - (uint32_t(vaddr) & 0xFFF);
        if (chunk > size) {
            chunk = size;
        }
        h->access_crosses = true;
        bool ok = rv64_sys_store(h, vaddr, src, chunk);
        h->access_crosses = false;
        if (!ok) {
            return false;
        }
        vaddr += chunk;
        src += chunk;
        size -= chunk;
    }
    return true;
}

bool rv64_sys_load(Rv64SysHartState *h, uint64_t vaddr, void *dst, uint32_t size) {
    if ((uint32_t(vaddr) & 0xFFF) + size > 0x1000) [[unlikely]] {
        return rv64_load_crossing(h, vaddr, (uint8_t *)dst, size);
    }
    uint64_t paddr;
    bool page_ok;
    if (!translate(h, vaddr, MemAccess::Load, size, &paddr, &page_ok)) [[unlikely]] {
        return false;
    }
    RvSystem *p_sys = h->p_sys;
    if (!in_dram(p_sys, paddr, size)) [[unlikely]] {
        return device_load(h, paddr, dst, size);
    }
    memcpy(dst, p_sys->dram + (paddr - p_sys->dram_base), size);
    return true;
}

bool rv64_sys_store(Rv64SysHartState *h, uint64_t vaddr, const void *src, uint32_t size) {
    if ((uint32_t(vaddr) & 0xFFF) + size > 0x1000) [[unlikely]] {
        return rv64_store_crossing(h, vaddr, (const uint8_t *)src, size);
    }
    uint64_t paddr;
    bool page_ok;
    if (!translate(h, vaddr, MemAccess::Store, size, &paddr, &page_ok)) [[unlikely]] {
        return false;
    }
    RvSystem *p_sys = h->p_sys;
    if (!in_dram(p_sys, paddr, size)) [[unlikely]] {
        return device_store(h, paddr, src, size);
    }
    memcpy(p_sys->dram + (paddr - p_sys->dram_base), src, size);
    if (p_sys->num_harts > 1) { // invalidate any other hart's reservation this store overlaps
        clear_load_reservations_if_overlap(p_sys, h, paddr, size);
    }
    return true;
}

bool rv64_sys_atomic_dram(Rv64SysHartState *h, uint64_t vaddr, uint32_t size, bool is_load, uint64_t *paddr) {
    bool page_ok;
    h->access_atomic = true;
    bool ok = translate(h, vaddr, is_load ? MemAccess::Load : MemAccess::Store, size, paddr, &page_ok);
    h->access_atomic = false;
    if (!ok) [[unlikely]] {
        return false; // trap already set
    }
    if (!in_dram(h->p_sys, *paddr, size)) [[unlikely]] {
        rv64_sys_raise(h, is_load ? EXC_LOAD_ACCESS : EXC_STORE_ACCESS, vaddr);
        return false;
    }
    return true;
}

void rv64_sys_atomic_misaligned(Rv64SysHartState *h, uint64_t vaddr, uint32_t size, bool is_load) {
    MemAccess acc = is_load ? MemAccess::Load : MemAccess::Store;
    uint64_t paddr;
    bool page_ok;
    uint32_t first = std::min<uint32_t>(size, 0x1000 - (uint32_t(vaddr) & 0xFFF));
    if (!translate(h, vaddr, acc, first, &paddr, &page_ok) ||
        ((first < size) && !translate(h, vaddr + first, acc, size - first, &paddr, &page_ok))) {
        return; // trap already set
    }
    rv64_sys_raise(h, is_load ? EXC_LOAD_ACCESS : EXC_STORE_ACCESS, vaddr);
}

// CBO.INVAL, CBO.CLEAN, CBO.FLUSH (Zicbom) and CBO.ZERO (Zicboz) on the 64-byte cache block holding vaddr. Below
// M-mode, menvcfg's field for the operation (CBIE, CBCFE, CBZE) enables it, and in U-mode also senvcfg's; CBIE 1
// (INVAL performs a flush) and 3 act alike, as there are no caches. CLEAN, FLUSH and INVAL check their access as a
// load and change nothing; ZERO stores zeros. A fault is a store fault at vaddr; the block must be main memory.
void rv64_sys_cbo(Rv64SysHartState *h, uint32_t inst, uint64_t vaddr) {
    uint32_t op = inst >> 20; // 0 INVAL, 1 CLEAN, 2 FLUSH, 4 ZERO
    vaddr = rv64_sys_pm_addr(h, vaddr);
    uint64_t enable = (op == 0) ? (3ull << 4) : (op == 4) ? (1ull << 7) : (1ull << 6);
    if ((h->priv != PRIV_M) && (!(h->menvcfg & enable) || ((h->priv == PRIV_U) && !(h->senvcfg & enable)))) {
        return rv64_sys_raise(h, EXC_ILLEGAL_INST, inst);
    }
    MemAccess acc = (op == 4) ? MemAccess::Store : MemAccess::Load;
    uint64_t paddr;
    bool page_ok;
    h->faults_as_store = true;
    bool ok = translate(h, vaddr, acc, 1, &paddr, &page_ok);
    h->faults_as_store = false;
    if (!ok) {
        return;
    }
    uint64_t block = paddr & ~63ull;
    if (!in_dram(h->p_sys, block, 64)) {
        return rv64_sys_raise(h, EXC_STORE_ACCESS, vaddr);
    }
    // PMP must allow the access on every byte of the block, wherever its entries' bounds fall in it
    uint32_t eff_priv = (h->mstatus & MSTATUS_MPRV) ? (h->mstatus & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT : h->priv;
    for (uint64_t pa = block;; pa = pmp_seg(h, pa)->last + 1) {
        if (!pmp_ok(h, pa, 1, acc, eff_priv)) {
            return rv64_sys_raise(h, EXC_STORE_ACCESS, vaddr);
        }
        if (pmp_seg(h, pa)->last >= block + 63) {
            break;
        }
    }
    if (op == 4) {
        memset(h->p_sys->dram + (block - h->p_sys->dram_base), 0, 64);
        if (h->p_sys->num_harts > 1) {
            clear_load_reservations_if_overlap(h->p_sys, h, block, 64);
        }
    }
}

void rv64_sys_sfence(Rv64SysHartState *h, uint64_t vaddr, uint64_t asid) {
    tlb_flush(h);
}

// The mip bits a timer drives: MTIP, and STIP while menvcfg.STCE is set (Sstc)
static inline uint64_t timer_ip(const Rv64SysHartState *h) {
    return MIP_MTIP | ((h->menvcfg & MENVCFG_STCE) ? MIP_STIP : 0);
}

// stimecmp below M-mode needs menvcfg.STCE and mcounteren.TM (U-mode's access already fails its privilege check)
static inline bool stimecmp_ok(const Rv64SysHartState *h) {
    return (h->priv == PRIV_M) || ((h->menvcfg & MENVCFG_STCE) && (h->mcounteren & 2));
}

static uint64_t get_sstatus(Rv64SysHartState *h) {
    return h->mstatus & SSTATUS_MASK;
}

static inline uint64_t trap_vector(uint64_t tvec, uint64_t cause) {
    return (tvec & ~3ull) + (((tvec & 1) && (cause >> 63)) ? (4 * (cause & 63)) : 0);
}

// menvcfg's and senvcfg's fields: FIOM, CBIE, CBCFE and CBZE (Zicbom, Zicboz), and PMM (Smnpm, Ssnpm; mseccfg's
// for Smmpm). CBIE's reserved value 2 keeps the field as it was (WARL), as do PMM's reserved 1 and its 3 (PMLEN 16)
static constexpr uint64_t ENVCFG_PMM = 3ull << 32;
static constexpr uint64_t ENVCFG_MASK = ENVCFG_PMM | 0xF1;
static constexpr uint64_t MSECCFG_USEED = 1ull << 8, MSECCFG_SSEED = 1ull << 9;

// Zkr's seed: below M-mode only where mseccfg's SSEED (S) or USEED (U) allows it
static bool seed_ok(const Rv64SysHartState *h) {
    return (h->priv == PRIV_M) || (h->mseccfg & ((h->priv == PRIV_S) ? MSECCFG_SSEED : MSECCFG_USEED));
}

// A seed read: ES16 with 16 bits from a fixed sequence per hart (splitmix64), so runs are reproducible
static uint64_t seed_read(Rv64SysHartState *h) {
    uint64_t z = (uint64_t(h->hart_id) << 48) + (++h->seed_count * 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return (2ull << 30) | ((z ^ (z >> 31)) & 0xFFFF);
}

static uint64_t envcfg_legalize(uint64_t old, uint64_t val) {
    if (((val >> 4) & 3) == 2) {
        val = (val & ~0x30ull) | (old & 0x30);
    }
    if (val & (1ull << 32)) {
        val = (val & ~ENVCFG_PMM) | (old & ENVCFG_PMM);
    }
    return val;
}

// Pointer masking with PMLEN 7 (PMM 2), for loads, stores, AMOs and CBOs, not fetches: the effective privilege's
// field (mseccfg's for M, menvcfg's for S, senvcfg's for U; none below M while mstatus.MXR is set) has a physical
// address's bits 63:57 cleared and a virtual one's copy bit 56. Called whenever the privilege, mstatus or a field
// changes.
static void pm_update(Rv64SysHartState *h) {
    uint32_t eff_priv = (h->mstatus & MSTATUS_MPRV) ? uint32_t((h->mstatus & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT) : h->priv;
    uint64_t cfg = (eff_priv == PRIV_M) ? h->mseccfg : (h->mstatus & MSTATUS_MXR) ? 0 :
                   (eff_priv == PRIV_S) ? h->menvcfg : h->senvcfg;
    h->pm_keep = (cfg & ENVCFG_PMM) ? (1ull << 57) - 1 : ~0ull;
}

// Counters count lazily: each is folded (hpm_fold) before anything that changes what it counts, and re-snapshotted
// after (hpm_update), so retiring an instruction costs nothing more. inc is 1 while the instruction doing the change
// will itself be counted, and it is counted as things were before it. Of the events, cycles count ttsim's cycle and
// instructions count those that retire or trap as ECALL and EBREAK do; any other event counts nothing.
#define HPM_EV_CYCLES 0x30000000ull
#define HPM_EV_INSTS 0x34000001ull
#define HPM_EV_MASK 0xF0FFFFFFFFFFFFFFull // bits 57:56 are reserved, 59:58 (VSINH, VUINH) need H
#define HPM_OF (1ull << 63) // Sscofpmf: overflowed; bits 62:60 stop the counter in M, S, U (MINH, SINH, UINH)
enum : uint8_t { HPM_OFF, HPM_CYCLES, HPM_INSTS, HPM_INSTRET };

static inline uint64_t hpm_count(const Rv64SysHartState *h, uint32_t kind) {
    const RvSystem *p_sys = h->p_sys;
    if (kind == HPM_CYCLES) {
        return p_sys->visible_icount;
    }
    uint64_t own = ((h == p_sys->active_hart) ? (p_sys->visible_icount - p_sys->idle_count) : h->left_at) - h->away;
    return own - ((kind == HPM_INSTRET) ? h->ecall_ebreak_count : 0);
}

static uint64_t hpm_read(const Rv64SysHartState *h, uint32_t i) {
    return h->hpm_base[i] + (h->hpm_kind[i] ? (hpm_count(h, h->hpm_kind[i]) - h->hpm_snap[i]) : 0);
}

// An event counter that has wrapped sets its OF, and mip.LCOFIP if OF was clear
static void hpm_fold(Rv64SysHartState *h, uint64_t inc) {
    for (uint32_t i = 0; i < HPM_N; i++) {
        uint64_t v = hpm_read(h, i) + (h->hpm_kind[i] ? inc : 0);
        if ((i >= 3) && (v < h->hpm_base[i]) && !(h->mhpmevent[i] & HPM_OF)) {
            h->mhpmevent[i] |= HPM_OF;
            h->mip |= MIP_LCOFIP;
        }
        h->hpm_base[i] = v;
    }
}

// Also schedules the next overflow check: a counter reaches 2^64 no sooner than one count per instruction allows
static void hpm_update(Rv64SysHartState *h, uint64_t inc) {
    h->hpm_ovf_at = h->hpm_wake_at = UINT64_MAX;
    h->hpm_filt = 0;
    for (uint32_t i = 0; i < HPM_N; i++) {
        uint64_t ev = h->mhpmevent[i] & ((1ull << 56) - 1);
        uint8_t kind = (i == 0) ? HPM_CYCLES : (i == 2) ? HPM_INSTRET :
                       (ev == HPM_EV_CYCLES) ? HPM_CYCLES : (ev == HPM_EV_INSTS) ? HPM_INSTS : HPM_OFF;
        if ((h->mcountinhibit >> i) & 1) {
            kind = HPM_OFF;
        }
        if (kind && (h->mhpmevent[i] & (7ull << 60))) { // a privilege filter: folded at every privilege change
            h->hpm_filt |= 1u << i;
            uint32_t inh = (h->priv == PRIV_M) ? 62 : (h->priv == PRIV_S) ? 61 : 60;
            if ((h->mhpmevent[i] >> inh) & 1) {
                kind = HPM_OFF;
            }
        }
        h->hpm_kind[i] = kind;
        h->hpm_snap[i] = kind ? (hpm_count(h, kind) + inc) : 0;
        uint64_t left = -h->hpm_base[i]; // counts until it wraps
        if ((i >= 3) && kind && !(h->mhpmevent[i] & HPM_OF) && left) {
            uint64_t at = h->p_sys->visible_icount + inc;
            at = (left > UINT64_MAX - at) ? UINT64_MAX : (at + left);
            h->hpm_ovf_at = std::min(h->hpm_ovf_at, at);
            h->hpm_wake_at = (kind == HPM_CYCLES) ? std::min(h->hpm_wake_at, at) : h->hpm_wake_at;
        }
    }
    irq_reschedule(h);
}

static void hpm_overflow(Rv64SysHartState *h) {
    if (h->p_sys->visible_icount >= h->hpm_ovf_at) {
        hpm_fold(h, 0);
        hpm_update(h, 0);
    }
}

uint64_t rv64_sys_read_csr(Rv64SysHartState *h, uint32_t csr, bool *ok) {
    *ok = true;
    switch (csr) {
        case CSR_MSTATUS: return h->mstatus;
        case CSR_MISA: return h->misa;
        case CSR_MEDELEG: return h->medeleg;
        case CSR_MIDELEG: return h->mideleg;
        case CSR_MIE: return h->mie;
        case CSR_MIP:
            clint_refresh_irq(h); // MTIP follows mtime >= mtimecmp even while nothing would deliver it
            return h->mip;
        case CSR_MTVEC: return h->mtvec;
        case CSR_MSCRATCH: return h->mscratch;
        case CSR_MEPC: return h->mepc;
        case CSR_MCAUSE: return h->mcause;
        case CSR_MTVAL: return h->mtval;
        case CSR_MCOUNTEREN: return h->mcounteren;
        case CSR_MCOUNTINHIBIT: return h->mcountinhibit;
        case CSR_MENVCFG: return h->menvcfg;
        case CSR_MSECCFG: return h->mseccfg;
        case CSR_SEED:
            *ok = seed_ok(h);
            return *ok ? seed_read(h) : 0;
        case CSR_MHARTID: return h->hart_id;
        case CSR_MVENDORID: case CSR_MARCHID: case CSR_MIMPID: case CSR_MCONFIGPTR: return 0;
        case CSR_SSTATUS: return get_sstatus(h);
        case CSR_SIE: return h->mie & h->mideleg;
        case CSR_SIP:
            if (h->menvcfg & MENVCFG_STCE) {
                clint_refresh_irq(h); // STIP follows time >= stimecmp
            }
            return h->mip & h->mideleg;
        case CSR_STIMECMP:
            *ok = stimecmp_ok(h);
            return h->stimecmp;
        case CSR_STVEC: return h->stvec;
        case CSR_SSCRATCH: return h->sscratch;
        case CSR_SEPC: return h->sepc;
        case CSR_SCAUSE: return h->scause;
        case CSR_STVAL: return h->stval;
        case CSR_SATP: return h->satp;
        case CSR_SRMCFG: return h->srmcfg;
        case CSR_SCOUNTEREN: return h->scounteren;
        case CSR_SENVCFG: return h->senvcfg;
        case CSR_TIME: return mtime_now(h->p_sys);
        case CSR_CYCLE: case CSR_MCYCLE: return hpm_read(h, 0);
        case CSR_INSTRET: case CSR_MINSTRET: return hpm_read(h, 2);
        case CSR_SCOUNTOVF: { // the event counters' OF bits; below M-mode, those mcounteren lets it read
            uint64_t v = 0;
            for (uint32_t i = 3; i < HPM_N; i++) {
                v |= (h->mhpmevent[i] >> 63) << i;
            }
            return (h->priv == PRIV_M) ? v : (v & h->mcounteren);
        }
        case CSR_FFLAGS: return h->fcsr & 0x1F;
        case CSR_FRM: return (h->fcsr >> 5) & 7;
        case CSR_FCSR: return h->fcsr & 0xFF;
        case CSR_PMPCFG0: case CSR_PMPCFG0 + 2: {
            uint64_t v = 0;
            for (uint32_t i = 0; i < 8; i++) {
                v |= uint64_t(h->pmpcfg[(csr - CSR_PMPCFG0) * 4 + i]) << (8 * i);
            }
            return v;
        }
        case CSR_PMPCFG0 + 4: case CSR_PMPCFG0 + 6: case CSR_PMPCFG0 + 8: case CSR_PMPCFG0 + 10:
        case CSR_PMPCFG0 + 12: case CSR_PMPCFG0 + 14:
            return 0; // entries 16-63 aren't implemented: read-only zero
        default:
            if ((csr >= CSR_PMPADDR0) && (csr <= CSR_PMPADDR0 + 63)) {
                uint32_t idx = csr - CSR_PMPADDR0;
                if (idx >= PMP_N) {
                    return 0;
                }
                // the 4 KiB grain: a NAPOT entry's bits 8:0 read as ones, an OFF one's bits 9:0 as zeros
                return ((h->pmpcfg[idx] & PMP_A) == PMP_A_NAPOT) ? (h->pmpaddr[idx] | 0x1FF) : (h->pmpaddr[idx] & ~0x3FFull);
            }
            if ((csr & 0x1F) >= 3) { // mhpmcounter3-31, hpmcounter3-31, mhpmevent3-31: 11-31 are read-only zero
                uint32_t i = csr & 0x1F;
                uint32_t group = csr & ~0x1Fu;
                if ((group == CSR_MCYCLE) || (group == CSR_CYCLE)) {
                    return (i < HPM_N) ? hpm_read(h, i) : 0;
                }
                if (group == CSR_MCOUNTINHIBIT) {
                    return (i < HPM_N) ? h->mhpmevent[i] : 0;
                }
            }
            *ok = false;
            return 0;
    }
}

void rv64_sys_write_csr(Rv64SysHartState *h, uint32_t csr, uint64_t val, bool *ok) {
    *ok = true;
    if (h->p_sys->visible_icount + 1 >= h->hpm_ovf_at) { // counted before its write: an overflow it causes comes first
        hpm_fold(h, 1);
        hpm_update(h, 1);
    }
    switch (csr) {
        case CSR_MSTATUS: case CSR_SSTATUS: case CSR_MIE: case CSR_SIE:
        case CSR_MIP: case CSR_SIP: case CSR_MIDELEG:
            h->steps_left = 0; // can make an already-pending interrupt deliverable
            break;
    }
    switch (csr) {
        case CSR_MSTATUS: {
            TTSIM_VERIFY((val & 0x7FFFFFF0FF818655ull) == 0, NonContractualBehavior,
                "mstatus write sets reserved (WPRI/hardwired) bits: 0x%llx", val);
            uint64_t m = (val & ~(MSTATUS_UXL | MSTATUS_SXL)) | MSTATUS_UXL | MSTATUS_SXL;
            if (((m & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT) == 2) {
                m &= ~MSTATUS_MPP; // legalize unsupported H -> U
            }
            h->mstatus = m;
            rv64_normalize_mstatus(&h->mstatus);
            irq_recompute_deliverable(h);
            tlb_flush_l1(h);
            pm_update(h);
            break;
        }
        case CSR_MEDELEG: // causes 0-9 and the page faults (12, 13, 15), as Ascalon (whose H adds 10 and 20-23)
            h->medeleg = val & 0xB3FF;
            break;
        case CSR_MIDELEG:
            h->mideleg = val & (MIP_SSIP | MIP_STIP | MIP_SEIP | MIP_LCOFIP);
            irq_recompute_deliverable(h);
            break;
        case CSR_MIE:
            h->mie = val & (MIP_SSIP | MIP_MSIP | MIP_STIP | MIP_MTIP | MIP_SEIP | MIP_MEIP | MIP_LCOFIP);
            irq_recompute_deliverable(h);
            break;
        case CSR_MIP:
            hart_write_mip(h, val);
            break;
        case CSR_MTVEC: h->mtvec = val & ~2ull; break; // WARL: MODE bit 1 reserved (only Direct/Vectored)
        case CSR_MSCRATCH: h->mscratch = val; break;
        case CSR_MEPC: h->mepc = val & ~1ull; break;
        case CSR_MCAUSE: h->mcause = val; break;
        case CSR_MTVAL: h->mtval = val; break;
        case CSR_MCOUNTEREN: h->mcounteren = val & 0xFFFFFFFF; break;
        case CSR_MCOUNTINHIBIT:
            hpm_fold(h, 1);
            h->mcountinhibit = val & 0xFFFFFFFD;
            hpm_update(h, 1);
            break;
        case CSR_MENVCFG:
            TTSIM_VERIFY(!(val & ~(ENVCFG_MASK | MENVCFG_STCE | MENVCFG_PBMTE)), NonContractualBehavior,
                "menvcfg write sets reserved/unimplemented bits: 0x%llx", val);
            if ((val ^ h->menvcfg) & MENVCFG_PBMTE) {
                tlb_flush(h); // no cached translation may outlive a change of what its PTE means
            }
            clint_refresh_irq(h); // when STCE is cleared, STIP keeps the value it had
            h->menvcfg = envcfg_legalize(h->menvcfg, val);
            clint_refresh_irq(h);
            pm_update(h);
            break;
        case CSR_SENVCFG:
            TTSIM_VERIFY(!(val & ~ENVCFG_MASK), NonContractualBehavior,
                "senvcfg write sets reserved/unimplemented bits: 0x%llx", val);
            h->senvcfg = envcfg_legalize(h->senvcfg, val);
            pm_update(h);
            break;
        case CSR_MSECCFG:
            TTSIM_VERIFY(!(val & ~(ENVCFG_PMM | MSECCFG_SSEED | MSECCFG_USEED)), NonContractualBehavior,
                "mseccfg write sets bits other than PMM, SSEED and USEED: 0x%llx", val);
            h->mseccfg = envcfg_legalize(h->mseccfg, val);
            pm_update(h);
            break;
        case CSR_SSTATUS: { // XS, UXL and SD read through sstatus but aren't writable
            const uint64_t w = SSTATUS_MASK & ~(MSTATUS_XS | MSTATUS_UXL | MSTATUS_SD);
            h->mstatus = (h->mstatus & ~w) | (val & w);
            rv64_normalize_mstatus(&h->mstatus);
            irq_recompute_deliverable(h);
            tlb_flush_l1(h);
            pm_update(h);
            break;
        }
        case CSR_SIE:
            h->mie = (h->mie & ~h->mideleg) | (val & h->mideleg);
            irq_recompute_deliverable(h);
            break;
        case CSR_SIP:
            h->mip = (h->mip & ~(h->mideleg & (MIP_SSIP | MIP_LCOFIP))) | (val & h->mideleg & (MIP_SSIP | MIP_LCOFIP));
            irq_recompute_deliverable(h);
            break;
        case CSR_STVEC: h->stvec = val & ~2ull; break; // WARL: MODE bit 1 reserved (only Direct/Vectored)
        case CSR_SSCRATCH: h->sscratch = val; break;
        case CSR_SEPC: h->sepc = val & ~1ull; break;
        case CSR_SCAUSE: h->scause = val; break;
        case CSR_STVAL: h->stval = val; break;
        case CSR_SATP: {
            uint32_t mode = (val >> 60) & 15;
            TTSIM_VERIFY((mode == 0) || (mode == 8), NonContractualBehavior,
                "satp write sets reserved mode: %d", mode);
            h->satp = val;
            tlb_flush(h);
            break;
        }
        case CSR_SCOUNTEREN: h->scounteren = val & 0xFFFFFFFF; break; // WARL, as mcounteren
        case CSR_SEED: *ok = seed_ok(h); break; // the value written is ignored
        case CSR_SRMCFG: // RCID (11:0) and MCID (27:16): as in Ascalon, RCID has 4 bits and MCID none, and a field
            // keeps its value when written one it can't hold
            TTSIM_VERIFY((val & ~0x0FFF0FFFull) == 0, NonContractualBehavior,
                "srmcfg write sets reserved bits: 0x%llx", val);
            h->srmcfg = ((val & 0xFFF) < 16) ? (val & 0xF) : h->srmcfg;
            break;
        case CSR_STIMECMP:
            if (!stimecmp_ok(h)) {
                *ok = false;
                break;
            }
            h->stimecmp = val;
            clint_refresh_irq(h);
            break;
        case CSR_FFLAGS: h->fcsr = (h->fcsr & ~0x1F) | (val & 0x1F); rv64_fpu_mark_dirty(h); break;
        case CSR_FRM: h->fcsr = (h->fcsr & 0x1F) | ((val & 7) << 5); rv64_fpu_mark_dirty(h); break;
        case CSR_FCSR: h->fcsr = val & 0xFF; rv64_fpu_mark_dirty(h); break;
        case CSR_PMPCFG0: case CSR_PMPCFG0 + 2:
            for (uint32_t i = 0; i < 8; i++) {
                uint32_t e = (csr - CSR_PMPCFG0) * 4 + i;
                uint32_t old = h->pmpcfg[e];
                if (old & PMP_L) {
                    continue; // a locked entry ignores writes until reset
                }
                uint32_t cfg = (val >> (8 * i)) & (PMP_R | PMP_W | PMP_X | PMP_A | PMP_L);
                if (((cfg & PMP_A) == PMP_A_TOR) || ((cfg & PMP_A) == PMP_A_NA4)) {
                    cfg = (cfg & ~PMP_A) | (old & PMP_A); // not selectable: A keeps its value, as in Ascalon
                }
                if ((cfg & (PMP_R | PMP_W)) == PMP_W) {
                    cfg = (cfg & ~(PMP_R | PMP_W | PMP_X)) | (old & (PMP_R | PMP_W | PMP_X)); // reserved: R, W, X keep theirs
                }
                h->pmpcfg[e] = uint8_t(cfg);
            }
            pmp_update(h);
            break;
        case CSR_PMPADDR0 ... CSR_PMPADDR0 + PMP_N - 1: {
            uint32_t e = csr - CSR_PMPADDR0;
            if (h->pmpcfg[e] & PMP_L) {
                break; // locked
            }
            h->pmpaddr[e] = val & PMPADDR_MASK;
            pmp_update(h);
            break;
        }
        case CSR_PMPCFG0 + 4: case CSR_PMPCFG0 + 6: case CSR_PMPCFG0 + 8: case CSR_PMPCFG0 + 10:
        case CSR_PMPCFG0 + 12: case CSR_PMPCFG0 + 14:
        case CSR_PMPADDR0 + PMP_N ... CSR_PMPADDR0 + 63:
            break; // entries 16-63 aren't implemented: read-only zero
        case CSR_MCYCLE: case CSR_MINSTRET: case CSR_MCYCLE + 3 ... CSR_MCYCLE + HPM_N - 1:
            hpm_fold(h, 1);
            h->hpm_base[csr & 0x1F] = val; // the next instruction reads val: this one isn't counted on top
            hpm_update(h, 1);
            break;
        case CSR_MCOUNTINHIBIT + 3 ... CSR_MCOUNTINHIBIT + HPM_N - 1:
            hpm_fold(h, 1);
            h->mhpmevent[csr - CSR_MCOUNTINHIBIT] = val & HPM_EV_MASK;
            hpm_update(h, 1);
            break;
        case CSR_MCYCLE + HPM_N ... CSR_MCYCLE + 31: case CSR_MCOUNTINHIBIT + HPM_N ... CSR_MCOUNTINHIBIT + 31:
            break; // counters 11-31 are read-only zero
        default:
            rv64_sys_read_csr(h, csr, ok); // no such CSR: illegal instruction
            TTSIM_VERIFY(!*ok, UnimplementedFunctionality, "csr=0x%x", csr);
    }
}

void rv64_sys_raise(Rv64SysHartState *h, uint64_t cause, uint64_t tval) {
    if (h->faults_as_store) [[unlikely]] {
        cause = (cause == EXC_LOAD_PAGE_FAULT) ? EXC_STORE_PAGE_FAULT : (cause == EXC_LOAD_ACCESS) ? EXC_STORE_ACCESS : cause;
    }
    if ((cause == EXC_BREAKPOINT) || (cause == 8) || (cause == 9) || (cause == 11)) {
        h->ecall_ebreak_count++; // still counted for cycle and mtime, as before
        uint64_t pc = current_insn_pc(h);
        uint64_t npc = pc;
        take_trap(h, &npc, cause, tval, false);
        h->trap_pending = true;
        h->trap_npc = npc;
        h->steps_left = 0;
        return;
    }
    fault(h, cause, tval);
}

void rv64_sys_xret(Rv64SysHartState *h, bool from_machine) {
    h->steps_left = 0;
    if (h->hpm_filt) {
        hpm_fold(h, 1); // counted in the privilege it ran in
    }
    if (from_machine) {
        uint32_t mpp = (h->mstatus & MSTATUS_MPP) >> MSTATUS_MPP_SHIFT;
        uint64_t st = h->mstatus;
        st = (st & ~MSTATUS_MIE) | ((st & MSTATUS_MPIE) ? MSTATUS_MIE : 0);
        st |= MSTATUS_MPIE;
        st &= ~MSTATUS_MPP;
        if (mpp != PRIV_M) {
            st &= ~MSTATUS_MPRV;
        }
        h->mstatus = st;
        h->priv = mpp;
        h->pc = h->mepc;
    } else {
        uint32_t spp = (h->mstatus & MSTATUS_SPP) ? PRIV_S : PRIV_U;
        uint64_t st = h->mstatus;
        st = (st & ~MSTATUS_SIE) | ((st & MSTATUS_SPIE) ? MSTATUS_SIE : 0);
        st |= MSTATUS_SPIE;
        st &= ~MSTATUS_SPP;
        if (spp != PRIV_M) {
            st &= ~MSTATUS_MPRV;
        }
        h->mstatus = st;
        h->priv = spp;
        h->pc = h->sepc;
    }
    tlb_flush_l1(h);
    pm_update(h);
    if (h->hpm_filt) {
        hpm_update(h, 1);
    }
    irq_recompute_deliverable(h); // a pending interrupt may now be deliverable
}

static inline uint64_t current_insn_pc(const Rv64SysHartState *p_hart) {
    return p_hart->pc - p_hart->pc_adjust;
}

static inline void scheduler_request_yield(Rv64SysHartState *p_hart) {
    if (g_sys.num_harts <= 1) {
        return;
    }
    g_sys.yield_hart = (p_hart->hart_id + 1) % g_sys.num_harts;
    p_hart->steps_left = 0;
}

static uint64_t clint_mtime_ticks_visible(const RvSystem *p_sys) {
    return g_sys.visible_icount / p_sys->timer_insns_per_tick;
}

static uint64_t clint_mtime_visible(const RvSystem *p_sys) {
    return p_sys->mtime_base + clint_mtime_ticks_visible(p_sys);
}

// The visible instruction count at which mtime reaches cmp (the current count if it has; UINT64_MAX: never)
static uint64_t clint_cmp_event_count(const RvSystem *p_sys, uint64_t cmp) {
    if (cmp == ~0ull) {
        return UINT64_MAX;
    }
    if (clint_mtime_visible(p_sys) >= cmp) {
        return g_sys.visible_icount;
    }
    if (cmp < p_sys->mtime_base) {
        return g_sys.visible_icount;
    }
    uint64_t target_ticks = cmp - p_sys->mtime_base;
    if (target_ticks > UINT64_MAX / p_sys->timer_insns_per_tick) {
        return UINT64_MAX;
    }
    return target_ticks * p_sys->timer_insns_per_tick;
}

// The first count at which a timer sets one of the mip bits in which (MTIP, STIP)
static uint64_t timer_event_count(const Rv64SysHartState *p_hart, uint64_t which) {
    const RvSystem *p_sys = p_hart->p_sys;
    uint64_t next = (which & MIP_MTIP) ? clint_cmp_event_count(p_sys, p_sys->mtimecmp[p_hart->hart_id]) : UINT64_MAX;
    if (which & MIP_STIP) {
        next = std::min(next, clint_cmp_event_count(p_sys, p_hart->stimecmp));
    }
    return next;
}

static void irq_reschedule(Rv64SysHartState *p_hart) {
    uint64_t next = UINT64_MAX;
    uint64_t timers = timer_ip(p_hart);
    uint64_t static_pending = p_hart->mip & p_hart->irq_deliverable & ~timers;
    if (static_pending) {
        next = g_sys.visible_icount;
    } else if (p_hart->irq_deliverable & timers) {
        next = timer_event_count(p_hart, p_hart->irq_deliverable & timers);
    }
    p_hart->irq_next_check = std::min(next, p_hart->hpm_ovf_at);
    p_hart->steps_left = 0;
}

// Fill the ITLB for a fetch at vaddr: the instruction's first halfword, or (second_half) the second halfword of
// one that crosses into vaddr's page. When PMP doesn't allow fetches from the whole page, the entry serves just
// this instruction (itlb_once), whose bytes are checked here.
static uint8_t *translate_host_cached(Rv64SysHartState *p_hart, uint64_t vaddr, bool second_half, uint64_t *pa_out) {
    uint64_t pa;
    bool page_ok;
    if (!translate(p_hart, vaddr, MemAccess::Fetch, 2, &pa, &page_ok)) {
        *pa_out = 0;
        return nullptr; // fault raised
    }
    *pa_out = pa;
    RvSystem *p_sys = p_hart->p_sys;
    uint64_t page = pa & ~uint64_t(0xFFF);
    uint8_t *host = nullptr;
    if ((pa >= p_sys->dram_base) && (pa < p_sys->dram_base + p_sys->dram_size)) {
        host = p_sys->dram + (page - p_sys->dram_base);
    } else if ((pa >= rv64_sys_reset_rom_base()) && (pa < rv64_sys_reset_rom_base() + RESET_ROM_SIZE)) {
        host = p_sys->reset_rom + (page - rv64_sys_reset_rom_base());
    }
    if (!host) { // devices and unmapped space aren't executable
        p_hart->itlb[0].vpn = ~uint64_t(0);
        rv64_sys_raise(p_hart, EXC_INST_ACCESS, vaddr);
        *pa_out = 0;
        return nullptr;
    }
    if (!page_ok) [[unlikely]] {
        uint32_t off = uint32_t(vaddr) & 0xFFF;
        if (!second_half && (off != 0xFFE) && ((mem_rd<uint16_t>(host + off) & 3) == 3) &&
            !pmp_ok(p_hart, pa + 2, 2, MemAccess::Fetch, p_hart->priv)) {
            p_hart->itlb[0].vpn = ~uint64_t(0);
            rv64_sys_raise(p_hart, EXC_INST_ACCESS, vaddr + 2);
            *pa_out = 0;
            return nullptr;
        }
        p_hart->itlb_once = true;
        p_hart->steps_left = 0;
    }
    p_hart->itlb[0].vpn = vaddr >> 12;
    p_hart->itlb[0].host_page = host;
    return host;
}

static void take_trap(Rv64SysHartState *p_hart, uint64_t *npc, uint64_t cause, uint64_t tval, bool is_interrupt) {
    uint32_t old_prv = p_hart->priv;
    // ECALL and EBREAK are counted (in the privilege they ran in), faulting instructions aren't
    uint64_t inc = !is_interrupt && ((cause == EXC_BREAKPOINT) || (cause == 8) || (cause == 9) || (cause == 11));
    if (p_hart->hpm_filt) {
        hpm_fold(p_hart, inc);
    }
    uint64_t code_bit = 1ull << (cause & 63);
    uint64_t deleg = is_interrupt ? p_hart->mideleg : p_hart->medeleg;
    bool to_s = (p_hart->priv <= 1) && (deleg & code_bit);

    uint64_t cause_val = cause | (is_interrupt ? (1ull << 63) : 0);
    uint64_t epc = current_insn_pc(p_hart);
    if (to_s) {
        p_hart->sepc = epc;
        p_hart->scause = cause_val;
        p_hart->stval = tval;
        // sstatus: SPIE = SIE, SIE = 0, SPP = prv(0|1)
        uint64_t ms = p_hart->mstatus;
        uint64_t sie = (ms >> 1) & 1;
        ms &= ~((1ull << 1) | (1ull << 5) | (1ull << 8));
        ms |= (sie << 5) | (uint64_t(p_hart->priv & 1) << 8);
        p_hart->mstatus = ms;
        p_hart->priv = 1;
        *npc = trap_vector(p_hart->stvec, cause_val);
    } else {
        p_hart->mepc = epc;
        p_hart->mcause = cause_val;
        p_hart->mtval = tval;
        uint64_t ms = p_hart->mstatus;
        uint64_t mie = (ms >> 3) & 1;
        ms &= ~((1ull << 3) | (1ull << 7) | (3ull << 11));
        ms |= (mie << 7) | (uint64_t(p_hart->priv) << 11);
        p_hart->mstatus = ms;
        p_hart->priv = 3;
        *npc = trap_vector(p_hart->mtvec, cause_val);
    }
    if (p_hart->priv != old_prv) {
        tlb_flush_l1(p_hart);
    }
    pm_update(p_hart);
    if (p_hart->hpm_filt) {
        hpm_update(p_hart, inc);
    }
    irq_recompute_deliverable(p_hart);
}

// Raise a synchronous exception. Callers must stop mutating architectural
// state once trap_pending is set; the main loop handles final accounting.
static void fault(Rv64SysHartState *p_hart, uint64_t cause, uint64_t tval) {
    uint64_t npc = current_insn_pc(p_hart);
    take_trap(p_hart, &npc, cause, tval, false);
    p_hart->trap_pending = true;
    p_hart->trap_npc = npc;
    if ((cause != EXC_INST_PAGE_FAULT) && (cause != EXC_INST_ACCESS)) { // for anything but an instruction fetch fault...
        g_sys.visible_icount--; // cancel out the later increment
    } else { // a faulting fetch: the main loop counts nothing, so count it here, toward --max and the time slice
        g_sys.insn_count++;
        if ((g_sys.num_harts > 1) && (g_sys.hart_quantum != 0) && ((g_sys.insn_count % g_sys.hart_quantum) == 0)) {
            scheduler_request_yield(p_hart);
        }
    }
    p_hart->steps_left = 0;
}

static void irq_recompute_deliverable(Rv64SysHartState *p_hart) {
    uint64_t enabled = p_hart->mie;
    uint64_t mideleg = p_hart->mideleg;
    uint64_t ms = p_hart->mstatus;
    bool mie = (ms >> 3) & 1;
    bool sie = (ms >> 1) & 1;

    uint64_t m_enabled = enabled & ~mideleg;
    uint64_t s_enabled = enabled & mideleg;
    if (!((p_hart->priv < 3) || ((p_hart->priv == 3) && mie))) {
        m_enabled = 0;
    }
    if (!((p_hart->priv < 1) || ((p_hart->priv == 1) && sie))) {
        s_enabled = 0;
    }
    p_hart->irq_deliverable = m_enabled | s_enabled;
    irq_reschedule(p_hart);
}

static void hart_write_mip(Rv64SysHartState *p_hart, uint64_t v) {
    clint_refresh_irq(p_hart);
    uint64_t sw = (MIP_SSIP | MIP_STIP | MIP_LCOFIP) & ~timer_ip(p_hart);
    p_hart->mip = (v & sw) | (p_hart->mip & ~sw);
    p_hart->mip_seip_sw = v & MIP_SEIP;
    plic_update(p_hart->p_sys);
    irq_reschedule(p_hart);
}

static void wfi_advance_virtual_time(Rv64SysHartState *p_hart) {
    uint64_t target_count = std::min(timer_event_count(p_hart, timer_ip(p_hart)), p_hart->hpm_wake_at);
    if ((target_count != UINT64_MAX) && (target_count > g_sys.visible_icount)) {
        g_sys.idle_count += target_count - g_sys.visible_icount;
        g_sys.visible_icount = target_count;
    }
}

static bool hart_has_wfi_wake_event(Rv64SysHartState *p_hart) {
    clint_refresh_irq(p_hart);
    hpm_overflow(p_hart);
    return (p_hart->mip & (MIP_PLATFORM_MASK | timer_ip(p_hart) | (p_hart->mie & MIP_LCOFIP))) != 0;
}

static bool hart_can_run_after_schedule_yield(Rv64SysHartState *p_hart) {
    if (!p_hart->wfi_sleeping) {
        return true;
    }
    if (hart_has_wfi_wake_event(p_hart)) {
        return true;
    }
    return false;
}

static Rv64SysHartState *scheduler_choose_hart(Rv64SysHartState *p_current_hart, uint32_t *p_next_hart) {
    if (g_sys.yield_hart < g_sys.num_harts) {
        uint32_t start = g_sys.yield_hart;
        g_sys.yield_hart = UINT32_MAX;
        for (uint32_t i = 0; i < g_sys.num_harts; i++) {
            uint32_t h = (start + i) % g_sys.num_harts;
            Rv64SysHartState *p_hart = &g_sys.harts[h];
            if (!hart_can_run_after_schedule_yield(p_hart)) {
                continue;
            }
            p_hart->wfi_sleeping = false;
            *p_next_hart = (h + 1) % g_sys.num_harts;
            return p_hart;
        }
    }

    if (p_current_hart && !p_current_hart->wfi_sleeping) {
        return p_current_hart;
    }

    bool allow_reset_wait = p_current_hart && p_current_hart->wfi_sleeping;
    for (uint32_t i = 0; i < g_sys.num_harts; i++) {
        uint32_t h = (*p_next_hart + i) % g_sys.num_harts;
        Rv64SysHartState *p_hart = &g_sys.harts[h];
        bool reset_vector_wait = p_hart->wfi_sleeping && (p_hart->pc == RESET_ROM_BASE);
        if (p_hart->wfi_sleeping && !(allow_reset_wait && reset_vector_wait) && !hart_has_wfi_wake_event(p_hart)) {
            continue;
        }
        p_hart->wfi_sleeping = false;
        *p_next_hart = (h + 1) % g_sys.num_harts;
        return p_hart;
    }

    uint64_t next = UINT64_MAX;
    for (uint32_t h = 0; h < g_sys.num_harts; h++) {
        Rv64SysHartState *p_h = &g_sys.harts[h];
        next = std::min({next, timer_event_count(p_h, timer_ip(p_h)), p_h->hpm_wake_at});
    }
    if (next != UINT64_MAX && next > g_sys.visible_icount) {
        g_sys.idle_count += next - g_sys.visible_icount;
        g_sys.visible_icount = next;
    }
    for (uint32_t i = 0; i < g_sys.num_harts; i++) {
        uint32_t h = (*p_next_hart + i) % g_sys.num_harts;
        Rv64SysHartState *p_hart = &g_sys.harts[h];
        if (hart_has_wfi_wake_event(p_hart)) {
            p_hart->wfi_sleeping = false;
            *p_next_hart = (h + 1) % g_sys.num_harts;
            return p_hart;
        }
    }
    TTSIM_ERROR(UnsupportedFunctionality, "all harts sleeping with no scheduled interrupt");
}

static void clint_refresh_irq(Rv64SysHartState *p_hart) {
    RvSystem *p_sys = p_hart->p_sys;
    uint32_t hart_id = p_hart->hart_id;
    uint64_t mip = p_hart->mip;
    if (clint_mtime_visible(p_sys) >= p_sys->mtimecmp[hart_id]) {
        mip |= MIP_MTIP;
    } else {
        mip &= ~MIP_MTIP;
    }
    if (p_hart->menvcfg & MENVCFG_STCE) {
        mip = (clint_mtime_visible(p_sys) >= p_hart->stimecmp) ? (mip | MIP_STIP) : (mip & ~MIP_STIP);
    }
    if (p_sys->msip[hart_id] & 1) {
        mip |= MIP_MSIP;
    } else {
        mip &= ~MIP_MSIP;
    }
    p_hart->mip = mip;
    irq_reschedule(p_hart);
}

static void check_interrupts(Rv64SysHartState *p_hart) {
    RvSystem *p_sys = p_hart->p_sys;
    hpm_overflow(p_hart);

    uint64_t deliverable = p_hart->irq_deliverable;
    if (!deliverable) [[likely]] {
        return irq_reschedule(p_hart);
    }

    uint64_t mip = p_hart->mip;
    if (deliverable & MIP_MTIP) {
        if (clint_mtime_visible(p_sys) >= p_sys->mtimecmp[p_hart->hart_id]) {
            mip |= MIP_MTIP;
        } else {
            mip &= ~MIP_MTIP;
        }
        p_hart->mip = mip;
    }
    if ((deliverable & MIP_STIP) && (p_hart->menvcfg & MENVCFG_STCE)) {
        mip = (clint_mtime_visible(p_sys) >= p_hart->stimecmp) ? (mip | MIP_STIP) : (mip & ~MIP_STIP);
        p_hart->mip = mip;
    }
    uint64_t all = mip & deliverable;
    if (!all) [[likely]] {
        return irq_reschedule(p_hart);
    }

    int cause = -1;
    if (all & ~p_hart->mideleg) {
        all &= ~p_hart->mideleg; // interrupts to M-mode go first
    }
    static const int pri[] = {11, 3, 7, 9, 1, 5, 13}; // MEI, MSI, MTI, SEI, SSI, STI, LCOFI
    for (size_t i = 0; i < std::size(pri); i++) {
        if (all & (1ull << pri[i])) {
            cause = pri[i];
            break;
        }
    }
    if (cause < 0) {
        return;
    }
    uint64_t npc = current_insn_pc(p_hart);
    take_trap(p_hart, &npc, uint64_t(cause), 0, true);
    p_hart->pc = npc;
}

void rv64_sys_run(RvSystem *p_sys, uint64_t max_insns) {
    Rv64SysHartState *p_hart = nullptr;
    uint32_t next_hart = 0;
    while (g_sys.insn_count < max_insns) {
        p_hart = scheduler_choose_hart(p_hart, &next_hart);
        if (p_hart != g_sys.active_hart) [[unlikely]] { // another hart's turn (hpm_count())
            uint64_t now = g_sys.visible_icount - g_sys.idle_count;
            if (g_sys.active_hart) {
                g_sys.active_hart->left_at = now;
            }
            p_hart->away += now - p_hart->left_at;
            g_sys.active_hart = p_hart;
        }
        interactive_serial_poll_if_due(p_sys);
        uart_inject_pump(p_sys);
        if (g_sys.visible_icount >= p_hart->irq_next_check) [[unlikely]] {
            check_interrupts(p_hart);
        }

        if (p_hart->irq_next_check <= g_sys.visible_icount) {
            p_hart->steps_left = 1;
        } else {
            p_hart->steps_left = max_insns - g_sys.insn_count;
            uint64_t irq_steps = p_hart->irq_next_check - g_sys.visible_icount;
            if (irq_steps < p_hart->steps_left) {
                p_hart->steps_left = irq_steps;
            }
        }

        while (p_hart->steps_left) {
            p_hart->steps_left--;
            uint64_t fetch_vpn = p_hart->pc >> 12;
            auto *p_itlb = &p_hart->itlb[0];
            if (p_itlb->vpn != fetch_vpn) [[unlikely]] {
                uint64_t pa = 0;
                uint8_t *p = translate_host_cached(p_hart, p_hart->pc, false, &pa);
                if (!p) [[unlikely]] {
                    TTSIM_ASSERT(p_hart->trap_pending, "fetch failed without a fault: pa=0x%lx", pa);
                    break;
                }
            }
            uint32_t fetch_off = p_hart->pc & 0xFFF;
            uint32_t raw = mem_rd<uint32_t>(p_itlb->host_page + fetch_off);
            if ((fetch_off == 0xFFE) && ((raw & 3) == 3)) [[unlikely]] {
                uint64_t pa = 0;
                uint8_t *p = translate_host_cached(p_hart, p_hart->pc + 2, true, &pa);
                if (!p) [[unlikely]] {
                    TTSIM_ASSERT(p_hart->trap_pending, "fetch failed without a fault: pa=0x%lx", pa);
                    break;
                }
                uint16_t hw1 = mem_rd<uint16_t>(p_itlb->host_page);
                raw = (raw & 0xFFFF) | (uint32_t(hw1) << 16);
            }
            uint64_t insn_pc = p_hart->pc;
            if ((raw & 3) == 3) [[likely]] {
                p_hart->pc_adjust = 4;
                p_hart->pc = insn_pc + 4;
                uint32_t f3 = (raw >> 12) & 7;
                uint32_t opcode = ((raw & 0x7f) >> 2) | (f3 << 5);
                s_decode_table[opcode](p_hart, raw);
            } else {
                p_hart->pc_adjust = 2;
                p_hart->pc = insn_pc + 2;
                uint32_t opcode = ((raw >> 11) & 0x1c) | (raw & 3);
                s_rv64c_decode_table[opcode](p_hart, raw);
            }
            p_hart->pc_adjust = 0;
            g_sys.visible_icount++;
            g_sys.insn_count++;
            if ((g_sys.num_harts > 1) && (g_sys.hart_quantum != 0) &&
                ((g_sys.insn_count % g_sys.hart_quantum) == 0)) [[unlikely]] {
                scheduler_request_yield(p_hart);
            }
        }
        if (p_hart->itlb_once) [[unlikely]] { // the ITLB entry was for one instruction only
            p_hart->itlb_once = false;
            p_hart->itlb[0].vpn = ~uint64_t(0);
        }
        if (p_hart->trap_pending) [[unlikely]] {
            TTSIM_ASSERT(!p_hart->wfi_retired, "should not have WFI retired with trap pending");
            TTSIM_ASSERT(!p_hart->pc_adjust, "should not have PC adjust set with trap pending");
            p_hart->pc = p_hart->trap_npc;
            p_hart->trap_pending = false;
            continue;
        }
        if (p_hart->wfi_retired) [[unlikely]] {
            p_hart->wfi_retired = false;
            uart_inject_pump(p_sys);
            if (p_hart->irq_next_check <= g_sys.visible_icount) {
                continue;
            }
            if (p_sys->uart.interactive) {
                interactive_serial_poll(p_sys);
                if (p_hart->irq_next_check <= g_sys.visible_icount) {
                    continue;
                }
            }
            if (g_sys.num_harts == 1) {
                wfi_advance_virtual_time(p_hart);
            }
            p_hart->wfi_sleeping = true;
        }
    }
}
