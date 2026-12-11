// SPDX-FileCopyrightText: (c) 2025-2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Mock Wormhole Ethernet base firmware, run on the erisc cores.
#include <stdint.h>
#include <stdbool.h>

#define ETH_HEARTBEAT_ADDR 0x1C
#define BASE_FW_HEARTBEAT_SIGNATURE 0xABCDu

#define PHYS_RD32(addr) (*(volatile uint32_t *)(addr))
#define PHYS_WR32(addr, data) do { *(volatile uint32_t *)(addr) = data; } while (0)

// During device init the host posts a go_msg_t to L1 0x2490, with the run signal in the
// top byte, and waits for the base fw to ack. Mimic silicon: ack RUN_MSG_INIT by clearing the signal.
#define ETH_GO_MSG_ADDR 0x2490
#define RUN_MSG_INIT 0x40u
#define RUN_MSG_GO 0x80u

// mailboxes_t / launch_msg_t layout (tt-metal dev_msgs.h, wormhole). The active/idle-erisc base FW
// polls go_messages[0].signal (top byte of 0x2490); on RUN_MSG_GO it reads launch[launch_msg_rd_ptr]
// and jumps to the enabled processor's kernel. Offsets from the compiled idle_erisc.elf layout:
// mailbox base 0x2000; launch_msg_rd_ptr @ +12; launch[8] @ +16, stride 144; go_messages @ +1168.
#define MAILBOX_BASE 0x2000u
#define LAUNCH_MSG_RD_PTR (MAILBOX_BASE + 12)
#define LAUNCH_BASE (MAILBOX_BASE + 16)
#define LAUNCH_STRIDE 144u
// kernel_config_msg_t field offsets within launch[i].
#define KCFG_BASE_OFF 0u    // kernel_config_base[ProgrammableCoreType::COUNT], u32
#define RTA_OFF_OFF 28u     // rta_offset[MaxProcessorsPerCoreType]: [0] = {rta_offset:u16, crta_offset:u16}
#define KTEXT_OFF 52u       // kernel_text_offset[MaxProcessorsPerCoreType], u32
#define ENABLES_OFF 120u    // enables bitmask, u32 (bit i => processor i enabled)
// ProgrammableCoreType indices into kernel_config_base[]; EthProcessorTypes::DM0 == 0.
#define CORE_TYPE_ACTIVE_ETH 1u
#define CORE_TYPE_IDLE_ETH 2u

// erisc kernel ABI: FW-owned locals the kernel reads, and its gp/stack. Addresses from the compiled
// idle_erisc.elf (LDM based at 0xFFB00000). setup_kernel_launch_args() / risc_init() populate these
// before the kernel runs; ttsim's base fw does the same in eth_launch_kernel.
#define KERNEL_GP 0xFFB007F0u          // __global_pointer$
#define KERNEL_STACK_TOP 0xFFB01000u   // __stack_top
#define RTA_L1_BASE_ADDR 0xFFB00010u   // uint32_t* rta_l1_base
#define CRTA_L1_BASE_ADDR 0xFFB0000Cu  // uint32_t* crta_l1_base
#define MY_X_ADDR 0xFFB00008u          // uint8_t my_x[NUM_NOCS]
#define MY_Y_ADDR 0xFFB00004u          // uint8_t my_y[NUM_NOCS]
#define NOC1_REGS_BASE 0xFFB30000u
#define NOC_NODE_ID_MASK 0x3Fu
#define NOC_ADDR_NODE_ID_BITS 6u
extern void eth_call_kernel(uint32_t entry, uint32_t gp, uint32_t sp);

// Cooperative-yield pointer an active-erisc app calls periodically to let the base fw run its
// housekeeping (tt-isa-documentation CallingIntoCustomerCode.md). We point it at eth_yield_entry (the ABI-preserving shim
// in crt0.S, which calls eth_yield_service) so routing keeps running while metal's app holds the core.
#define ETH_APP_YIELD_PTR_ADDR 0x9020
extern void eth_yield_entry(void);

// Legacy remote-queue the host (UMD) uses to reach a remote chip: it writes a command into this eth
// core's L1 and bumps the request write pointer; the base fw drains it. Layout per tile.cpp.
#define REQ_QUEUE_BASE 0x11080
#define REQ_ROUTING_QUEUE_BASE (REQ_QUEUE_BASE + 0x40)
#define REQ_WRPTR (REQ_QUEUE_BASE + 0x20)
#define REQ_RDPTR (REQ_QUEUE_BASE + 0x30)
#define RESP_QUEUE_BASE (REQ_QUEUE_BASE + 2 * 0xC0)
#define RESP_ROUTING_QUEUE_BASE (RESP_QUEUE_BASE + 0x40)
#define RESP_WRPTR (RESP_QUEUE_BASE + 0x20)
#define CMD_BUF_PTR_MASK 7u
#define CMD_BUF_SIZE_MASK 3u
#define CMD_WR_REQ 0x1u // single 32-bit write
#define CMD_RD_REQ 0x4u // single 32-bit read
#define CMD_RD_DATA 0x8u // response flag written back for a read
#define CMD_DATA_BLOCK 0x40u // payload is a byte block (data field is its size)
#define CMD_DATA_BLOCK_DRAM 0x10u // block source/dest is host DRAM
#define CMD_BROADCAST 0x80u // multicast the (host-DRAM) block to the tensix grid of every targeted chip
#define CMD_ORDERED 0x1000u // ordering hint; satisfied by our synchronous, in-order delivery (masked off before matching)
#define BROADCAST_HEADER_SIZE 32 // header prefixing the broadcast payload: which chips, rows and columns to write
// Broadcast header, eight words, as UMD's EthernetBroadcast builds them. Words 0-2 are the inverted rack/shelf
// selection (rack 0 / shelf 0 alone is {~1, ~0, ~0}); word 3 is the inverted chip mask, one bit per chip at 8 * x + y
// of its chip coordinate (chip (1,0) is ~(1 << 8)); word 4 holds the rows to exclude in bits 0-14 and the columns in
// 16-25, as NOC0 indices. With its bit 15 set they are translated indices in UMD's encoding (rows 0, 6, 1-5, 7-11 are
// translated y 16-27; columns 0, 5, 1-4, 6-9 translated x 16-25), applied after the chip's harvesting translation by
// multicasting in translated coordinates. That reading is inferred from UMD's encoding, not confirmed on silicon: it is
// the only one under which UMD's translated rectangles reach their targets on a harvested chip.
#define BCAST_HDR_CHIPS 12
#define BCAST_HDR_EXCL 16
#define BCAST_EXCL_ROWS(excl) ((excl) & 0x7FFFu)
#define BCAST_EXCL_COLS(excl) (((excl) >> 16) & 0x3FFu)
#define BCAST_EXCL_TRANSLATED (1u << 15)
#define TENSIX_ROW_MASK 0xFBEu // NOC0 rows 1-5 and 7-11
// NODE_INFO word the sim writes on each linked eth core: this chip's coordinate, x in bits 23:16, y in 31:24.
#define NODE_INFO_LOCAL_ADDR 0x1108
// Per-slot L1 block staging the host/fw use for CMD_DATA_BLOCK payloads.
#define ETH_ROUTING_DATA_BUFFER_ADDR 0x12000
#define MAX_L1_BLOCK_SIZE 1024
#define ROUTING_CMD_SRC_ADDR_TAG 28 // routing-cmd offset of the host-DRAM source tag

#define PCIE_COORD 0xC0u // tile P0
#define PCIE_HOST_WINDOW_BASE 0x800000000ull

// NOC0 command buffer 0: the eth core issues NOC transactions by programming these registers. On WH
// the target coordinate lives in the address' bits 47:36 and the sim applies coordinate translation.
#define NOC0_REGS_BASE 0xFFB20000u
#define NOC_TARG_ADDR_LO 0x0
#define NOC_TARG_ADDR_MID 0x4
#define NOC_RET_ADDR_LO 0xC
#define NOC_RET_ADDR_MID 0x10
#define NOC_CTRL 0x1C
#define NOC_AT_LEN_BE 0x20
#define NOC_CMD_CTRL 0x28
#define NOC_NODE_ID 0x2C
#define NOC_ROUTER_CFG_3 0x110 // harvested and non-tensix NOC0 rows
#define NOC_CTRL_WR_POSTED 0x2u // bit1 = write request (posted)
#define NOC_CTRL_RD_NONPOSTED 0x10u // bit4 = nonposted; read otherwise (bit1 clear)
#define NOC_CTRL_MCAST 0x122u // bit1 write | bit5 multicast | bit8 path-reserve (posted)
#define NOC_MAX_PACKET_SIZE 8192u  // max bytes per NOC transaction (WH)
#define RISCV_LOCAL_MEM_BASE 0xFFB00000u // targets at/above this are MMIO: NOC reads capped at 4 bytes

// Sim-only error channel (not silicon): a 4-byte write here aborts the sim, reporting the value as an
// error code (handled in e_tile_mmio_wr32). Lets the fw flag a condition it cannot handle, instead of
// the sim inspecting the remote queue and guessing the topology the fw would misroute.
#define ETH_FW_SIM_ERROR_ADDR 0xFFB12FF0u
#define ETH_ERR_UNROUTABLE 1u // remote-queue target chip not reachable in a single eth hop from this chip
#define ETH_ERR_BCAST_RACK_SHELF 2u // broadcast header selects something other than rack 0 / shelf 0 alone
#define ETH_ERR_BCAST_CHIP 3u // broadcast chip mask names no chip, or one neither this chip nor in BCAST_ROUTE_TABLE
#define ETH_ERR_BCAST_GRID 4u // broadcast includes a non-tensix row/column, tensix rows or columns that are not contiguous, or harvested translated rows
#define ETH_ERR_BCAST_NO_COORD 5u // broadcast posted on an eth core without a link, so it has no NODE_INFO coordinate
#define ETH_ERR_BCAST_SHORT 6u // broadcast block shorter than its 32-byte header

#define NCRISC_WR_CMD_BUF 0u
#define NCRISC_RD_CMD_BUF 1u
#define NCRISC_WR_REG_CMD_BUF 2u
#define NCRISC_AT_CMD_BUF 3u
#define NOC_CMD_BUF_STRIDE 0x400u  // per-cmd-buf register block stride
#define NOC_COORD_REG_OFFSET 4u    // x|y<<6 coordinate sits at bit 4 of the *_ADDR_MID register
#define MEM_NOC_ATOMIC_RET_VAL_ADDR 4u
// Static read control: NOC_CMD_RD | NOC_CMD_RESP_MARKED | NOC_CMD_VC_STATIC | NOC_CMD_STATIC_VC(1).
#define NOC_RD_CTRL_STATIC (NOC_CTRL_RD_NONPOSTED | (1u << 7) | (1u << 13))

// ETH_TXQ queue 0: move local L1 bytes to the link peer's L1 (eth_send_packet). 16-byte aligned.
#define ETH_TXQ_BASE 0xFFB90000u
#define ETH_TXQ_CMD 0x4
#define ETH_TXQ_TRANSFER_START_ADDR 0x14
#define ETH_TXQ_TRANSFER_SIZE_BYTES 0x18
#define ETH_TXQ_DEST_ADDR 0x1C
#define ETH_TXQ_CMD_START_DATA 2u

// Routing scratch in this core's L1 (16-byte aligned; only used under ETH_FW_FEATURE_ROUTING). Each
// core receives forwarded requests/acks from its link peer here and stages its own sends. The whole fw
// -- code (0x13000-0x15000), this scratch, and the stack (top ETH_FW_STACK_TOP=0x18000) -- lives in
// tt-metal's ROUTING_FW_RESERVED region (0x11000-0x18000), above UMD's tunnel queues/buffer at 0x11000.
#define SEND_SEQ_ADDR 0x15010 // sender: next link sequence number
#define LAST_RECV_SEQ_ADDR 0x15014 // receiver: last processed inbox sequence number
// route_my_peer() / route_my_index(), cached at boot: the sim writes ROUTE_TABLE once, before the fw runs.
#define MY_PEER_ADDR 0x15018
#define MY_INDEX_ADDR 0x1501C
#define REQ_INBOX_ADDR 0x15040 // peer -> me: forwarded remote-queue requests
#define RESP_INBOX_ADDR 0x15080 // peer -> me: acks / read responses
#define OUTBOX_ADDR 0x150C0 // me -> peer: staged header packet
#define NOC_STAGE_ADDR 0x15100 // receiver: single-word NOC source, alignment-matched to the target
// Max bytes staged in a block buffer per transfer -- bounds BLOCK_BUF / NOC_BLOCK_STAGE so the fw's code,
// scratch, and stack all fit in the 20KB above 0x13000. DRAM/block transfers chunk to this; larger
// requests are split into multiple chunks.
#define ETH_BLOCK_CHUNK 4096u
// A block write lands in the peer's BLOCK_BUF at (target & 15), a block read at (target & 63), so the receiver
// NOC-accesses the target in place.
#define BLOCK_BUF_ADDR 0x15500 // block payload staged for / landed from the link (holds an ETH_BLOCK_CHUNK)
#define NOC_BLOCK_STAGE_ADDR 0x16540 // block/broadcast NOC source realigned to the target, when the source is not
// A host broadcast payload follows a 32-byte header, so its fixed read/link slot is 32 mod 64. The ERISC
// that issues a multicast copies the payload to the NOC stage at the destination's mod-16 offset.
#define BCAST_READ_ADDR (BLOCK_BUF_ADDR + BROADCAST_HEADER_SIZE)
#define BCAST_CHUNK 2048u

#define ROUTING_FIRMWARE_STATE 0x104C
// Multi-hop relay. UMD round-robins each remote-queue command over ALL of an MMIO chip's active eth
// cores, so a command whose target chip is peered by a SIBLING eth core (not this one's link peer) is
// forwarded over the on-chip NOC to that egress core; the egress does the single eth hop and returns the
// reply. The sim writes ROUTE_TABLE (per active eth core): count, then {peer chip mesh coord, that core's
// NOC coord} per active local eth core -- used to find the egress core (or confirm I peer the target).
#define ROUTE_TABLE_ADDR 0x15140
// Broadcast forward table (count, then one mesh coord each): the distinct tunneled-remote peer chips this
// chip must forward an eth broadcast to. UMD posts a broadcast per MMIO group, so MMIO-sibling peers are
// hit by the host directly and excluded; only the eth-tunneled remotes need forwarding from here.
#define BCAST_ROUTE_TABLE_ADDR 0x15200
// Egress inbox: one request slot per potential ingress core (indexed by the ingress's route-table index).
#define RELAY_REQ_BASE 0x15280
#define RELAY_SLOT_SIZE 0x20
#define RELAY_LAST_SEQ_BASE 0x15480 // egress: per-ingress last-serviced seq (0 until first relay)
#define RELAY_RESP_ADDR 0x154C0     // ingress: reply slot the egress writes back {seq, data}
#define RELAY_SEND_SEQ_ADDR 0x154D0 // ingress: next relay sequence number (per ingress core)
#define RELAY_WAIT_ADDR 0x154D4     // ingress: 1 while a posted relay awaits its reply (non-blocking)
// Egress: nonzero once a sibling has posted to any slot; the egress clears it and scans its slots, keeping
// its idle poll short however many siblings it has.
#define RELAY_DOORBELL_ADDR 0x154E0
// Ingress landing buffer for a relayed block read. Distinct from BLOCK_BUF because the ingress keeps
// using BLOCK_BUF for its receiver/egress roles while the relay is in flight, and would clobber it.
#define RELAY_RESP_BLOCK_ADDR 0x17580
_Static_assert((BCAST_CHUNK & 63u) == 0, "broadcast chunks must preserve host and destination alignment");
_Static_assert(BCAST_READ_ADDR + BCAST_CHUNK <= NOC_BLOCK_STAGE_ADDR, "broadcast read and NOC stages overlap");
_Static_assert(NOC_BLOCK_STAGE_ADDR + 15u + BCAST_CHUNK <= RELAY_RESP_BLOCK_ADDR,
    "destination-aligned broadcast stage overlaps relay response buffer");
_Static_assert(BLOCK_BUF_ADDR % 64u == 0 && BLOCK_BUF_ADDR + 63u + ETH_BLOCK_CHUNK <= NOC_BLOCK_STAGE_ADDR,
    "target-aligned block buffer overlaps NOC stage");
_Static_assert(NOC_BLOCK_STAGE_ADDR + 15u + ETH_BLOCK_CHUNK <= RELAY_RESP_BLOCK_ADDR,
    "destination-aligned block stage overlaps relay response buffer");
// The stack grows down from ETH_FW_STACK_TOP (0x18000, rules.py) and needs under 300 bytes; keep 1 KiB.
_Static_assert(RELAY_RESP_BLOCK_ADDR + 63u + MAX_L1_BLOCK_SIZE <= 0x18000u - 1024u,
    "relay response buffer crowds the stack");
// Relay request slot (32 bytes). The whole slot lands in one NOC write, so the egress polls RLY_SEQ safely.
#define RLY_OP 4
#define RLY_SYS_LO 8
#define RLY_SYS_HI 12
#define RLY_SIZE 16
#define RLY_DATA 20
#define RLY_INGRESS 24 // ingress core's NOC coord (reply + block-buffer target)
#define RLY_BLOCK 28   // ingress L1 block-buffer addr (block-write source / block-read dest)
_Static_assert((NOC_STAGE_ADDR + 64u) <= ROUTE_TABLE_ADDR, "NOC stage overlaps the route table");
// The route tables and relay slots hold one entry per eth core.
#define ETH_CORES_PER_CHIP 16u // WH
_Static_assert((ROUTE_TABLE_ADDR + 4u + (ETH_CORES_PER_CHIP * 8u)) <= BCAST_ROUTE_TABLE_ADDR, "route table overlaps broadcast table");
_Static_assert((BCAST_ROUTE_TABLE_ADDR + 4u + (ETH_CORES_PER_CHIP * 4u)) <= RELAY_REQ_BASE, "broadcast table overlaps relay slots");
_Static_assert((RELAY_REQ_BASE + (ETH_CORES_PER_CHIP * RELAY_SLOT_SIZE)) <= RELAY_LAST_SEQ_BASE, "relay slots overlap their seqs");
_Static_assert((RELAY_LAST_SEQ_BASE + (ETH_CORES_PER_CHIP * 4u)) <= RELAY_RESP_ADDR, "relay seqs overlap the reply slot");
_Static_assert((RELAY_DOORBELL_ADDR + 4u) <= BLOCK_BUF_ADDR, "relay doorbell overlaps the block buffer");

// Link packet (32 bytes, 16-aligned). seq is nonzero and monotonically increasing per sender.
#define PKT_SEQ 0
#define PKT_OP 4
#define PKT_ADDR_LO 8 // ret_addr_lo = sys_addr[31:0]
#define PKT_ADDR_MID 12 // ret_addr_mid = sys_addr[47:32] (target coord + addr[35:32])
#define PKT_SIZE 16
#define PKT_DATA 20
#define PKT_BYTES 32
#define OP_WRITE 1u // single-word write; PKT_DATA carries the word
#define OP_READ 2u // single-word read
#define OP_ACK 3u // write/block-write done
#define OP_RESP 4u // single-word read done; PKT_DATA carries the read word
#define OP_BLOCK_WRITE 5u // block write; the block precedes this header at BLOCK_BUF
#define OP_BLOCK_READ 6u // block read; PKT_SIZE bytes wanted
#define OP_BLOCK_RESP 7u // block read done; the block precedes this header at BLOCK_BUF
#define OP_BROADCAST 8u // multicast the block (staged at BCAST_READ) to the tensix grid minus PKT_ADDR_MID (header word 4)
// Relay-internal ops (RLY_OP only, never sent as a link packet): the egress streams host DRAM itself.
#define OP_DRAM_WRITE 9u  // egress streams a host-DRAM block to its link peer's DRAM
#define OP_DRAM_READ 10u  // egress block-reads its link peer into the host window

// Copy `n` bytes (rounded up to a word) between eth L1 addresses; used to realign block payloads.
// not safe if dst is inside [src, src + n)
static void l1_copy(uint32_t dst, uint32_t src, uint32_t n) {
    for (uint32_t i = 0; i < n; i += 4) {
        PHYS_WR32(dst + i, PHYS_RD32(src + i));
    }
}
static inline uint32_t round16(uint32_t n) {
    return (n + 15u) & ~15u;
}

// Trigger the command programmed into NOC command buffer 0 and wait for the NIU to accept it
static void noc_trigger(void) {
    PHYS_WR32(NOC0_REGS_BASE + NOC_CMD_CTRL, 1);
    while (PHYS_RD32(NOC0_REGS_BASE + NOC_CMD_CTRL)) {
    }
}

// Issue a NOC unicast write of `size` bytes from local L1 `src` to the target encoded by
// (ret_lo, ret_mid) on this chip. `src` must satisfy (src & 15) == (ret_lo & 15).
static void noc_write(uint32_t ret_lo, uint32_t ret_mid, uint32_t src, uint32_t size) {
    uint32_t my_coord = PHYS_RD32(NOC0_REGS_BASE + NOC_NODE_ID) & 0xFFF; // physical coord (identity remap on NOC0)
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_LO, src);
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_MID, my_coord << 4); // src is my own L1 (< 4 GiB)
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_LO, ret_lo);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_MID, ret_mid);
    PHYS_WR32(NOC0_REGS_BASE + NOC_CTRL, NOC_CTRL_WR_POSTED);
    PHYS_WR32(NOC0_REGS_BASE + NOC_AT_LEN_BE, size);
    noc_trigger();
}

// Issue a NOC unicast read of `size` bytes from the target encoded by (src_lo, src_mid) on this chip
// into local L1 `dst`. `dst` must satisfy (dst & 63) == (src_lo & 63) to match every target's alignment.
static void noc_read(uint32_t src_lo, uint32_t src_mid, uint32_t dst, uint32_t size) {
    uint32_t my_coord = PHYS_RD32(NOC0_REGS_BASE + NOC_NODE_ID) & 0xFFF;
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_LO, src_lo);
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_MID, src_mid);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_LO, dst);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_MID, my_coord << 4); // dst is my own L1 (< 4 GiB)
    PHYS_WR32(NOC0_REGS_BASE + NOC_CTRL, NOC_CTRL_RD_NONPOSTED);
    PHYS_WR32(NOC0_REGS_BASE + NOC_AT_LEN_BE, size);
    noc_trigger();
}

// Issue a NOC multicast write of `size` bytes from local L1 `src` to L1 offset `dst` on every tensix in
// the rectangle [start_coord, end_coord] on this chip. `src` must satisfy (src & 15) == (dst & 15).
static void noc_multicast(uint32_t dst, uint32_t start_coord, uint32_t end_coord, uint32_t src, uint32_t size) {
    uint32_t my_coord = PHYS_RD32(NOC0_REGS_BASE + NOC_NODE_ID) & 0xFFF;
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_LO, src);
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_MID, my_coord << 4);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_LO, dst);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_MID, ((start_coord << 12) | end_coord) << 4); // targ rectangle
    PHYS_WR32(NOC0_REGS_BASE + NOC_CTRL, NOC_CTRL_MCAST);
    PHYS_WR32(NOC0_REGS_BASE + NOC_AT_LEN_BE, size);
    noc_trigger();
}

// Forward `size` bytes staged at local `src` to the link peer's L1 at `dst`.
static void eth_send(uint32_t dst, uint32_t src, uint32_t size) {
    PHYS_WR32(ETH_TXQ_BASE + ETH_TXQ_TRANSFER_START_ADDR, src);
    PHYS_WR32(ETH_TXQ_BASE + ETH_TXQ_TRANSFER_SIZE_BYTES, size);
    PHYS_WR32(ETH_TXQ_BASE + ETH_TXQ_DEST_ADDR, dst);
    PHYS_WR32(ETH_TXQ_BASE + ETH_TXQ_CMD, ETH_TXQ_CMD_START_DATA);
}

// Address of the `size` bytes at `src` with the alignment of `addr` mod 16, as a NOC write to `addr` needs:
// `src` itself if it already matches, else a copy in the NOC stage.
static uint32_t realign16(uint32_t src, uint32_t addr, uint32_t size) {
    if (!((src ^ addr) & 15u)) {
        return src;
    }
    l1_copy(NOC_BLOCK_STAGE_ADDR + (addr & 15u), src, size);
    return NOC_BLOCK_STAGE_ADDR + (addr & 15u);
}

// Ship the `size` bytes at local `src` to the link peer's BLOCK_BUF + (target & 15).
static void eth_send_block(uint32_t src, uint32_t target, uint32_t size) {
    src = realign16(src, target, size);
    eth_send(BLOCK_BUF_ADDR, src & ~15u, round16((src & 15u) + size));
}

// --- Multi-hop relay: route a command to the local eth core that peers its target chip (see ROUTE_TABLE) ---
static uint32_t my_noc_coord(void) {
    return PHYS_RD32(NOC0_REGS_BASE + NOC_NODE_ID) & 0xFFF;
}

static inline bool routing_enabled(void) {
    return PHYS_RD32(ROUTING_FIRMWARE_STATE) == 0;
}

// Find this eth core's own route-table entry: the mesh coord of the chip its link peers (0xFFFFFFFF if
// none), and its index -- also its request-slot index on any egress core.
static void route_cache_init(void) {
    uint32_t my = my_noc_coord();
    uint32_t n = PHYS_RD32(ROUTE_TABLE_ADDR);
    PHYS_WR32(MY_PEER_ADDR, 0xFFFFFFFF);
    PHYS_WR32(MY_INDEX_ADDR, 0);
    for (uint32_t i = 0; i < n; i++) {
        if (PHYS_RD32(ROUTE_TABLE_ADDR + 4 + 8 * i + 4) == my) {
            PHYS_WR32(MY_PEER_ADDR, PHYS_RD32(ROUTE_TABLE_ADDR + 4 + 8 * i));
            PHYS_WR32(MY_INDEX_ADDR, i);
            return;
        }
    }
}

static uint32_t route_my_peer(void) {
    return PHYS_RD32(MY_PEER_ADDR);
}
static uint32_t route_my_index(void) {
    return PHYS_RD32(MY_INDEX_ADDR);
}

// NOC coord of the local eth core that link-peers chip `tc`, or 0xFFFFFFFF if none is on this chip.
static uint32_t route_egress(uint32_t tc) {
    uint32_t n = PHYS_RD32(ROUTE_TABLE_ADDR);
    for (uint32_t i = 0; i < n; i++) {
        if (PHYS_RD32(ROUTE_TABLE_ADDR + 4 + 8 * i) == tc) {
            return PHYS_RD32(ROUTE_TABLE_ADDR + 4 + 8 * i + 4);
        }
    }
    return 0xFFFFFFFF;
}

// Report an unhandled condition to the sim: writing ETH_FW_SIM_ERROR_ADDR aborts the sim with `code`.
[[noreturn]] static void sim_error(uint32_t code) {
    PHYS_WR32(ETH_FW_SIM_ERROR_ADDR, code);
    while (1) {
    }
}

// Intra-chip NOC copy to/from another eth core `coord`'s L1 (src/dst must be alignment-matched per noc_*).
static void noc_put(uint32_t coord, uint32_t dst, uint32_t src, uint32_t size) {
    noc_write(dst, coord << 4, src, size);
}
static void noc_get(uint32_t coord, uint32_t src, uint32_t dst, uint32_t size) {
    noc_read(src, coord << 4, dst, size);
}

// Translated range (first | last << 6) of the tensix rows or columns set in `incl`, taken in bit order from bit 1 up to
// `end` without the non-tensix bit `gap` (row 6 or column 5); 0 if there are none. The non-tensix bits 0 and `gap` must
// be clear and the included ones one contiguous run.
static uint32_t bcast_span(uint32_t incl, uint32_t gap, uint32_t end) {
    uint32_t first = 0;
    uint32_t last = 0;
    uint32_t n = 0;
    for (uint32_t v = 1, t = 18; v < end; v++) {
        if (v == gap) {
            continue;
        }
        if (incl & (1u << v)) {
            first = first ? first : t;
            last = t;
            n++;
        }
        t++;
    }
    if ((incl & (1u | (1u << gap))) || (n && (n != ((last - first) + 1)))) {
        sim_error(ETH_ERR_BCAST_GRID);
    }
    return n ? (first | (last << 6)) : 0;
}

// Multicast `size` bytes at local `src` to L1 `dst` on this chip's tensix cores outside the excluded rows and
// columns of `excl`: one multicast (none if every row or column is excluded) over the included rows and
// the included columns. The multicast skips row 6, column 5 and the harvested rows via router_cfg.
static void bcast_multicast(uint32_t dst, uint32_t excl, uint32_t src, uint32_t size) {
    uint32_t x = bcast_span(~BCAST_EXCL_COLS(excl), 5, 10);
    uint32_t y = bcast_span(~BCAST_EXCL_ROWS(excl), 6, 12);
    uint32_t x0 = x & 63;
    uint32_t x1 = x >> 6;
    uint32_t y0 = y & 63;
    uint32_t y1 = y >> 6;
    if (excl & BCAST_EXCL_TRANSLATED) {
        uint32_t rows = y ? ((2u << y1) - (1u << y0)) : 0; // translated rows y0-y1
        uint32_t end = 1u << 28; // translated rows past the active ones lead to harvested rows
        for (uint32_t h = PHYS_RD32(NOC0_REGS_BASE + NOC_ROUTER_CFG_3) & TENSIX_ROW_MASK; h; h &= (h - 1)) {
            end >>= 1;
        }
        if (rows >= end) {
            sim_error(ETH_ERR_BCAST_GRID);
        }
    } else {
        // Tensix column t of a span is NOC0 column t - 17, or t - 16 past column 5; rows likewise past row 6.
        x0 -= (x0 > 21) ? 16 : 17;
        x1 -= (x1 > 21) ? 16 : 17;
        y0 -= (y0 > 22) ? 16 : 17;
        y1 -= (y1 > 22) ? 16 : 17;
    }
    if (x && y) {
        noc_multicast(dst, x0 | (y0 << 6), x1 | (y1 << 6), src, size);
    }
}

// Bit of chip coordinate `coord` (x | y << 6) in the broadcast chip mask, 0 if the mask cannot name it.
static uint32_t bcast_chip_bit(uint32_t coord) {
    uint32_t id = (8 * (coord & 0x3F)) + ((coord >> 6) & 0x3F);
    return (id < 32) ? (1u << id) : 0;
}

// Stream the host-DRAM broadcast payload (past its 32-byte header) in chunks, multicasting each to this chip's
// tensix grid minus the exclusions `excl`. `tag` is the host-window offset of the block; `sys_lo` the L1 dest.
static void bcast_to_grid(uint32_t sys_lo, uint32_t tag, uint32_t payload, uint32_t excl) {
    for (uint32_t done = 0; done < payload; done += BCAST_CHUNK) {
        uint32_t chunk = payload - done < BCAST_CHUNK ? payload - done : BCAST_CHUNK;
        uint64_t src = PCIE_HOST_WINDOW_BASE + tag + BROADCAST_HEADER_SIZE + done;
        noc_read((uint32_t)src, (PCIE_COORD << 4) | (uint32_t)((src >> 32) & 0xF), BCAST_READ_ADDR, chunk);
        uint32_t stage = realign16(BCAST_READ_ADDR, sys_lo, chunk);
        bcast_multicast(sys_lo + done, excl, stage, chunk);
    }
}

// Stream the same payload and forward each chunk to this core's link peer (OP_BROADCAST) for its own local
// multicast minus `excl`, waiting for the peer's ack per chunk. Used by the core that link-peers the target remote chip.
static void bcast_to_peer(uint32_t sys_lo, uint32_t tag, uint32_t payload, uint32_t excl, uint32_t *send_seq) {
    for (uint32_t done = 0; done < payload; done += BCAST_CHUNK) {
        uint32_t chunk = payload - done < BCAST_CHUNK ? payload - done : BCAST_CHUNK;
        uint64_t src = PCIE_HOST_WINDOW_BASE + tag + BROADCAST_HEADER_SIZE + done;
        noc_read((uint32_t)src, (PCIE_COORD << 4) | (uint32_t)((src >> 32) & 0xF), BCAST_READ_ADDR, chunk);
        uint32_t seq = ++(*send_seq);
        eth_send(BCAST_READ_ADDR, BCAST_READ_ADDR, round16(chunk));
        PHYS_WR32(OUTBOX_ADDR + PKT_SEQ, seq);
        PHYS_WR32(OUTBOX_ADDR + PKT_OP, OP_BROADCAST);
        PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_LO, sys_lo + done);
        PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_MID, excl);
        PHYS_WR32(OUTBOX_ADDR + PKT_SIZE, chunk);
        eth_send(REQ_INBOX_ADDR, OUTBOX_ADDR, PKT_BYTES);
        while (PHYS_RD32(RESP_INBOX_ADDR + PKT_SEQ) != seq) {
        }
    }
}

// DRAM-block write forward: stream the block from the host window in NOC-sized chunks and forward each as
// a block write to this core's link peer, blocking on its ack per chunk. Used by the core that peers the target.
static void dram_write_to_peer(uint32_t sys_lo, uint32_t sys_hi, uint32_t tag, uint32_t size, uint32_t *send_seq) {
    for (uint32_t done = 0; done < size; done += ETH_BLOCK_CHUNK) {
        uint32_t chunk = size - done < ETH_BLOCK_CHUNK ? size - done : ETH_BLOCK_CHUNK;
        uint64_t src = PCIE_HOST_WINDOW_BASE + tag + done;
        uint32_t buf = BLOCK_BUF_ADDR + ((uint32_t)src & 63u);
        noc_read((uint32_t)src, (PCIE_COORD << 4) | (uint32_t)((src >> 32) & 0xF), buf, chunk);
        uint32_t seq = ++(*send_seq);
        eth_send_block(buf, sys_lo + done, chunk);
        PHYS_WR32(OUTBOX_ADDR + PKT_SEQ, seq);
        PHYS_WR32(OUTBOX_ADDR + PKT_OP, OP_BLOCK_WRITE);
        PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_LO, sys_lo + done); // target advances per chunk (no 4 GiB carry expected)
        PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_MID, sys_hi & 0xFFFF);
        PHYS_WR32(OUTBOX_ADDR + PKT_SIZE, chunk);
        eth_send(REQ_INBOX_ADDR, OUTBOX_ADDR, PKT_BYTES);
        while (PHYS_RD32(RESP_INBOX_ADDR + PKT_SEQ) != seq) {
        }
    }
}

// DRAM-block read forward: block-read this core's link peer in NOC-sized chunks, pushing each landed chunk
// to the host window. Used by the core that peers the target.
static void dram_read_to_host(uint32_t sys_lo, uint32_t sys_hi, uint32_t tag, uint32_t size, uint32_t *send_seq) {
    for (uint32_t done = 0; done < size; done += ETH_BLOCK_CHUNK) {
        uint32_t chunk = size - done < ETH_BLOCK_CHUNK ? size - done : ETH_BLOCK_CHUNK;
        uint32_t seq = ++(*send_seq);
        PHYS_WR32(OUTBOX_ADDR + PKT_SEQ, seq);
        PHYS_WR32(OUTBOX_ADDR + PKT_OP, OP_BLOCK_READ);
        PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_LO, sys_lo + done);
        PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_MID, sys_hi & 0xFFFF);
        PHYS_WR32(OUTBOX_ADDR + PKT_SIZE, chunk);
        eth_send(REQ_INBOX_ADDR, OUTBOX_ADDR, PKT_BYTES);
        while (PHYS_RD32(RESP_INBOX_ADDR + PKT_SEQ) != seq) {
        }
        uint64_t dst = PCIE_HOST_WINDOW_BASE + tag + done;
        uint32_t buf = realign16(BLOCK_BUF_ADDR + ((sys_lo + done) & 63u), (uint32_t)dst, chunk);
        noc_write((uint32_t)dst, (PCIE_COORD << 4) | (uint32_t)((dst >> 32) & 0xF), buf, chunk);
    }
}

// Do one single-hop remote access to this core's link peer and wait for the reply. For OP_BLOCK_WRITE the
// block must be staged at `block_src` (shipped to the peer's BLOCK_BUF ahead of the header); for
// OP_BLOCK_READ the block lands at BLOCK_BUF + (sys_lo & 63). Returns the read word for OP_READ.
static uint32_t single_hop(uint32_t op, uint32_t sys_lo, uint32_t sys_hi, uint32_t size, uint32_t data,
                           uint32_t block_src, uint32_t *send_seq) {
    uint32_t seq = ++(*send_seq);
    if (op == OP_BLOCK_WRITE) {
        eth_send_block(block_src, sys_lo, size);
    }
    PHYS_WR32(OUTBOX_ADDR + PKT_SEQ, seq);
    PHYS_WR32(OUTBOX_ADDR + PKT_OP, op);
    PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_LO, sys_lo);
    PHYS_WR32(OUTBOX_ADDR + PKT_ADDR_MID, sys_hi & 0xFFFF);
    PHYS_WR32(OUTBOX_ADDR + PKT_SIZE, size);
    PHYS_WR32(OUTBOX_ADDR + PKT_DATA, data);
    eth_send(REQ_INBOX_ADDR, OUTBOX_ADDR, PKT_BYTES);
    while (PHYS_RD32(RESP_INBOX_ADDR + PKT_SEQ) != seq) {
    }
    return PHYS_RD32(RESP_INBOX_ADDR + PKT_DATA);
}

// Ingress role: post a relay to sibling egress core `egress` (which peers the target chip) and return
// WITHOUT waiting. The egress does the single eth hop and writes the reply back into our RELAY_RESP; the
// ingress collects it on a later eth_service tick (see service_request_queue). Not spinning here is what
// lets the egress/receiver roles keep running, so two siblings relaying through each other can't deadlock.
// `ingress_block` is the buffer the egress uses: the block-write source, or the block-read landing buffer.
static void relay_post(uint32_t egress, uint32_t op, uint32_t sys_lo, uint32_t sys_hi, uint32_t size,
                       uint32_t data, uint32_t ingress_block) {
    uint32_t seq = PHYS_RD32(RELAY_SEND_SEQ_ADDR) + 1;
    PHYS_WR32(RELAY_SEND_SEQ_ADDR, seq);
    PHYS_WR32(OUTBOX_ADDR + PKT_SEQ, seq); // RLY_SEQ == PKT_SEQ == 0
    PHYS_WR32(OUTBOX_ADDR + RLY_OP, op);
    PHYS_WR32(OUTBOX_ADDR + RLY_SYS_LO, sys_lo);
    PHYS_WR32(OUTBOX_ADDR + RLY_SYS_HI, sys_hi);
    PHYS_WR32(OUTBOX_ADDR + RLY_SIZE, size);
    PHYS_WR32(OUTBOX_ADDR + RLY_DATA, data);
    PHYS_WR32(OUTBOX_ADDR + RLY_INGRESS, my_noc_coord());
    PHYS_WR32(OUTBOX_ADDR + RLY_BLOCK, ingress_block);
    noc_put(egress, RELAY_REQ_BASE + route_my_index() * RELAY_SLOT_SIZE, OUTBOX_ADDR, RELAY_SLOT_SIZE);
    PHYS_WR32(OUTBOX_ADDR + RELAY_SLOT_SIZE, 1);
    noc_put(egress, RELAY_DOORBELL_ADDR, OUTBOX_ADDR + RELAY_SLOT_SIZE, 4); // lands after the slot write
}

// Post a relay and block until the egress replies. Only the broadcast fan-out uses this: a broadcast is
// single-in-flight per MMIO group and already blocks in bcast_to_peer, so waiting on a sibling here cannot
// form the two-siblings-relaying-through-each-other cycle that the single/block path stays non-blocking to
// avoid. (RELAY_WAIT is untouched, so it never collides with the non-blocking single/block relay state.)
static void relay_wait(uint32_t egress, uint32_t op, uint32_t sys_lo, uint32_t sys_hi, uint32_t size,
                       uint32_t data, uint32_t ingress_block) {
    relay_post(egress, op, sys_lo, sys_hi, size, data, ingress_block);
    while (PHYS_RD32(RELAY_RESP_ADDR) != PHYS_RD32(RELAY_SEND_SEQ_ADDR)) {
    }
}

// Egress role: service the new relay request sibling `i` forwarded to us (we peer its target chip): do the
// single hop to our peer and write the reply back into the ingress core's RELAY_RESP.
static __attribute__((noinline)) void service_relay(uint32_t i, uint32_t *send_seq) {
    uint32_t slot = RELAY_REQ_BASE + i * RELAY_SLOT_SIZE;
    uint32_t seq = PHYS_RD32(slot + PKT_SEQ);
    uint32_t op = PHYS_RD32(slot + RLY_OP);
    uint32_t size = PHYS_RD32(slot + RLY_SIZE);
    uint32_t ingress = PHYS_RD32(slot + RLY_INGRESS);
    uint32_t ingress_block = PHYS_RD32(slot + RLY_BLOCK);
    uint32_t sys_lo = PHYS_RD32(slot + RLY_SYS_LO);
    uint32_t reply = 0;
    if (op == OP_BROADCAST) {
        // A sibling forwarded a broadcast whose target remote we link-peer: forward it to our peer
        // (RLY_DATA holds the host block tag, RLY_SYS_LO the per-tensix L1 dest, RLY_SIZE the payload).
        bcast_to_peer(sys_lo, PHYS_RD32(slot + RLY_DATA), size, PHYS_RD32(slot + RLY_SYS_HI), send_seq);
    } else if (op == OP_DRAM_WRITE) {
        // A sibling forwarded a DRAM-block write whose target we link-peer (RLY_DATA holds the host tag).
        dram_write_to_peer(sys_lo, PHYS_RD32(slot + RLY_SYS_HI), PHYS_RD32(slot + RLY_DATA), size, send_seq);
    } else if (op == OP_DRAM_READ) {
        dram_read_to_host(sys_lo, PHYS_RD32(slot + RLY_SYS_HI), PHYS_RD32(slot + RLY_DATA), size, send_seq);
    } else {
        if (op == OP_BLOCK_WRITE) {
            noc_get(ingress, ingress_block, BLOCK_BUF_ADDR, round16(size)); // fetch the block to ship
        }
        reply = single_hop(op, sys_lo, PHYS_RD32(slot + RLY_SYS_HI), size, PHYS_RD32(slot + RLY_DATA),
                           BLOCK_BUF_ADDR, send_seq);
        if (op == OP_BLOCK_READ) { // deposit into ingress's relay buffer, at the same target alignment
            noc_put(ingress, ingress_block + (sys_lo & 63u), BLOCK_BUF_ADDR + (sys_lo & 63u), size);
        }
    }
    PHYS_WR32(RELAY_LAST_SEQ_BASE + 4 * i, seq);
    PHYS_WR32(OUTBOX_ADDR + 0, seq);
    PHYS_WR32(OUTBOX_ADDR + 4, reply);
    noc_put(ingress, RELAY_RESP_ADDR, OUTBOX_ADDR, 8);
}

// Receiver role: the peer forwarded a new request; perform the local NOC access and reply.
static __attribute__((noinline)) void service_inbox(void) {
    uint32_t seq = PHYS_RD32(REQ_INBOX_ADDR + PKT_SEQ);
    uint32_t op = PHYS_RD32(REQ_INBOX_ADDR + PKT_OP);
    uint32_t addr_lo = PHYS_RD32(REQ_INBOX_ADDR + PKT_ADDR_LO);
    uint32_t addr_mid = PHYS_RD32(REQ_INBOX_ADDR + PKT_ADDR_MID);
    uint32_t size = PHYS_RD32(REQ_INBOX_ADDR + PKT_SIZE);
    uint32_t off = addr_lo & 63u; // NOC needs (staging & 63) == (target & 63) for L1/DRAM/MMIO
    uint32_t reply_op = OP_ACK;
    uint32_t reply_data = 0;
    if (op == OP_WRITE) {
        PHYS_WR32(NOC_STAGE_ADDR + off, PHYS_RD32(REQ_INBOX_ADDR + PKT_DATA));
        noc_write(addr_lo, addr_mid, NOC_STAGE_ADDR + off, size);
    } else if (op == OP_READ) {
        noc_read(addr_lo, addr_mid, NOC_STAGE_ADDR + off, size);
        reply_data = PHYS_RD32(NOC_STAGE_ADDR + off);
        reply_op = OP_RESP;
    } else if (op == OP_BLOCK_WRITE) {
        noc_write(addr_lo, addr_mid, BLOCK_BUF_ADDR + (addr_lo & 15u), size); // the block preceded this header
    } else if (op == OP_BLOCK_READ) {
        // NOC-read the block, then send it back ahead of the response header. Reads from an MMIO
        // target (e.g. ARC/eth regs) are capped at 4 bytes per NOC transaction, so chunk them.
        uint32_t mmio = (addr_mid & 0xF) || (addr_lo >= RISCV_LOCAL_MEM_BASE);
        uint32_t chunk_max = mmio ? 4u : ETH_BLOCK_CHUNK;
        for (uint32_t done = 0; done < size; done += chunk_max) {
            uint32_t chunk = size - done < chunk_max ? size - done : chunk_max;
            noc_read(addr_lo + done, addr_mid, BLOCK_BUF_ADDR + off + done, chunk);
        }
        eth_send(BLOCK_BUF_ADDR, BLOCK_BUF_ADDR, round16(off + size));
        reply_op = OP_BLOCK_RESP;
    } else if (op == OP_BROADCAST) {
        // The block preceded this header at BCAST_READ; PKT_ADDR_MID holds the row/column exclusions.
        bcast_multicast(addr_lo, addr_mid, realign16(BCAST_READ_ADDR, addr_lo, size), size);
    }
    PHYS_WR32(LAST_RECV_SEQ_ADDR, seq);
    PHYS_WR32(OUTBOX_ADDR + PKT_SEQ, seq);
    PHYS_WR32(OUTBOX_ADDR + PKT_OP, reply_op);
    PHYS_WR32(OUTBOX_ADDR + PKT_DATA, reply_data);
    eth_send(RESP_INBOX_ADDR, OUTBOX_ADDR, PKT_BYTES);
}

// Finish a single/L1-block command: signal write completion or fill the host response queue. `block_src`
// is where a block-read result landed -- in BLOCK_BUF for a direct hop, RELAY_RESP_BLOCK_ADDR for a relay.
static void complete_single(uint32_t is_read, uint32_t is_block, uint32_t size, uint32_t reply, uint32_t block_src) {
    if (!is_read) {
        uint32_t wr_req = PHYS_RD32(REQ_QUEUE_BASE + 0);
        PHYS_WR32(REQ_QUEUE_BASE + 0, wr_req + 1); // host polls these for write completion
        PHYS_WR32(REQ_QUEUE_BASE + 4, wr_req + 1);
    } else {
        uint32_t resp_wrptr = PHYS_RD32(RESP_WRPTR) & CMD_BUF_PTR_MASK;
        uint32_t resp_id = resp_wrptr & CMD_BUF_SIZE_MASK;
        uint32_t resp_addr = RESP_ROUTING_QUEUE_BASE + 32 * resp_id;
        if (is_block) {
            l1_copy(ETH_ROUTING_DATA_BUFFER_ADDR + resp_id * MAX_L1_BLOCK_SIZE, block_src, size);
            PHYS_WR32(resp_addr + 12, CMD_DATA_BLOCK | CMD_RD_DATA);
        } else {
            PHYS_WR32(resp_addr + 8, reply); // read result for the host
            PHYS_WR32(resp_addr + 12, CMD_RD_DATA);
        }
        PHYS_WR32(RESP_WRPTR, (resp_wrptr + 1) & CMD_BUF_PTR_MASK);
    }
}

// Sender role: drain the host request queue, forwarding each command to the link peer and waiting for
// its reply before signalling completion / filling the response queue. Handles single-word, L1-block,
// DRAM-block reads/writes, plus broadcast. A command that must be relayed through a sibling egress core
// is non-blocking: it is posted once and this function returns, resuming from the same queue slot on a
// later tick once the reply arrives, so the egress/receiver roles keep running in between.
static __attribute__((noinline)) void service_request_queue(uint32_t *send_seq) {
    if (PHYS_RD32(RELAY_WAIT_ADDR) && PHYS_RD32(RELAY_RESP_ADDR) != PHYS_RD32(RELAY_SEND_SEQ_ADDR)) {
        return; // the relay posted for the head command hasn't replied; skip re-decoding and routing it
    }
    uint32_t wrptr = PHYS_RD32(REQ_WRPTR) & CMD_BUF_PTR_MASK;
    while ((PHYS_RD32(REQ_RDPTR) & CMD_BUF_PTR_MASK) != wrptr) {
        uint32_t rdptr = PHYS_RD32(REQ_RDPTR) & CMD_BUF_PTR_MASK;
        uint32_t cmd_id = rdptr & CMD_BUF_SIZE_MASK;
        uint32_t cmd_addr = REQ_ROUTING_QUEUE_BASE + 32 * cmd_id;
        uint32_t sys_lo = PHYS_RD32(cmd_addr + 0);
        uint32_t sys_hi = PHYS_RD32(cmd_addr + 4);
        uint32_t data = PHYS_RD32(cmd_addr + 8);
        uint32_t flags = PHYS_RD32(cmd_addr + 12) & ~CMD_ORDERED; // ORDERED is a no-op for us; match the rest
        uint32_t tc = (sys_hi >> 16) & 0xFFF;
        uint32_t tc_egress_route = 0; // the egress is only needed to post a relay (a waiting one was checked then)
        if (!(flags & CMD_BROADCAST) && tc != route_my_peer() && !PHYS_RD32(RELAY_WAIT_ADDR)) {
            tc_egress_route = route_egress(tc);
            if (tc_egress_route == 0xFFFFFFFF) {
                sim_error(ETH_ERR_UNROUTABLE);
            }
        }
        if (flags == CMD_WR_REQ || flags == CMD_RD_REQ ||
            flags == (CMD_WR_REQ | CMD_DATA_BLOCK) || flags == (CMD_RD_REQ | CMD_DATA_BLOCK)) {
            uint32_t is_block = flags & CMD_DATA_BLOCK;
            uint32_t is_read = flags & CMD_RD_REQ;
            uint32_t size = is_block ? data : 4;
            uint32_t op = is_block ? (is_read ? OP_BLOCK_READ : OP_BLOCK_WRITE) : (is_read ? OP_READ : OP_WRITE);
            if (tc == route_my_peer()) { // I link-peer the target: do the single eth hop (blocking on my peer)
                uint32_t block_buf = ETH_ROUTING_DATA_BUFFER_ADDR + cmd_id * MAX_L1_BLOCK_SIZE;
                uint32_t reply = single_hop(op, sys_lo, sys_hi, size, data, block_buf, send_seq);
                complete_single(is_read, is_block, size, reply, BLOCK_BUF_ADDR + (sys_lo & 63u));
            } else if (!PHYS_RD32(RELAY_WAIT_ADDR)) { // forward to the sibling egress; collect the reply later
                uint32_t ingress_block = is_read ? RELAY_RESP_BLOCK_ADDR
                                                 : ETH_ROUTING_DATA_BUFFER_ADDR + cmd_id * MAX_L1_BLOCK_SIZE;
                relay_post(tc_egress_route, op, sys_lo, sys_hi, size, data, ingress_block);
                PHYS_WR32(RELAY_WAIT_ADDR, 1);
                return; // yield so the egress/receiver roles run; resume this slot on a later tick
            } else { // reply is in: RELAY_RESP holds the read word, a block read landed in RELAY_RESP_BLOCK
                PHYS_WR32(RELAY_WAIT_ADDR, 0);
                complete_single(is_read, is_block, size, PHYS_RD32(RELAY_RESP_ADDR + 4),
                                RELAY_RESP_BLOCK_ADDR + (sys_lo & 63u));
            }
        } else if (flags == (CMD_WR_REQ | CMD_DATA_BLOCK | CMD_DATA_BLOCK_DRAM)) {
            // DRAM-source block write: stream the host-window block to the target's DRAM, directly if this
            // core link-peers the target chip, else via the sibling egress core that does. A relayed
            // transfer is posted once and collected on a later tick (as the single/L1-block path), so the
            // whole multi-chunk DRAM transfer never parks this core's egress/receiver roles. The egress
            // streams the block itself (it reads the host window), so no ingress block buffer is passed.
            uint32_t size = data;
            uint32_t tag = PHYS_RD32(cmd_addr + ROUTING_CMD_SRC_ADDR_TAG);
            if (tc != route_my_peer()) {
                if (!PHYS_RD32(RELAY_WAIT_ADDR)) {
                    relay_post(tc_egress_route, OP_DRAM_WRITE, sys_lo, sys_hi, size, tag, 0);
                    PHYS_WR32(RELAY_WAIT_ADDR, 1);
                    return; // yield so the egress/receiver roles run; resume this slot on a later tick
                }
                PHYS_WR32(RELAY_WAIT_ADDR, 0);
            } else {
                dram_write_to_peer(sys_lo, sys_hi, tag, size, send_seq);
            }
            uint32_t wr_req = PHYS_RD32(REQ_QUEUE_BASE + 0);
            PHYS_WR32(REQ_QUEUE_BASE + 0, wr_req + 1); // host polls these for write completion
            PHYS_WR32(REQ_QUEUE_BASE + 4, wr_req + 1);
        } else if (flags == (CMD_RD_REQ | CMD_DATA_BLOCK | CMD_DATA_BLOCK_DRAM)) {
            // DRAM-dest block read: read the target into the host window, directly if this core link-peers
            // the target chip, else via the sibling egress core that does (non-blocking, as the write above).
            uint32_t size = data;
            uint32_t tag = PHYS_RD32(cmd_addr + ROUTING_CMD_SRC_ADDR_TAG);
            if (tc != route_my_peer()) {
                if (!PHYS_RD32(RELAY_WAIT_ADDR)) {
                    relay_post(tc_egress_route, OP_DRAM_READ, sys_lo, sys_hi, size, tag, 0);
                    PHYS_WR32(RELAY_WAIT_ADDR, 1);
                    return; // yield so the egress/receiver roles run; resume this slot on a later tick
                }
                PHYS_WR32(RELAY_WAIT_ADDR, 0);
            } else {
                dram_read_to_host(sys_lo, sys_hi, tag, size, send_seq);
            }
            uint32_t resp_wrptr = PHYS_RD32(RESP_WRPTR) & CMD_BUF_PTR_MASK;
            uint32_t resp_id = resp_wrptr & CMD_BUF_SIZE_MASK;
            uint32_t resp_addr = RESP_ROUTING_QUEUE_BASE + 32 * resp_id;
            PHYS_WR32(resp_addr + 12, CMD_DATA_BLOCK | CMD_DATA_BLOCK_DRAM | CMD_RD_DATA);
            PHYS_WR32(RESP_WRPTR, (resp_wrptr + 1) & CMD_BUF_PTR_MASK);
        } else if (flags == (CMD_WR_REQ | CMD_DATA_BLOCK | CMD_DATA_BLOCK_DRAM | CMD_BROADCAST)) {
            // Eth broadcast: the host-DRAM block is a 32-byte header (see BROADCAST_HEADER_SIZE) followed by the
            // payload. Multicast it to this chip's grid if the chip mask names this chip, and forward it to each
            // tunneled-remote peer chip in BCAST_ROUTE_TABLE that the mask names, so it multicasts to its own grid --
            // directly if this core link-peers that chip, else via the sibling egress core that does. Every
            // multicast skips the header's excluded rows and columns. Header forms we don't model are refused
            // before anything is written, except translated rows past the active ones, which only the multicasting
            // chip refuses.
            if (data < BROADCAST_HEADER_SIZE) {
                sim_error(ETH_ERR_BCAST_SHORT);
            }
            uint32_t payload = data - BROADCAST_HEADER_SIZE;
            uint32_t tag = PHYS_RD32(cmd_addr + ROUTING_CMD_SRC_ADDR_TAG);
            uint64_t hdr_src = PCIE_HOST_WINDOW_BASE + tag;
            uint32_t hdr = BLOCK_BUF_ADDR + (tag & 63u);
            noc_read((uint32_t)hdr_src, (PCIE_COORD << 4) | (uint32_t)((hdr_src >> 32) & 0xF), hdr, BROADCAST_HEADER_SIZE);
            if ((PHYS_RD32(hdr) != ~1u) || (PHYS_RD32(hdr + 4) != ~0u) || (PHYS_RD32(hdr + 8) != ~0u)) {
                sim_error(ETH_ERR_BCAST_RACK_SHELF);
            }
            uint32_t chips = ~PHYS_RD32(hdr + BCAST_HDR_CHIPS);
            uint32_t excl = PHYS_RD32(hdr + BCAST_HDR_EXCL);
            bcast_span(~BCAST_EXCL_COLS(excl), 5, 10);
            bcast_span(~BCAST_EXCL_ROWS(excl), 6, 12);
            if (route_my_peer() == 0xFFFFFFFF) {
                sim_error(ETH_ERR_BCAST_NO_COORD);
            }
            uint32_t node_info = PHYS_RD32(NODE_INFO_LOCAL_ADDR);
            uint32_t self = bcast_chip_bit(((node_info >> 16) & 0x3F) | (((node_info >> 24) & 0x3F) << 6));
            uint32_t bn = PHYS_RD32(BCAST_ROUTE_TABLE_ADDR);
            uint32_t known = self;
            for (uint32_t i = 0; i < bn; i++) {
                known |= bcast_chip_bit(PHYS_RD32(BCAST_ROUTE_TABLE_ADDR + 4 + (4 * i)));
            }
            if (!chips || (chips & ~known)) {
                sim_error(ETH_ERR_BCAST_CHIP);
            }
            if (chips & self) {
                bcast_to_grid(sys_lo, tag, payload, excl);
            }
            for (uint32_t i = 0; i < bn; i++) {
                uint32_t remote = PHYS_RD32(BCAST_ROUTE_TABLE_ADDR + 4 + 4 * i);
                if (!(chips & bcast_chip_bit(remote))) {
                    continue;
                }
                if (route_my_peer() == remote) {
                    bcast_to_peer(sys_lo, tag, payload, excl, send_seq);
                } else {
                    relay_wait(route_egress(remote), OP_BROADCAST, sys_lo, excl, payload, tag, 0);
                }
            }
            uint32_t wr_req = PHYS_RD32(REQ_QUEUE_BASE + 0);
            PHYS_WR32(REQ_QUEUE_BASE + 0, wr_req + 1); // host polls these for write completion
            PHYS_WR32(REQ_QUEUE_BASE + 4, wr_req + 1);
        }
        // an unmodeled command variant -- advancing rdptr without servicing it would stall the
        // host, so anything unexpected here needs handling above.
        PHYS_WR32(REQ_RDPTR, (rdptr + 1) & CMD_BUF_PTR_MASK);
    }
}

// Drain the remote-routing queue and service the link inbox. Called both from the main loop and,
// crucially, from the active-erisc app's cooperative yield (eth_yield_entry) so routing continues
// while metal's app holds the core. State lives in L1 so it survives across those two call sites.
// Each role runs out of line and only when it has work, keeping the poll short: every remote command's
// reply waits on it.
void eth_service(void) {
    if (!routing_enabled()) {
        return;
    }
    uint32_t send_seq = PHYS_RD32(SEND_SEQ_ADDR);
    if ((PHYS_RD32(REQ_RDPTR) ^ PHYS_RD32(REQ_WRPTR)) & CMD_BUF_PTR_MASK) {
        service_request_queue(&send_seq); // ingress: my host queue (single-hop, or relay to a sibling egress)
    }
    if (PHYS_RD32(REQ_INBOX_ADDR + PKT_SEQ) != PHYS_RD32(LAST_RECV_SEQ_ADDR)) {
        service_inbox(); // receiver: a peer forwarded a request to me
    }
    if (PHYS_RD32(RELAY_DOORBELL_ADDR)) {
        PHYS_WR32(RELAY_DOORBELL_ADDR, 0); // before the scan, so a post landing during it rings again
        uint32_t n = PHYS_RD32(ROUTE_TABLE_ADDR);
        for (uint32_t i = 0; i < n; i++) {
            if (PHYS_RD32(RELAY_REQ_BASE + i * RELAY_SLOT_SIZE + PKT_SEQ) != PHYS_RD32(RELAY_LAST_SEQ_BASE + 4 * i)) {
                service_relay(i, &send_seq); // egress: a sibling forwarded a relay to me; do its single hop
            }
        }
    }
    PHYS_WR32(SEND_SEQ_ADDR, send_seq);
}

// Seed the NOC command buffers a launched kernel inherits.
static void noc_init(void) {
    for (uint32_t n = 0; n < 2; n++) { // NUM_NOCS
        uint32_t base = n ? NOC1_REGS_BASE : NOC0_REGS_BASE;
        uint32_t coord = (PHYS_RD32(base + NOC_NODE_ID) & 0xFFFu) << NOC_COORD_REG_OFFSET;
        PHYS_WR32(base + NCRISC_WR_CMD_BUF * NOC_CMD_BUF_STRIDE + NOC_TARG_ADDR_MID, coord);
        PHYS_WR32(base + NCRISC_WR_REG_CMD_BUF * NOC_CMD_BUF_STRIDE + NOC_TARG_ADDR_MID, coord);
        PHYS_WR32(base + NCRISC_AT_CMD_BUF * NOC_CMD_BUF_STRIDE + NOC_RET_ADDR_LO, MEM_NOC_ATOMIC_RET_VAL_ADDR);
        PHYS_WR32(base + NCRISC_AT_CMD_BUF * NOC_CMD_BUF_STRIDE + NOC_RET_ADDR_MID, coord);
        PHYS_WR32(base + NCRISC_RD_CMD_BUF * NOC_CMD_BUF_STRIDE + NOC_CTRL, NOC_RD_CTRL_STATIC);
        PHYS_WR32(base + NCRISC_RD_CMD_BUF * NOC_CMD_BUF_STRIDE + NOC_RET_ADDR_MID, coord);
    }
}

// The base fw and app share NOC0 command buffer 0. Preserve the app's state while servicing a
// cooperative yield so a resumed stateful NOC operation sees exactly the registers it left behind.
// Non-static: referenced by the crt0 yield shim.
void eth_yield_service(void) {
    uint32_t targ_lo = PHYS_RD32(NOC0_REGS_BASE + NOC_TARG_ADDR_LO);
    uint32_t targ_mid = PHYS_RD32(NOC0_REGS_BASE + NOC_TARG_ADDR_MID);
    uint32_t ret_lo = PHYS_RD32(NOC0_REGS_BASE + NOC_RET_ADDR_LO);
    uint32_t ret_mid = PHYS_RD32(NOC0_REGS_BASE + NOC_RET_ADDR_MID);
    uint32_t ctrl = PHYS_RD32(NOC0_REGS_BASE + NOC_CTRL);
    uint32_t at_len_be = PHYS_RD32(NOC0_REGS_BASE + NOC_AT_LEN_BE);

    eth_service();

    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_LO, targ_lo);
    PHYS_WR32(NOC0_REGS_BASE + NOC_TARG_ADDR_MID, targ_mid);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_LO, ret_lo);
    PHYS_WR32(NOC0_REGS_BASE + NOC_RET_ADDR_MID, ret_mid);
    PHYS_WR32(NOC0_REGS_BASE + NOC_CTRL, ctrl);
    PHYS_WR32(NOC0_REGS_BASE + NOC_AT_LEN_BE, at_len_be);
}

// Handle a RUN_MSG_GO by launching the enabled processor's kernel, mirroring the active/idle-erisc
// base FW: read launch[launch_msg_rd_ptr], resolve the kernel entry, and call it. The kernel runs
// cooperatively -- it yields back through ETH_APP_YIELD_PTR_ADDR so routing continues -- and returns
// here on termination, at which point we ack the host by clearing the signal to RUN_MSG_DONE (0).
static void eth_launch_kernel(void) {
    uint32_t rd_ptr = PHYS_RD32(LAUNCH_MSG_RD_PTR);
    uint32_t launch = LAUNCH_BASE + rd_ptr * LAUNCH_STRIDE;
    // A peered eth core is ProgrammableCoreType::ACTIVE_ETH; an idle one is IDLE_ETH.
    uint32_t core_type = (route_my_peer() != 0xFFFFFFFF) ? CORE_TYPE_ACTIVE_ETH : CORE_TYPE_IDLE_ETH;

    if (PHYS_RD32(launch + ENABLES_OFF) & 1u) { // EthProcessorTypes::DM0
        uint32_t kcfg_base = PHYS_RD32(launch + KCFG_BASE_OFF + core_type * 4);
        uint32_t entry = kcfg_base + PHYS_RD32(launch + KTEXT_OFF);

        // setup_kernel_launch_args(): point the kernel's runtime-arg bases at its config region.
        uint32_t rta = PHYS_RD32(launch + RTA_OFF_OFF); // {rta_offset:lo16, crta_offset:hi16}
        PHYS_WR32(RTA_L1_BASE_ADDR, kcfg_base + (rta & 0xFFFFu));
        PHYS_WR32(CRTA_L1_BASE_ADDR, kcfg_base + (rta >> 16));
        // risc_init(): my_x[n]/my_y[n] are this core's NOC-n coordinate (the kernel routes credits to it).
        for (uint32_t n = 0; n < 2; n++) { // NUM_NOCS
            uint32_t id = PHYS_RD32((n ? NOC1_REGS_BASE : NOC0_REGS_BASE) + NOC_NODE_ID);
            ((volatile uint8_t *)MY_X_ADDR)[n] = id & NOC_NODE_ID_MASK;
            ((volatile uint8_t *)MY_Y_ADDR)[n] = (id >> NOC_ADDR_NODE_ID_BITS) & NOC_NODE_ID_MASK;
        }

        noc_init();
        eth_call_kernel(entry, KERNEL_GP, KERNEL_STACK_TOP);
    }

    PHYS_WR32(ETH_GO_MSG_ADDR, PHYS_RD32(ETH_GO_MSG_ADDR) & 0x00FFFFFFu);
}

void eth_fw_main(void) {
    uint32_t hb = 0;

    // Route the app's periodic yield through the base fw's routing service.
    PHYS_WR32(ETH_APP_YIELD_PTR_ADDR, (uint32_t)&eth_yield_entry);

    route_cache_init();
    noc_init();

    for (;;) {
        hb = (hb + 1) & 0xFFFFu;
        PHYS_WR32(ETH_HEARTBEAT_ADDR, (BASE_FW_HEARTBEAT_SIGNATURE << 16) | hb);

        uint32_t go = PHYS_RD32(ETH_GO_MSG_ADDR);
        if ((go >> 24) == RUN_MSG_INIT) {
            PHYS_WR32(ETH_GO_MSG_ADDR, go & 0x00FFFFFFu);
        } else if ((go >> 24) == RUN_MSG_GO) {
            eth_launch_kernel();
        }

        eth_service();
    }
}
